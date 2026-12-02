import hashlib
import json
import logging

from google.genai.types import Content, Part

from ..core.interfaces import GuardDecision

logger = logging.getLogger(__name__)


class ToneHintStep:
    """Вставляет tone hint в последнее сообщение пользователя."""

    def __init__(self, tone_hints: dict | None = None, analyzer=None):
        self.tone_hints = tone_hints or {}
        self.analyzer = analyzer

    def apply(self, new_contents: list, callback_context) -> None:
        if not self.analyzer or not self.tone_hints:
            return
        emotion = callback_context.state.get("current_emotion", "neutral")
        tone_hint = self.tone_hints.get(emotion)
        if tone_hint and new_contents and new_contents[-1].role == "user" and new_contents[-1].parts:
            part = new_contents[-1].parts[0]
            prefix = f"{part.text}\n\n" if part.text else ""
            new_part = Part(text=f"{prefix}[Tone hint: {tone_hint}]")
            new_parts = [new_part] + new_contents[-1].parts[1:]
            new_contents[-1] = Content(role="user", parts=new_parts)


class ToolGuardStep:
    """Проверяет вызов инструмента через guards и HITL."""

    def __init__(self, guards=None, enable_hitl: bool = False, hitl_tools=None):
        self.guards = guards or []
        self.enable_hitl = enable_hitl
        self.hitl_tools = hitl_tools or set()

    def check(self, tool, args, tool_context):
        force_hitl = False
        is_safe = False
        for guard in self.guards:
            decision = guard.check(tool.name, args, {})
            if decision == GuardDecision.DENY:
                return {"error": f"Tool '{tool.name}' blocked by security guard."}
            elif decision == GuardDecision.REQUIRE_HITL:
                force_hitl = True
            elif decision == GuardDecision.ALLOW:
                is_safe = True

        needs_hitl = False
        if force_hitl:
            needs_hitl = True
        elif not is_safe and self.enable_hitl and tool.name in self.hitl_tools:
            needs_hitl = True

        if needs_hitl:
            args_str = json.dumps(args, sort_keys=True, ensure_ascii=False)
            args_hash = hashlib.md5(args_str.encode("utf-8")).hexdigest()[:8]
            state_key = f"hitl_approved_{tool.name}_{args_hash}"
            state = getattr(tool_context, "state", {})
            if not state.get(state_key):
                return {
                    "status": "confirmation_required",
                    "message": (
                        f"⚠️ HITL: Действие '{tool.name}' требует подтверждения пользователя. "
                        f"Аргументы: {args}. "
                        f"Спросите пользователя, разрешить ли это действие. "
                        f"Если он согласен, вызовите инструмент `approve_action` с параметрами: "
                        f"tool_name='{tool.name}', args_hash='{args_hash}'. "
                        f"После этого вы сможете снова вызвать '{tool.name}'."
                    ),
                }
        return None


class MemorySearchStep:
    """Дополняет запрос пользователя найденными воспоминаниями и фактами."""

    def __init__(self, memory_provider=None, fact_memory_provider=None, secret_editor=None):
        self.memory_provider = memory_provider
        self.fact_memory_provider = fact_memory_provider
        self.secret_editor = secret_editor

    def apply(self, session_id: str, new_contents: list) -> None:
        if not new_contents:
            return
        if new_contents[-1].role == "user" and new_contents[-1].parts:
            part = new_contents[-1].parts[0]
            if query := (getattr(part, "text", "") or ""):
                mem_text = ""
                if self.memory_provider:
                    if memories := self.memory_provider.search(query, limit=3):
                        joined = "\n".join(f"- {m}" for m in memories)
                        mem_text += f"\n\n[Relevant context from past conversations]:\n{joined}"
                        logger.info("Найдено %d фрагментов в памяти.", len(memories))
                if self.fact_memory_provider:
                    if facts := self.fact_memory_provider.search(query, limit=5):
                        joined_facts = "\n".join(f"- {f}" for f in facts)
                        mem_text += f"\n\n[Known facts about user]:\n{joined_facts}"
                        logger.info("Найдено %d фактов о пользователе.", len(facts))
                if mem_text:
                    safe_mem_text = (
                        self.secret_editor.redact(
                            mem_text, session_id=session_id, event_id="memory_context", role="system"
                        )
                        if self.secret_editor
                        else mem_text
                    )
                    new_part = Part(text=query + safe_mem_text)
                    new_parts = [new_part] + new_contents[-1].parts[1:]
                    new_contents[-1] = Content(role="user", parts=new_parts)


class EmptyResponseStep:
    """Восстанавливает пустой ответ модели из последнего сообщения пользователя."""

    def __init__(self, flag_key: str, event_to_text):
        self.flag_key = flag_key
        self.event_to_text = event_to_text

    def handle(self, callback_context, llm_response) -> None:
        callback_context.state[self.flag_key] = False
        error_count = callback_context.state.get("error_count", 0) + 1
        callback_context.state["error_count"] = error_count
        reason = f"Сбой API: {llm_response.error_code}" if llm_response.error_code else "Модель вернула пустоту"
        logger.warning("%s. Сбой №%d.", reason, error_count)
        if session := callback_context.session:
            for event in reversed(session.events):
                if event.author == "user":
                    if text := self.event_to_text(event):
                        llm_response.content = Content(role="model", parts=[Part(text=text)])
                        llm_response.error_code = None
                        llm_response.error_message = None
                    break
