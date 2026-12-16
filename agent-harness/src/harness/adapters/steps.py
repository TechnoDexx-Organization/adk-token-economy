import hashlib
import json
import logging

from google.genai.types import Content, Part

from ..core.interfaces import GuardDecision
from ..modules.cost import CostLimitExceeded
from ..modules.resilience import request_id_extra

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

    def __init__(
        self,
        memory_provider=None,
        fact_memory_provider=None,
        secret_editor=None,
        fragment_guard=None,
    ):
        self.memory_provider = memory_provider
        self.fact_memory_provider = fact_memory_provider
        self.secret_editor = secret_editor
        # Необязательный заслон на подмешиваемые фрагменты. Нужен потому, что
        # память хранит прошлые реплики как есть: там может оказаться и
        # безобидное упоминание системного промпта, и настоящая инъекция,
        # осевшая в истории. Отбрасываем фрагмент, а не весь запрос.
        self.fragment_guard = fragment_guard

    def _keep(self, fragment: str, kind: str) -> bool:
        """Пропускает фрагмент, если заслон не задан или не сработал."""
        if self.fragment_guard is None:
            return True
        try:
            suspicious = bool(self.fragment_guard(fragment))
        except Exception as e:  # noqa: BLE001
            # Ошибка заслона не должна ломать диалог, но и пропускать
            # непроверенное в модель не стоит: теряем один фрагмент.
            logger.warning("Заслон фрагментов (%s) дал сбой: %s", kind, e)
            return False
        if suspicious:
            logger.warning(
                "Фрагмент (%s) отброшен как подозрительный: %s",
                kind,
                fragment[:120],
                extra={"kind": "memory_fragment_block", "source": kind, **request_id_extra()},
            )
        return not suspicious

    def _collect(self, provider, query, limit, label):
        """Собирает прошедшие заслон фрагменты одного провайдера."""
        if provider is None:
            return []
        try:
            found = provider.search(query, limit=limit) or []
        except Exception as e:  # noqa: BLE001
            logger.warning("Поиск в памяти (%s) не удался: %s", label, e, extra={"kind": "memory_search_error", "source": label, **request_id_extra()})
            return []
        kept = [f for f in found if self._keep(f, label)]
        if len(kept) != len(found):
            logger.info("Память (%s): %d из %d фрагментов отброшено.", label, len(found) - len(kept), len(found))
        return kept

    def apply(self, session_id: str, new_contents: list) -> None:
        if not new_contents:
            return
        if new_contents[-1].role == "user" and new_contents[-1].parts:
            part = new_contents[-1].parts[0]
            if query := (getattr(part, "text", "") or ""):
                mem_text = ""
                if memories := self._collect(self.memory_provider, query, 3, "memory"):
                    joined = "\n".join(f"- {m}" for m in memories)
                    mem_text += f"\n\n[Relevant context from past conversations]:\n{joined}"
                    logger.info("Найдено %d фрагментов в памяти.", len(memories))
                if facts := self._collect(self.fact_memory_provider, query, 5, "facts"):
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


class ToolResponseStep:
    """Вычищает секреты из ответов инструментов и обрезает слишком длинные значения."""

    def __init__(self, secret_editor=None, tool_response_max_chars: int = 10_000, cache_max_size: int = 4096):
        self.secret_editor = secret_editor
        self.tool_response_max_chars = tool_response_max_chars
        self.cache_max_size = cache_max_size
        self._processed_tool_ids: set[str] = set()

    def apply(self, session_id: str, contents: list) -> None:
        if not self.secret_editor:
            return
        for content in contents:
            if not content.parts:
                continue
            for idx, part in enumerate(content.parts):
                resp = getattr(part, "function_response", None)
                if resp is not None:
                    if not (resp_id := getattr(resp, "id", None)):
                        raw = (
                            f"{resp.name}|{json.dumps(resp.response, sort_keys=True, ensure_ascii=False, default=str)}"
                        )
                        resp_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
                    cache_key = f"{session_id}:{resp_id}"
                    if cache_key in self._processed_tool_ids:
                        continue
                    if len(self._processed_tool_ids) > self.cache_max_size:
                        self._processed_tool_ids.clear()
                    self._processed_tool_ids.add(cache_key)
                    response = resp.response
                    if isinstance(response, dict):
                        new_response = dict(response)
                        changed = False
                        for key, value in new_response.items():
                            if isinstance(value, str):
                                safe = self.secret_editor.redact(
                                    value, session_id=session_id, event_id="tool_response", role="tool"
                                )
                                if len(safe) > self.tool_response_max_chars:
                                    safe = f"{safe[: self.tool_response_max_chars]}\n...[TRUNCATED: {len(value)} -> {self.tool_response_max_chars}]"
                                if safe != value:
                                    new_response[key] = safe
                                    changed = True
                        if changed:
                            new_resp = resp.model_copy(update={"response": new_response})
                            new_part = part.model_copy(update={"function_response": new_resp})
                            content.parts[idx] = new_part


class ModelResponseStep:
    """Обрабатывает ответ модели: пустоту, canary, метрики и лимит бюджета."""

    def __init__(
        self,
        cost_tracker,
        empty_response_step,
        canary_guard=None,
        flag_key: str = "_processed",
    ):
        self.canary_guard = canary_guard
        self.cost_tracker = cost_tracker
        self.flag_key = flag_key
        self.empty_response_step = empty_response_step

    def handle(self, callback_context, llm_response) -> None:
        is_empty = (
            not llm_response.content
            or not llm_response.content.parts
            or not any(p.text for p in llm_response.content.parts)
        )
        if is_empty:
            self.empty_response_step.handle(callback_context, llm_response)
            return
        has_function_call = any(part.function_call is not None for part in llm_response.content.parts)
        if reply_text := "".join(part.text for part in llm_response.content.parts if part.text):
            if self.canary_guard and self.canary_guard.check_outgoing(
                reply_text, session_id=getattr(callback_context.session, "id", "")
            ):
                # Маркер в ответе модели => системный промпт утёк наружу.
                callback_context.state["canary_leak"] = True
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Ответ модели:\n%s\n%s", reply_text, "=" * 20)
        if llm_response.usage_metadata:
            cached = getattr(llm_response.usage_metadata, "cached_content_token_count", 0)
            prompt = getattr(llm_response.usage_metadata, "prompt_token_count", 0)
            total = getattr(llm_response.usage_metadata, "total_token_count", 0)
            logger.info(
                "Метрики: prompt=%s, cached=%s",
                prompt,
                cached,
                extra={"kind": "usage_metrics", "prompt_tokens": prompt, "cached_tokens": cached, **request_id_extra()},
            )
            try:
                model_name = callback_context.state.get("model_name", "unknown")
                self.cost_tracker.track(
                    model_name=model_name,
                    prompt_tokens=prompt,
                    cached_tokens=cached,
                    total_tokens=total,
                )
                self.cost_tracker.check_limit()
            except CostLimitExceeded as exc:
                # Бюджет исчерпан: помечаем состояние и останавливаем исполнение.
                callback_context.state["cost_limit_exceeded"] = True
                llm_response.content = Content(
                    role="model",
                    parts=[Part(text=f"⛔ {exc}")],
                )
                llm_response.error_code = "cost_limit_exceeded"
                llm_response.error_message = str(exc)
                return
        if not has_function_call:
            callback_context.state[self.flag_key] = False
            logger.debug("after_model: финал, флаг снят")
