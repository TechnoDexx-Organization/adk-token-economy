import difflib
import hashlib
import json
import logging
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.genai.types import Content, Part

from ..modules.analyzer import EmotionAnalyzer
from ..modules.canary import CanaryGuard
from ..modules.cost import CostTracker
from ..modules.memory import FactMemoryProvider, MemoryProvider
from ..modules.resilience import request_id_extra
from ..modules.secret_editor import SecretEditor
from ..modules.sparsifier import TextSparsifier
from ..modules.storage import ColdStorage
from ..modules.window import SlidingWindow
from .steps import (
    EmptyResponseStep,
    MemorySearchStep,
    ModelResponseStep,
    ToneHintStep,
    ToolGuardStep,
    ToolResponseStep,
)

logger = logging.getLogger(__name__)

# Заглушка, которая подставляется вместо заблокированного сообщения.
# Живёт в ядре, потому что нужна адаптеру; сам guard — плагин.
BLOCKED_PLACEHOLDER = "[BLOCKED: Prompt Injection Detected]"


class ADKAgentCallbacks:
    """
    Класс-адаптер, который транслирует логику Harness в колбэки Google ADK.
    """

    def __init__(
        self,
        analyzer: EmotionAnalyzer | None = None,
        sparsifier: TextSparsifier | None = None,
        storage: ColdStorage | None = None,
        window: SlidingWindow | None = None,
        tone_hints: dict | None = None,
        guards: list | None = None,
        secret_editor: SecretEditor | None = None,
        enable_hitl: bool = True,
        memory_provider: MemoryProvider | None = None,
        fact_memory_provider: FactMemoryProvider | None = None,
        canary_guard: CanaryGuard | None = None,
        cost_tracker: CostTracker | None = None,
        prompt_guard: Any | None = None,
    ):
        self.analyzer = analyzer
        self.sparsifier = sparsifier
        self.storage = storage
        self.window = window
        self.tone_hints = tone_hints or {}
        self.tone_hint_step = ToneHintStep(tone_hints=self.tone_hints, analyzer=self.analyzer)
        self.guards = guards or []
        # Передаем storage в SecretEditor, чтобы аудит работал
        self.secret_editor = secret_editor or SecretEditor(storage=storage)
        self.enable_hitl = enable_hitl
        self.memory_provider = memory_provider
        self.fact_memory_provider = fact_memory_provider
        # Канареечный токен: None => защита выключена (маркер в промпт не вставляется)
        self.canary_guard = canary_guard
        # Семантическая защита от инъекций: None => выключена
        self.prompt_guard = prompt_guard
        self.cost_tracker = cost_tracker or CostTracker()
        self.flag_key = "_processed"
        self.ledger_key = "_ledger_upto"

        self.hitl_tools = {"run_shell_command", "write_file", "manage_rag_stack"}
        self.tool_guard_step = ToolGuardStep(
            guards=self.guards, enable_hitl=self.enable_hitl, hitl_tools=self.hitl_tools
        )
        self.empty_response_step = EmptyResponseStep(flag_key=self.flag_key, event_to_text=self._event_to_text)
        self.memory_search_step = MemorySearchStep(
            memory_provider=self.memory_provider,
            fact_memory_provider=self.fact_memory_provider,
            secret_editor=self.secret_editor,
            fragment_guard=self._fragment_guard,
        )
        self.model_response_step = ModelResponseStep(
            canary_guard=self.canary_guard,
            cost_tracker=self.cost_tracker,
            flag_key=self.flag_key,
            empty_response_step=self.empty_response_step,
        )
        self.tool_response_max_chars = 10_000

        self._sparse_cache: dict[str, str] = {}
        self._emotion_cache: dict[str, str] = {}
        self._final_cache: dict[str, str] = {}
        self._cache_max_size = 4096
        self.tool_response_step = ToolResponseStep(
            secret_editor=self.secret_editor,
            tool_response_max_chars=self.tool_response_max_chars,
            cache_max_size=self._cache_max_size,
        )

    def _event_to_text(self, event) -> str:
        if not event.content or not event.content.parts:
            return ""
        return "".join(part.text for part in event.content.parts if part.text)

    def _event_key(self, event) -> str:
        if event_id := getattr(event, "id", "") or "":
            return event_id
        raw = f"{getattr(event, 'author', '')}|{getattr(event, 'invocation_id', '')}|{self._event_to_text(event)}"
        return "synthetic-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _cache_key(self, session_id: str, event_key: str) -> str:
        return f"{session_id}:{event_key}"

    def _role_of(self, event) -> str:
        return "user" if getattr(event, "author", "") == "user" else "model"

    @staticmethod
    def _get_opcodes(original: str, processed: str) -> list:
        """Возвращает список opcodes для манифеста."""
        matcher = difflib.SequenceMatcher(None, original, processed, autojunk=False)
        return matcher.get_opcodes()

    def _evict_lru(self, cache: dict):
        while len(cache) > self._cache_max_size:
            oldest_key = next(iter(cache))
            del cache[oldest_key]

    @staticmethod
    def _has_parts(event) -> bool:
        content = getattr(event, "content", None)
        return bool(content and getattr(content, "parts", None))

    @staticmethod
    def _tool_payload(event) -> str:
        payload = []
        for part in getattr(event.content, "parts", []) or []:
            call = getattr(part, "function_call", None)
            response = getattr(part, "function_response", None)
            if call is not None:
                payload.append({"call": getattr(call, "name", "")})
            elif response is not None:
                payload.append({"response": getattr(response, "name", "")})
        return json.dumps(payload, ensure_ascii=False) if payload else ""

    def _ledger_new_events(self, session, callback_context: CallbackContext) -> None:
        if not self.storage:
            return
        events = list(session.events or [])
        logged_upto = callback_context.state.get(self.ledger_key, 0) or 0
        if logged_upto > len(events):
            logged_upto = 0
        for event in events[logged_upto:]:
            text = self._event_to_text(event)
            kind = "user_message" if self._role_of(event) == "user" else "model_message"
            if not text:
                text = self._tool_payload(event)
                kind = "tool_event"
            if not text:
                continue
            self.storage.log(
                session.id,
                self._role_of(event),
                text,
                invocation_id=getattr(event, "invocation_id", "") or "",
                event_id=self._event_key(event),
                kind=kind,
            )
        callback_context.state[self.ledger_key] = len(events)

    def _process_last_user_message(self, session, callback_context: CallbackContext) -> str | None:
        last_user_event = next(
            (
                event
                for event in reversed(session.events or [])
                if getattr(event, "author", "") == "user" and self._event_to_text(event)
            ),
            None,
        )
        if last_user_event is None:
            return None

        original = self._event_to_text(last_user_event)
        event_key = self._event_key(last_user_event)
        cache_key = self._cache_key(session.id, event_key)
        invocation_id = getattr(last_user_event, "invocation_id", "") or ""

        if self.analyzer:
            emotion = self._emotion_cache.get(cache_key)
            if emotion is None:
                emotion = self.analyzer.analyze(original)
                self._evict_lru(self._emotion_cache)
                self._emotion_cache[cache_key] = emotion
            callback_context.state["current_emotion"] = emotion

        processed = original
        if self.sparsifier:
            cached = self._sparse_cache.get(cache_key)
            if cached is None:
                processed = self.sparsifier.process(original, {})
                self._evict_lru(self._sparse_cache)
                self._sparse_cache[cache_key] = processed
                self._final_cache.pop(cache_key, None)
                if self.storage and processed != original:
                    self.storage.log_manifest(
                        session.id,
                        event_id=event_key,
                        invocation_id=invocation_id,
                        role="user",
                        original=original,
                        processed=processed,
                        opcodes=self._get_opcodes(original, processed),
                        ops=["sparsify"],
                    )
            else:
                processed = cached
        return processed

    def _apply_prompt_guard(self, contents: list[Content]) -> bool:
        """Заменяет текст пользовательских сообщений заглушкой при инъекции.

        Возвращает True, если хотя бы одно сообщение было заблокировано.

        Вызывать это нужно ДО `MemorySearchStep` и `ToneHintStep`. Защита
        работает в любом случае, но граница проверки важна: если вызвать позже,
        заслон получает текст вместе с тем, что харнесс подмешал сам, и
        безобидная фраза «system prompt» из прошлой реплики блокирует весь
        запрос. Непредусмотренная ветка исполнения, исправлена 14.12.2026 —
        см. tests/test_guard_scope.py.
        """
        if not self.prompt_guard:
            return False
        blocked = False
        for content in contents:
            if content.role != "user" or not content.parts:
                continue
            text = "".join(part.text for part in content.parts if part.text)
            if not text or not self.prompt_guard.check(text):
                continue
            content.parts = [Part(text=BLOCKED_PLACEHOLDER)]
            blocked = True
        return blocked

    def _fragment_guard(self, fragment: str) -> bool:
        """Заслон для отдельного фрагмента памяти (True = подозрительный).

        Память хранит прошлые реплики как есть, поэтому подмешивать их в
        контекст без проверки нельзя. Отличие от `_apply_prompt_guard`:
        отбрасывается сам фрагмент, а не запрос пользователя.
        """
        if not self.prompt_guard:
            return False
        return bool(self.prompt_guard.check(fragment))

    def _final_text(self, session_id: str, event) -> str:
        event_key = self._event_key(event)
        cache_key = self._cache_key(session_id, event_key)
        cached = self._final_cache.get(cache_key)
        if cached is not None:
            return cached

        text = self._event_to_text(event)
        if self._role_of(event) == "user":
            text = self._sparse_cache.get(cache_key, text)

        window = self.window
        if window is not None:
            compacted = window.compact(text)
            if compacted != text:
                self._log_cap_manifest(session_id, event, text, compacted)
                text = compacted

        self._evict_lru(self._final_cache)
        self._final_cache[cache_key] = text
        return text

    def _log_cap_manifest(self, session_id: str, event, original: str, processed: str) -> None:
        if not self.storage:
            return
        self.storage.log_manifest(
            session_id,
            event_id=self._event_key(event),
            invocation_id=getattr(event, "invocation_id", "") or "",
            role=self._role_of(event),
            original=original,
            processed=processed,
            opcodes=self._get_opcodes(original, processed),
            ops=["cap"],
        )

    def _select_events(self, session) -> list:
        events = [event for event in (session.events or []) if self._has_parts(event)]
        window = self.window
        if window is None:
            return events
        return window.select(events, size=lambda e: self._final_size(session.id, e))

    def _final_size(self, session_id: str, event) -> int:
        window = self.window
        return 0 if window is None else window.count(self._final_text(session_id, event))

    def _build_contents(self, session_id: str, events: list) -> list:
        contents: list[Content] = []
        for event in events:
            content = event.content
            if not content or not content.parts:
                continue
            parts: list[Part] = []
            final_text = self._final_text(session_id, event)
            if self.canary_guard and self.canary_guard.check_incoming(final_text, session_id=session_id):
                # Во входящем тексте канареечный маркер — это провокация/инъекция.
                # Текст в модель не уходит, заменяется заглушкой.
                final_text = "[BLOCKED: обнаружен канареечный маркер в запросе — вероятная prompt injection]"
            safe_text = (
                self.secret_editor.redact(
                    final_text,
                    session_id=session_id,
                    event_id=self._event_key(event),
                    invocation_id=getattr(event, "invocation_id", ""),
                    role=self._role_of(event),
                )
                if self.secret_editor
                else final_text
            )

            is_first_text = True
            for part in content.parts:
                if part.text:
                    if is_first_text:
                        parts.append(Part(text=safe_text))
                        is_first_text = False
                else:
                    parts.append(part)
            if parts:
                contents.append(Content(role=self._role_of(event), parts=parts))
        return contents

    def before_model(self, callback_context: CallbackContext, llm_request: LlmRequest):
        session = callback_context.session
        if not session:
            return
        self._ledger_new_events(session, callback_context)
        is_tool_step = callback_context.state.get(self.flag_key, False)
        if not is_tool_step:
            self._process_last_user_message(session, callback_context)
        selected = self._select_events(session)
        new_contents = self._build_contents(session.id, selected)
        self.tool_response_step.apply(session.id, new_contents)
        if not is_tool_step:
            # Порядок задаёт границу проверки (исправлено 14.12.2026): сперва
            # проверяется авторский текст пользователя, и только потом в него
            # подмешиваются память и tone hint. Защита при этом не отключается
            # — она всегда на месте, вопрос лишь в том, что именно она видит.
            self._apply_prompt_guard(new_contents)
            self.memory_search_step.apply(session.id, new_contents)
            self.tone_hint_step.apply(new_contents, callback_context)
        window = self.window
        if window is not None:
            mode = window.describe()
            total_tokens = sum(window.count(self._final_text(session.id, event)) for event in selected)
        else:
            mode = "вся история"
            total_tokens = 0
        logger.info(
            "Контекст (%s): сообщений=%d, токенов~%d",
            mode,
            len(new_contents),
            total_tokens,
            extra={
                "kind": "context_metrics",
                "mode": mode,
                "messages": len(new_contents),
                "approx_tokens": total_tokens,
                **request_id_extra(),
            },
        )
        llm_request.contents = new_contents
        callback_context.state[self.flag_key] = True
        callback_context.state["model_name"] = llm_request.model

    def before_tool(self, tool, args, tool_context):
        return self.tool_guard_step.check(tool, args, tool_context)

    def after_model(self, callback_context: CallbackContext, llm_response: LlmResponse):
        return self.model_response_step.handle(callback_context, llm_response)
