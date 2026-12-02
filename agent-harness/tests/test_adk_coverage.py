"""P1-14a: покрытие шести непокрытых методов `ADKAgentCallbacks` из `adk.py`.

Каждый тест вызывает метод на простом входе и проверяет результат:
возвращаемое значение или изменение аргумента.
"""

from conftest import make_event
from google.adk.models import LlmResponse
from google.genai.types import Content, FunctionResponse, Part, UsageMetadata

from harness.adapters.adk import ADKAgentCallbacks
from harness.core.interfaces import GuardDecision
from harness.modules.cost import CostLimitExceeded, CostTracker
from harness.modules.secret_editor import SecretEditor


class FakeSession:
    def __init__(self, events, session_id="session-1"):
        self.id = session_id
        self.events = events


class FakeContext:
    def __init__(self, session, state=None):
        self.session = session
        self.state = dict(state or {})


class FakeTool:
    def __init__(self, name):
        self.name = name


class FakeToolContext:
    def __init__(self, state=None):
        self.state = dict(state or {})


class FakeAnalyzer:
    def analyze(self, text: str) -> str:
        return "neutral"


class FakeMemoryProvider:
    def __init__(self, results):
        self.results = results
        self.queries = []

    def search(self, query, limit=3):
        self.queries.append((query, limit))
        return self.results


class FakeFactMemoryProvider:
    def __init__(self, results):
        self.results = results
        self.queries = []

    def search(self, query, limit=5):
        self.queries.append((query, limit))
        return self.results


class FakeGuard:
    def __init__(self, decision):
        self.decision = decision

    def check(self, tool_name, args, context):
        return self.decision


class FakeCostTracker(CostTracker):
    """Счётчик, который записывает вызовы и сообщает об исчерпании бюджета."""

    def __init__(self, limit=1.0):
        super().__init__(limit=limit)
        self.calls = []

    def track(self, model_name, prompt_tokens, cached_tokens, total_tokens):
        self.calls.append((model_name, prompt_tokens, cached_tokens, total_tokens))
        raise CostLimitExceeded(spent=self.limit, limit=self.limit)


class FakeCostTrackerNoLimit(CostTracker):
    """Счётчик без лимита: записывает вызовы и не падает."""

    def __init__(self):
        super().__init__(limit=None)
        self.calls = []

    def track(self, model_name, prompt_tokens, cached_tokens, total_tokens):
        self.calls.append((model_name, prompt_tokens, cached_tokens, total_tokens))


# 1. _apply_tone_hint -------------------------------------------------------


def test_apply_tone_hint_appends_hint_to_last_user_message():
    callbacks = ADKAgentCallbacks(analyzer=FakeAnalyzer(), tone_hints={"neutral": "будь краток"})
    context = FakeContext(FakeSession([]), state={"current_emotion": "neutral"})
    contents = [
        Content(role="model", parts=[Part(text="прошлый ответ")]),
        Content(role="user", parts=[Part(text="вопрос")]),
    ]

    callbacks.tone_hint_step.apply(contents, context)

    assert contents[-1].parts[0].text == "вопрос\n\n[Tone hint: будь краток]"
    assert contents[0].parts[0].text == "прошлый ответ"


# 2. _process_tool_responses ------------------------------------------------


def test_process_tool_responses_redacts_secret_in_tool_output():
    callbacks = ADKAgentCallbacks(secret_editor=SecretEditor())
    secret = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2"
    response = FunctionResponse(name="read_file", response={"content": f"ключ: {secret}"})
    contents = [Content(role="model", parts=[Part(function_response=response)])]

    callbacks.tool_response_step.apply("session-1", contents)

    processed = contents[0].parts[0].function_response.response["content"]
    assert secret not in processed
    assert "[REDACTED]" in processed


# 3. _apply_memory_search ---------------------------------------------------


def test_apply_memory_search_appends_memories_and_facts_to_query():
    memory = FakeMemoryProvider(["пользователь любит Python"])
    facts = FakeFactMemoryProvider(["работает над agent-harness"])
    callbacks = ADKAgentCallbacks(memory_provider=memory, fact_memory_provider=facts)
    contents = [Content(role="user", parts=[Part(text="что я люблю?")])]

    callbacks.memory_search_step.apply("session-1", contents)

    text = contents[-1].parts[0].text
    assert text.startswith("что я люблю?")
    assert "[Relevant context from past conversations]:\n- пользователь любит Python" in text
    assert "[Known facts about user]:\n- работает над agent-harness" in text
    assert memory.queries == [("что я люблю?", 3)]
    assert facts.queries == [("что я люблю?", 5)]


# 4. before_tool ------------------------------------------------------------


def test_before_tool_requires_hitl_for_shell_command_without_approval():
    callbacks = ADKAgentCallbacks(guards=[])
    tool_context = FakeToolContext()

    result = callbacks.before_tool(FakeTool("run_shell_command"), {"cmd": "ls"}, tool_context)

    assert result["status"] == "confirmation_required"
    assert "run_shell_command" in result["message"]
    assert "approve_action" in result["message"]


def test_before_tool_allows_safe_tool_without_hitl():
    callbacks = ADKAgentCallbacks(guards=[FakeGuard(GuardDecision.ALLOW)])

    result = callbacks.before_tool(FakeTool("run_shell_command"), {"cmd": "ls"}, FakeToolContext())

    assert result is None


# 5. after_model ------------------------------------------------------------


def test_after_model_tracks_usage_and_resets_flag_on_final_answer():
    tracker = FakeCostTrackerNoLimit()
    callbacks = ADKAgentCallbacks(cost_tracker=tracker)
    context = FakeContext(FakeSession([]), state={callbacks.flag_key: True, "model_name": "gpt-4o"})
    llm_response = LlmResponse(
        content=Content(role="model", parts=[Part(text="готово")]),
        usage_metadata=UsageMetadata(prompt_token_count=10, cached_content_token_count=2, total_token_count=15),
    )

    callbacks.after_model(context, llm_response)

    assert tracker.calls == [("gpt-4o", 10, 2, 15)]
    assert context.state[callbacks.flag_key] is False


def test_after_model_stops_execution_when_cost_limit_exceeded():
    tracker = FakeCostTracker()
    callbacks = ADKAgentCallbacks(cost_tracker=tracker)
    context = FakeContext(FakeSession([]), state={callbacks.flag_key: True, "model_name": "gpt-4o"})
    llm_response = LlmResponse(
        content=Content(role="model", parts=[Part(text="готово")]),
        usage_metadata=UsageMetadata(prompt_token_count=10, cached_content_token_count=2, total_token_count=15),
    )

    callbacks.after_model(context, llm_response)

    assert tracker.calls == [("gpt-4o", 10, 2, 15)]
    assert context.state["cost_limit_exceeded"] is True
    assert llm_response.error_code == "cost_limit_exceeded"
    assert "Лимит стоимости исчерпан" in llm_response.content.parts[0].text


# 6. _handle_empty_response -------------------------------------------------


def test_handle_empty_response_restores_last_user_message():
    events = [
        make_event("user", "первый вопрос", "inv1"),
        make_event("model", "ответ", "inv1"),
        make_event("user", "последний вопрос", "inv2"),
    ]
    callbacks = ADKAgentCallbacks()
    context = FakeContext(FakeSession(events), state={callbacks.flag_key: True})
    llm_response = LlmResponse(error_code="500")

    callbacks.empty_response_step.handle(context, llm_response)

    assert context.state[callbacks.flag_key] is False
    assert context.state["error_count"] == 1
    assert llm_response.content.parts[0].text == "последний вопрос"
    assert llm_response.error_code is None
