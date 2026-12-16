"""Тесты отказоустойчивости на границе API (resilience.py)."""

import json
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from harness.modules.resilience import (
    API_KEY_HEADER,
    HEADER_NAME,
    AuthMiddleware,
    CircuitBreaker,
    CircuitBreakerLlm,
    CircuitOpenError,
    IdempotencyRegistry,
    RateLimitExceeded,
    RateLimiter,
    RequestContextMiddleware,
    api_error_handler,
    check_dependency,
    health_details,
    health_route,
    idempotent,
    request_id,
    request_id_extra,
    with_circuit_breaker,
)


# --- request_id -----------------------------------------------------------

def test_request_id_generates_uuid_by_default():
    rid = request_id()
    assert rid
    assert len(rid) == 36  # uuid4 hex с дефисами


def test_request_id_is_stable_within_context():
    first = request_id()
    second = request_id()
    assert first == second


def test_request_id_extra_injects_current_id():
    rid = "req-correl-7"
    from harness.modules import resilience

    resilience._set_request_id(rid)
    try:
        assert request_id_extra() == {"request_id": rid}
    finally:
        resilience._reset_request_id()


# --- api_error_handler ----------------------------------------------------

def _body_of(response) -> dict:
    """Извлекает dict из JSONResponse."""
    return json.loads(response.body)


def test_error_handler_returns_safe_json_shape():
    resp = api_error_handler(KeyError("boom"))
    assert resp.status_code == 500
    body = _body_of(resp)
    assert set(body.keys()) == {"error", "request_id"}
    assert body["error"] == "internal"
    assert body["request_id"]


def test_error_handler_does_not_leak_exception_message():
    resp = api_error_handler(KeyError("super-secret-detail"))
    assert "super-secret-detail" not in resp.body.decode()


def test_error_handler_carries_current_request_id(caplog):
    rid = "req-abc-123"
    # имитируем: middleware уже установил request_id
    from harness.modules import resilience

    resilience._set_request_id(rid)
    try:
        with caplog.at_level("ERROR"):
            resp = api_error_handler(RuntimeError("x"))
        assert _body_of(resp)["request_id"] == rid
        assert any("req-abc-123" in record.getMessage() for record in caplog.records)
    finally:
        resilience._reset_request_id()


# --- health_route ---------------------------------------------------------

def test_health_route_ok_shape():
    body = health_route(service_name="my-agent", version="1.2.3")
    assert body["status"] == "ok"
    assert body["service"] == "my-agent"
    assert body["version"] == "1.2.3"


def test_health_route_defaults():
    body = health_route()
    assert body["status"] == "ok"
    assert body["service"] == "harness"
    assert body["version"] == "0.0.0"


# --- check_dependency / health_details -------------------------------------

def test_check_dependency_ok():
    result = check_dependency("memory", lambda: True)
    assert result == {"name": "memory", "ok": True, "detail": "ok"}


def test_check_dependency_false():
    result = check_dependency("memory", lambda: False)
    assert result["ok"] is False
    assert result["detail"] == "unavailable"


def test_check_dependency_raises():
    def boom():
        raise ConnectionError("refused")

    result = check_dependency("memory", boom)
    assert result["ok"] is False
    assert "refused" in result["detail"]


def test_check_dependency_none():
    result = check_dependency("memory", None)
    assert result["ok"] is False
    assert result["detail"] == "no check provided"


def test_health_details_all_ok():
    details = health_details([("a", lambda: True), ("b", lambda: True)])
    assert details["status"] == "ok"
    assert all(d["ok"] for d in details["dependencies"])


def test_health_details_degraded_when_any_fails():
    details = health_details([("a", lambda: True), ("b", lambda: False)])
    assert details["status"] == "degraded"
    assert details["dependencies"][1]["ok"] is False


def test_health_details_includes_names_in_order():
    details = health_details([("first", lambda: True), ("second", lambda: True)])
    assert [d["name"] for d in details["dependencies"]] == ["first", "second"]


# --- CircuitBreaker ---------------------------------------------------------

def _boom():
    raise ConnectionError("provider down")


def test_breaker_starts_closed():
    cb = CircuitBreaker("test")
    assert cb.state == CircuitBreaker.CLOSED
    assert cb.failure_count == 0


def test_breaker_allows_calls_when_closed():
    cb = CircuitBreaker("test")
    assert cb.call(lambda: "ok") == "ok"
    assert cb.state == CircuitBreaker.CLOSED


def test_breaker_opens_after_threshold():
    cb = CircuitBreaker("test", failure_threshold=3)
    for _ in range(3):
        with pytest.raises(ConnectionError):
            cb.call(_boom)
    assert cb.state == CircuitBreaker.OPEN


def test_breaker_rejects_when_open():
    cb = CircuitBreaker("test", failure_threshold=2)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            cb.call(_boom)
    with pytest.raises(CircuitOpenError):
        cb.call(lambda: "should not run")


def test_breaker_does_not_call_fn_when_open():
    cb = CircuitBreaker("test", failure_threshold=1)
    with pytest.raises(ConnectionError):
        cb.call(_boom)
    calls = []

    def side_effect():
        calls.append(1)
        return "x"

    with pytest.raises(CircuitOpenError):
        cb.call(side_effect)
    assert calls == []  # функция не вызывалась


def test_breaker_recovers_after_cooldown():
    cb = CircuitBreaker("test", failure_threshold=2, cooldown_seconds=0.01)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            cb.call(_boom)
    assert cb.state == CircuitBreaker.OPEN

    time.sleep(0.02)
    # half-open: один пробный вызов
    assert cb.call(lambda: "recovered") == "recovered"
    assert cb.state == CircuitBreaker.CLOSED


def test_breaker_reset_closes():
    cb = CircuitBreaker("test", failure_threshold=1)
    with pytest.raises(ConnectionError):
        cb.call(_boom)
    cb.reset()
    assert cb.state == CircuitBreaker.CLOSED
    assert cb.call(lambda: "ok") == "ok"


def test_breaker_success_resets_failures():
    cb = CircuitBreaker("test", failure_threshold=3)
    with pytest.raises(ConnectionError):
        cb.call(_boom)
    with pytest.raises(ConnectionError):
        cb.call(_boom)
    assert cb.failure_count == 2
    cb.call(lambda: "ok")
    assert cb.failure_count == 0
    assert cb.state == CircuitBreaker.CLOSED


def test_state_info_shape():
    cb = CircuitBreaker("svc", failure_threshold=2, cooldown_seconds=30)
    info = cb.state_info()
    assert info["name"] == "svc"
    assert info["state"] == CircuitBreaker.CLOSED
    assert info["threshold"] == 2
    assert "failures" in info
    assert "opened_at" in info


# --- with_circuit_breaker ---------------------------------------------------

def test_with_breaker_uses_fallback_when_open():
    cb = CircuitBreaker("test", failure_threshold=1)
    with pytest.raises(ConnectionError):
        cb.call(_boom)

    result = with_circuit_breaker(cb, _boom, fallback=lambda: "fallback")
    assert result == "fallback"


def test_with_breaker_no_fallback_raises_open():
    cb = CircuitBreaker("test", failure_threshold=1)
    with pytest.raises(ConnectionError):
        cb.call(_boom)
    with pytest.raises(CircuitOpenError):
        with_circuit_breaker(cb, _boom)


def test_with_breaker_fallback_on_direct_failure():
    cb = CircuitBreaker("test", failure_threshold=3)

    def fail_once():
        raise ValueError("boom")

    result = with_circuit_breaker(cb, fail_once, fallback=lambda: "fb")
    assert result == "fb"
    # одиночный сбой не разомкнул цепь
    assert cb.state == CircuitBreaker.CLOSED


def test_with_breaker_passes_args_to_fn_and_fallback():
    cb = CircuitBreaker("test", failure_threshold=1)
    seen = []
    with pytest.raises(ConnectionError):
        cb.call(_boom)

    def fallback(*args, **kwargs):
        seen.append((args, kwargs))
        return "fb"

    result = with_circuit_breaker(cb, _boom, 1, key="v", fallback=fallback)
    assert result == "fb"
    assert seen == [((1,), {"key": "v"})]


# --- CircuitBreakerLlm (ADK-обёртка) ---------------------------------------

class _FakeLlm:
    """Фейковая ADK-модель: async-генератор ответов или ошибка."""

    def __init__(self, name: str, fail: bool = False):
        self.name = name
        self.model = name
        self.fail = fail

    async def generate_content_async(self, llm_request, stream: bool = False):
        if self.fail:
            raise ConnectionError(f"{self.name} down")
        yield {"role": "model", "content": f"response from {self.name}"}


def _run_llm(wrapped, request=None):
    """Прогоняет async-генератор обёртки до конца (в отдельном цикле)."""
    import asyncio

    async def _collect():
        return [item async for item in wrapped.generate_content_async(request)]

    return asyncio.run(_collect())


def test_breaker_llm_primary_works():
    primary = _FakeLlm("primary")
    breaker = CircuitBreaker("llm")
    wrapped = CircuitBreakerLlm(primary, breaker)

    results = _run_llm(wrapped)
    assert results == [{"role": "model", "content": "response from primary"}]
    assert breaker.state == CircuitBreaker.CLOSED


def test_breaker_llm_falls_back_on_failure():
    primary = _FakeLlm("primary", fail=True)
    backup = _FakeLlm("backup")
    breaker = CircuitBreaker("llm", failure_threshold=1)
    wrapped = CircuitBreakerLlm(primary, breaker, fallback_model=backup)

    results = _run_llm(wrapped)
    assert results == [{"role": "model", "content": "response from backup"}]


def test_breaker_llm_raises_without_fallback():
    primary = _FakeLlm("primary", fail=True)
    breaker = CircuitBreaker("llm", failure_threshold=1)
    wrapped = CircuitBreakerLlm(primary, breaker)

    with pytest.raises(ConnectionError):
        _run_llm(wrapped)


def test_breaker_llm_delegates_unknown_attrs():
    primary = _FakeLlm("primary")
    wrapped = CircuitBreakerLlm(primary, CircuitBreaker("llm"))
    assert wrapped.name == "primary"  # через __getattr__


# --- integration: FastAPI app --------------------------------------------

def _build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    # то же подключение, что и в реальном api.py
    app.add_exception_handler(Exception, api_error_handler)

    @app.get("/health")
    def health():
        return health_route(service_name="test-app", version="0.1")

    @app.get("/boom")
    def boom():
        raise KeyError("secret")

    @app.get("/request-id")
    def echo_rid():
        return {"request_id": request_id()}

    return app


def _client() -> TestClient:
    # raise_server_exceptions=False: обработчик 500 уже отработал и отдал
    # JSON; без этого флага TestClient пробрасывает исключение до теста,
    # хотя до реального клиента оно не доходит.
    return TestClient(_build_app(), raise_server_exceptions=False)


def test_health_endpoint_returns_200():
    client = _client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_unhandled_error_returns_safe_500():
    client = _client()
    resp = client.get("/boom")
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"] == "internal"
    assert body["request_id"]
    assert "secret" not in resp.text


def test_middleware_injects_x_request_id_header():
    client = _client()
    resp = client.get("/health")
    assert HEADER_NAME in resp.headers
    assert resp.headers[HEADER_NAME]


def test_middleware_honours_client_supplied_request_id():
    client = _client()
    rid = "client-rid-42"
    resp = client.get("/health", headers={HEADER_NAME: rid})
    assert resp.headers[HEADER_NAME] == rid


def test_request_id_is_visible_inside_handler():
    client = _client()
    resp = client.get("/request-id")
    rid_in_handler = resp.json()["request_id"]
    rid_in_header = resp.headers[HEADER_NAME]
    assert rid_in_handler == rid_in_header


# --- AuthMiddleware --------------------------------------------------------

def _build_auth_app(
    api_key: str | None = "secret-key", exempt_paths: set[str] | None = None
) -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(AuthMiddleware, api_key=api_key, exempt_paths=exempt_paths)
    app.add_exception_handler(Exception, api_error_handler)

    @app.get("/health")
    def health():
        return health_route(service_name="auth-test", version="0.1")

    @app.get("/models")
    def models():
        return {"models": ["m1"]}

    @app.get("/open")
    def open_route():
        return {"ok": True}

    return app


def _auth_client(api_key: str | None = "secret-key") -> TestClient:
    return TestClient(_build_auth_app(api_key), raise_server_exceptions=False)


def test_auth_blocks_without_key():
    client = _auth_client()
    resp = client.get("/models")
    assert resp.status_code == 401
    body = resp.json()
    assert body["error"] == "unauthorized"
    assert body["request_id"]


def test_auth_blocks_wrong_key():
    client = _auth_client()
    resp = client.get("/models", headers={API_KEY_HEADER: "wrong"})
    assert resp.status_code == 401


def test_auth_allows_correct_key():
    client = _auth_client()
    resp = client.get("/models", headers={API_KEY_HEADER: "secret-key"})
    assert resp.status_code == 200
    assert resp.json() == {"models": ["m1"]}


def test_auth_health_is_exempt_by_default():
    """/health доступен без ключа — мониторинг должен достучаться всегда."""
    client = _auth_client()
    resp = client.get("/health")
    assert resp.status_code == 200


def test_auth_exempt_paths_custom():
    client = TestClient(
        _build_auth_app(api_key="k", exempt_paths={"/health", "/open"}),
        raise_server_exceptions=False,
    )
    assert client.get("/open").status_code == 200
    assert client.get("/models", headers={API_KEY_HEADER: "k"}).status_code == 200
    assert client.get("/models").status_code == 401


def test_auth_disabled_when_key_none():
    client = _auth_client(api_key=None)
    resp = client.get("/models")
    assert resp.status_code == 200


def test_auth_unauthorized_does_not_leak_request_body():
    """401 приходит без исполнения хендлера (нет утечки через error handler)."""
    client = _auth_client()
    resp = client.get("/models", headers={API_KEY_HEADER: ""})
    assert resp.status_code == 401
    assert "models" not in resp.text


# --- RateLimiter ------------------------------------------------------------

def test_rate_limiter_allows_up_to_limit():
    limiter = RateLimiter(limit=3, window_seconds=60)
    for _ in range(3):
        limiter.check("client-1")  # не должно бросить


def test_rate_limiter_exceeds():
    limiter = RateLimiter(limit=2, window_seconds=60)
    limiter.check("c")
    limiter.check("c")
    with pytest.raises(RateLimitExceeded) as excinfo:
        limiter.check("c")
    assert excinfo.value.retry_after > 0


def test_rate_limiter_retry_after_header():
    limiter = RateLimiter(limit=1, window_seconds=60)
    limiter.check("c")
    with pytest.raises(RateLimitExceeded) as excinfo:
        limiter.check("c")
    # для Retry-After можно взять int
    assert int(excinfo.value.retry_after) >= 1


def test_rate_limiter_remaining():
    limiter = RateLimiter(limit=3, window_seconds=60)
    assert limiter.remaining("c") == 3
    limiter.check("c")
    assert limiter.remaining("c") == 2


def test_rate_limiter_per_client():
    limiter = RateLimiter(limit=1, window_seconds=60)
    limiter.check("a")
    limiter.check("b")  # другой клиент — ок
    with pytest.raises(RateLimitExceeded):
        limiter.check("a")


def test_rate_limiter_window_expires():
    limiter = RateLimiter(limit=1, window_seconds=0.15)
    limiter.check("c")
    time.sleep(0.2)  # больше окна (окно снизу ограничено 0.1s)
    limiter.check("c")  # окно истекло


def test_rate_limiter_reset():
    limiter = RateLimiter(limit=1, window_seconds=60)
    limiter.check("c")
    with pytest.raises(RateLimitExceeded):
        limiter.check("c")
    limiter.reset("c")
    limiter.check("c")  # сброшено


# --- IdempotencyRegistry / idempotent ---------------------------------------

def test_idempotency_registry_put_get():
    reg = IdempotencyRegistry()
    reg.put("k", {"result": 42})
    assert reg.get("k") == {"result": 42}


def test_idempotency_registry_ttl_expires():
    reg = IdempotencyRegistry(ttl_seconds=0.05)
    reg.put("k", "v")
    time.sleep(0.06)
    assert reg.get("k") is None


def test_idempotency_decorator_caches_result():
    reg = IdempotencyRegistry()
    calls = []

    @idempotent(reg, key_fn=lambda tool, args, **kw: f"{tool}:{args}")
    def run_tool(tool, args):
        calls.append((tool, args))
        return f"done-{tool}-{args}"

    assert run_tool("write_file", "abc") == "done-write_file-abc"
    assert run_tool("write_file", "abc") == "done-write_file-abc"
    assert len(calls) == 1  # второй раз — из кэша


def test_idempotency_decorator_different_keys():
    reg = IdempotencyRegistry()
    calls = []

    @idempotent(reg, key_fn=lambda tool, args, **kw: f"{tool}:{args}")
    def run_tool(tool, args):
        calls.append(args)
        return args

    run_tool("write_file", "a")
    run_tool("write_file", "b")  # другой args — выполнится
    assert calls == ["a", "b"]


def test_idempotency_registry_evicts_oldest_when_full():
    reg = IdempotencyRegistry(ttl_seconds=3600, max_entries=3)
    reg.put("a", 1)
    reg.put("b", 2)
    reg.put("c", 3)
    reg.put("d", 4)  # должно вытеснить что-то из a/b/c
    assert reg.contains("d")
    # осталось не более max_entries
    kept = [k for k in ("a", "b", "c", "d") if reg.contains(k)]
    assert len(kept) <= 3
