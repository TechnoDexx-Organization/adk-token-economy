"""Отказоустойчивость на границе API (Production Hardening).

Слой защиты №3 из «Соображений по ошибкам...»: любая необработанная
ошибка должна умирать на границе — клиенту уходит безопасный JSON
с `request_id`, а полный стектрейс — в лог под этим же `request_id`.

Что здесь живёт:
- `request_id()` — генератор и корреляция запросов;
- `api_error_handler()` — Starlette/FastAPI exception handler (500 fallback);
- `health_route()` — эндпоинт `/health`, отдающий статус и версию;
- `RequestContextMiddleware` — сквозной `X-Request-ID` + время обработки;
- `AuthMiddleware` — проверка API-ключа (401 + безопасный JSON);
- `RateLimiter` / `RateLimitExceeded` — лимиты на клиента (429 + Retry-After);
- `IdempotencyRegistry` / `idempotent` — повтор запроса не выполняет
  действие дважды (идемпотентность).

Модуль не тянет FastAPI жёстко: зависимость мягкая, только для аннотаций
и типов. Основная логика — на голом Starlette/ASGI API.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
import uuid
from typing import Any, Awaitable, Callable

from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

#: заголовок, через который клиент передаёт свой request_id
HEADER_NAME = "X-Request-ID"
#: заголовок, через который клиент передаёт API-ключ (auth)
API_KEY_HEADER = "X-API-Key"
#: контекстная переменная с request_id текущего запроса
_REQUEST_ID: dict[str, str] = {}


def request_id() -> str:
    """Возвращает request_id текущего запроса.

    Если middleware уже установил request_id — отдаёт его (стабильно в
    рамках одного запроса). Если контекста нет — генерирует новый.
    """
    current = _REQUEST_ID.get("value")
    if current:
        return current
    rid = str(uuid.uuid4())
    _REQUEST_ID["value"] = rid
    return rid


def _set_request_id(value: str) -> None:
    _REQUEST_ID["value"] = value


def _reset_request_id() -> None:
    _REQUEST_ID.pop("value", None)


def api_error_handler(request: Any = None, exc: Exception = None) -> JSONResponse:
    """Превращает необработанное исключение в безопасный ответ для клиента.

    Возвращает JSONResponse (status 500) — то, что FastAPI ждёт от
    exception handler. Клиент видит `{"error": "internal", "request_id": ...}`,
    полный стек — только в лог под этим `request_id`.

    Совместима и с FastAPI (вызов `(request, exc)`), и с прямым вызовом
    `(exc)` — оба варианта работают.
    """
    if exc is None:
        exc = request  # вызывали как api_error_handler(exc)
    rid = request_id()
    logger.exception(
        "Unhandled error: %s: %s (request_id=%s)",
        type(exc).__name__,
        exc,
        rid,
    )
    return JSONResponse(
        status_code=500,
        content={"error": "internal", "request_id": rid},
    )


class RequestContextMiddleware:
    """ASGI-middleware: выдаёт `X-Request-ID` на каждый запрос и логирует его.

    - если клиент прислал `X-Request-ID` — используем его (идемпотентность
      повторов: тот же id можно найти в логах);
    - иначе генерируем свой и отдаём в ответе тем же заголовком.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = None
        for name, value in scope.get("headers", []):
            if name.lower() == HEADER_NAME.lower().encode():
                incoming = value.decode()
                break

        rid = incoming or str(uuid.uuid4())
        _set_request_id(rid)
        started = time.monotonic()
        logger.info("request start request_id=%s", rid)

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append(
                    (HEADER_NAME.lower().encode(), rid.encode())
                )
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.monotonic() - started) * 1000
            logger.info(
                "request end request_id=%s elapsed_ms=%.1f",
                rid,
                elapsed_ms,
            )
            _reset_request_id()


class AuthMiddleware:
    """ASGI-middleware: проверяет API-ключ на запросах (кроме исключений).

    Защищает endpoint от доступа «снаружи»: без ключа — 401 + безопасный
    JSON (как и остальной error boundary). Работает на голом ASGI, без
    зависимости от FastAPI.

    - `api_key` — ожидаемый ключ; None => проверка отключена (все пропущены);
    - `exempt_paths` — пути, доступные без ключа (по умолчанию только /health:
      мониторинг должен достучаться всегда);
    - `header_name` — заголовок, в котором клиент передаёт ключ.

    Проверка сравнением в постоянном времени (secrets.compare_digest),
    чтобы не светить ключ через timing.
    """

    def __init__(
        self,
        app: Any,
        api_key: str | None = None,
        exempt_paths: set[str] | None = None,
        header_name: str = API_KEY_HEADER,
    ) -> None:
        self.app = app
        self.api_key = api_key
        self.exempt_paths = exempt_paths if exempt_paths is not None else {"/health"}
        self.header_name = header_name

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if self.api_key is None or path in self.exempt_paths:
            await self.app(scope, receive, send)
            return

        provided = ""
        for name, value in scope.get("headers", []):
            if name.lower() == self.header_name.lower().encode():
                provided = value.decode()
                break

        if not provided or not secrets.compare_digest(provided, self.api_key):
            rid = request_id()
            response = JSONResponse(
                status_code=401,
                content={"error": "unauthorized", "request_id": rid},
                headers={HEADER_NAME.lower(): rid},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def health_route(
    *,
    service_name: str = "harness",
    version: str = "0.0.0",
) -> dict[str, Any]:
    """Возвращает тело ответа эндпоинта `/health`.

    Намеренно не требует FastAPI: любой фреймворк может отдать этот dict
    как JSON. Статус — 200, когда сервис жив.
    """
    return {
        "status": "ok",
        "service": service_name,
        "version": version,
    }


def check_dependency(
    name: str,
    check: Callable[[], Any] | None = None,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Проверяет одну внешнюю зависимость для `/health`.

    `check` — функция без аргументов, возвращающая True при доступности.
    Если `check` не передана — зависимость считается неизвестной (ok=False).

    Возвращает:
        {"name": name, "ok": bool, "detail": str}
    """
    if check is None:
        return {"name": name, "ok": False, "detail": "no check provided"}
    try:
        result = check()
        ok = bool(result)
        return {
            "name": name,
            "ok": ok,
            "detail": "ok" if ok else "unavailable",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "name": name,
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }


def health_details(
    checks: list[tuple[str, Callable[[], Any] | None]],
) -> dict[str, Any]:
    """Собирает полный отчёт `/health` по списку проверок.

    Каждый элемент `checks` — `(имя_зависимости, функция_проверки)`.
    Возвращает:
        {"status": "ok"|"degraded", "dependencies": {...}}
    """
    dependencies = [
        check_dependency(name, fn) for name, fn in checks
    ]
    all_ok = all(dep["ok"] for dep in dependencies)
    return {
        "status": "ok" if all_ok else "degraded",
        "dependencies": dependencies,
    }


class CircuitBreaker:
    """Circuit breaker для внешних вызовов (провайдеры LLM, память, инструменты).

    Состояния:
    - CLOSED: всё ок, вызовы идут;
    - OPEN: после `failure_threshold` ошибок подряд — вызовы блокируются
      на `cooldown_seconds`, возвращается `CircuitOpenError`;
    - HALF_OPEN: после cooldown один пробный вызов разрешён; успех -> CLOSED,
      ошибка -> снова OPEN.

    Потокобезопасен (lock на переходах). Пример:

        cb = CircuitBreaker("yandex", failure_threshold=3, cooldown_seconds=60)
        try:
            result = cb.call(provider.request)
        except CircuitOpenError:
            result = fallback_provider.request()
    """

    #: состояние "замкнуто" — вызовы разрешены
    CLOSED = "closed"
    #: состояние "разомкнуто" — вызовы запрещены до истечения cooldown
    OPEN = "open"
    #: состояние "полуоткрыто" — разрешён один пробный вызов
    HALF_OPEN = "half_open"

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        cooldown_seconds: float = 60.0,
    ):
        self.name = name
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._state = self.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    # --- публичный API -----------------------------------------------------

    @property
    def state(self) -> str:
        """Текущее состояние (для логов и /health)."""
        with self._lock:
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failures

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Выполняет `fn(*args, **kwargs)` под защитой breaker-а.

        Если цепь разомкнута — сразу `CircuitOpenError`, без вызова fn.
        В HALF_OPEN разрешён один пробный вызов.
        """
        if not self._allow_attempt():
            raise CircuitOpenError(
                f"Circuit '{self.name}' is open; retry after {self._cooldown_remaining():.0f}s"
            )
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            self._record_failure()
            raise
        self._record_success()
        return result

    def reset(self) -> None:
        """Принудительно закрывает цепь и обнуляет счётчик ошибок."""
        with self._lock:
            self._state = self.CLOSED
            self._failures = 0
            self._opened_at = None

    def state_info(self) -> dict[str, Any]:
        """Диагностика для /health и логов."""
        with self._lock:
            return {
                "name": self.name,
                "state": self._state,
                "failures": self._failures,
                "threshold": self.failure_threshold,
                "opened_at": self._opened_at,
            }

    # --- внутренности ------------------------------------------------------

    def _allow_attempt(self) -> bool:
        with self._lock:
            if self._state == self.OPEN:
                if self._cooldown_elapsed():
                    self._state = self.HALF_OPEN
                    return True
                return False
            return True  # CLOSED или HALF_OPEN

    def _cooldown_elapsed(self) -> bool:
        if self._opened_at is None:
            return True
        return time.monotonic() - self._opened_at >= self.cooldown_seconds

    def _cooldown_remaining(self) -> float:
        if self._opened_at is None:
            return 0.0
        return max(0.0, self.cooldown_seconds - (time.monotonic() - self._opened_at))

    def _record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._state == self.HALF_OPEN:
                # пробный вызов упал — снова размыкаем
                self._state = self.OPEN
                self._opened_at = time.monotonic()
            elif self._failures >= self.failure_threshold:
                self._state = self.OPEN
                self._opened_at = time.monotonic()

    def _record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = self.CLOSED
            self._opened_at = None


class CircuitOpenError(RuntimeError):
    """Цепь разомкнута: внешний вызов временно запрещён (после N ошибок подряд)."""


class CircuitBreakerLlm:
    """Обёртка над ADK-моделью с circuit breaker и fallback на резервную модель.

    Прозрачна для ADK: реализует `generate_content_async(llm_request, stream)`
    и возвращает AsyncGenerator[LlmResponse]. При сбое основной модели или
    размыкании цепи — переключается на `fallback_model` (если задан).

    Пример:
        breaker = CircuitBreaker("yandex", failure_threshold=3, cooldown_seconds=60)
        wrapped = CircuitBreakerLlm(primary_model, breaker, fallback_model=backup)
        agent = Agent(model=wrapped, ...)
    """

    def __init__(
        self,
        model: Any,
        breaker: CircuitBreaker,
        fallback_model: Any | None = None,
    ):
        self.model = model
        self.breaker = breaker
        self.fallback_model = fallback_model

    async def generate_content_async(self, llm_request, stream: bool = False):
        """Делегирует в основную модель; при сбое/размыкании — в резервную."""
        try:
            async for response in self.breaker.call(
                self.model.generate_content_async, llm_request, stream=stream
            ):
                yield response
        except (CircuitOpenError, Exception) as exc:  # noqa: BLE001
            if self.fallback_model is None:
                raise
            logger.warning(
                "Model '%s' failed (%s); falling back to %s",
                getattr(self.model, "model", type(self.model).__name__),
                type(exc).__name__,
                getattr(self.fallback_model, "model", type(self.fallback_model).__name__),
            )
            async for response in self.fallback_model.generate_content_async(
                llm_request, stream=stream
            ):
                yield response

    # --- вспомогательное для совместимости с pydantic/ADK ------------------
    def __getattr__(self, name: str):
        # остальные атрибуты (capabilities, supported_models и т.п.) —
        # делегируем основной модели, чтобы ADK не падал на отсутствии
        return getattr(self.model, name)


def with_circuit_breaker(
    breaker: CircuitBreaker,
    fn: Callable[..., Any],
    *args: Any,
    fallback: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Вызывает `fn(*args, **kwargs)` под circuit breaker-ом, при размыкании — `fallback`.

    Если цепь открыта или `fn` упала:
    - при наличии `fallback` — вызывается `fallback(*args, **kwargs)` и её
      результат возвращается (ошибка провайдера не выходит к клиенту);
    - без fallback — пробрасывается `CircuitOpenError`.
    """
    try:
        return breaker.call(fn, *args, **kwargs)
    except CircuitOpenError:
        if fallback is None:
            raise
        logger.warning(
            "Circuit '%s' open; using fallback %s",
            breaker.name,
            getattr(fallback, "__name__", fallback),
        )
        return fallback(*args, **kwargs)
    except Exception:
        # fn упала по своей причине — тоже пробуем fallback
        if fallback is None:
            raise
        logger.exception("Call failed; using fallback %s", getattr(fallback, "__name__", fallback))
        return fallback(*args, **kwargs)


class RateLimitExceeded(Exception):
    """Клиент превысил лимит запросов. Несёт `retry_after` (секунды)."""

    def __init__(self, retry_after: float = 0.0, detail: str = "rate limit exceeded"):
        super().__init__(detail)
        self.retry_after = retry_after
        self.detail = detail


class RateLimiter:
    """Скользящее окно лимита запросов на клиента (sliding window).

    Позволяет не более `limit` запросов за `window_seconds` на каждого
    клиента (по ключу, обычно IP или api_key). Потокобезопасен.

    Пример:
        limiter = RateLimiter(limit=100, window_seconds=60)
        try:
            limiter.check("client-42")
        except RateLimitExceeded as exc:
            return JSONResponse(status_code=429, headers={"Retry-After": str(exc.retry_after)}, ...)
    """

    def __init__(self, limit: int, window_seconds: float = 60.0):
        self.limit = max(1, limit)
        self.window_seconds = max(0.1, window_seconds)
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Проверяет лимит для `key`. Кидает `RateLimitExceeded`, если превышен."""
        now = time.monotonic()
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if now - t < self.window_seconds]
            if len(hits) >= self.limit:
                oldest = hits[0] if hits else now
                retry_after = max(0.0, self.window_seconds - (now - oldest))
                raise RateLimitExceeded(retry_after=retry_after)
            hits.append(now)
            self._hits[key] = hits

    def remaining(self, key: str) -> int:
        """Сколько запросов ещё разрешено клиенту в текущем окне."""
        now = time.monotonic()
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if now - t < self.window_seconds]
            return max(0, self.limit - len(hits))

    def reset(self, key: str | None = None) -> None:
        """Сбрасывает счётчик для `key` (или для всех, если key не задан)."""
        with self._lock:
            if key is None:
                self._hits.clear()
            else:
                self._hits.pop(key, None)


class IdempotencyRegistry:
    """Хранилище результатов по ключу идемпотентности.

    Повторный вызов с тем же ключом возвращает запомненный результат,
    не выполняя действие второй раз. Потокобезопасен, с TTL и лимитом
    размера (LRU-подобное вытеснение самых старых).
    """

    def __init__(self, ttl_seconds: float = 3600.0, max_entries: int = 10000):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max(1, max_entries)
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        """Возвращает сохранённый результат по ключу (или None)."""
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            ts, value = item
            if time.monotonic() - ts > self.ttl_seconds:
                self._store.pop(key, None)
                return None
            return value

    def put(self, key: str, value: Any) -> None:
        """Сохраняет результат по ключу. При переполнении — вытесняет старые."""
        with self._lock:
            if len(self._store) >= self.max_entries:
                # вытесняем самые старые записи (простая эвристика)
                oldest_keys = sorted(
                    self._store.keys(),
                    key=lambda k: self._store[k][0],
                )[: max(1, len(self._store) // 10)]
                for k in oldest_keys:
                    self._store.pop(k, None)
            self._store[key] = (time.monotonic(), value)

    def contains(self, key: str) -> bool:
        return self.get(key) is not None


def idempotent(
    registry: IdempotencyRegistry,
    key_fn: Callable[..., str],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Декоратор: повторный вызов с тем же ключом не выполняет действие.

    `key_fn` — функция, которая из аргументов вызова строит ключ
    идемпотентности (например, `lambda tool_name, args_hash, **kw: f"{tool_name}:{args_hash}"`).

    Пример:
        @idempotent(registry, key_fn=lambda name, **kw: name)
        def run_tool(name, payload): ...
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = key_fn(*args, **kwargs)
            cached = registry.get(key)
            if cached is not None:
                logger.info("Idempotency hit: %s", key)
                return cached
            result = fn(*args, **kwargs)
            registry.put(key, result)
            return result

        return wrapper

    return decorator


def request_id_extra() -> dict[str, str]:
    """Возвращает `{"request_id": <текущий>}` для подмешивания в `extra` логов.

    Используется в местах, где надо протянуть корреляцию запроса в лог:

        logger.info("...", extra={"kind": "usage_metrics", **request_id_extra()})
    """
    return {"request_id": request_id()}
