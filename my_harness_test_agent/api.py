"""HTTP-API для управления моделями агента.

Любой UI может запросить список моделей у OpenAI-совместимого endpoint
и переключить активную модель, не трогая код агента.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv, set_key
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# Пакет harness лежит в agent-harness/src и не всегда установлен в окружение.
_HARNESS_SRC = BASE_DIR.parent / "agent-harness" / "src"
if str(_HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(_HARNESS_SRC))

from harness import (
    AuthMiddleware,
    IdempotencyRegistry,
    RateLimiter,
    RateLimitExceeded,
    RequestContextMiddleware,
    SettingsError,
    api_error_handler,
    fetch_available_models,
    health_details,
    health_route,
    idempotent,
    list_providers,
    load_settings,
    resolve_provider,
    save_settings,
)

load_dotenv(ENV_PATH)

app = FastAPI(title="Harness Model API", version="0.1.0")
app.add_middleware(RequestContextMiddleware)
# AuthMiddleware добавляем ПОСЛЕДНИМ: в Starlette он становится самым внешним
# и проверяет ключ раньше rate-limit (401 вместо 429 на незащищённый запрос).
# Ключ берётся из .env; пустой — доступ без проверки (локальная разработка).
app.add_middleware(AuthMiddleware, api_key=os.getenv("API_AUTH_KEY") or None)

# --- Лимиты на клиента (429 + Retry-After) --------------------------------
rate_limiter = RateLimiter(
    limit=int(os.getenv("API_RATE_LIMIT", "100")),
    window_seconds=float(os.getenv("API_RATE_WINDOW_SECONDS", "60")),
)
#: пропускаем /health — он должен быть доступен всегда (мониторинг)
_RATE_LIMIT_SKIP_PATHS = {"/health", "/openapi.json", "/docs", "/redoc"}


@app.middleware("http")
async def rate_limit_middleware(request, call_next):
    """Ограничивает число запросов на клиента (по X-Request-ID или IP)."""
    if request.url.path in _RATE_LIMIT_SKIP_PATHS:
        return await call_next(request)

    client_id = request.headers.get("X-Request-ID") or (
        request.client.host if request.client else "unknown"
    )
    try:
        rate_limiter.check(client_id)
    except RateLimitExceeded as exc:
        return JSONResponse(
            status_code=429,
            content={
                "error": "rate_limit_exceeded",
                "detail": exc.detail,
                "request_id": request.headers.get("X-Request-ID", ""),
            },
            headers={"Retry-After": str(int(exc.retry_after))},
        )
    return await call_next(request)


# --- Идемпотентность -------------------------------------------------------
idem_registry = IdempotencyRegistry(
    ttl_seconds=float(os.getenv("IDEMPOTENCY_TTL_SECONDS", "3600")),
    max_entries=int(os.getenv("IDEMPOTENCY_MAX_ENTRIES", "10000")),
)


@app.exception_handler(Exception)
async def unhandled_error_handler(request, exc: Exception) -> JSONResponse:
    """Единый error boundary: необработанная ошибка умирает на границе."""
    return api_error_handler(request, exc)


def _memory_check() -> bool:
    """Проверяет доступность активного провайдера памяти.

    Для векторного — живой Qdrant, для файлового — существование файла.
    """
    provider_type = os.getenv("MEMORY_PROVIDER_TYPE", "file").lower()
    if provider_type == "vector":
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        from qdrant_client import QdrantClient

        client = QdrantClient(url=qdrant_url, timeout=3, check_compatibility=False)
        # лёгкий запрос, без создания коллекций
        collections = client.get_collections()
        return collections is not None
    if provider_type == "http":
        url = os.getenv("MEMORY_HTTP_URL")
        if not url:
            return False
        import requests

        resp = requests.get(url, timeout=3)
        return resp.status_code < 500
    # file
    path = os.getenv("MEMORY_FILE_PATH", "")
    if not path:
        path = str(Path(__file__).resolve().parent / "cold_storage.jsonl")
    return Path(path).exists()


def _llm_check() -> bool:
    """Проверяет доступность OpenAI-совместимого endpoint провайдера."""
    base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
    api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
    if not base_url or not api_key:
        return False
    import requests

    # лёгкий запрос к /models (не тратим токены)
    resp = requests.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=3,
    )
    return resp.status_code < 500


# Инъекция проверок: в проде — реальные, в тестах — подменяются.
health_checks: list[tuple[str, object]] = [
    ("memory", _memory_check),
    ("llm_provider", _llm_check),
]


@app.get("/health")
def health() -> dict:
    """Живость сервиса + состояние зависимостей (память, LLM-провайдер)."""
    base = health_route(service_name="harness-model-api", version="0.1.0")
    details = health_details(
        [(name, check) for name, check in health_checks if callable(check)]
    )
    base["status"] = details["status"]
    base["dependencies"] = details["dependencies"]
    return base


class SelectModelRequest(BaseModel):
    model: str = Field(..., min_length=1, description="Название модели")


@app.get("/models")
def list_models(
    base_url: str | None = Query(default=None),
    api_key: str | None = Query(default=None),
) -> dict[str, list[str]]:
    """Возвращает список моделей, доступных на endpoint."""
    resolved_url = base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
    resolved_key = api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")

    if not resolved_url or not resolved_key:
        raise HTTPException(
            status_code=400,
            detail="Не заданы base_url и api_key: передайте их в запросе или заполните .env",
        )

    try:
        models = fetch_available_models(resolved_url, resolved_key)
    except Exception as exc:  # сеть, HTTP-ошибка, неожиданный формат ответа
        raise HTTPException(
            status_code=502, detail=f"Endpoint недоступен: {exc}"
        ) from exc

    return {"models": models}


@app.post("/select-model")
def select_model(request: Request, payload: SelectModelRequest) -> dict[str, str]:
    """Записывает выбранную модель в .env и переключает провайдера.

    Идемпотентен: повторный POST с тем же заголовком `Idempotency-Key`
    возвращает прежний результат и НЕ пишет в .env второй раз.
    """
    idem_key = request.headers.get("Idempotency-Key")
    return _select_model_impl(payload, idempotency_key=idem_key)


@idempotent(
    idem_registry,
    key_fn=lambda payload, **kw: (
        kw.get("idempotency_key") or f"select-model:{payload.model}"
    ),
)
def _select_model_impl(
    payload: SelectModelRequest, idempotency_key: str | None = None
) -> dict[str, str]:
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_MODEL", payload.model)
    # Без этого build_llm_model() уйдёт в ветку другого провайдера.
    set_key(str(ENV_PATH), "AI_PROVIDER", "openai_compatible")

    return {"status": "ok", "message": "Модель обновлена"}


# --- Настройки и hot-apply --------------------------------------------------


class SettingsApplyRequest(BaseModel):
    """Partial-настройки: можно передать только изменившиеся поля."""

    provider: str | None = None
    model: str | None = None
    project: str | None = None
    temperature: float | None = None


class _AppState:
    """Состояние приложения: настройки, агент и раннер (пересоздаются на apply)."""

    def __init__(self) -> None:
        self.current_settings: dict | None = None
        self.root_agent = None
        self.runner = None
        self.session_service = None
        self.runner_cache: dict = {}

    def ensure_initialized(self) -> None:
        if self.current_settings is not None:
            return
        try:
            self.current_settings = load_settings()
        except Exception:  # noqa: BLE001 — нет configs/ или невалидный профиль
            self.current_settings = {}
        self._rebuild()

    def _rebuild(self) -> None:
        """Пересоздаёт root_agent и Runner, сохраняя session_service и сессии."""
        from google.adk.runners import Runner

        from my_harness_test_agent.agent import build_root_agent

        self.root_agent = build_root_agent(self.current_settings or None)
        if self.session_service is None:
            from google.adk.sessions import InMemorySessionService

            self.session_service = InMemorySessionService()
        self.runner = Runner(
            agent=self.root_agent,
            app_name="harness_test_agent",
            session_service=self.session_service,
        )
        self.runner_cache.clear()

    def rebuild(self) -> None:
        """Публичная точка пересборки (используется тестами и apply)."""
        self._rebuild()

    def apply(self, partial: dict) -> dict:
        saved = save_settings(partial)
        self.current_settings = saved
        self._rebuild()
        return saved


app_state = _AppState()


def _masked_settings(settings: dict) -> dict:
    """Настройки для ответа: секретов в них нет, только имена."""
    return {
        "provider": settings.get("provider", ""),
        "model": settings.get("model", ""),
        "project": settings.get("project", ""),
        "temperature": settings.get("temperature", 0.7),
    }


@app.get("/settings")
def get_settings() -> dict:
    """Текущие настройки (без секретов)."""
    app_state.ensure_initialized()
    return _masked_settings(app_state.current_settings or {})


@app.post("/settings/apply")
def apply_settings(request: Request, payload: SettingsApplyRequest) -> dict:
    """Применяет partial-настройки и пересоздаёт агента/раннер без перезапуска."""
    idem_key = request.headers.get("Idempotency-Key")
    partial = payload.model_dump(exclude_none=True)
    return _apply_settings_impl(partial, idempotency_key=idem_key)


@idempotent(
    idem_registry,
    key_fn=lambda partial, **kw: (
        kw.get("idempotency_key") or f"settings-apply:{sorted(partial.items())}"
    ),
)
def _apply_settings_impl(partial: dict, idempotency_key: str | None = None) -> dict:
    app_state.ensure_initialized()
    try:
        saved = app_state.apply(partial)
    except SettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "settings": _masked_settings(saved)}


@app.get("/providers")
def get_providers() -> dict:
    """Список провайдеров без секретов."""
    return {"providers": list_providers()}


@app.get("/providers/{name}/models")
def get_provider_models(name: str) -> dict:
    """Тянет список моделей у провайдера с resolved-ключом."""
    try:
        provider = resolve_provider(name)
    except SettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    base_url = provider.get("base_url", "")
    endpoint = provider.get("models_endpoint", "/models")
    api_key = provider.get("api_key", "")
    if not base_url or not api_key:
        raise HTTPException(
            status_code=400, detail=f"Провайдер '{name}' настроен неполно"
        )

    url = base_url.rstrip("/") + "/" + endpoint.lstrip("/")
    try:
        models = fetch_available_models(url, api_key)
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Провайдер '{name}' недоступен"
        ) from exc
    if not models:
        raise HTTPException(
            status_code=502, detail=f"Провайдер '{name}' не вернул модели"
        )
    return {"provider": name, "models": models}
