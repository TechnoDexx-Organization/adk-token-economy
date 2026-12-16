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
    API_KEY_HEADER,
    AuthMiddleware,
    IdempotencyRegistry,
    RateLimitExceeded,
    RateLimiter,
    RequestContextMiddleware,
    api_error_handler,
    fetch_available_models,
    health_details,
    health_route,
    idempotent,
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
def _select_model_impl(payload: SelectModelRequest, idempotency_key: str | None = None) -> dict[str, str]:
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_MODEL", payload.model)
    # Без этого build_llm_model() уйдёт в ветку другого провайдера.
    set_key(str(ENV_PATH), "AI_PROVIDER", "openai_compatible")

    return {"status": "ok", "message": "Модель обновлена"}
