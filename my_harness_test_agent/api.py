"""HTTP-API для управления моделями агента.

Любой UI может запросить список моделей у OpenAI-совместимого endpoint
и переключить активную модель, не трогая код агента.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv, set_key
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# Пакет harness лежит в agent-harness/src и не всегда установлен в окружение.
_HARNESS_SRC = BASE_DIR.parent / "agent-harness" / "src"
if str(_HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(_HARNESS_SRC))

from harness import fetch_available_models

load_dotenv(ENV_PATH)

app = FastAPI(title="Harness Model API", version="0.1.0")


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
def select_model(payload: SelectModelRequest) -> dict[str, str]:
    """Записывает выбранную модель в .env и переключает провайдера."""
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_MODEL", payload.model)
    # Без этого build_llm_model() уйдёт в ветку другого провайдера.
    set_key(str(ENV_PATH), "AI_PROVIDER", "openai_compatible")

    return {"status": "ok", "message": "Модель обновлена"}
