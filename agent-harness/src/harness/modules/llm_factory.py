import logging
import os

import requests
from google.adk.models.lite_llm import LiteLlm

from .retry import build_retry_config

logger = logging.getLogger(__name__)


def _get_bool_env(key: str, default: bool = True) -> bool:
    val = os.getenv(key, str(default)).lower()
    return val in ("true", "1", "yes", "on")


def fetch_available_models(base_url: str, api_key: str) -> list[str]:
    """Запрашивает список моделей у OpenAI-совместимого API."""
    try:
        # Убираем лишние слэши в конце
        url = base_url.rstrip("/") + "/models"
        headers = {"Authorization": f"Bearer {api_key}"}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        return [m["id"] for m in data.get("data", [])]
    except Exception as e:  # noqa: BLE001
        logger.error("Ошибка получения списка моделей: %s", e)
        return []


def build_llm_model(provider: str | None = None, settings: dict | None = None) -> LiteLlm:
    """
    Собирает и возвращает настроенный LiteLlm.

    Args:
        provider: Явное указание провайдера (yandex, selectel, selectel_router).
                  Если не указан, берется из AI_PROVIDER (по умолчанию yandex).
        settings: Профиль настроек из settings.json. Если передан — base_url,
                  model и ключ берутся из провайдера через resolve_provider.
                  Если нет — старое поведение из .env.
    """
    if settings is not None:
        return _build_from_settings(settings)

    provider = (provider or os.getenv("AI_PROVIDER", "yandex")).lower()

    # Явно заданный OpenAI-совместимый endpoint имеет приоритет над AI_PROVIDER:
    # его пишет setup_model.py, и пользователь ждёт, что заработает именно он.
    if os.getenv("OPENAI_COMPATIBLE_BASE_URL"):
        provider = "openai_compatible"

    # Подготавливаем конфигурацию retry (если включена)
    retry_kwargs: dict = {}
    if _get_bool_env("ENABLE_RETRY", True):
        retry_kwargs = build_retry_config(
            max_retries=int(os.getenv("RETRY_MAX_ATTEMPTS", "3")),
            timeout_seconds=int(os.getenv("RETRY_TIMEOUT_SECONDS", "60")),
            backoff_factor=float(os.getenv("RETRY_BACKOFF_FACTOR", "2.0")),
        )
        logger.info(
            "🔁 Retry Logic включен: max_retries=%s, timeout=%ss",
            retry_kwargs.get("max_retries"),
            retry_kwargs.get("timeout"),
        )
    else:
        logger.info("🚫 Retry Logic отключен (ENABLE_RETRY=false)")

    if provider == "selectel":
        logger.info("🔌 Используем Selectel AI Gateway (напрямую)")
        api_key = os.getenv("SELECTEL_API_KEY")
        if not api_key:
            raise ValueError("❌ SELECTEL_API_KEY не задан в окружении")
        return LiteLlm(
            model="openai/deepseek/deepseek-v4.1-flash",
            api_base="https://api.selectel.ru/aig/v1",
            api_key=api_key,
            reasoning_effort="off",
            **retry_kwargs,
        )

    if provider == "selectel_router":
        router_model = os.getenv("SELECTEL_ROUTER_MODEL", "moonshotai/kimi-k2.6")
        logger.info("🔌 Используем Selectel AI Router (модель: %s)", router_model)
        api_key = os.getenv("SELECTEL_API_KEY")
        if not api_key:
            raise ValueError("❌ SELECTEL_API_KEY не задан в окружении")
        return LiteLlm(
            model=f"openai/{router_model}",
            api_base="https://api.selectel.ru/aig/v1",
            api_key=api_key,
            reasoning_effort=os.getenv("SELECTEL_ROUTER_REASONING", "low"),
            **retry_kwargs,
        )

    if provider == "yandex":
        logger.info("🔌 Используем Yandex AI Studio")
        folder_id = os.getenv("YANDEX_FOLDER_ID")
        api_key = os.getenv("YANDEX_API_KEY")
        if not folder_id:
            raise ValueError("❌ YANDEX_FOLDER_ID не задан в окружении")
        if not api_key:
            raise ValueError("❌ YANDEX_API_KEY не задан в окружении")
        return LiteLlm(
            model=f"openai/gpt://{folder_id}/deepseek-v4.1-flash/latest",
            api_base=os.getenv("YANDEX_API_BASE"),
            api_key=api_key,
            extra_headers={"OpenAI-Project": folder_id},
            reasoning_effort="none",
            **retry_kwargs,
        )

    if provider == "openai_compatible":
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
        model_name = os.getenv("OPENAI_COMPATIBLE_MODEL")
        if not base_url:
            raise ValueError("❌ OPENAI_COMPATIBLE_BASE_URL не задан в окружении")
        if not api_key:
            raise ValueError("❌ OPENAI_COMPATIBLE_API_KEY не задан в окружении")
        if not model_name:
            raise ValueError(
                "❌ OPENAI_COMPATIBLE_MODEL не задан в окружении. Запустите my_harness_test_agent/setup_model.py"
            )
        logger.info("🔌 Используем OpenAI-совместимый endpoint: %s", base_url)
        logger.info("🤖 Используется модель: %s", model_name)
        return LiteLlm(
            model=f"openai/{model_name}",
            api_base=base_url,
            api_key=api_key,
            **retry_kwargs,
        )

    raise ValueError(f"❌ Неизвестный AI_PROVIDER: {provider}")


def _build_from_settings(settings: dict) -> LiteLlm:
    """Собирает LiteLlm по профилю настроек (settings.json + провайдер)."""
    from .settings import resolve_provider

    provider_name = settings.get("provider")
    model_name = settings.get("model")
    if not provider_name:
        raise ValueError("❌ В настройках не указан provider")
    if not model_name:
        raise ValueError("❌ В настройках не указана model")

    provider = resolve_provider(provider_name)
    base_url = provider.get("base_url")
    api_key = provider.get("api_key")
    if not base_url:
        raise ValueError(f"❌ У провайдера '{provider_name}' не задан base_url")
    if not api_key:
        raise ValueError(f"❌ У провайдера '{provider_name}' не найден API-ключ")

    retry_kwargs: dict = {}
    if _get_bool_env("ENABLE_RETRY", True):
        retry_kwargs = build_retry_config(
            max_retries=int(os.getenv("RETRY_MAX_ATTEMPTS", "3")),
            timeout_seconds=int(os.getenv("RETRY_TIMEOUT_SECONDS", "60")),
            backoff_factor=float(os.getenv("RETRY_BACKOFF_FACTOR", "2.0")),
        )

    logger.info("🔌 Провайдер из настроек: %s (%s)", provider_name, base_url)
    logger.info("🤖 Модель из настроек: %s", model_name)
    return LiteLlm(
        model=f"openai/{model_name}",
        api_base=base_url,
        api_key=api_key,
        **retry_kwargs,
    )
