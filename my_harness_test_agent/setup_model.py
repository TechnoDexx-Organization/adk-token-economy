"""Интерактивная настройка OpenAI-совместимой модели.

Спрашивает base_url и api_key, получает список моделей у провайдера,
даёт выбрать одну и записывает три переменные в .env рядом с агентом.

Запуск:
    uv run python my_harness_test_agent/setup_model.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv, set_key

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# setup_model.py запускают из корня проекта, где harness не в sys.path
sys.path.insert(0, str(BASE_DIR.parent / "agent-harness" / "src"))

from harness import fetch_available_models


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value or default


def _choose_model(models: list[str]) -> str | None:
    print("\nДоступные модели:")
    for i, name in enumerate(models, start=1):
        print(f"  {i}. {name}")

    while True:
        raw = input("\nВыберите модель по номеру (Enter — отмена): ").strip()
        if not raw:
            return None
        if not raw.isdigit():
            print("Введите число.")
            continue
        index = int(raw)
        if 1 <= index <= len(models):
            return models[index - 1]
        print(f"Номер должен быть от 1 до {len(models)}.")


def main() -> int:
    load_dotenv(ENV_PATH)

    print("=== Настройка OpenAI-совместимой модели ===\n")
    base_url = _ask(
        "Базовый URL API (например, https://api.openai.com/v1)",
        os.getenv("OPENAI_COMPATIBLE_BASE_URL", ""),
    )
    if not base_url:
        print("❌ Без базового URL продолжить нельзя.")
        return 1

    api_key = _ask(
        "API-ключ",
        os.getenv("OPENAI_COMPATIBLE_API_KEY", ""),
    )
    if not api_key:
        print("❌ Без API-ключа продолжить нельзя.")
        return 1

    print(f"\n⏳ Запрашиваю список моделей у {base_url} ...")
    models = fetch_available_models(base_url, api_key)
    if not models:
        print("❌ Не удалось получить список моделей. Проверьте URL и ключ.")
        return 1

    model_name = _choose_model(models)
    if model_name is None:
        print("Отменено, .env не изменён.")
        return 1

    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_BASE_URL", base_url)
    set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_API_KEY", api_key)
    set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_MODEL", model_name)

    print(f"\n✅ Записано в {ENV_PATH}")
    print(f"   OPENAI_COMPATIBLE_BASE_URL={base_url}")
    print("   OPENAI_COMPATIBLE_API_KEY=******")
    print(f"   OPENAI_COMPATIBLE_MODEL={model_name}")
    print("\nПерезапустите агента, чтобы он подхватил новую модель.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
