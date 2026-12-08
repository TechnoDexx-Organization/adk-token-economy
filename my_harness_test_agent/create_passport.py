"""Генерация YAML-паспорта агента и упаковка его в ZIP-архив.

Запуск: uv run python my_harness_test_agent/create_passport.py
"""

import os
import pathlib
import sys
import zipfile

import yaml

BASE_DIR = pathlib.Path(__file__).resolve().parent

# Импорт агента выполняет всю настройку (чтение .env, создание провайдеров,
# загрузку навыков) — это ожидаемо и не мешает сбору паспорта.
sys.path.insert(0, str(BASE_DIR))
from agent import root_agent  # noqa: E402

PASSPORT_PATH = BASE_DIR / "agent_passport.yaml"
ARCHIVE_PATH = BASE_DIR / "agent_package.zip"


def _tool_name(tool) -> str:
    """Возвращает человекочитаемое имя инструмента."""
    name = getattr(tool, "name", None)
    if isinstance(name, str) and name:
        return name
    func_name = getattr(tool, "__name__", None)
    if isinstance(func_name, str) and func_name:
        return func_name
    return type(tool).__name__


def _model_name(model) -> str:
    """Достаёт чистое имя модели без repr и адреса в памяти."""
    if isinstance(model, str):
        return model
    # LiteLlm хранит имя в атрибуте model
    inner = getattr(model, "model", None)
    if isinstance(inner, str) and inner:
        return inner
    return type(model).__name__


def _instruction_text() -> str:
    """Достаёт текст инструкции: строка или результат вызова функции."""
    instruction = root_agent.instruction
    if callable(instruction):
        try:
            instruction = instruction(None)
        except Exception as exc:  # noqa: BLE001
            return f"<не удалось получить инструкцию: {exc}>"
    return str(instruction or "")


def build_passport() -> dict:
    """Собирает словарь с описанием агента."""
    return {
        "name": root_agent.name,
        "description": root_agent.description,
        "model": _model_name(root_agent.model),
        "instruction": _instruction_text(),
        "tools": [_tool_name(tool) for tool in root_agent.tools],
    }


def write_passport(passport: dict) -> pathlib.Path:
    """Записывает паспорт в YAML."""
    with PASSPORT_PATH.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(passport, fh, allow_unicode=True, sort_keys=False)
    return PASSPORT_PATH


def build_archive() -> pathlib.Path:
    """Упаковывает паспорт, agent.py, .env.example и prompts в ZIP."""
    with zipfile.ZipFile(ARCHIVE_PATH, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(PASSPORT_PATH, arcname="agent_passport.yaml")
        archive.write(BASE_DIR / "agent.py", arcname="agent.py")

        env_example = BASE_DIR / ".env.example"
        if env_example.exists():
            archive.write(env_example, arcname=".env.example")

        prompts_dir = BASE_DIR / "prompts"
        if prompts_dir.is_dir():
            for path in sorted(prompts_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, arcname=str(path.relative_to(BASE_DIR)))
    return ARCHIVE_PATH


def main() -> None:
    passport = build_passport()
    write_passport(passport)
    build_archive()

    print(f"✅ Паспорт создан: {PASSPORT_PATH}")
    print(f"✅ Архив создан: {ARCHIVE_PATH}")
    print(f"   Инструментов в паспорте: {len(passport['tools'])}")


if __name__ == "__main__":
    main()
