"""Профили настроек агента: settings.json + провайдеры + проекты.

Структура каталога конфигов (по умолчанию `my_harness_test_agent/configs`,
переопределяется через `HARNESS_CONFIG_DIR`):

    configs/
    ├── settings.json          # активный профиль
    ├── providers/
    │   ├── yandex.json
    │   ├── selectel.json
    │   └── nodul.json
    └── projects/
        └── test_agent.json

Секреты в JSON не хранятся: провайдер ссылается на имя секрета
(`api_key_secret`) и переменную окружения (`api_key_env`), а значение
достаётся через `harness.modules.secrets.get_secret`.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from .secrets import get_secret

logger = logging.getLogger(__name__)

CONFIG_DIR_ENV = "HARNESS_CONFIG_DIR"
SETTINGS_FILE = "settings.json"
PROVIDERS_DIR = "providers"
PROJECTS_DIR = "projects"

DEFAULT_SETTINGS: dict[str, Any] = {
    "provider": "yandex",
    "model": "",
    "project": "test_agent",
    "temperature": 0.7,
}


class SettingsError(ValueError):
    """Ошибка валидации настроек. Текст безопасен: без значений секретов."""


def get_config_dir() -> Path:
    """Каталог конфигов: `HARNESS_CONFIG_DIR` или `configs/` рядом с агентом."""
    override = os.getenv(CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser()
    # settings.py лежит в agent-harness/src/harness/modules → поднимаемся к корню
    # проекта и берём my_harness_test_agent/configs.
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root / "my_harness_test_agent" / "configs"


def _settings_path() -> Path:
    return get_config_dir() / SETTINGS_FILE


def _providers_dir() -> Path:
    return get_config_dir() / PROVIDERS_DIR


def _projects_dir() -> Path:
    return get_config_dir() / PROJECTS_DIR


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise SettingsError(f"Не удалось прочитать {path.name}: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise SettingsError(f"{path.name} должен содержать JSON-объект")
    return data


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Атомарная запись JSON: tmp-файл в том же каталоге + os.replace, под lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                    json.dump(data, tmp, ensure_ascii=False, indent=2)
                    tmp.write("\n")
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.replace(tmp_name, path)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _provider_names() -> list[str]:
    directory = _providers_dir()
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.json"))


def _project_names() -> list[str]:
    directory = _projects_dir()
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.json"))


def _migrate_from_env() -> dict[str, Any]:
    """Собирает settings.json из текущего .env, если файла ещё нет."""
    provider = (os.getenv("AI_PROVIDER") or "yandex").lower()
    model = os.getenv("OPENAI_COMPATIBLE_MODEL") or ""
    if os.getenv("OPENAI_COMPATIBLE_BASE_URL"):
        provider = "nodul" if "nodul" in os.getenv("OPENAI_COMPATIBLE_BASE_URL", "") else provider
    settings = dict(DEFAULT_SETTINGS)
    settings["provider"] = provider
    settings["model"] = model
    if not model:
        # В .env модели может не быть — берём default_model провайдера.
        provider_file = _providers_dir() / f"{provider}.json"
        if provider_file.exists():
            try:
                settings["model"] = _read_json(provider_file).get("default_model", "")
            except SettingsError:
                pass
    return settings


def _validate(settings: dict[str, Any]) -> dict[str, Any]:
    provider = settings.get("provider")
    if not isinstance(provider, str) or not provider.strip():
        raise SettingsError("Поле 'provider' обязательно и должно быть строкой")
    if provider not in _provider_names():
        raise SettingsError(f"Провайдер '{provider}' не найден. Доступные: {', '.join(_provider_names()) or 'нет'}")

    model = settings.get("model")
    if not isinstance(model, str) or not model.strip():
        raise SettingsError("Поле 'model' обязательно и не может быть пустым")

    project = settings.get("project")
    if project:
        if not isinstance(project, str):
            raise SettingsError("Поле 'project' должно быть строкой")
        if project not in _project_names():
            raise SettingsError(f"Проект '{project}' не найден. Доступные: {', '.join(_project_names()) or 'нет'}")

    temperature = settings.get("temperature", DEFAULT_SETTINGS["temperature"])
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise SettingsError("Поле 'temperature' должно быть числом")
    if not 0 <= float(temperature) <= 2:
        raise SettingsError("Поле 'temperature' должно быть в диапазоне 0..2")

    return {
        "provider": provider,
        "model": model.strip(),
        "project": project or "",
        "temperature": float(temperature),
    }


def load_settings() -> dict[str, Any]:
    """Читает и валидирует settings.json. Если файла нет — мигрирует из .env."""
    path = _settings_path()
    if not path.exists():
        settings = _validate(_migrate_from_env())
        _atomic_write_json(path, settings)
        logger.info("settings.json создан из .env: %s", path)
        return settings
    return _validate(_read_json(path))


def save_settings(partial: dict[str, Any]) -> dict[str, Any]:
    """Merge partial в текущие настройки, валидирует и атомарно пишет."""
    if not isinstance(partial, dict):
        raise SettingsError("Ожидается JSON-объект с настройками")
    current = load_settings()
    merged = {**current, **partial}
    validated = _validate(merged)
    _atomic_write_json(_settings_path(), validated)
    return validated


def list_providers() -> list[dict[str, Any]]:
    """Список провайдеров без секретов (только метаданные)."""
    result: list[dict[str, Any]] = []
    for name in _provider_names():
        data = _read_json(_providers_dir() / f"{name}.json")
        result.append(
            {
                "id": name,
                "name": data.get("name", name),
                "base_url": data.get("base_url", ""),
                "default_model": data.get("default_model", ""),
                "api_key_secret": data.get("api_key_secret", ""),
                "api_key_env": data.get("api_key_env", ""),
            }
        )
    return result


def resolve_provider(name: str) -> dict[str, Any]:
    """Конфиг провайдера + resolved API-ключ через get_secret."""
    if name not in _provider_names():
        raise SettingsError(f"Провайдер '{name}' не найден. Доступные: {', '.join(_provider_names()) or 'нет'}")
    data = _read_json(_providers_dir() / f"{name}.json")
    secret_name = data.get("api_key_secret")
    env_name = data.get("api_key_env")
    if not secret_name:
        raise SettingsError(f"У провайдера '{name}' не задан api_key_secret")
    try:
        api_key = get_secret(secret_name, env_name)
    except KeyError as exc:
        raise SettingsError(f"API-ключ провайдера '{name}' не найден (секрет '{secret_name}')") from exc
    resolved = dict(data)
    resolved["api_key"] = api_key
    return resolved
