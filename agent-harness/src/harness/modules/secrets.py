"""Доступ к секретам: keyring → переменная окружения → локальный файл.

Порядок поиска:
1. `keyring.get_password("agent-harness", secret_name)` (gnome-keyring и т.п.);
2. переменная окружения `env_name`, если передана;
3. файл `~/.config/agent-harness/secrets.json` (mapping `secret_name -> value`).

Если keyring недоступен или заблокирован — не падаем, пишем предупреждение
один раз и идём по fallback. Значения секретов никогда не попадают в лог
и в текст ошибок — только имена.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path

logger = logging.getLogger(__name__)

KEYRING_SERVICE = "agent-harness"
SECRETS_FILE_ENV = "HARNESS_SECRETS_FILE"

#: Предупреждение о недоступном keyring пишем один раз на процесс.
_keyring_warned = False


def _default_secrets_path() -> Path:
    override = os.getenv(SECRETS_FILE_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "agent-harness" / "secrets.json"


def _warn_keyring_unavailable(exc: Exception) -> None:
    global _keyring_warned
    if _keyring_warned:
        return
    _keyring_warned = True
    logger.warning(
        "keyring недоступен (%s); секреты ищем в переменных окружения и файле",
        type(exc).__name__,
    )


def _from_keyring(secret_name: str) -> str | None:
    try:
        import keyring
    except Exception as exc:  # noqa: BLE001 — нет пакета/бэкенда
        _warn_keyring_unavailable(exc)
        return None
    try:
        value = keyring.get_password(KEYRING_SERVICE, secret_name)
    except Exception as exc:  # noqa: BLE001 — D-Bus недоступен, keyring заблокирован
        _warn_keyring_unavailable(exc)
        return None
    return value or None


def _lookup_keyring(secret_name: str) -> str | None:
    """Обёртка: любая ошибка keyring не должна ронять get_secret."""
    try:
        return _from_keyring(secret_name)
    except Exception as exc:  # noqa: BLE001 — тесты/бэкенды могут бросать что угодно
        _warn_keyring_unavailable(exc)
        return None


def _from_file(secret_name: str) -> str | None:
    path = _default_secrets_path()
    if not path.exists():
        return None
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            logger.warning(
                "Файл секретов %s доступен группе/другим (права %o); рекомендуется chmod 600",
                path,
                mode,
            )
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — битый JSON/нет прав
        logger.warning("Не удалось прочитать файл секретов %s: %s", path, type(exc).__name__)
        return None
    if not isinstance(data, dict):
        return None
    value = data.get(secret_name)
    return value if isinstance(value, str) and value else None


def get_secret(secret_name: str, env_name: str | None = None) -> str:
    """Возвращает значение секрета по имени.

    Args:
        secret_name: имя секрета (например, `provider.yandex.api_key`).
        env_name: имя переменной окружения для fallback (например, `YANDEX_API_KEY`).

    Raises:
        KeyError: секрет не найден ни в одном источнике. Текст ошибки содержит
            только имя секрета, без значения.
    """
    value = _lookup_keyring(secret_name)
    if value:
        return value

    if env_name:
        env_value = os.getenv(env_name)
        if env_value:
            return env_value

    value = _from_file(secret_name)
    if value:
        return value

    raise KeyError(
        f"Секрет '{secret_name}' не найден: проверьте keyring, переменную окружения и файл {_default_secrets_path()}"
    )


def reset_keyring_warning() -> None:
    """Сбрасывает флаг «предупреждение уже показано» (для тестов)."""
    global _keyring_warned
    _keyring_warned = False
