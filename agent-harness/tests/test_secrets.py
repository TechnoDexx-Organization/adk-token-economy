"""Тесты модуля секретов: keyring → env → файл, без реального D-Bus."""

from __future__ import annotations

import json
import logging
import os

import pytest

from harness.modules import secrets as secrets_mod
from harness.modules.secrets import get_secret, reset_keyring_warning


@pytest.fixture(autouse=True)
def _reset(monkeypatch, tmp_path):
    """Изолируем файл секретов и флаг предупреждения keyring."""
    reset_keyring_warning()
    monkeypatch.setenv("HARNESS_SECRETS_FILE", str(tmp_path / "secrets.json"))
    yield
    reset_keyring_warning()


def _write_secrets(path, data, mode=0o600):
    path.write_text(json.dumps(data), encoding="utf-8")
    os.chmod(path, mode)


def test_keyring_has_priority(monkeypatch):
    monkeypatch.setattr(secrets_mod, "_from_keyring", lambda name: "from-keyring")
    monkeypatch.setenv("MY_ENV", "from-env")
    assert get_secret("provider.test.api_key", "MY_ENV") == "from-keyring"


def test_env_fallback_when_keyring_empty(monkeypatch):
    monkeypatch.setattr(secrets_mod, "_from_keyring", lambda name: None)
    monkeypatch.setenv("MY_ENV", "from-env")
    assert get_secret("provider.test.api_key", "MY_ENV") == "from-env"


def test_file_fallback_when_keyring_and_env_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(secrets_mod, "_from_keyring", lambda name: None)
    monkeypatch.delenv("MY_ENV", raising=False)
    _write_secrets(tmp_path / "secrets.json", {"provider.test.api_key": "from-file"})
    assert get_secret("provider.test.api_key", "MY_ENV") == "from-file"


def test_missing_secret_raises_without_value(monkeypatch):
    monkeypatch.setattr(secrets_mod, "_from_keyring", lambda name: None)
    monkeypatch.delenv("MY_ENV", raising=False)
    with pytest.raises(KeyError) as exc_info:
        get_secret("provider.test.api_key", "MY_ENV")
    message = str(exc_info.value)
    assert "provider.test.api_key" in message
    assert "from-file" not in message


def test_keyring_unavailable_falls_back_and_warns_once(monkeypatch, caplog):
    def boom(name):
        raise RuntimeError("D-Bus unavailable")

    monkeypatch.setattr(secrets_mod, "_from_keyring", boom)
    monkeypatch.setenv("MY_ENV", "from-env")
    with caplog.at_level(logging.WARNING):
        assert get_secret("provider.test.api_key", "MY_ENV") == "from-env"
        assert get_secret("provider.test.api_key", "MY_ENV") == "from-env"
    warnings = [r for r in caplog.records if "keyring" in r.getMessage()]
    assert len(warnings) == 1


def test_secret_value_not_in_logs_or_error(monkeypatch, caplog, tmp_path):
    secret_value = "super-secret-value-123"
    monkeypatch.setattr(secrets_mod, "_from_keyring", lambda name: None)
    monkeypatch.delenv("MY_ENV", raising=False)
    _write_secrets(tmp_path / "secrets.json", {"provider.test.api_key": secret_value})
    with caplog.at_level(logging.DEBUG):
        assert get_secret("provider.test.api_key", "MY_ENV") == secret_value
    assert secret_value not in caplog.text

    with pytest.raises(KeyError) as exc_info:
        get_secret("provider.other.api_key", "MY_ENV")
    assert secret_value not in str(exc_info.value)


def test_file_with_loose_permissions_warns(monkeypatch, caplog, tmp_path):
    monkeypatch.setattr(secrets_mod, "_from_keyring", lambda name: None)
    monkeypatch.delenv("MY_ENV", raising=False)
    path = tmp_path / "secrets.json"
    _write_secrets(path, {"provider.test.api_key": "v"}, mode=0o644)
    with caplog.at_level(logging.WARNING):
        assert get_secret("provider.test.api_key", "MY_ENV") == "v"
    assert any("доступен группе" in r.getMessage() for r in caplog.records)


def test_file_with_600_permissions_no_warning(monkeypatch, caplog, tmp_path):
    monkeypatch.setattr(secrets_mod, "_from_keyring", lambda name: None)
    monkeypatch.delenv("MY_ENV", raising=False)
    path = tmp_path / "secrets.json"
    _write_secrets(path, {"provider.test.api_key": "v"}, mode=0o600)
    with caplog.at_level(logging.WARNING):
        assert get_secret("provider.test.api_key", "MY_ENV") == "v"
    assert not any("доступен группе" in r.getMessage() for r in caplog.records)


def test_real_keyring_import_failure_is_handled(monkeypatch):
    """Если keyring недоступен на уровне импорта — не падаем, идём в env."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "keyring":
            raise ImportError("no keyring")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setenv("MY_ENV", "from-env")
    assert get_secret("provider.test.api_key", "MY_ENV") == "from-env"
