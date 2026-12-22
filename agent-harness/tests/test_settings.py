"""Тесты SettingsManager: load/save/merge, валидация, миграция из .env."""

from __future__ import annotations

import json

import pytest

from harness.modules import settings as settings_mod
from harness.modules.settings import (
    SettingsError,
    list_providers,
    load_settings,
    resolve_provider,
    save_settings,
)


@pytest.fixture()
def config_dir(tmp_path, monkeypatch):
    """Временный каталог конфигов с провайдерами и проектом."""
    monkeypatch.setenv("HARNESS_CONFIG_DIR", str(tmp_path))
    # Изолируем миграцию из .env: переменные других тестов не должны влиять.
    for var in ("AI_PROVIDER", "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "providers").mkdir()
    (tmp_path / "projects").mkdir()
    (tmp_path / "providers" / "yandex.json").write_text(
        json.dumps(
            {
                "name": "Yandex AI Studio",
                "base_url": "https://ai.api.cloud.yandex.net/v1",
                "api_key_secret": "provider.yandex.api_key",
                "api_key_env": "YANDEX_API_KEY",
                "models_endpoint": "/models",
                "default_model": "gpt://folder/deepseek-v4.1-flash/latest",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "providers" / "nodul.json").write_text(
        json.dumps(
            {
                "name": "Nodul Router",
                "base_url": "https://router.nodul.ru/api/v1",
                "api_key_secret": "provider.nodul.api_key",
                "api_key_env": "NODUL_ROUTER_API_KEY",
                "models_endpoint": "/models",
                "default_model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "projects" / "test_agent.json").write_text(json.dumps({"name": "test_agent"}), encoding="utf-8")
    return tmp_path


def test_load_creates_settings_from_env(config_dir, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nodul")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "deepseek-v4.1-flash")
    settings = load_settings()
    assert settings["provider"] == "nodul"
    assert settings["model"] == "deepseek-v4.1-flash"
    assert (config_dir / "settings.json").exists()


def test_load_existing_does_not_overwrite(config_dir, monkeypatch):
    path = config_dir / "settings.json"
    path.write_text(
        json.dumps(
            {
                "provider": "yandex",
                "model": "gpt://folder/deepseek-v4.1-flash/latest",
                "project": "test_agent",
                "temperature": 0.5,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_PROVIDER", "nodul")
    settings = load_settings()
    assert settings["provider"] == "yandex"
    assert settings["temperature"] == 0.5


def test_save_merges_partial(config_dir):
    save_settings(
        {
            "provider": "yandex",
            "model": "gpt://folder/deepseek-v4.1-flash/latest",
            "project": "test_agent",
            "temperature": 0.7,
        }
    )
    updated = save_settings({"temperature": 0.2})
    assert updated["temperature"] == 0.2
    assert updated["provider"] == "yandex"
    assert updated["model"] == "gpt://folder/deepseek-v4.1-flash/latest"


def test_validation_unknown_provider(config_dir):
    with pytest.raises(SettingsError, match="не найден"):
        save_settings({"provider": "unknown", "model": "m"})


def test_validation_empty_model(config_dir):
    with pytest.raises(SettingsError, match="model"):
        save_settings({"provider": "yandex", "model": "  "})


def test_validation_unknown_project(config_dir):
    with pytest.raises(SettingsError, match="Проект"):
        save_settings({"provider": "yandex", "model": "m", "project": "nope"})


def test_validation_temperature_range(config_dir):
    with pytest.raises(SettingsError, match="temperature"):
        save_settings({"provider": "yandex", "model": "m", "temperature": 5})


def test_atomic_write_leaves_no_tmp(config_dir):
    save_settings({"provider": "yandex", "model": "m"})
    leftovers = list(config_dir.glob("*.tmp"))
    assert leftovers == []


def test_list_providers_without_secrets(config_dir):
    providers = list_providers()
    ids = {p["id"] for p in providers}
    assert ids == {"yandex", "nodul"}
    for provider in providers:
        assert "api_key" not in provider
        assert "api_key_secret" in provider


def test_resolve_provider_returns_key(config_dir, monkeypatch):
    monkeypatch.setattr(settings_mod, "get_secret", lambda name, env=None: "resolved-key")
    resolved = resolve_provider("yandex")
    assert resolved["api_key"] == "resolved-key"
    assert resolved["base_url"] == "https://ai.api.cloud.yandex.net/v1"


def test_resolve_provider_missing_secret(config_dir, monkeypatch):
    def boom(name, env=None):
        raise KeyError(name)

    monkeypatch.setattr(settings_mod, "get_secret", boom)
    with pytest.raises(SettingsError, match="API-ключ"):
        resolve_provider("yandex")


def test_resolve_unknown_provider(config_dir):
    with pytest.raises(SettingsError, match="не найден"):
        resolve_provider("nope")
