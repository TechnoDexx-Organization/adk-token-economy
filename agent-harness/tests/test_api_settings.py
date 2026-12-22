"""Тесты API настроек: /settings, /settings/apply, /providers, hot-apply."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HARNESS_SANDBOX_NO_WARMUP", "1")

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# AuthMiddleware читает API_AUTH_KEY при импорте api; в изолированном прогоне
# корневой conftest.py может не примениться — задаём ключ явно ДО импорта.
os.environ.setdefault("API_AUTH_KEY", "test-secret")

import my_harness_test_agent.api as api  # noqa: E402


def _auth_headers(**extra) -> dict:
    return {"X-API-Key": "test-secret", **extra}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Клиент с временным каталогом конфигов и подменённой пересборкой агента."""
    monkeypatch.setenv("HARNESS_CONFIG_DIR", str(tmp_path))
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
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "provider": "yandex",
                "model": "gpt://folder/deepseek-v4.1-flash/latest",
                "project": "test_agent",
                "temperature": 0.7,
            }
        ),
        encoding="utf-8",
    )

    # Пересборка агента в тестах не должна поднимать реальный ADK/LLM.
    rebuilds = []

    def fake_rebuild(self):
        rebuilds.append(self.current_settings)
        self.root_agent = object()
        self.runner = object()
        self.runner_cache.clear()

    monkeypatch.setattr(api._AppState, "_rebuild", fake_rebuild)
    monkeypatch.setattr(api, "app_state", api._AppState())
    monkeypatch.setattr(api, "idem_registry", api.IdempotencyRegistry())
    return TestClient(api.app), rebuilds


def test_get_settings_masks_secrets(client):
    test_client, _ = client
    response = test_client.get("/settings", headers=_auth_headers())
    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "yandex"
    assert "api_key" not in body
    assert "secret" not in json.dumps(body).lower()


def test_settings_requires_auth(client):
    test_client, _ = client
    assert test_client.get("/settings").status_code == 401
    assert test_client.post("/settings/apply", json={"temperature": 0.1}).status_code == 401


def test_health_exempt_from_auth(client):
    test_client, _ = client
    assert test_client.get("/health").status_code == 200


def test_apply_changes_settings_and_rebuilds_runner(client):
    test_client, rebuilds = client
    response = test_client.post(
        "/settings/apply",
        json={"provider": "nodul", "model": "deepseek-v4.1-flash"},
        headers=_auth_headers(),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["settings"]["provider"] == "nodul"
    assert body["settings"]["model"] == "deepseek-v4.1-flash"
    # Первая пересборка — ленивая инициализация при первом запросе, вторая — apply.
    assert len(rebuilds) == 2

    current = test_client.get("/settings", headers=_auth_headers()).json()
    assert current["provider"] == "nodul"


def test_apply_invalid_provider_returns_400_and_keeps_settings(client):
    test_client, rebuilds = client
    response = test_client.post(
        "/settings/apply",
        json={"provider": "unknown"},
        headers=_auth_headers(),
    )
    assert response.status_code == 400
    # Пересборка была только при ленивой инициализации, apply её не добавил.
    assert len(rebuilds) == 1
    current = test_client.get("/settings", headers=_auth_headers()).json()
    assert current["provider"] == "yandex"


def test_providers_list_without_secrets(client):
    test_client, _ = client
    response = test_client.get("/providers", headers=_auth_headers())
    assert response.status_code == 200
    providers = response.json()["providers"]
    assert {p["id"] for p in providers} == {"yandex", "nodul"}
    for provider in providers:
        assert "api_key" not in provider


def test_provider_models_uses_resolved_key(client, monkeypatch):
    test_client, _ = client
    seen = {}

    def fake_fetch(url, key):
        seen["url"] = url
        seen["key"] = key
        return ["m1", "m2"]

    monkeypatch.setattr(api, "fetch_available_models", fake_fetch)
    monkeypatch.setattr(
        api,
        "resolve_provider",
        lambda name: {
            "base_url": "https://router.nodul.ru/api/v1",
            "models_endpoint": "/models",
            "api_key": "resolved-key",
        },
    )
    response = test_client.get("/providers/nodul/models", headers=_auth_headers())
    assert response.status_code == 200
    assert response.json()["models"] == ["m1", "m2"]
    assert seen["url"] == "https://router.nodul.ru/api/v1/models"
    assert seen["key"] == "resolved-key"


def test_provider_models_failure_returns_502_without_secret(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(
        api,
        "resolve_provider",
        lambda name: {
            "base_url": "https://router.nodul.ru/api/v1",
            "models_endpoint": "/models",
            "api_key": "resolved-key",
        },
    )

    def boom(url, key):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(api, "fetch_available_models", boom)
    response = test_client.get("/providers/nodul/models", headers=_auth_headers())
    assert response.status_code == 502
    assert "resolved-key" not in response.text
