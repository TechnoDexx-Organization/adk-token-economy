"""Тесты HTTP-API управления моделями."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import api


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Клиент с подменённым путём к .env — настоящий файл не трогаем."""
    env_path = tmp_path / ".env"
    env_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(api, "ENV_PATH", env_path)
    return TestClient(api.app), env_path


def test_models_from_env(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "key")
    monkeypatch.setattr(api, "fetch_available_models", lambda url, key: ["m1", "m2"])

    response = test_client.get("/models")

    assert response.status_code == 200
    assert response.json() == {"models": ["m1", "m2"]}


def test_models_from_query_params(client, monkeypatch):
    test_client, _ = client
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    seen = {}

    def fake_fetch(url, key):
        seen["url"] = url
        seen["key"] = key
        return ["q1"]

    monkeypatch.setattr(api, "fetch_available_models", fake_fetch)

    response = test_client.get(
        "/models", params={"base_url": "https://q.example.com", "api_key": "qk"}
    )

    assert response.status_code == 200
    assert response.json() == {"models": ["q1"]}
    assert seen == {"url": "https://q.example.com", "key": "qk"}


def test_query_params_override_env(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://env.example.com")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "envkey")
    seen = {}

    def fake_fetch(url, key):
        seen["url"] = url
        return ["x"]

    monkeypatch.setattr(api, "fetch_available_models", fake_fetch)

    test_client.get("/models", params={"base_url": "https://query.example.com"})

    assert seen["url"] == "https://query.example.com"


def test_models_without_config_returns_400(client, monkeypatch):
    test_client, _ = client
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)

    response = test_client.get("/models")

    assert response.status_code == 400


def test_models_endpoint_failure_returns_502(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "key")

    def boom(url, key):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(api, "fetch_available_models", boom)

    response = test_client.get("/models")

    assert response.status_code == 502


def test_select_model_writes_env(client):
    test_client, env_path = client

    response = test_client.post("/select-model", json={"model": "openai/gpt-4o"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Модель обновлена"}
    content = env_path.read_text(encoding="utf-8")
    assert (
        "OPENAI_COMPATIBLE_MODEL='openai/gpt-4o'" in content
        or "OPENAI_COMPATIBLE_MODEL=openai/gpt-4o" in content
    )


def test_select_model_sets_provider(client):
    test_client, env_path = client

    test_client.post("/select-model", json={"model": "some-model"})

    content = env_path.read_text(encoding="utf-8")
    assert "AI_PROVIDER" in content
    assert "openai_compatible" in content


def test_select_model_empty_name_returns_422(client):
    test_client, _ = client

    response = test_client.post("/select-model", json={"model": ""})

    assert response.status_code == 422


def test_select_model_missing_field_returns_422(client):
    test_client, _ = client

    response = test_client.post("/select-model", json={})

    assert response.status_code == 422
