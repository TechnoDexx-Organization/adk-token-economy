"""Тесты HTTP-API управления моделями."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Импорт `api` тянет пакет `my_harness_test_agent` (через __init__.py -> agent),
# а `agent` при старте прогревает песочницу (podman build). В окружениях, где
# Podman недоступен/read-only, это роняет коллекцию тестов. Прогрев здесь не
# нужен — отключаем до импортов.
os.environ.setdefault("HARNESS_SANDBOX_NO_WARMUP", "1")

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import api


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Клиент с подменённым путём к .env — настоящий файл не трогаем.

    API_AUTH_KEY задаётся в корневом conftest.py (до импорта api), чтобы
    app построился с ключом один раз; тесты ходят с этим ключом.
    """
    env_path = tmp_path / ".env"
    env_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(api, "ENV_PATH", env_path)
    return TestClient(api.app), env_path


# --- Auth ----------------------------------------------------------------


def _auth_headers(**extra) -> dict:
    return {"X-API-Key": "test-secret", **extra}


def test_unauthorized_without_key(client):
    test_client, _ = client
    response = test_client.get("/models")
    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"


def test_unauthorized_wrong_key(client):
    test_client, _ = client
    response = test_client.get("/models", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_health_is_exempt_from_auth(client):
    """Мониторинг должен достучаться до /health всегда."""
    test_client, _ = client
    response = test_client.get("/health")
    assert response.status_code == 200


# --- /models ---------------------------------------------------------------


def test_models_from_env(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "key")
    monkeypatch.setattr(api, "fetch_available_models", lambda url, key: ["m1", "m2"])

    response = test_client.get("/models", headers=_auth_headers())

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
        "/models",
        params={"base_url": "https://q.example.com", "api_key": "qk"},
        headers=_auth_headers(),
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

    test_client.get(
        "/models",
        params={"base_url": "https://query.example.com"},
        headers=_auth_headers(),
    )

    assert seen["url"] == "https://query.example.com"


def test_models_without_config_returns_400(client, monkeypatch):
    test_client, _ = client
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)

    response = test_client.get("/models", headers=_auth_headers())

    assert response.status_code == 400


def test_models_endpoint_failure_returns_502(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "key")

    def boom(url, key):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(api, "fetch_available_models", boom)

    response = test_client.get("/models", headers=_auth_headers())

    assert response.status_code == 502


def test_select_model_writes_env(client):
    test_client, env_path = client

    response = test_client.post(
        "/select-model", json={"model": "openai/gpt-4o"}, headers=_auth_headers()
    )

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Модель обновлена"}
    content = env_path.read_text(encoding="utf-8")
    assert (
        "OPENAI_COMPATIBLE_MODEL='openai/gpt-4o'" in content
        or "OPENAI_COMPATIBLE_MODEL=openai/gpt-4o" in content
    )


def test_select_model_sets_provider(client):
    test_client, env_path = client

    test_client.post(
        "/select-model", json={"model": "some-model"}, headers=_auth_headers()
    )

    content = env_path.read_text(encoding="utf-8")
    assert "AI_PROVIDER" in content
    assert "openai_compatible" in content


def test_select_model_empty_name_returns_422(client):
    test_client, _ = client

    response = test_client.post(
        "/select-model", json={"model": ""}, headers=_auth_headers()
    )

    assert response.status_code == 422


def test_select_model_missing_field_returns_422(client):
    test_client, _ = client

    response = test_client.post("/select-model", json={}, headers=_auth_headers())

    assert response.status_code == 422


# --- /health ---------------------------------------------------------------


def test_health_returns_200_and_base_shape(client):
    test_client, _ = client
    response = test_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "harness-model-api"
    assert body["version"] == "0.1.0"
    assert "dependencies" in body


def test_health_status_ok_when_all_checks_pass(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(api, "health_checks", [("memory", lambda: True), ("llm", lambda: True)])

    response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_status_degraded_when_any_check_fails(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(api, "health_checks", [("memory", lambda: False), ("llm", lambda: True)])

    response = test_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    deps = {d["name"]: d for d in body["dependencies"]}
    assert deps["memory"]["ok"] is False
    assert deps["llm"]["ok"] is True


def test_health_status_ok_when_checks_missing(client, monkeypatch):
    """Если проверки не заданы — сервис жив (не degraded из-за конфигурации)."""
    test_client, _ = client
    monkeypatch.setattr(api, "health_checks", [])

    response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# --- Rate limiting ----------------------------------------------------------


def test_rate_limit_allows_within_limit(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(api, "rate_limiter", api.RateLimiter(limit=2, window_seconds=60))

    assert test_client.get(
        "/models", params={"base_url": "x", "api_key": "y"}, headers=_auth_headers()
    ).status_code in (200, 400, 502)
    assert test_client.get(
        "/models", params={"base_url": "x", "api_key": "y"}, headers=_auth_headers()
    ).status_code in (200, 400, 502)


def test_rate_limit_returns_429_when_exceeded(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr(api, "rate_limiter", api.RateLimiter(limit=1, window_seconds=60))

    test_client.get("/models", params={"base_url": "x", "api_key": "y"}, headers=_auth_headers())
    response = test_client.get(
        "/models", params={"base_url": "x", "api_key": "y"}, headers=_auth_headers()
    )

    assert response.status_code == 429
    assert "Retry-After" in response.headers


def test_rate_limit_skips_health(client, monkeypatch):
    """/health не лимитируется (мониторинг должен всегда достучаться)."""
    test_client, _ = client
    monkeypatch.setattr(api, "rate_limiter", api.RateLimiter(limit=1, window_seconds=60))

    test_client.get("/health")
    response = test_client.get("/health")
    assert response.status_code == 200


def test_rate_limit_per_client_id(client, monkeypatch):
    """Разные X-Request-ID — разные каюты (bulkhead)."""
    test_client, _ = client
    monkeypatch.setattr(api, "rate_limiter", api.RateLimiter(limit=1, window_seconds=60))

    test_client.get(
        "/models",
        params={"base_url": "x", "api_key": "y"},
        headers=_auth_headers(**{"X-Request-ID": "client-a"}),
    )
    response_b = test_client.get(
        "/models",
        params={"base_url": "x", "api_key": "y"},
        headers=_auth_headers(**{"X-Request-ID": "client-b"}),
    )
    assert response_b.status_code != 429  # другой клиент не задет


# --- Idempotency ------------------------------------------------------------


def test_select_model_idempotent_with_same_key(client, monkeypatch):
    """Повторный POST с тем же Idempotency-Key не пишет в .env дважды."""
    test_client, env_path = client
    monkeypatch.setattr(api, "idem_registry", api.IdempotencyRegistry())

    headers = _auth_headers(**{"Idempotency-Key": "key-1"})
    r1 = test_client.post("/select-model", json={"model": "m1"}, headers=headers)
    r2 = test_client.post("/select-model", json={"model": "m1"}, headers=headers)

    assert r1.status_code == 200
    assert r2.status_code == 200
    content = env_path.read_text(encoding="utf-8")
    assert content.count("OPENAI_COMPATIBLE_MODEL") == 1  # записано один раз


def test_select_model_different_keys_execute(client, monkeypatch):
    """Разные ключи — разные операции (обе выполняются, модель меняется)."""
    test_client, env_path = client
    monkeypatch.setattr(api, "idem_registry", api.IdempotencyRegistry())

    test_client.post(
        "/select-model", json={"model": "m1"}, headers=_auth_headers(**{"Idempotency-Key": "k1"})
    )
    test_client.post(
        "/select-model", json={"model": "m2"}, headers=_auth_headers(**{"Idempotency-Key": "k2"})
    )

    content = env_path.read_text(encoding="utf-8")
    # set_key перезаписывает ключ: остаётся последнее значение
    assert "OPENAI_COMPATIBLE_MODEL='m2'" in content
    assert "m1" not in content
