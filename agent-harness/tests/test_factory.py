"""Тесты фабрики агента: build_root_agent(settings) и env-fallback."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HARNESS_SANDBOX_NO_WARMUP", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.modules import llm_factory  # noqa: E402


@pytest.fixture()
def config_dir(tmp_path, monkeypatch):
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
    (tmp_path / "projects" / "test_agent.json").write_text(json.dumps({"name": "test_agent"}), encoding="utf-8")
    return tmp_path


def test_build_llm_model_from_settings(config_dir, monkeypatch):
    monkeypatch.setenv("ENABLE_RETRY", "false")
    monkeypatch.setenv("YANDEX_API_KEY", "env-key")
    settings = {
        "provider": "yandex",
        "model": "gpt://folder/deepseek-v4.1-flash/latest",
        "project": "test_agent",
        "temperature": 0.7,
    }
    model = llm_factory.build_llm_model(settings=settings)
    assert model.model == "openai/gpt://folder/deepseek-v4.1-flash/latest"
    assert model._additional_args["api_base"] == "https://ai.api.cloud.yandex.net/v1"
    assert model._additional_args["api_key"] == "env-key"


def test_build_llm_model_settings_missing_provider(config_dir):
    with pytest.raises(ValueError, match="provider"):
        llm_factory.build_llm_model(settings={"model": "m"})


def test_build_llm_model_settings_missing_model(config_dir):
    with pytest.raises(ValueError, match="model"):
        llm_factory.build_llm_model(settings={"provider": "yandex"})


def test_env_fallback_still_works(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "my-model")
    monkeypatch.setenv("ENABLE_RETRY", "false")
    model = llm_factory.build_llm_model()
    assert model.model == "openai/my-model"
    assert model._additional_args["api_base"] == "https://api.example.com/v1"


def test_build_root_agent_uses_settings(config_dir, monkeypatch):
    monkeypatch.setenv("ENABLE_RETRY", "false")
    monkeypatch.setenv("YANDEX_API_KEY", "env-key")
    from my_harness_test_agent import agent as agent_mod

    settings = {
        "provider": "yandex",
        "model": "gpt://folder/deepseek-v4.1-flash/latest",
        "project": "test_agent",
        "temperature": 0.7,
    }
    root = agent_mod.build_root_agent(settings)
    assert root.name == "harness_test_agent"
    assert root.model.model == "openai/gpt://folder/deepseek-v4.1-flash/latest"


def test_build_root_agent_env_fallback(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "my-model")
    monkeypatch.setenv("ENABLE_RETRY", "false")
    from my_harness_test_agent import agent as agent_mod

    root = agent_mod.build_root_agent(None)
    assert root.model.model == "openai/my-model"
