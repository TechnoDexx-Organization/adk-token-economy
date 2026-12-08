"""Тесты llm_factory: список моделей и сборка LiteLlm под OpenAI-совместимый endpoint."""

from unittest.mock import MagicMock, patch

import pytest

from harness.modules.llm_factory import build_llm_model, fetch_available_models


def _mock_response(payload, status_ok=True):
    response = MagicMock()
    response.json.return_value = payload
    if status_ok:
        response.raise_for_status.return_value = None
    else:
        response.raise_for_status.side_effect = Exception("500 Server Error")
    return response


class TestFetchAvailableModels:
    def test_returns_model_ids(self):
        payload = {"data": [{"id": "gpt-4o"}, {"id": "gpt-4o-mini"}]}
        with patch(
            "harness.modules.llm_factory.requests.get",
            return_value=_mock_response(payload),
        ) as mock_get:
            models = fetch_available_models("https://api.example.com/v1", "sk-test")

        assert models == ["gpt-4o", "gpt-4o-mini"]
        mock_get.assert_called_once_with(
            "https://api.example.com/v1/models",
            headers={"Authorization": "Bearer sk-test"},
            timeout=10,
        )

    def test_strips_trailing_slash(self):
        payload = {"data": [{"id": "m1"}]}
        with patch(
            "harness.modules.llm_factory.requests.get",
            return_value=_mock_response(payload),
        ) as mock_get:
            fetch_available_models("https://api.example.com/v1///", "sk-test")

        assert mock_get.call_args[0][0] == "https://api.example.com/v1/models"

    def test_empty_data_returns_empty_list(self):
        with patch(
            "harness.modules.llm_factory.requests.get",
            return_value=_mock_response({"data": []}),
        ):
            assert fetch_available_models("https://api.example.com/v1", "k") == []

    def test_http_error_returns_empty_list(self):
        with patch(
            "harness.modules.llm_factory.requests.get",
            return_value=_mock_response({}, status_ok=False),
        ):
            assert fetch_available_models("https://api.example.com/v1", "k") == []

    def test_network_error_returns_empty_list(self):
        with patch(
            "harness.modules.llm_factory.requests.get",
            side_effect=ConnectionError("no route"),
        ):
            assert fetch_available_models("https://api.example.com/v1", "k") == []


class TestBuildLlmModelOpenAICompatible:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.example.com/v1")
        monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "my-model")
        monkeypatch.setenv("ENABLE_RETRY", "false")

    def test_returns_litellm_with_base_url_and_model(self):
        model = build_llm_model()

        assert model.model == "openai/my-model"
        assert model._additional_args["api_base"] == "https://api.example.com/v1"
        assert model._additional_args["api_key"] == "sk-test"

    def test_overrides_ai_provider(self, monkeypatch):
        monkeypatch.setenv("AI_PROVIDER", "yandex")
        model = build_llm_model()

        assert model.model == "openai/my-model"

    def test_missing_model_raises(self, monkeypatch):
        monkeypatch.delenv("OPENAI_COMPATIBLE_MODEL")
        with pytest.raises(ValueError, match="OPENAI_COMPATIBLE_MODEL"):
            build_llm_model()

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY")
        with pytest.raises(ValueError, match="OPENAI_COMPATIBLE_API_KEY"):
            build_llm_model()

    def test_no_base_url_falls_back_to_provider(self, monkeypatch):
        monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL")
        monkeypatch.setenv("AI_PROVIDER", "unknown_provider")
        with pytest.raises(ValueError, match="Неизвестный AI_PROVIDER"):
            build_llm_model()
