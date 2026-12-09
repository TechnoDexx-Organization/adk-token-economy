"""Тесты WebTools: сеть и SSRF-проверка замоканы."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from harness.modules.web_tools import WebTools


def _response(chunks: list[bytes], encoding: str = "utf-8") -> MagicMock:
    """Фейковый ответ requests: отдаёт заданные чанки и не падает на raise_for_status."""
    response = MagicMock()
    response.encoding = encoding
    response.iter_content.return_value = iter(chunks)
    response.raise_for_status.return_value = None
    return response


@patch("harness.modules.web_tools.is_safe_url", return_value=True)
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_returns_text(mock_get, _mock_safe):
    mock_get.return_value = _response([b"# Qdrant\n", b"Vector database"])

    result = WebTools().fetch_url("https://skills.qdrant.tech/docs")

    assert result == "# Qdrant\nVector database"
    mock_get.assert_called_once_with(
        "https://skills.qdrant.tech/docs",
        timeout=10,
        stream=True,
        allow_redirects=False,
    )


@patch("harness.modules.web_tools.is_safe_url", return_value=False)
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_blocks_ssrf(mock_get, _mock_safe):
    result = WebTools().fetch_url("http://169.254.169.254/latest/meta-data/")

    assert "SSRF" in result
    mock_get.assert_not_called()


@patch("harness.modules.web_tools.is_safe_url", return_value=True)
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_truncates_large_response(mock_get, _mock_safe):
    mock_get.return_value = _response([b"a" * 8192, b"b" * 8192, b"c" * 8192])

    result = WebTools().fetch_url("https://example.com/big", max_bytes=10_000)

    assert "текст обрезан, превышен лимит в 10000 байт" in result
    # Прочитано два чанка по 8192 — третий уже не читался
    assert result.count("a") == 8192
    assert result.count("b") == 8192
    assert "c" not in result


@patch("harness.modules.web_tools.is_safe_url", return_value=True)
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_handles_timeout(mock_get, _mock_safe):
    mock_get.side_effect = requests.Timeout("timed out")

    result = WebTools().fetch_url("https://example.com/slow")

    assert result.startswith("Ошибка сети:")
    assert "timed out" in result


@patch("harness.modules.web_tools.is_safe_url", return_value=True)
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_handles_connection_error(mock_get, _mock_safe):
    mock_get.side_effect = requests.ConnectionError("refused")

    result = WebTools().fetch_url("https://example.com/down")

    assert result.startswith("Ошибка сети:")


@patch("harness.modules.web_tools.is_safe_url", return_value=True)
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_handles_http_error(mock_get, _mock_safe):
    response = _response([b""])
    response.raise_for_status.side_effect = requests.HTTPError("404 Client Error")
    mock_get.return_value = response

    result = WebTools().fetch_url("https://example.com/missing")

    assert result.startswith("Ошибка сети:")
    assert "404" in result


@patch("harness.modules.web_tools.is_safe_url", return_value=True)
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_decodes_with_replace(mock_get, _mock_safe):
    # Байты не из utf-8 не должны ронять декодирование
    mock_get.return_value = _response([b"\xff\xfe broken"])

    result = WebTools().fetch_url("https://example.com/binary")

    assert "broken" in result


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://localhost:8080", "http://192.168.1.1"])
@patch("harness.modules.web_tools.requests.get")
def test_fetch_url_blocks_unsafe_urls_with_real_ssrf(mock_get, url):
    """Без мока is_safe_url: настоящая проверка должна отсечь эти адреса."""
    result = WebTools().fetch_url(url)

    assert "SSRF" in result
    mock_get.assert_not_called()
