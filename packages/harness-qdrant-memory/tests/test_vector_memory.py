"""Тесты VectorMemoryProvider без запущенных контейнеров (всё замокано)."""

from unittest.mock import MagicMock, patch

import pytest
from harness_qdrant_memory.provider import VectorMemoryProvider
from qdrant_client import models


@pytest.fixture
def provider():
    with patch("harness_qdrant_memory.provider.QdrantClient") as client_cls:
        client = MagicMock()
        client.collection_exists.return_value = True
        client_cls.return_value = client
        instance = VectorMemoryProvider(
            qdrant_url="http://qdrant:6333",
            embedding_url="http://embed:8000/embed",
            reranker_url="http://rerank:8001/v1/rerank",
            tenant_id="tenant-a",
        )
    return instance


def _embed_response(vector):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"data": [{"embedding": vector}]}
    return response


def _rerank_response(scores):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "results": [
            {"index": index, "relevance_score": score}
            for index, score in enumerate(scores)
        ]
    }
    return response


def test_add_stores_text_and_tenant(provider):
    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1, 0.2, 0.3]),
    ):
        assert provider.add("Я люблю кофе") is True

    provider.client.upsert.assert_called_once()
    points = provider.client.upsert.call_args.kwargs["points"]
    assert points[0].payload["text"] == "Я люблю кофе"
    assert points[0].payload["tenant_id"] == "tenant-a"


def test_add_returns_false_when_embedding_fails(provider):
    with patch(
        "harness_qdrant_memory.provider.requests.post",
        side_effect=ConnectionError("down"),
    ):
        assert provider.add("текст") is False

    provider.client.upsert.assert_not_called()


def test_search_returns_reranked_texts(provider):
    point_a = MagicMock(payload={"text": "Собаки лают"})
    point_b = MagicMock(payload={"text": "Кошка спит"})
    provider.client.query_points.return_value = MagicMock(points=[point_a, point_b])

    embed = _embed_response([0.1, 0.2, 0.3])
    rerank = _rerank_response([0.2, 0.9])
    with patch(
        "harness_qdrant_memory.provider.requests.post", side_effect=[embed, rerank]
    ):
        result = provider.search("домашние животные", limit=2)

    assert result == ["Кошка спит", "Собаки лают"]


def test_search_passes_tenant_filter(provider):
    provider.client.query_points.return_value = MagicMock(points=[])

    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1]),
    ):
        provider.search("запрос")

    query_filter = provider.client.query_points.call_args.kwargs["query_filter"]
    condition = query_filter.must[0]
    assert condition.key == "tenant_id"
    assert condition.match.value == "tenant-a"


def test_search_uses_hybrid_prefetch_and_rrf(provider):
    provider.client.query_points.return_value = MagicMock(points=[])

    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1]),
    ):
        provider.search("запрос")

    kwargs = provider.client.query_points.call_args.kwargs
    assert len(kwargs["prefetch"]) == 2
    assert isinstance(kwargs["query"], models.FusionQuery)
    assert kwargs["query"].fusion == models.Fusion.RRF
    sparse_prefetch = kwargs["prefetch"][1]
    assert isinstance(sparse_prefetch.query, models.Document)
    assert sparse_prefetch.query.model == "qdrant/bm25"


def test_search_returns_empty_on_qdrant_error(provider):
    provider.client.query_points.side_effect = RuntimeError("qdrant down")

    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1]),
    ):
        assert provider.search("запрос") == []


def test_search_returns_empty_on_embedding_error(provider):
    with patch(
        "harness_qdrant_memory.provider.requests.post",
        side_effect=ConnectionError("down"),
    ):
        assert provider.search("запрос") == []

    provider.client.query_points.assert_not_called()


def test_search_falls_back_to_qdrant_order_when_reranker_fails(provider):
    point_a = MagicMock(payload={"text": "Собаки лают"})
    point_b = MagicMock(payload={"text": "Кошка спит"})
    provider.client.query_points.return_value = MagicMock(points=[point_a, point_b])

    embed = _embed_response([0.1])
    with patch(
        "harness_qdrant_memory.provider.requests.post",
        side_effect=[embed, ConnectionError("reranker down")],
    ):
        result = provider.search("домашние животные", limit=2)

    assert result == ["Собаки лают", "Кошка спит"]
