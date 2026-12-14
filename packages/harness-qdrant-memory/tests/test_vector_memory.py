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


# --- sparse-вектор и хранение полного текста ---------------------------------
#
# Регрессия (найдена 14.12.2026): `add()` писал только dense-вектор, а `search()`
# ищет гибридно — с prefetch по sparse `bm25`. Точки без sparse в BM25-ветку не
# попадают вообще, поэтому RRF сливал dense-результаты с пустотой: заявленный
# гибридный поиск гибридным не был.
#
# Вторая часть: текст обрезался ДО записи, поэтому в payload уходила усечённая
# версия и оригинал терялся. Обрезка нужна только для запроса к эмбеддеру.


def test_add_writes_sparse_vector_alongside_dense(provider):
    """Точка должна нести и dense, и sparse — иначе гибридный поиск не гибридный."""
    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1, 0.2, 0.3]),
    ):
        assert provider.add("Я люблю кофе") is True

    point = provider.client.upsert.call_args.kwargs["points"][0]
    assert "dense" in point.vector
    assert "bm25" in point.vector, "sparse-вектор не записан — BM25-ветка не найдёт точку"
    bm25 = point.vector["bm25"]
    assert isinstance(bm25, models.Document)
    assert bm25.model == "qdrant/bm25"
    assert bm25.text == "Я люблю кофе"


def test_add_keeps_full_text_in_payload(provider):
    """В payload — оригинал, а не обрезанная версия.

    5000 символов не влезут в эмбеддер (лимит 512 токенов), но потерять их
    из памяти нельзя.
    """
    long_text = ("слово " * 1000).strip()  # ~6000 символов, без хвостового пробела

    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1]),
    ):
        assert provider.add(long_text) is True

    point = provider.client.upsert.call_args.kwargs["points"][0]
    assert point.payload["text"] == long_text
    assert len(point.payload["text"]) == len(long_text)
    # Sparse тоже получает полный текст: его считает Qdrant, лимитов эмбеддера тут нет.
    assert point.vector["bm25"].text == long_text


def test_add_sends_full_text_when_within_limit(provider):
    """Обрезки нет: эмбеддер и реранкер запущены с -ub 8192.

    До правки физический батч был 512, и текст длиннее ~1200 символов получал
    500. Обрезка маскировала это и молча теряла данные, поэтому убрана:
    теперь в эмбеддер уходит столько же, сколько хранится в памяти.
    """
    long_text = "а" * 5000

    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1]),
    ) as post:
        provider.add(long_text)

    sent = post.call_args.kwargs["json"]["input"]
    assert sent == long_text, "текст обрезан, хотя лимит позволяет целиком"

    point = provider.client.upsert.call_args.kwargs["points"][0]
    assert point.payload["text"] == long_text


def test_add_trims_only_beyond_safety_cap(provider):
    """Страховочный потолок остался для окружений с меньшим батчем."""
    from harness_qdrant_memory.provider import MAX_EMBEDDING_CHARS

    huge_text = "б" * (MAX_EMBEDDING_CHARS + 5000)

    with patch(
        "harness_qdrant_memory.provider.requests.post",
        return_value=_embed_response([0.1]),
    ) as post:
        provider.add(huge_text)

    sent = post.call_args.kwargs["json"]["input"]
    assert len(sent) == MAX_EMBEDDING_CHARS

    # В память всё равно уходит полный текст.
    point = provider.client.upsert.call_args.kwargs["points"][0]
    assert len(point.payload["text"]) == len(huge_text)
    assert point.vector["bm25"].text == huge_text


def test_all_texts_returns_tenant_texts(provider):
    """all_texts читает пагинацией и отдаёт тексты текущего тенанта."""
    point_a = MagicMock(payload={"text": "первый", "tenant_id": "tenant-a"})
    point_b = MagicMock(payload={"text": "второй", "tenant_id": "tenant-a"})
    provider.client.scroll.return_value = ([point_a, point_b], None)

    assert provider.all_texts() == ["первый", "второй"]

    kwargs = provider.client.scroll.call_args.kwargs
    assert kwargs["with_payload"] is True


def test_all_texts_paginates_until_offset_is_none(provider):
    """У Qdrant потолок на страницу: без пагинации вернулась бы только часть."""
    first = MagicMock(payload={"text": "страница 1"})
    second = MagicMock(payload={"text": "страница 2"})
    provider.client.scroll.side_effect = [([first], "next-offset"), ([second], None)]

    assert provider.all_texts() == ["страница 1", "страница 2"]
    assert provider.client.scroll.call_count == 2


def test_all_texts_skips_points_without_text(provider):
    provider.client.scroll.return_value = ([MagicMock(payload={}), MagicMock(payload={"text": "ок"})], None)
    assert provider.all_texts() == ["ок"]


def test_all_texts_returns_empty_on_error(provider):
    provider.client.scroll.side_effect = RuntimeError("qdrant down")
    assert provider.all_texts() == []


def test_default_timeout_allows_long_texts(provider):
    """Дефолтный таймаут покрывает обработку длинных записей.

    Замеры 14.12.2026: текст 16807 символов обрабатывается 41 секунду.
    С прежним дефолтом 10 с такие записи отваливались по таймауту.
    """
    from harness_qdrant_memory.provider import VectorMemoryProvider as _V

    with patch("harness_qdrant_memory.provider.QdrantClient"):
        instance = _V(
            qdrant_url="http://qdrant:6333",
            embedding_url="http://embed:8000/embed",
            reranker_url="http://rerank:8001/v1/rerank",
        )

    assert instance.timeout >= 60.0, "таймаут меньше времени обработки длинного текста"
