"""
Гибридный RAG: dense-эмбеддинги (BGE-M3) + BM25 на стороне Qdrant + reranker.

Схема поиска:
1. Запрос уходит на embedding-сервис за dense-вектором.
2. Qdrant выполняет два prefetch-запроса: dense (по вектору) и sparse (BM25,
   который считает сам Qdrant по тексту из `models.Document`).
3. Результаты сливаются через RRF.
4. Кандидаты переранжируются внешним reranker-сервисом.

Любая сетевая ошибка не роняет агента: логируется и превращается в пустой
результат (graceful degradation).
"""

import logging
import uuid

import requests
from harness.modules.memory import MemoryProvider
from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

# Имя dense-вектора в коллекции. Sparse-вектор называется "bm25".
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"


class VectorMemoryProvider(MemoryProvider):
    """RAG-провайдер на Qdrant с гибридным поиском и reranker-ом."""

    def __init__(
        self,
        qdrant_url: str,
        embedding_url: str,
        reranker_url: str,
        collection_name: str = "memory",
        tenant_id: str = "default",
        timeout: float = 10.0,
    ):
        self.qdrant_url = qdrant_url
        self.embedding_url = embedding_url
        self.reranker_url = reranker_url
        self.collection_name = collection_name
        self.tenant_id = tenant_id
        self.timeout = timeout
        self.client = QdrantClient(url=qdrant_url)

    # --- служебное ---------------------------------------------------------

    def _embed(self, text: str) -> list[float] | None:
        """Возвращает dense-вектор текста или None при ошибке."""
        try:
            response = requests.post(
                self.embedding_url,
                json={"input": text},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            # Поддерживаем оба распространённых формата ответа.
            if isinstance(data, dict) and "data" in data:
                return data["data"][0]["embedding"]
            if isinstance(data, dict) and "embeddings" in data:
                return data["embeddings"][0]
            if isinstance(data, list):
                return data[0]
            logger.error("Неожиданный формат ответа embedding-сервиса: %s", type(data))
            return None
        except Exception as e:  # noqa: BLE001
            logger.error("Ошибка получения эмбеддинга: %s", e)
            return None

    def _ensure_collection(self, vector_size: int) -> bool:
        """Создаёт коллекцию с dense+sparse векторами, если её ещё нет."""
        try:
            if self.client.collection_exists(self.collection_name):
                return True
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
            logger.info("Создана коллекция Qdrant: %s", self.collection_name)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("Ошибка создания коллекции %s: %s", self.collection_name, e)
            return False

    def _tenant_filter(self) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=self.tenant_id),
                )
            ]
        )

    # --- публичный API -----------------------------------------------------

    def add(self, text: str, metadata: dict | None = None) -> bool:
        """Добавляет текст в коллекцию. Возвращает True при успехе."""
        vector = self._embed(text)
        if vector is None:
            return False
        if not self._ensure_collection(len(vector)):
            return False

        payload = {"text": text, "tenant_id": self.tenant_id}
        if metadata:
            payload.update(metadata)

        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector={DENSE_VECTOR_NAME: vector},
                        payload=payload,
                    )
                ],
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("Ошибка записи в Qdrant: %s", e)
            return False

    def add_many(self, texts: list[str]) -> int:
        """Добавляет несколько текстов. Возвращает число успешно записанных."""
        added = 0
        for text in texts:
            if self.add(text):
                added += 1
        return added

    def _rerank(self, query: str, documents: list[str], limit: int) -> list[str]:
        """Переранжирует документы внешним сервисом. При ошибке — исходный порядок."""
        if not documents:
            return []
        try:
            response = requests.post(
                self.reranker_url,
                json={"query": query, "documents": documents},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            results = data.get("results", data) if isinstance(data, dict) else data
            scored = sorted(
                results,
                key=lambda item: item.get("relevance_score", 0.0),
                reverse=True,
            )
            ordered = []
            for item in scored[:limit]:
                index = item.get("index")
                if isinstance(index, int) and 0 <= index < len(documents):
                    ordered.append(documents[index])
            return ordered or documents[:limit]
        except Exception as e:  # noqa: BLE001
            logger.error("Ошибка reranker-а, возвращаю порядок Qdrant: %s", e)
            return documents[:limit]

    def search(self, query: str, limit: int = 3) -> list[str]:
        """Гибридный поиск: dense + BM25 -> RRF -> reranker."""
        vector = self._embed(query)
        if vector is None:
            return []

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=vector,
                        using=DENSE_VECTOR_NAME,
                        limit=limit * 4,
                    ),
                    models.Prefetch(
                        query=models.Document(text=query, model="qdrant/bm25"),
                        using=SPARSE_VECTOR_NAME,
                        limit=limit * 4,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=self._tenant_filter(),
                limit=limit * 4,
                with_payload=True,
            )
            points = getattr(response, "points", response)
        except Exception as e:  # noqa: BLE001
            logger.error("Ошибка поиска в Qdrant: %s", e)
            return []

        documents: list[str] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            text = payload.get("text")
            if text:
                documents.append(text)

        if not documents:
            return []
        return self._rerank(query, documents, limit)
