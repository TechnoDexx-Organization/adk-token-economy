"""
Ручная проверка VectorMemoryProvider на реальных контейнерах.

Запуск (из корня проекта, при поднятых Qdrant + embedding + reranker):
    uv run python my_harness_test_agent/test_vector_memory_manual.py

Переменные окружения (значения по умолчанию — локальные контейнеры):
    QDRANT_URL, EMBEDDING_URL, RERANKER_URL, QDRANT_COLLECTION, MEMORY_TENANT_ID
"""

import os
import sys
from pathlib import Path

# Пакет живёт в agent-harness/src — добавляем в путь, чтобы не ставить его.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent-harness" / "src"))

from harness.modules.vector_memory import VectorMemoryProvider

TEXTS = ["Я люблю кофе", "Собаки лают", "Кошка спит"]
QUERY = "домашние животные"


def main() -> int:
    provider = VectorMemoryProvider(
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        embedding_url=os.getenv("EMBEDDING_URL", "http://127.0.0.1:9932/v1/embeddings"),
        reranker_url=os.getenv("RERANKER_URL", "http://127.0.0.1:9933/v1/rerank"),
        collection_name=os.getenv("QDRANT_COLLECTION", "memory"),
        tenant_id=os.getenv("MEMORY_TENANT_ID", "default"),
    )

    print(f"Qdrant: {provider.qdrant_url}, коллекция: {provider.collection_name}")

    # Чистая коллекция: удаляем, если есть — провайдер создаст заново при add.
    try:
        if provider.client.collection_exists(provider.collection_name):
            provider.client.delete_collection(provider.collection_name)
            print("Старая коллекция удалена.")
    except Exception as e:  # noqa: BLE001
        print(f"Не удалось удалить коллекцию: {e}")
        return 1

    added = provider.add_many(TEXTS)
    print(f"Добавлено текстов: {added} из {len(TEXTS)}")
    if added != len(TEXTS):
        print("Часть текстов не записалась — проверьте embedding-сервис.")
        return 1

    results = provider.search(QUERY, limit=3)
    print(f"\nЗапрос: {QUERY!r}")
    for position, text in enumerate(results, start=1):
        print(f"  {position}. {text}")

    top_two = " ".join(results[:2]).lower()
    ok = "собак" in top_two and "кошк" in top_two
    print(
        "\n[OK] В топе 'Собаки' и 'Кошка'."
        if ok
        else "\n[FAIL] Ожидались 'Собаки' и 'Кошка' в топе."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
