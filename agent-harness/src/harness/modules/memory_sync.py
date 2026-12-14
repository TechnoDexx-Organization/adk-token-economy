"""Перенос памяти между провайдерами при смене `MEMORY_PROVIDER_TYPE`.

Зачем: память живёт в двух разных местах. На `file` это `cold_storage.jsonl`,
на `vector` — коллекция Qdrant. При переключении провайдера записи никуда не
переезжают, и агент начинает работать с пустой (или почти пустой) памятью,
не подавая виду: `search()` просто возвращает мало результатов.

Как работает: при старте агент сравнивает текущий провайдер с записанным в
`state_path`. Если он изменился — переносит недостающие тексты в сторону
текущего провайдера и обновляет состояние. На первом запуске состояние только
записывается: иначе установка молча залила бы всю историю в Qdrant.

Состояние фиксируется ТОЛЬКО при успешном переносе, поэтому неудачная попытка
(например, стек не поднят) повторится в следующий раз.

Про длинные тексты: эмбеддер bge-m3 в текущей конфигурации принимает не больше
512 токенов и отвечает 500 на всё, что длиннее. Поэтому в эмбеддер уходит
обрезанный текст, но в Qdrant записывается ПОЛНЫЙ: payload хранит оригинал, а
sparse-вектор BM25 Qdrant считает сам на сервере, без внешнего сервиса.
Обрезка — свойство конкретной конфигурации эмбеддера (`--batch-size`), а не
памяти, поэтому данные от неё страдать не должны.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# Провайдеры, между которыми умеем переносить. `http` — внешний RAG,
# его содержимое нам недоступно, поэтому он вне обмена.
SUPPORTED = ("file", "vector")

# Потолок на число переносимых текстов за один заход: страховка от того,
# чтобы первый же перенос не занял минуты и не выбил стек по памяти.
DEFAULT_BATCH_LIMIT = 2000

# Потолок длины текста для эмбеддера. bge-m3 в текущей конфигурации режет вход
# по 512 токенов:
#   input (5336 tokens) is too large to process. increase the physical batch
#   size (current batch size: 512)
# 1024 символа — с запасом ниже порога даже для русского (~2.4 символа/токен).
# Служит только для запроса к эмбеддеру; в память уходит полный текст.
MAX_EMBEDDING_CHARS = 1024


def prepare_text_for_embedding(text: str) -> str:
    """Обрезает текст для отправки в эмбеддер (не для хранения).

    Длинный текст нельзя отправить в эмбеддер как есть — он ответит 500.
    Но и выбрасывать его из памяти нельзя. Поэтому режем только вход
    эмбеддера; в Qdrant запись уходит целиком (см. `trim_for_embedding`
    в провайдере и `sync_memory` ниже).
    """
    text = (text or "").strip()
    if len(text) <= MAX_EMBEDDING_CHARS:
        return text
    return text[:MAX_EMBEDDING_CHARS]


# --- чтение и запись JSONL ---------------------------------------------------


def read_texts_from_jsonl(path: str | Path) -> list[str]:
    """Уникальные непустые тексты из JSONL в порядке появления.

    Читает поле `text`; строки без него (манифесты, аудит DLP) пропускает.
    Битые строки и нечитаемый файл не считаются ошибкой: память — не тот
    ресурс, из-за которого стоит ронять агент.
    """
    path = Path(path)
    if not path.exists():
        return []

    seen: set[str] = set()
    texts: list[str] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict):
                    continue
                text = (entry.get("text") or "").strip()
                if not text or text in seen:
                    continue
                seen.add(text)
                texts.append(text)
    except OSError as e:
        logger.warning("Не удалось прочитать %s: %s", path, e)
        return []
    return texts


def append_texts_to_jsonl(path: str | Path, texts: list[str]) -> int:
    """Дописывает тексты, которых ещё нет в файле. Возвращает число записей.

    Дедупликация идёт по тексту без учёта окружающих пробелов: «Привет» и
    «  Привет  » — одна и та же запись.
    """
    path = Path(path)
    existing = set(read_texts_from_jsonl(path))

    fresh: list[str] = []
    for raw in texts:
        text = (raw or "").strip()
        if not text or text in existing:
            continue
        existing.add(text)
        fresh.append(text)

    if not fresh:
        return 0

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "a", encoding="utf-8") as f:
            for text in fresh:
                entry = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "kind": "memory_sync",
                    "role": "system",
                    "text": text,
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.warning("Не удалось дописать в %s: %s", path, e)
        return 0
    return len(fresh)


# --- состояние провайдера ----------------------------------------------------


def load_state(state_path: str | Path) -> dict:
    """Читает состояние. Битый или отсутствующий файл — пустой словарь."""
    path = Path(state_path)
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Состояние памяти не прочитано (%s): %s", path, e)
        return {}
    return data if isinstance(data, dict) else {}


def save_state(state_path: str | Path, provider_type: str) -> None:
    """Записывает текущий провайдер и время."""
    path = Path(state_path)
    payload = {
        "provider": provider_type,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except OSError as e:
        logger.warning("Не удалось сохранить состояние памяти (%s): %s", path, e)


# --- перенос -----------------------------------------------------------------


def _vector_texts(vector_provider, limit: int) -> list[str]:
    """Все тексты из векторного провайдера."""
    if vector_provider is None:
        raise RuntimeError("векторный провайдер недоступен")
    getter = getattr(vector_provider, "all_texts", None)
    if getter is None:
        raise RuntimeError("у векторного провайдера нет метода all_texts")
    return list(getter(limit=limit) or [])


def sync_memory(
    provider_type: str,
    jsonl_path: str | Path,
    vector_provider=None,
    state_path: str | Path | None = None,
    batch_limit: int = DEFAULT_BATCH_LIMIT,
) -> dict:
    """Переносит память при смене провайдера. Никогда не бросает исключений.

    Returns:
        Отчёт: `direction`, `transferred`, `skipped` или `error`.
    """
    provider_type = (provider_type or "").strip().lower()
    report: dict = {"provider": provider_type, "transferred": 0, "skipped": None, "error": None}

    if state_path is None:
        report["skipped"] = "no_state_path"
        return report

    if provider_type not in SUPPORTED:
        report["skipped"] = "unsupported_provider"
        return report

    previous = (load_state(state_path).get("provider") or "").strip().lower()

    if not previous:
        # Первый запуск: запоминаем провайдер, но ничего не переносим.
        save_state(state_path, provider_type)
        report["skipped"] = "first_run"
        return report

    if previous == provider_type:
        report["skipped"] = "provider_unchanged"
        return report

    if provider_type == "vector":
        report["direction"] = "file->vector"
        try:
            source = read_texts_from_jsonl(jsonl_path)[:batch_limit]
        except Exception as e:  # noqa: BLE001
            report["error"] = f"чтение {jsonl_path}: {e}"
            return report

        if vector_provider is None:
            report["error"] = "векторный провайдер недоступен (стек не поднят?)"
            logger.warning("Перенос памяти не выполнен: %s", report["error"])
            return report

        try:
            existing = set(_vector_texts(vector_provider, batch_limit))
            # Сравниваем по ПОЛНОМУ тексту: в памяти теперь лежат оригиналы,
            # а не обрезанные версии (обрезается только вход эмбеддера).
            missing = [t for t in source if t and t not in existing]
            if not missing:
                save_state(state_path, provider_type)
                return report
            added = int(vector_provider.add_many(missing) or 0)
        except Exception as e:  # noqa: BLE001
            report["error"] = f"запись в Qdrant: {e}"
            logger.warning("Перенос памяти не выполнен: %s", report["error"])
            return report

        report["transferred"] = added
        if added != len(missing):
            # Часть записей не легла: состояние не фиксируем, повторим.
            report["error"] = f"записано {added} из {len(missing)}"
            logger.warning("Перенос памяти частичный: %s", report["error"])
            return report

    else:  # provider_type == "file"
        report["direction"] = "vector->file"
        try:
            source = _vector_texts(vector_provider, batch_limit)
        except Exception as e:  # noqa: BLE001
            report["error"] = str(e)
            logger.warning("Перенос памяти не выполнен: %s", report["error"])
            return report

        try:
            report["transferred"] = append_texts_to_jsonl(jsonl_path, source)
        except Exception as e:  # noqa: BLE001
            report["error"] = f"запись в {jsonl_path}: {e}"
            logger.warning("Перенос памяти не выполнен: %s", report["error"])
            return report

    save_state(state_path, provider_type)
    logger.info(
        "Память перенесена (%s): %d записей",
        report["direction"],
        report["transferred"],
        extra={"kind": "memory_sync", "direction": report["direction"], "transferred": report["transferred"]},
    )
    return report
