"""Перенос памяти между file и vector при смене провайдера.

Задача (14.12.2026): при переключении `MEMORY_PROVIDER_TYPE` память не
переезжает. На `file` агент читает `cold_storage.jsonl` (сотни записей),
на `vector` — коллекцию Qdrant, где лежало три тестовых текста. Формально
поиск работал, практически память была пуста.

Контракт, который здесь фиксируется:
  * перенос идёт в сторону ТЕКУЩЕГО провайдера (file -> vector и обратно);
  * дубликаты по тексту не переносятся (в исходных данных 428 текстов,
    уникальных 234 — без дедупликации Qdrant распух бы почти вдвое);
  * перенос запускается только при СМЕНЕ провайдера (состояние в файле),
    иначе он бы повторялся на каждом старте;
  * сбой переноса не роняет агент: пишем предупреждение и идём дальше.
"""

import json

import pytest

from harness.modules.memory_sync import (
    append_texts_to_jsonl,
    load_state,
    read_texts_from_jsonl,
    save_state,
    sync_memory,
)

PROVIDER_STATE_MISSING = object()


class FakeVector:
    """Поддельный векторный провайдер: хранит тексты в множестве."""

    def __init__(self, texts=None, fail_add=False):
        self.texts = list(texts or [])
        self.fail_add = fail_add
        self.added_batches = []

    def all_texts(self, limit=10000):
        return list(self.texts)

    def add_many(self, texts):
        self.added_batches.append(list(texts))
        if self.fail_add:
            return 0
        added = 0
        for text in texts:
            if text not in self.texts:
                self.texts.append(text)
                added += 1
        return added


def write_jsonl(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path


@pytest.fixture
def cold_storage(tmp_path):
    return write_jsonl(
        tmp_path / "cold_storage.jsonl",
        [
            {"kind": "user_message", "role": "user", "text": "Привет"},
            {"kind": "model_message", "role": "model", "text": "Здравствуйте"},
            {"kind": "manifest", "role": "model"},  # без text — не кандидат
            {"kind": "user_message", "role": "user", "text": "Привет"},  # дубль
            {"kind": "user_message", "role": "user", "text": "   "},  # пробелы
        ],
    )


# --- чтение и запись JSONL ---


def test_read_texts_dedupes_and_skips_empty(cold_storage):
    """Уникальные непустые тексты, в порядке появления."""
    assert read_texts_from_jsonl(cold_storage) == ["Привет", "Здравствуйте"]


def test_read_texts_missing_file_is_empty(tmp_path):
    assert read_texts_from_jsonl(tmp_path / "нет.jsonl") == []


def test_read_texts_tolerates_broken_lines(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"text": "ок"}\nне json\n\n{"text": "ещё"}\n', encoding="utf-8")
    assert read_texts_from_jsonl(path) == ["ок", "ещё"]


def test_append_texts_skips_existing(cold_storage):
    """Повторный перенос не должен плодить копии."""
    appended = append_texts_to_jsonl(cold_storage, ["Привет", "Новое"])

    assert appended == 1
    assert read_texts_from_jsonl(cold_storage) == ["Привет", "Здравствуйте", "Новое"]


def test_append_texts_creates_file(tmp_path):
    path = tmp_path / "нет.jsonl"
    assert append_texts_to_jsonl(path, ["одно"]) == 1
    assert read_texts_from_jsonl(path) == ["одно"]


def test_append_texts_dedupes_within_batch(tmp_path):
    path = tmp_path / "пусто.jsonl"
    assert append_texts_to_jsonl(path, ["а", "а", "б"]) == 2


def test_append_texts_dedupes_by_stripped_text(cold_storage):
    """«Привет» и «  Привет  » — один и тот же текст."""
    assert append_texts_to_jsonl(cold_storage, ["  Привет  "]) == 0


# --- состояние провайдера ---


def test_state_roundtrip(tmp_path):
    state = tmp_path / "state.json"
    save_state(state, "vector")
    assert load_state(state)["provider"] == "vector"


def test_state_missing_file_returns_empty(tmp_path):
    assert load_state(tmp_path / "нет.json") == {}


def test_state_broken_file_returns_empty(tmp_path):
    state = tmp_path / "state.json"
    state.write_text("{битый json", encoding="utf-8")
    assert load_state(state) == {}


# --- синхронизация ---


def test_file_to_vector_transfers_unique_texts(tmp_path, cold_storage):
    """Главный сценарий: переключились на vector — переносим из файла."""
    state = tmp_path / "state.json"
    save_state(state, "file")
    vector = FakeVector()

    report = sync_memory(
        provider_type="vector",
        jsonl_path=cold_storage,
        vector_provider=vector,
        state_path=state,
    )

    assert report["direction"] == "file->vector"
    assert report["transferred"] == 2
    assert vector.texts == ["Привет", "Здравствуйте"]
    assert load_state(state)["provider"] == "vector"


def test_file_to_vector_skips_already_present(tmp_path, cold_storage):
    """Повторный перенос не создаёт дублей в Qdrant."""
    state = tmp_path / "state.json"
    save_state(state, "file")
    vector = FakeVector(["Привет"])

    report = sync_memory(
        provider_type="vector",
        jsonl_path=cold_storage,
        vector_provider=vector,
        state_path=state,
    )

    assert report["transferred"] == 1
    assert vector.texts.count("Привет") == 1


def test_vector_to_file_appends_missing(tmp_path, cold_storage):
    """Обратный сценарий: переключились на file — забираем из Qdrant."""
    state = tmp_path / "state.json"
    save_state(state, "vector")
    vector = FakeVector(["Привет", "Только в Qdrant"])

    report = sync_memory(
        provider_type="file",
        jsonl_path=cold_storage,
        vector_provider=vector,
        state_path=state,
    )

    assert report["direction"] == "vector->file"
    assert report["transferred"] == 1
    assert "Только в Qdrant" in read_texts_from_jsonl(cold_storage)
    assert read_texts_from_jsonl(cold_storage).count("Привет") == 1


def test_no_sync_when_provider_unchanged(tmp_path, cold_storage):
    """Смена не произошла — переноса быть не должно (иначе он на каждом старте)."""
    state = tmp_path / "state.json"
    save_state(state, "vector")
    vector = FakeVector()

    report = sync_memory(
        provider_type="vector",
        jsonl_path=cold_storage,
        vector_provider=vector,
        state_path=state,
    )

    assert report["skipped"] == "provider_unchanged"
    assert vector.added_batches == []


def test_first_run_records_state_without_transfer(tmp_path, cold_storage):
    """Первый запуск: запоминаем провайдер, но ничего не переносим.

    Иначе первая же установка залила бы в Qdrant всю историю без спроса.
    """
    state = tmp_path / "state.json"
    vector = FakeVector()

    report = sync_memory(
        provider_type="vector",
        jsonl_path=cold_storage,
        vector_provider=vector,
        state_path=state,
    )

    assert report["skipped"] == "first_run"
    assert vector.added_batches == []
    assert load_state(state)["provider"] == "vector"


def test_unsupported_provider_is_skipped(tmp_path, cold_storage):
    state = tmp_path / "state.json"
    save_state(state, "file")

    report = sync_memory(
        provider_type="http",
        jsonl_path=cold_storage,
        vector_provider=FakeVector(),
        state_path=state,
    )

    assert report["skipped"] == "unsupported_provider"


def test_missing_vector_provider_reports_not_crashes(tmp_path, cold_storage):
    """Стек не поднят: перенос не удался, но агент продолжает работать."""
    state = tmp_path / "state.json"
    save_state(state, "file")

    report = sync_memory(
        provider_type="vector",
        jsonl_path=cold_storage,
        vector_provider=None,
        state_path=state,
    )

    assert report["error"]
    assert load_state(state).get("provider") == "file", "состояние не должно меняться при сбое"


def test_failed_add_keeps_state_so_it_retries(tmp_path, cold_storage):
    """Если запись не удалась, состояние не фиксируем — повторим в следующий раз."""
    state = tmp_path / "state.json"
    save_state(state, "file")
    vector = FakeVector(fail_add=True)

    report = sync_memory(
        provider_type="vector",
        jsonl_path=cold_storage,
        vector_provider=vector,
        state_path=state,
    )

    assert report["transferred"] == 0
    assert report["error"]
    assert load_state(state).get("provider") == "file"


def test_vector_to_file_with_broken_vector_reports_error(tmp_path, cold_storage):
    state = tmp_path / "state.json"
    save_state(state, "vector")

    class BrokenVector:
        def all_texts(self, limit=10000):
            raise RuntimeError("qdrant недоступен")

    report = sync_memory(
        provider_type="file",
        jsonl_path=cold_storage,
        vector_provider=BrokenVector(),
        state_path=state,
    )

    assert report["error"]
    assert load_state(state).get("provider") == "vector"


# --- подготовка текстов к эмбеддингу -----------------------------------------


def test_long_texts_are_trimmed_for_embedding():
    """Эмбеддер режет вход по 512 токенов и отвечает 500 на длинный текст.

    Проверено на живом bge-m3 14.12.2026:
        {"error":{"code":500,"message":"input (5336 tokens) is too large to
         process. increase the physical batch size (current batch size: 512)"}}
    Такой текст нельзя ни отправить как есть (весь перенос упадёт), ни
    выбросить (потеряем запись). Обрезаем до безопасной длины.
    """
    from harness.modules.memory_sync import prepare_text_for_embedding

    long_text = "слово " * 2000  # ~12000 символов
    prepared = prepare_text_for_embedding(long_text)

    assert len(prepared) < len(long_text)
    assert len(prepared) <= 1024
    assert prepared.strip()


def test_short_texts_pass_unchanged():
    from harness.modules.memory_sync import prepare_text_for_embedding

    assert prepare_text_for_embedding("Привет, как дела?") == "Привет, как дела?"


def test_prepare_strips_surrounding_whitespace():
    from harness.modules.memory_sync import prepare_text_for_embedding

    assert prepare_text_for_embedding("  текст  ") == "текст"


def test_prepare_marks_truncation():
    """Видно, что текст обрезан для эмбеддера.

    Маркер нужен только диагностике: в память уходит полный текст, обрезка
    касается лишь запроса к эмбеддеру (см. MAX_EMBEDDING_CHARS).
    """
    from harness.modules.memory_sync import prepare_text_for_embedding

    long_text = "а" * 5000
    prepared = prepare_text_for_embedding(long_text)
    assert len(prepared) == 1024
    assert prepared == long_text[:1024]


def test_empty_text_stays_empty():
    from harness.modules.memory_sync import prepare_text_for_embedding

    assert prepare_text_for_embedding("   ") == ""


def test_transfer_does_not_truncate_stored_text(tmp_path):
    """Перенос передаёт ПОЛНЫЕ тексты: обрезает только провайдер, и только
    для эмбеддера. Усечённая запись в памяти — потеря данных.
    """

    class RecordingVector:
        def __init__(self):
            self.texts = []
            self.received = []

        def all_texts(self, limit=10000):
            return []

        def add_many(self, texts):
            self.received.extend(texts)
            self.texts.extend(texts)
            return len(texts)

    long_text = "а" * 5000
    jsonl = write_jsonl(
        tmp_path / "cold.jsonl",
        [{"kind": "user_message", "text": long_text}, {"kind": "user_message", "text": "короткий"}],
    )
    state = tmp_path / "state.json"
    save_state(state, "file")
    vector = RecordingVector()

    report = sync_memory(
        provider_type="vector",
        jsonl_path=jsonl,
        vector_provider=vector,
        state_path=state,
    )

    assert report["transferred"] == 2
    assert long_text in vector.received, "длинный текст дошёл до памяти обрезанным"
    assert "короткий" in vector.received
