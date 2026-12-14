"""Загрузка плагинов: изоляция сбоев и явный отчёт об ошибках.

Регрессия (найдена 14.12.2026): `try/except` в `load_plugins` стоял СНАРУЖИ
цикла по Entry Points. Первый же плагин, упавший на `entry_point.load()`,
обрывал весь цикл — терялись не только он, но и все последующие. Хуже того,
сбой не был виден вызывающему: функция возвращала неполный словарь как ни в чём
не бывало, а агент продолжал работать БЕЗ защиты от инъекций и БЕЗ RAG,
печатая одну строчку в лог.

Здесь фиксируется контракт:
  * сбойный плагин не мешает загрузиться остальным;
  * список сбоев доступен вызывающему через `load_plugins_report`;
  * `strict=True` превращает неполную загрузку в исключение.
"""

from unittest.mock import MagicMock, patch

import pytest

from harness.plugins import PluginLoadError, load_plugins, load_plugins_report

GROUP = "harness.guards"


def make_entry_point(name, *, fails=False, error=None):
    """Поддельная Entry Point: успешная или падающая на load()."""
    entry_point = MagicMock()
    entry_point.name = name
    if fails:
        entry_point.load.side_effect = error or RuntimeError(f"{name} сломан")
    else:
        entry_point.load.return_value = f"<{name}>"
    return entry_point


def with_entry_points(points):
    """Патч importlib.metadata.entry_points на возврат заданного списка."""
    return patch("harness.plugins.importlib.metadata.entry_points", return_value=points)


def test_all_plugins_load_when_healthy():
    points = [make_entry_point("a"), make_entry_point("b")]
    with with_entry_points(points):
        plugins, errors = load_plugins_report(GROUP)

    assert plugins == {"a": "<a>", "b": "<b>"}
    assert errors == {}


def test_broken_plugin_does_not_stop_the_rest():
    """Главная регрессия: сбой в середине не должен терять последующие."""
    points = [
        make_entry_point("first"),
        make_entry_point("broken", fails=True),
        make_entry_point("last"),
    ]
    with with_entry_points(points):
        plugins, errors = load_plugins_report(GROUP)

    assert set(plugins) == {"first", "last"}, "сбойный плагин оборвал загрузку остальных"
    assert "broken" in errors


def test_error_message_is_preserved():
    """Отчёт должен объяснять причину, а не просто «не загрузился»."""
    points = [make_entry_point("broken", fails=True, error=ImportError("нет qdrant-client"))]
    with with_entry_points(points):
        _, errors = load_plugins_report(GROUP)

    assert "ImportError" in errors["broken"]
    assert "нет qdrant-client" in errors["broken"]


def test_missing_dependency_reports_every_plugin_as_failed():
    """Если сам перечень Entry Points недоступен — это тоже видно."""
    with patch(
        "harness.plugins.importlib.metadata.entry_points",
        side_effect=RuntimeError("сломанные метаданные"),
    ):
        plugins, errors = load_plugins_report(GROUP)

    assert plugins == {}
    assert errors, "сбой перечисления Entry Points остался незамеченным"


def test_empty_group_is_not_an_error():
    """Плагинов нет — это не ошибка, а пустой результат."""
    with with_entry_points([]):
        plugins, errors = load_plugins_report(GROUP)

    assert plugins == {}
    assert errors == {}


def test_load_plugins_keeps_backward_compatible_signature():
    """Старый вызов load_plugins(group) -> dict продолжает работать."""
    points = [make_entry_point("first"), make_entry_point("broken", fails=True)]
    with with_entry_points(points):
        plugins = load_plugins(GROUP)

    assert set(plugins) == {"first"}


def test_strict_mode_raises_on_failure():
    """strict=True нужен там, где неполная загрузка недопустима."""
    points = [make_entry_point("ok"), make_entry_point("broken", fails=True)]
    with with_entry_points(points):
        with pytest.raises(PluginLoadError) as exc_info:
            load_plugins(GROUP, strict=True)

    assert "broken" in str(exc_info.value)


def test_strict_mode_is_silent_when_everything_loads():
    points = [make_entry_point("ok")]
    with with_entry_points(points):
        assert load_plugins(GROUP, strict=True) == {"ok": "<ok>"}
