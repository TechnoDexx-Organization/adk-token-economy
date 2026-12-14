"""Упаковка данных: Containerfile песочницы должен ехать в дистрибутив.

Регрессия (найдена 14.12.2026): setuptools кладёт в пакет только `.py`, поэтому
без `[tool.setuptools.package-data]` файл `modules/Containerfile` оставался на
диске разработчика и не попадал ни в wheel, ни в sdist. Локально это не
проявлялось — образ `local-harness-sandbox` уже собран, и `_ensure_image()`
выходил на первой проверке. На чистой машине песочница падала с
`FileNotFoundError` ещё до первой команды.

Проверка дешёвая (без сборки wheel): сверяем объявление в `pyproject.toml` с
файлом, который реально ждёт `PodmanSandbox`.
"""

from pathlib import Path

import tomllib

from harness.modules.sandbox import PodmanSandbox

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _package_data() -> dict:
    with PYPROJECT.open("rb") as f:
        config = tomllib.load(f)
    return config["tool"]["setuptools"]["package-data"]


def test_containerfile_declared_as_package_data():
    """Файл должен быть объявлен, иначе он не попадёт в wheel/sdist."""
    assert "modules/Containerfile" in _package_data()["harness"]


def test_declared_path_matches_what_sandbox_expects(tmp_path):
    """Объявленный путь и путь, который ищет песочница, — один и тот же файл."""
    expected = PodmanSandbox(str(tmp_path)).containerfile_path
    package_root = PYPROJECT.parent / "src" / "harness"
    assert expected == package_root / "modules" / "Containerfile"


def test_containerfile_is_present_next_to_module(tmp_path):
    """Наличие файла там, где его ищет песочница (защита от переезда модуля)."""
    assert PodmanSandbox(str(tmp_path)).containerfile_path.is_file()
