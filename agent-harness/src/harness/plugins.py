"""Загрузчик плагинов через Entry Points.

Ядро не знает о конкретных реализациях памяти и защиты: пакеты-плагины
регистрируют себя в группах `harness.memory_providers` и `harness.guards`,
а агент достаёт их по имени.
"""

import importlib.metadata
import logging

logger = logging.getLogger(__name__)


def load_plugins(group: str) -> dict:
    """Возвращает {имя плагина: объект} для указанной группы Entry Points."""
    plugins = {}
    try:
        for entry_point in importlib.metadata.entry_points(group=group):
            plugins[entry_point.name] = entry_point.load()
            logger.info("✅ Загружен плагин: %s", entry_point.name)
    except Exception as e:  # noqa: BLE001
        logger.error("⚠️ Ошибка загрузки плагинов %s: %s", group, e)
    return plugins
