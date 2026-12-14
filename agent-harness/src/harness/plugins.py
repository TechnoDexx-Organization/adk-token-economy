"""Загрузчик плагинов через Entry Points.

Ядро не знает о конкретных реализациях памяти и защиты: пакеты-плагины
регистрируют себя в группах `harness.memory_providers` и `harness.guards`,
а агент достаёт их по имени.

Сбой одного плагина не должен мешать остальным и не должен оставаться
незамеченным: раньше `try/except` стоял снаружи цикла, поэтому первый же
упавший плагин обрывал загрузку всех последующих, а вызывающий получал
неполный словарь без единого признака проблемы.
"""

import importlib.metadata
import logging

logger = logging.getLogger(__name__)


class PluginLoadError(RuntimeError):
    """Не все плагины группы загрузились (используется в строгом режиме)."""


def load_plugins_report(group: str) -> tuple[dict, dict[str, str]]:
    """Загружает плагины группы, изолируя сбои.

    Returns:
        (plugins, errors): словарь `{имя: объект}` и словарь
        `{имя: описание ошибки}` для тех, что загрузить не удалось.

        Ошибка перечисления Entry Points самой группы попадает в `errors`
        под ключом `"<group>"`: без этого потеря всех плагинов выглядела бы
        как «плагинов нет».
    """
    plugins: dict = {}
    errors: dict[str, str] = {}

    try:
        entry_points = list(importlib.metadata.entry_points(group=group))
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        logger.error("⚠️ Не удалось перечислить плагины группы %s: %s", group, message)
        return plugins, {group: message}

    for entry_point in entry_points:
        try:
            plugins[entry_point.name] = entry_point.load()
        except Exception as e:  # noqa: BLE001
            # Сбой локализован здесь: остальные плагины продолжают грузиться.
            message = f"{type(e).__name__}: {e}"
            errors[entry_point.name] = message
            logger.error(
                "⚠️ Плагин %s (%s) не загрузился: %s",
                entry_point.name,
                group,
                message,
            )
            continue
        logger.info("✅ Загружен плагин: %s", entry_point.name)

    return plugins, errors


def load_plugins(group: str, *, strict: bool = False) -> dict:
    """Возвращает {имя плагина: объект} для указанной группы Entry Points.

    Args:
        group: имя группы Entry Points.
        strict: при True неполная загрузка поднимает `PluginLoadError`.
            Нужно там, где молчаливая потеря плагина недопустима — например,
            когда отсутствие плагина защиты означает работу без защиты.
    """
    plugins, errors = load_plugins_report(group)

    if errors:
        summary = "; ".join(f"{name}: {reason}" for name, reason in errors.items())
        if strict:
            raise PluginLoadError(f"Не все плагины группы {group} загрузились — {summary}")
        logger.warning(
            "Плагины группы %s загружены не полностью (%d из %d): %s",
            group,
            len(plugins),
            len(plugins) + len(errors),
            summary,
        )

    return plugins
