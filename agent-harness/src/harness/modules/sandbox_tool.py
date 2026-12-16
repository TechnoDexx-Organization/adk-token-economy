"""Tool для агента: выполнение shell-команд в zero-trust песочнице.

Обёртка PodmanSandbox под Google ADK.
Дизайн-решения:
- Модель видит только параметр command; write_access и timeout — конфигурация
  фабрики, а не аргументы вызова (иначе модель сама открывала бы дверь записи).
- Длинный stdout/stderr обрезается до начала+конца: контекст модели конечен.
- Возврат — словарь со status по конвенции ADK.
"""

import os

from .sandbox import PodmanSandbox

MAX_OUTPUT_CHARS = 4000  # порог обрезки
HEAD_CHARS = 3000  # сколько символов начала оставить
TAIL_CHARS = 800  # сколько символов конца оставить


def _should_warmup() -> bool:
    """Прогрев образа при старте агента можно отключить.

    В окружениях, где Podman недоступен или read-only (CI, контейнер,
    песочница), `podman build` при импорте роняет агента ещё до диалога.
    `HARNESS_SANDBOX_NO_WARMUP=1` пропускает прогрев — образ соберётся
    лениво при первом вызове инструмента (и ошибка вернётся как `error`,
    а не упадёт при импорте).
    """
    return os.getenv("HARNESS_SANDBOX_NO_WARMUP", "").lower() not in ("1", "true", "yes", "on")


def _truncate(text: str) -> str:
    """Обрезает длинный вывод, сохраняя начало и конец."""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return (
        f"{text[:HEAD_CHARS]}\n\n"
        f"... [обрезано: показано начало и конец; всего {len(text)} символов] ...\n\n"
        f"{text[-TAIL_CHARS:]}"
    )


def make_sandbox_tool(
    base_dir: str,
    write_access: bool = False,
    timeout: int = 30,
):
    """Создаёт ADK tool из песочницы.

    base_dir: рабочая папка, которую агент увидит как /workspace.
    write_access: может ли агент ПИСАТЬ в /workspace. False — только чтение.
    timeout: лимит одной команды в секундах.
    """
    sandbox = PodmanSandbox(base_dir)
    if _should_warmup():
        sandbox.warmup()  # прогрев при старте агента: 3,5 с не попадут в диалог
    else:
        # ленивая сборка при первом вызове; сбой вернётся как error, а не упадёт при импорте
        sandbox.warmup = lambda: None

    mode = "чтение и запись" if write_access else "только чтение"

    def run_shell_command(command: str) -> dict:
        """Выполняет shell-команду в изолированной Linux-песочнице.

        Рабочая папка проекта смонтирована как /workspace. Внутри песочницы
        нет доступа к сети, к корневой файловой системе хоста и к чему-либо
        за пределами /workspace. Команда выполняется как `sh -c '<command>'`
        от обычного пользователя.

        Используйте для: проверки кода (python, pytest), просмотра файлов
        (ls, cat, head, grep), обработки текста в /workspace.

        Args:
            command: Shell-команда для выполнения в песочнице.

        Returns:
            dict: статус выполнения и его результаты:
                status: "success", если команда отработала (exit_code == 0),
                    иначе "error";
                exit_code: код возврата команды;
                stdout: стандартный вывод (длинный вывод обрезан);
                stderr: поток ошибок (длинный вывод обрезан);
                error: описание сбоя песочницы, если команда не смогла запуститься.
        """
        res = sandbox.run(command, timeout=timeout, write_access=write_access)

        if res["error"] is not None:
            return {
                "status": "error",
                "exit_code": res["exit_code"],
                "stdout": "",
                "stderr": "",
                "error": res["error"],
            }

        return {
            "status": "success" if res["exit_code"] == 0 else "error",
            "exit_code": res["exit_code"],
            "stdout": _truncate(res["stdout"]),
            "stderr": _truncate(res["stderr"]),
            "error": None,
        }

    # Докстринг нельзя делать f-string'ом (Python не считает его докстрингом),
    # поэтому динамическую часть (режим доступа, таймаут) добавляем присваиванием:
    run_shell_command.__doc__ = f"""Выполняет shell-команду в изолированной Linux-песочнице.

        Рабочая папка проекта смонтирована как /workspace, режим доступа: {mode}.
        Внутри песочницы нет доступа к сети, к корневой файловой системе хоста
        и к чему-либо за пределами /workspace. Команда выполняется как
        `sh -c '<command>'` от обычного пользователя. Лимит времени — {timeout} с.

        Используйте для: проверки кода (python, pytest), просмотра файлов
        (ls, cat, head, grep), обработки текста в /workspace.

        Args:
            command: Shell-команда для выполнения в песочнице.

        Returns:
            dict: статус выполнения и его результаты:
                status: "success", если команда отработала (exit_code == 0),
                    иначе "error";
                exit_code: код возврата команды;
                stdout: стандартный вывод (длинный вывод обрезан);
                stderr: поток ошибок (длинный вывод обрезан);
                error: описание сбоя песочницы, если команда не смогла запуститься.
        """

    return run_shell_command


if __name__ == "__main__":
    # Прямой вызов tool без агента: проверяем контракт ответа
    from pathlib import Path

    test_dir = Path(__file__).parent / "sandbox_test_dir"
    test_dir.mkdir(exist_ok=True)

    tool = make_sandbox_tool(str(test_dir))

    print("=== Докстринг, который увидит модель ===")
    print(tool.__doc__)

    print("\n=== Вызов 1: обычная команда ===")
    result = tool("echo hello && ls /workspace")
    for key, value in result.items():
        print(f"{key}: {value!r}")

    print("\n=== Вызов 2: падающая команда ===")
    result = tool("exit 42")
    for key, value in result.items():
        print(f"{key}: {value!r}")
