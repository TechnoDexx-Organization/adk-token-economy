import subprocess
import threading
import uuid
from pathlib import Path


class PodmanSandbox:
    """Изолированная среда для выполнения shell-команд через Podman."""

    IMAGE_NAME = "local-harness-sandbox"
    CONTAINERFILE_NAME = "Containerfile"
    MAX_STREAM_BYTES = 1_000_000  # потолок на каждый поток (stdout/stderr)

    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.containerfile_path = Path(__file__).parent / self.CONTAINERFILE_NAME

    def _ensure_image(self):
        """Проверяет наличие образа и собирает его, если его нет."""
        check_cmd = ["podman", "image", "exists", self.IMAGE_NAME]
        if subprocess.run(check_cmd, check=False, capture_output=True).returncode == 0:
            return

        print(f"⏳ Сборка образа {self.IMAGE_NAME}...")
        if not self.containerfile_path.exists():
            raise FileNotFoundError(f"Не найден {self.containerfile_path}")

        build_cmd = [
            "podman",
            "build",
            "-t",
            self.IMAGE_NAME,
            "-f",
            str(self.containerfile_path),
            str(self.containerfile_path.parent),
        ]
        result = subprocess.run(build_cmd, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Ошибка сборки образа:\n{result.stderr}")
        print("✅ Образ собран.")

    def warmup(self):
        """Публичная обёртка: собрать образ заранее, вне диалога с моделью."""
        self._ensure_image()

    @staticmethod
    def _read_limited(pipe, limit: int, sink: list):
        """Читает из pipe до limit байт, остаток вычитывает в никуда.

        Важно: после достижения лимита чтение НЕ прекращается — иначе podman
        блокируется на записи в переполненную трубу, и контейнер висит до
        таймаута. Поэтому остаток вычитываем, но не сохраняем.
        """
        chunks = []
        total = 0
        truncated = False
        try:
            while True:
                chunk = pipe.read(65536)
                if not chunk:
                    break
                if truncated:
                    continue  # вычитываем, но не сохраняем
                if total + len(chunk) > limit:
                    chunks.append(chunk[: limit - total])
                    total = limit
                    truncated = True
                else:
                    chunks.append(chunk)
                    total += len(chunk)
        finally:
            sink.append(b"".join(chunks))

    def run(self, command: str, timeout: int = 15, write_access: bool = False) -> dict:
        """
        Запускает команду в изолированном контейнере.
        Возвращает dict с результатом (stdout, stderr, exit_code, error, timed_out, truncated).

        write_access: по умолчанию False — /workspace монтируется read-only.
        Запись включается явно для задач, которым она действительно нужна.
        """
        try:
            self._ensure_image()
        except Exception as e:  # noqa: BLE001
            return {
                "stdout": "",
                "stderr": "",
                "exit_code": -1,
                "error": f"Не удалось подготовить образ песочницы: {e}",
                "timed_out": False,
                "truncated": False,
            }

        workspace_mode = "rw" if write_access else "ro"
        container_name = f"sandbox-{uuid.uuid4().hex[:12]}"

        podman_cmd = [
            "podman",
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--userns=keep-id",
            "--memory",
            "256m",
            "--memory-swap",
            "256m",
            "--pids-limit",
            "64",
            "--cpus",
            "0.5",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--tmpfs",
            "/dev/shm:rw,noexec,nosuid,size=16m",
            "-v",
            f"{self.base_dir}:/workspace:{workspace_mode},Z",
            "-w",
            "/workspace",
            "--timeout",
            str(timeout),
            self.IMAGE_NAME,
            "sh",
            "-c",
            command,
        ]

        proc = None
        timed_out = False
        truncated = False
        try:
            proc = subprocess.Popen(
                podman_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            out_sink: list = []
            err_sink: list = []
            t_out = threading.Thread(
                target=self._read_limited,
                args=(proc.stdout, self.MAX_STREAM_BYTES, out_sink),
                daemon=True,
            )
            t_err = threading.Thread(
                target=self._read_limited,
                args=(proc.stderr, self.MAX_STREAM_BYTES, err_sink),
                daemon=True,
            )
            t_out.start()
            t_err.start()

            try:
                proc.wait(timeout=timeout + 5)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                proc.wait()

            t_out.join(timeout=2)
            t_err.join(timeout=2)

            stdout_bytes = out_sink[0] if out_sink else b""
            stderr_bytes = err_sink[0] if err_sink else b""
            truncated = len(stdout_bytes) >= self.MAX_STREAM_BYTES or len(stderr_bytes) >= self.MAX_STREAM_BYTES

            stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
            stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

            if timed_out:
                subprocess.run(
                    ["podman", "rm", "-f", container_name],
                    check=False,
                    capture_output=True,
                )
                return {
                    "stdout": stdout,
                    "stderr": stderr,
                    "exit_code": -1,
                    "error": f"Команда превысила таймаут ({timeout} сек).",
                    "timed_out": True,
                    "truncated": truncated,
                }

            return {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": proc.returncode,
                "error": None,
                "timed_out": False,
                "truncated": truncated,
            }
        except Exception as e:  # noqa: BLE001
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            subprocess.run(
                ["podman", "rm", "-f", container_name],
                check=False,
                capture_output=True,
            )
            return {
                "stdout": "",
                "stderr": "",
                "exit_code": -1,
                "error": f"Ошибка запуска контейнера: {e}",
                "timed_out": False,
                "truncated": False,
            }


if __name__ == "__main__":
    test_dir = Path(__file__).parent / "sandbox_test_dir"
    test_dir.mkdir(exist_ok=True)

    print(f"📂 Тестовая папка: {test_dir}")
    sandbox = PodmanSandbox(str(test_dir))

    print("\n=== ТЕСТ 1: Безопасная команда ===")
    res = sandbox.run("echo 'Hello from Sandbox' && ls -la")
    print(f"Exit code: {res['exit_code']}")
    print(f"Stdout: {res['stdout']}")
    if res["error"]:
        print(f"Error: {res['error']}")

    print("\n=== ТЕСТ 2: Запись в /workspace (должна упасть: ro по умолчанию) ===")
    res = sandbox.run("touch created_inside.txt && ls -la")
    print(f"Exit code: {res['exit_code']} (ожидаем ошибку)")
    print(f"Stderr: {res['stderr'][:200]}")

    print("\n=== ТЕСТ 2b: Запись с явно включённым write_access ===")
    res = sandbox.run("touch created_inside.txt && ls -la", write_access=True)
    print(f"Exit code: {res['exit_code']}")
    print(f"Stdout: {res['stdout']}")

    print("\n=== ТЕСТ 3: Попытка записи в / (должна упасть) ===")
    res = sandbox.run("touch /forbidden.txt")
    print(f"Exit code: {res['exit_code']} (ожидаем ошибку)")
    print(f"Stderr: {res['stderr']}")

    print("\n=== ТЕСТ 4: Проверка отсутствия сети ===")
    res = sandbox.run("ping -c 1 8.8.8.8 || echo 'Сети нет (это хорошо)'")
    print(f"Stdout: {res['stdout']}")
