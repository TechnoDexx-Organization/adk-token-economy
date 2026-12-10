import logging
import shlex
import subprocess
from pathlib import Path
from typing import Literal

import podman

logger = logging.getLogger(__name__)

COMPOSE_NAMES = (
    "podman-compose.yml",
    "podman-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "docker-compose.yml",
    "docker-compose.yaml",
)


class InfrastructureTools:
    def __init__(
        self,
        project_root: str,
        podman_socket: str = "unix:///run/user/1000/podman/podman.sock",
    ):
        self.project_root = Path(project_root).resolve()
        self.podman_socket = podman_socket

    def _find_compose_file(self) -> Path | None:
        # Сначала смотрим в infrastructure/ — там лежит основной стек,
        # и только потом обходим весь проект.
        search_roots = [self.project_root / "infrastructure", self.project_root]
        for root in search_roots:
            if not root.is_dir():
                continue
            for name in COMPOSE_NAMES:
                candidate = root / name
                if candidate.is_file():
                    return candidate

        for name in COMPOSE_NAMES:
            matches = list(self.project_root.rglob(name))
            if matches:
                matches.sort(key=lambda p: len(p.parts))
                return matches[0]
        return None

    def list_containers(self) -> str:
        """Возвращает текстовый список всех контейнеров Podman (имя, статус, порты)."""
        try:
            with podman.PodmanClient(base_url=self.podman_socket) as client:
                containers = client.containers.list(all=True)
                if not containers:
                    return "Контейнеров не найдено."

                lines = []
                for c in containers:
                    # Свойство Container.status в SDK читает attrs["State"]["Status"],
                    # а Podman отдаёт State строкой — поэтому берём attrs напрямую.
                    attrs = c.attrs or {}
                    name = c.name or "unknown"
                    state = attrs.get("State") or "unknown"
                    health = attrs.get("Status") or ""
                    status = f"{state} ({health})" if health else state

                    ports = "—"
                    ports_raw = attrs.get("Ports") or []
                    rendered = [
                        f"{p.get('host_port')}->{p.get('container_port')}" for p in ports_raw if isinstance(p, dict)
                    ]
                    if rendered:
                        ports = ", ".join(rendered)

                    lines.append(f"[{status}] {name} (Порты: {ports})")
                return "\n".join(lines)
        except Exception as e:
            logger.error(f"Ошибка при получении списка контейнеров: {e}")
            return f"Ошибка Podman: {e}. (Проверьте, запущен ли podman.socket)"

    def manage_compose(self, action: Literal["up", "down", "restart"]) -> str:
        """Управляет стеком контейнеров через podman-compose."""
        compose_file = self._find_compose_file()
        if not compose_file:
            return "Ошибка: compose-файл не найден."

        cmd_map = {"up": "up -d", "down": "down", "restart": "restart"}
        cmd = cmd_map.get(action)
        if not cmd:
            return f"Ошибка: неизвестное действие '{action}'."

        try:
            result = subprocess.run(
                ["podman-compose", "-f", str(compose_file)] + shlex.split(cmd),
                cwd=compose_file.parent,
                capture_output=True,
                text=True,
                check=True,
            )
            return f"Успех: {action}. Вывод:\n{result.stdout}"
        except subprocess.CalledProcessError as e:
            logger.error(f"Ошибка compose {action}: {e.stderr}")
            return f"Ошибка выполнения {action}:\n{e.stderr}"
        except FileNotFoundError:
            return "Ошибка: podman-compose не установлен."
