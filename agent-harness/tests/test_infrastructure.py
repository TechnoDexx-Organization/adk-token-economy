"""Тесты InfrastructureTools: Podman и podman-compose замоканы."""

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from harness.modules.infrastructure import InfrastructureTools


@pytest.fixture
def tools(tmp_path):
    return InfrastructureTools(str(tmp_path))


def test_manage_compose_without_compose_file(tools):
    assert tools.manage_compose("up") == "Ошибка: compose-файл не найден."


def test_manage_compose_calls_podman_compose(tools, tmp_path):
    compose = tmp_path / "podman-compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")

    completed = MagicMock()
    completed.stdout = "ok\n"

    with patch("harness.modules.infrastructure.subprocess.run", return_value=completed) as run:
        result = tools.manage_compose("up")

    assert result.startswith("Успех: up.")
    args, kwargs = run.call_args
    assert args[0] == ["podman-compose", "-f", str(compose), "up", "-d"]
    assert kwargs["cwd"] == compose.parent
    assert kwargs["check"] is True


def test_manage_compose_unknown_action(tools, tmp_path):
    (tmp_path / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    assert tools.manage_compose("explode").startswith("Ошибка: неизвестное действие")


def test_manage_compose_reports_called_process_error(tools, tmp_path):
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")

    error = subprocess.CalledProcessError(1, "podman-compose", stderr="boom")
    with patch("harness.modules.infrastructure.subprocess.run", side_effect=error):
        result = tools.manage_compose("down")

    assert "boom" in result


def test_manage_compose_without_podman_compose(tools, tmp_path):
    (tmp_path / "compose.yaml").write_text("services: {}\n", encoding="utf-8")

    with patch(
        "harness.modules.infrastructure.subprocess.run",
        side_effect=FileNotFoundError,
    ):
        result = tools.manage_compose("restart")

    assert result == "Ошибка: podman-compose не установлен."


def _fake_container(attrs):
    container = MagicMock()
    container.attrs = attrs
    return container


def test_list_containers_parses_ports(tools):
    container = _fake_container(
        {
            "Names": ["/test"],
            "State": {"Status": "running"},
            "Ports": [{"host_port": 8080, "container_port": 80}],
        }
    )
    client = MagicMock()
    client.containers.list.return_value = [container]
    client.__enter__.return_value = client
    client.__exit__.return_value = False

    with patch("harness.modules.infrastructure.podman.PodmanClient", return_value=client):
        result = tools.list_containers()

    assert result == "[running] test (Порты: 8080->80)"


def test_list_containers_without_ports(tools):
    container = _fake_container({"Names": ["/qdrant"], "State": {"Status": "exited"}, "Ports": []})
    client = MagicMock()
    client.containers.list.return_value = [container]
    client.__enter__.return_value = client
    client.__exit__.return_value = False

    with patch("harness.modules.infrastructure.podman.PodmanClient", return_value=client):
        result = tools.list_containers()

    assert result == "[exited] qdrant (Порты: —)"


def test_list_containers_empty(tools):
    client = MagicMock()
    client.containers.list.return_value = []
    client.__enter__.return_value = client
    client.__exit__.return_value = False

    with patch("harness.modules.infrastructure.podman.PodmanClient", return_value=client):
        assert tools.list_containers() == "Контейнеров не найдено."


def test_list_containers_handles_podman_error(tools):
    with patch(
        "harness.modules.infrastructure.podman.PodmanClient",
        side_effect=RuntimeError("socket down"),
    ):
        result = tools.list_containers()

    assert result.startswith("Ошибка Podman: socket down")
