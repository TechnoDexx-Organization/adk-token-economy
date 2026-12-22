venv для проектов agent_harness и my_harness_test_agent - /home/itshark/Programming/Python/AI Agents/.venv

Секреты провайдеров хранятся в keyring: `python -m keyring set agent-harness provider.yandex.api_key`.
Fallback: переменные окружения (`YANDEX_API_KEY`, `SELECTEL_API_KEY`, `NODUL_ROUTER_API_KEY`) или
`~/.config/agent-harness/secrets.json` (права 600). Профили настроек — в `my_harness_test_agent/configs/`
(`settings.json`, `providers/`, `projects/`), путь переопределяется через `HARNESS_CONFIG_DIR`.
