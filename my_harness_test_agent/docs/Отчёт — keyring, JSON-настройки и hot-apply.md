# Отчёт: keyring + JSON-настройки + hot-apply

## Что сделано

**Секреты через keyring** (`agent-harness/src/harness/modules/secrets.py`).
Добавлена зависимость `keyring>=25.7.0`. `get_secret(name, env_var)` идёт по цепочке:
`keyring.get_password("agent-harness", name)` → переменная окружения → файл
`~/.config/agent-harness/secrets.json` (права 600). Если keyring недоступен или
заблокирован (D-Bus, нет бэкенда), harness не падает: пишет предупреждение один раз
и уходит в fallback. Значения секретов не попадают в логи и текст ошибок.

**Профили настроек в JSON** (`agent-harness/src/harness/modules/settings.py`).
Вместо плоского `.env` настройки лежат в `my_harness_test_agent/configs/`:
`settings.json` (провайдер, модель, проект, temperature), `providers/*.json`
(yandex, selectel, nodul) и `projects/*.json`. Путь переопределяется через
`HARNESS_CONFIG_DIR`. Запись атомарная (временный файл + `os.replace`), поэтому
обрыв не оставляет битый JSON. Валидация проверяет провайдера, непустую модель,
существование проекта и диапазон temperature. Старый `.env` мигрируется автоматически.

**Hot-apply без перезапуска** (`my_harness_test_agent/api.py`).
Добавлены `GET /settings` (секреты замаскированы), `GET /providers`,
`POST /settings/apply` и `POST /select-model`. `POST /settings/apply` принимает
частичные изменения, пересобирает `root_agent` и `Runner`, но сохраняет
`session_service` — открытые сессии не теряются. Невалидный провайдер возвращает 400
и не меняет настройки. `select-model` идемпотентен по `Idempotency-Key`.

**Фабрика LLM** (`llm_factory.py`, `agent.py`).
`build_llm_model(settings=None)` собирает модель из профиля настроек, а не только из env;
`build_root_agent(settings)` пересобирается при apply.

**Тесты и документация.**
Новые наборы: `test_secrets.py`, `test_settings.py`, `test_factory.py`,
`test_api_settings.py`; keyring замокан, реальный D-Bus не нужен. Обновлены
`.env.example`, `README.md` обоих пакетов и `AGENTS.md` (команда
`python -m keyring set agent-harness provider.yandex.api_key`, fallback, расположение
`configs/`). В `.gitignore` добавлены `secrets.json`, `*.json.lock`, `*.json.tmp`.

## Проверка

- `uv run pytest .` — **331 passed** (было 173).
- `uv run ruff check` по изменённым файлам — чисто.

## Что осталось

- Ручная проверка в `adk web`: ввод ключа через keyring и переключение провайдера
  через `/settings/apply` на живом сервере не выполнялись.
- Изменения не закоммичены (коммит — по отдельной просьбе).
