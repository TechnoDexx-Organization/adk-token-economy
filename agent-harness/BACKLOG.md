# План дальнейшей разработки `agent-harness`

## ✅ Что уже сделано (Архитектурный фундамент)

### Базовые модули и безопасность

- [X] SlidingWindow (экономия токенов, cap на сообщение)
- [X] TextSparsifier (сушка текста)
- [X] EmotionAnalyzer (анализ тональности)
- [X] ColdStorage (ледник и аудит)
- [X] SecretEditor (DLP, защита от утечек)
- [X] HITL (Human-in-the-Loop с проверкой args_hash)
- [X] Skills (динамические навыки)
- [X] FileTools (чтение/запись файлов)
- [X] Retry Logic (защита от сбоев API)
- [X] Prompt Management (инструкции в .md файлах)
- [X] MemoryProvider (RAG-заглушка через файл)
- [X] FactMemoryProvider (`facts.jsonl` + инструмент `remember_fact`)
- [X] Feature Flags (управление модулями через `.env`)
- [X] LLM Factory (`llm_factory.py`) — Yandex, Selectel, Selectel Router

### 🛡️ Закрытые критические уязвимости (Аудит P0)

- [X] **P0-1 (Экономия токенов):** Окно теперь применяется и на шагах с инструментами (контекст не раздувается).
- [X] **P0-2 (Дублирование):** Защита от дублирования текста при многокомпонентных событиях.
- [X] **P0-3 (Обратимость):** Переход на `difflib` opcodes. Точное восстановление текста после `replace` и `cap`.
- [X] **P0-4 (Мультитенантность):** Изоляция кэшей по `session_id` + LRU-вытеснение (защита от утечек между пользователями и Memory Leak).
- [X] **P0-5 (Defense in Depth):** Защита `run_shell_command` внутри `FileTools` (прямой обход Guard заблокирован).
- [X] **P0-6 (Умный Guard):** Внедрен `GuardDecision` Enum, гибридная логика `DENY -> ALLOW -> HITL` (команды больше не блокируются тупо по черному списку).
- [X] **P0-7 (Иммутабельность):** Ответы инструментов копируются, а не мутируют историю сессии.
- [X] **P0-8 (Аудит DLP):** `SecretEditor` логирует вырезанные секреты (по `sha256`) в `ColdStorage`.

---

## 🚀 Следующие шаги (Backlog)

### 1. Архитектурный долг и чистота (Из аудита P1/P2)

*Эти пункты важны для стабильности и переносимости библиотеки.*

- [X] **Ленивые импорты (P1-9):** `harness/__init__.py` переведен на PEP 562 (`__getattr__`). `import harness` больше не тянет `google-adk`/`litellm`/`transformers` — они грузятся при первом обращении к символу. Проверено: после `import harness` и доступа к `SlidingWindow` ни одной тяжёлой зависимости в `sys.modules`.
- [X] **Починить дефолты окна (P1-13):** В `SlidingWindow.select()` `if/elif` заменен на цепочку (`max_messages` → `max_turns` → `max_tokens`), неявный `max_turns=10` убран (без лимитов история сохраняется целиком). Добавлены 2 TDD-теста.
- [X] **Логирование вместо `print` (P2-20):** Все 13 `print` заменены на `logging` (`adk.py`, `analyzer.py`, `storage.py`), в `harness/__init__.py` добавлен `NullHandler`. Полный дамп ответа модели переведен в `DEBUG`. В `pyproject.toml` добавлен `[tool.mypy]` (постепенная типизация).
- [X] **Pythonpath в pyproject (P2-19):** `pythonpath = ["src"]` в `agent-harness/pyproject.toml` и `pythonpath = agent-harness/src` в корневом `pytest.ini`. Тесты идут на чистом клоне без `pip install -e .` — проверено с обеих сторон.
- [X] **Разделить `ADKAgentCallbacks` (P1-14):** 441 строка и 6 ответственностей. Вынести шаги в отдельные классы пайплайна (LedgerStep, SparsifyStep, WindowStep и т.д.). **РЕШЕНО (02.12): Решено приятным коллективом единомышленников.**

### 2. Надежность и Мониторинг (Надежность)

- [~] **Отказоустойчивость API (Production Hardening):** «Грубая ошибка» не должна выйти к клиенту — она должна умирать на границе. Зафиксировано из «Соображения по ошибкам...» (корневой `Соображения по ошибкам если не увлекаться их отловом, а выпустить продукт в production.md`). Внутренняя устойчивость уже есть (graceful degradation памяти/плагинов, песочница с таймаутами, `HARNESS_ALLOW_DEGRADED`, oomd). Не хватает внешней — на границе API:
  - [X] **Error boundary + request_id:** единый обработчик исключений в `api.py`; необработанная ошибка → клиенту `{"error":"internal","request_id":...}`, стек с `request_id` в лог. Модуль `harness/modules/resilience.py` (`api_error_handler`/`health_route`), 13 тестов.
  - [X] **`/health`:** эндпоинт, проверяющий живость агента, доступность памяти и провайдера. *Сделано 16.12: `health_route` + `health_details`/`check_dependency` в `resilience.py`, реальные проверки памяти (vector→Qdrant, file→файл, http→GET) и LLM-провайдера (GET /models) в `api.py`, статус `ok`/`degraded`, инъекция проверок для тестов. Покрыто тестами (`test_resilience.py`, `test_api.py`).*
  - [X] **Circuit breaker + fallback:** после N ошибок подряд — «размыкать цепь» на минуту, возвращать «провайдер временно недоступен», при падении основного роутера — переключаться на резервный (их три). *Сделано 16.12: `CircuitBreaker` (CLOSED→OPEN→HALF_OPEN, потокобезопасный), `CircuitOpenError`, `with_circuit_breaker` (fallback), `CircuitBreakerLlm` (ADK-обёртка над моделью с fallback на резервную). Интегрировано в `agent.py`: `ENABLE_LLM_FALLBACK`/`LLM_CIRCUIT_*`/`LLM_FALLBACK_PROVIDER` в `.env.example`. Покрыто тестами (16 новых в `test_resilience.py`).*
  - [X] **Лимиты на клиента:** лимиты запросов/мин, токенов на клиента; 429; очередь при перегрузке. *Сделано 16.12: `RateLimiter` (скользящее окно, потокобезопасный, per-client по X-Request-ID/IP) + `RateLimitExceeded` в `resilience.py`; middleware в `api.py` — 429 с `Retry-After`, `/health` не лимитируется (мониторинг). Покрыто тестами.*
  - [X] **Идемпотентность инструментов:** повтор запроса не должен выполнять действие дважды (`manage_rag_stack`, `write_file`). *Сделано 16.12: `IdempotencyRegistry` (TTL, max_entries, потокобезопасный) + декоратор `idempotent` в `resilience.py`; применено к `POST /select-model` (по `Idempotency-Key`) и `manage_rag_stack` (по action). Покрыто тестами.*
  - [X] **Логи с корреляцией:** `request_id` протянут через все логи (LLM, инструменты, память) — поиск грубой ошибки за минуту, а не за час. *Сделано 16.12: `request_id_extra()` в `resilience.py`; `request_id` добавлен в ключевые логи `steps.py` (usage_metrics, memory_fragment_block, memory_search_error) и `adk.py` (context_metrics). Middleware уже ставил `X-Request-ID` — теперь он же попадает в JSON-логи по тем же полям.*



- [X] **Cost & Token Tracking:** Модуль подсчёта потраченных токенов и рублей. Остановка при превышении дневного лимита. **СДЕЛАНО (20.11):** новый модуль `modules/cost.py` (`CostTracker` — потокобезопасный, `threading.Lock`; `CostLimitExceeded`). Прайс из `HARNESS_MODEL_PRICING` (JSON) или параметра `pricing`, приоритет над `DEFAULT_PRICING`; fallback для неизвестных моделей (input=1.0, cached=0.5, output=1.0 ₽/1k). Формула: `(prompt-cached)*input + cached*cached_rate + output*output`. Лимит в рублях из `HARNESS_COST_LIMIT` (пусто = безлимит). Интеграция в `ADKAgentCallbacks`: имя модели сохраняется в `before_model` (`state["model_name"]`), в `after_model` вызывается `track()` + `check_limit()`; при превышении — флаг `state["cost_limit_exceeded"]=True` + ответ с `error_code="cost_limit_exceeded"` и остановка. Публичный API через `harness`: `configure_logging`, `CostTracker`, `CostLimitExceeded`. Добавлен `tests/test_cost.py` (26 тестов). `.env.example` создан; в `.env` добавлены секции Telemetry и Cost Tracking.
  - *Источник данных:* `usage_metadata` из ADK-событий (token_count_*); `accumulated_token_usage` в новом формате DeepSeek (`chat_sessions/*.json`) как альтернатива.
- [X] **Structured Logging:** Настройка JSON-логов (перекликается с P2-20). **СДЕЛАНО (20.11):** новый модуль `modules/telemetry.py` (`JsonFormatter` + `configure_logging()`). Ядро не настраивает логирование само (`NullHandler` остаётся) — `configure_logging()` вызывает приложение. Все Security-события переведены на `extra`-поля (`kind=ssrf_block/ssrf_dns_fail/ssrf_output/canary_hit/dlp_redact/guard_deny/guard_hitl/usage_metrics`, `session_id`, `event_id`, `direction`, `prompt_tokens`, `cached_tokens`), чтобы в Monium строились алерты по полям. Endpoint (`OTEL_EXPORTER_OTLP_ENDPOINT`), `service.name` (`OTEL_SERVICE_NAME`) и ресурсы (`OTEL_RESOURCE_ATTRIBUTES`) — из env. Без extra — JSON в stdout; OTel-зависимости вынесены в optional extra `observability` (Yandex Monium / Managed Service for OpenTelemetry). Добавлен `tests/test_telemetry.py` (8 тестов).
- [X] **Оптимизация `EmotionAnalyzer` (P2-21):** Модель грузится лениво при первом `analyze()`, а не в конструкторе; добавлен кэш результатов по тексту (с лимитом). *Асинхронность пропущена (20.11): ADK-колбэки синхронны, async-версия требует асинхронного пайплайна — отложено до перехода на async-агента.*
- [X] **Оптимизация `memory.py` (P2-23):** Добавлен общий кэш `_JsonlKeywordIndex` с инвалидацией по mtime для `FileMemoryProvider` и `FactMemoryProvider` (после `add_fact` индекс сбрасывается явно). Добавлен `tests/test_memory.py` (5 тестов). В перспективе — замена на `VectorMemoryProvider`.

### 3. Продвинутая архитектура (Масштабирование)

- [ ] **Multi-Agent System:** Создание агента-Оркестратора, который передаёт задачи специализированным агентам (Кодер, Аналитик и т.д.).
- [ ] **Human-in-the-Loop v2:** Добавление кнопок «Approve/Reject» в UI (вместо текстового ввода).
- [X] **Интеграция с настоящим RAG:**

  - [X] **BGE-M3 поднят в Podman** (порт 9932). Эмбеддинги работают (1024 числа).
  - [X] **`podman-compose.yml`** подготовлен для BGE-M3 + Qdrant.
  - [X] **`VectorMemoryProvider`** на базе BGE-M3 + Qdrant (гибридный поиск: Dense + BM25 + RRF + Reranker). **СДЕЛАНО (07.12):** реализован `vector_memory.py`, graceful degradation, мультитенантность (`tenant_id`). Живой прогон успешен, 8 тестов на моках. Агент интегрирован.
- [X] **Плагинная система для `MemoryProvider` (Entry Points):** Возможность подключать новые БД (Qdrant, YDB, Postgres) как внешние Python-пакеты (плагины) без изменения кода ядра `agent-harness`. Регистрация через `pyproject.toml`. **СДЕЛАНО (08.12):** `VectorMemoryProvider` вынесен в пакет `packages/harness-qdrant-memory`. Ядро использует `load_plugins("harness.memory_providers")`.
- [X] **Плагинная система для `Guard`/`PreProcessor`:** Вынести проверки безопасности (SSRF-фильтр, канареечные токены, деобфускатор) в отдельные пакеты-плагины, чтобы не раздувать ядро. **СДЕЛАНО (08.12):** `PromptChunkGuard` вынесен в пакет `packages/harness-prompt-guard`. Ядро использует `load_plugins("harness.guards")`.
- [X] **Qdrant Agent Skills:** Интеграция skill-слоя (`skills.qdrant.tech`) для принятия архитектурных решений по Qdrant.

### 4. Продукт и Дистрибуция (Выход в мир)

- [X] **Паспортизация агентов:** Упаковка агента в YAML-паспорт и ZIP-архив. **СДЕЛАНО (08.12):** написан `create_passport.py`, добавлен `.env.example`, артефакты исключены из Git.
- [ ] **Docker/Podman:** Контейнеризация проекта для On-Premise версии.
- [ ] **Кастомный UI:** Интеграция готового интерфейса от «Незримого Собеседника».
- [ ] **Конфигурируемый Workspace для песочницы:** Вынести жесткий `BASE_DIR` в переменные окружения (`.env`), чтобы при production-деплое можно было указать любой путь без изменения кода.

### 5. Гигиена проекта (Из аудита P2)

- [X] **Актуализация README (P2-15):** Описаны все модули (13 строк таблицы с `adapters/adk.py`), исправлено число тестов (40), добавлены секции про ленивые импорты, цепочку окна (без неявного `max_turns=10`), обратимость через opcodes и запуск без установки.
- [X] **Метаданные пакета (P2-16):** Добавлены `LICENSE` (MIT), `authors`, `classifiers`, `keywords`, маркер `py.typed`.
- [~] **CI/CD (P2-17):** **ОТКАЗАЛИСЬ (20.11.2026).** Файл `.github/workflows/ci.yml` был создан (коммит `6040712`, 35 строк: ruff check, ruff format --check, pytest, mypy) и в тот же день удалён осознанно (коммит `194c279`, чистое удаление без правок содержимого).
  Причина: проверка шла через `pip install -e ".[dev]"`, тогда как тесты должны проходить на чистом клоне без установки (P2-19); `mypy` стоял с `continue-on-error`, то есть не проверял ничего. Дополнительной ценности не давал, настройка — лишняя.
  Файла нет ни на диске, ни в одной ветке (проверено 14.12.2026, включая `origin`, `origin-gitverse`, `origin-sourcecraft`). Возвращаться к вопросу — только если появится внешний CI, не требующий установки пакета.
- [X] **Депрекация `token-economy-lib` (P2-24):** В README пакета добавлена шапка-заглушка со ссылкой на `agent-harness`.

### 6. Продвинутая безопасность (Security Hardening)

*Это следующий уровень защиты. Нужен, когда агент выйдет за пределы локальной машины.*

- [X] **Защита от SSRF (Server-Side Request Forgery):** Запретить `HttpMemoryProvider` обращаться к `127.0.0.1`, `localhost` и приватным подсетям. **СДЕЛАНО (20.11):** новый модуль `modules/ssrf.py` (`is_safe_url`/`find_blocked_urls`): localhost-алиасы, RFC1918/CGNAT/link-local (метаданные облака), не-HTTP схемы, IPv4-in-IPv6, DNS-rebinding, fail closed при ошибке DNS. `HttpMemoryProvider` проверяет URL в конструкторе и перед каждым `search()`, редиректы не переходятся. SSRF-контроль добавлен и в вывод `run_shell_command`.
- [X] **Песочница для инструментов (Sandboxing):** Изолировать выполнение `run_shell_command` (например, в Podman/Docker или `nsjail`), чтобы даже при обходе Guard агент не мог навредить основной системе.
- [X] **Outbound DLP:** Прогонять через `SecretEditor` не только входящие сообщения, но и исходящие данные (записываемые файлы, внешние HTTP-запросы). **СДЕЛАНО (20.11):** `FileTools.write_file` вырезает секреты до записи на диск (аудит `kind=redaction`, `role=outbound`); исходящие HTTP (`HttpMemoryProvider`) закрыты SSRF-фильтром.
- [X] **`PromptChunkGuard` (Защита от Prompt Injection):** Реализован гибридный подход. **СДЕЛАНО (07.12):** `modules/prompt_guard.py` использует Regex-паттерны для известных атак + `difflib.SequenceMatcher` для поиска утечек системного промпта (порог зависит от `threshold`). Эмбеддинги не требуются, работает мгновенно. Тесты: 10 шт. Все 144 теста passed.
- [X] **Канареечные токены (Canary Tokens):** Вставить уникальные маркеры в системный промпт. Если они появляются во входящем тексте — сигнал инъекции. **СДЕЛАНО (20.11):** новый модуль `modules/canary.py` (`CanaryGuard`, криптостойкий маркер на сессию). `ADKAgentCallbacks(canary_guard=...)`: маркер в ответе модели => `state["canary_leak"]=True` + аудит; маркер/sha256 во входящем тексте => сообщение заменяется заглушкой `[BLOCKED...]` и не уходит в модель. В ледник пишется только факт хита.
- [ ] **Пре-сканирование входа маленькой моделью:** Использовать `rubert-tiny2` (или отдельный классификатор) как дешевый локальный фильтр *до* основного LLM (поиск паттернов инъекций и обфускации).
- [ ] **Деобфускация на входе (Interleaving/Shuffle):** Если входящий текст похож на шифр с перестановкой — разделить его на каналы и проверить *оба* через `SecretEditor` и `PromptChunkGuard`.
- [ ] **Stego-транспорт (Neural Steganography):** Опциональный модуль для сокрытия передаваемых данных в шуме (с использованием диффузионных моделей). Позволяет передавать данные через враждебные сети (DPI), где трафик выглядит как случайный шум или безобидные картинки.

---

## 📝 Заметки на полях

- 14.12.2026: Аудит бэклога по фактам (сверка каждой галочки с кодом, `pytest` прогнан). Исправлено: **P2-17 (CI/CD) помечен как отказ** — файл был удалён ещё 20.11, но строка стояла `[X]`. Число тестов на 14.12 — **146** в `agent-harness` (+10 и +8 в плагинах); в бэклоге стояло 144, в README — 83.
- 04.12.2026: Sandboxing тоже закрыт. Тесты закрыты, всё хорошо. Новые условия работы с Chat DeepSeek не помешали работать.
- 02.12.2026: Закрыт P1-14, следующий Sandboxing (по приоритетности и важности)
- *20.11.2026: Закрыт блок «Продвинутая безопасность» (раздел 6): SSRF-фильтр (`modules/ssrf.py`), Outbound DLP в `FileTools.write_file`, Canary Tokens (`modules/canary.py` + интеграция в `ADKAgentCallbacks`). 75 тестов. `token-economy-lib` признана мёртвой — вся работа только в `agent-harness`. Остались в разделе 6: Sandboxing (нужен Podman/nsjail), PromptChunkGuard (частично закрыт канарейками, нужно семантическое сравнение), пре-сканирование маленькой моделью, деобфускация, Stego.*
- *20.11.2026: Закрыт блок «Structured Logging» (раздел 2): `modules/telemetry.py` + 8 тестов, все Security-события на `extra`, pyproject extra `observability`, README обновлён. 83 теста. Остался раздел 2: Cost & Token Tracking (нужны `chat_sessions/*.json`).*
- *20.11.2026: Закрыт блок «Cost & Token Tracking» (раздел 2): `modules/cost.py` (`CostTracker`+`CostLimitExceeded`) + 26 тестов, интеграция в `ADKAgentCallbacks` (`before_model`/`after_model`), env `HARNESS_COST_LIMIT`/`HARNESS_MODEL_PRICING`, публичный API через `harness`. `.env.example` создан, `.env` дополнен секциями Telemetry/Cost. 109 тестов проходят. Раздел 2 закрыт полностью.*
- *20.11.2026: Выполнен блок «Архитектурный долг + гигиена» (P1-9, P1-13, P2-15..P2-21, P2-23, P2-24). Сознательно пропущены: P1-14 (рефакторинг ADKAgentCallbacks), async в P2-21, всё из разделов 2-4 и 6 (нужны внешние ресурсы/данные). Не найдены `chat_sessions/*.json` для Cost & Token Tracking — нужны примеры файлов.*
- *Для интеграции RAG потребуется отдельный проект `memory-service`.*
- *Перед тестированием новых модулей всегда проверять флаги в `.env`.*
- *`accumulated_token_usage` есть в каждом сообщении нового формата DeepSeek — готовый источник для Cost & Token Tracking.*
- *Число тестов — два разных, и оба правильные (проверено 14.12.2026). Всё зависит от аргумента пути:*
  - *`uv run pytest` или `pytest` (из корня либо из `agent-harness`) → **146**. Работает `testpaths` из `pyproject.toml` (`agent-harness/tests`), остальное не собирается.*
  - *`uv run pytest .` → **177**. Аргумент `.` перебивает `testpaths`, pytest обходит всё дерево: +13 тестов в `my_harness_test_agent`, +10 в `packages/harness-prompt-guard`, +8 в `packages/harness-qdrant-memory`.*
  - *VS Code видит **177** по той же причине: в `.vscode/settings.json` стоит `python.testing.pytestArgs: ["."]`.*
  - *Разница не между `uv` и VS Code, а между наличием пути в команде. Раньше здесь стояли устаревшие 37/33.*
- *Проект перешел на TDD-подход при исправлении критических багов (сначала падающий тест, потом код).*
