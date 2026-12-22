import logging
import os
import pathlib

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.tools import ToolContext

# Импортируем из нашей универсальной библиотеки agent-harness
from harness import (
    CircuitBreaker,
    CircuitBreakerLlm,
    ColdStorage,
    EmotionAnalyzer,
    FactMemoryProvider,
    FileMemoryProvider,
    FileTools,
    HttpMemoryProvider,
    IdempotencyRegistry,
    InfrastructureTools,
    ShellCommandGuard,
    SlidingWindow,
    TextSparsifier,
    WebTools,
    build_llm_model,
    idempotent,
    make_sandbox_tool,
)
from harness.adapters.adk import ADKAgentCallbacks
from harness.modules.memory_sync import sync_memory
from harness.modules.secret_editor import SecretEditor
from harness.modules.skills import build_safe_skill_toolset
from harness.plugins import load_plugins_report

load_dotenv()

logger = logging.getLogger(__name__)


def get_bool_env(key: str, default: bool = True) -> bool:
    val = os.getenv(key, str(default)).lower()
    return val in ("true", "1", "yes", "on")


TONE_HINTS = {
    "sadness": "The user is feeling sad or fearful. Be gentle, supportive, and brief.",
    "fear": "The user is feeling sad or fearful. Be gentle, supportive, and brief.",
    "anger": "The user is irritated or angry. Be calm, objective, and concise.",
    "disgust": "The user is irritated or angry. Be calm, objective, and concise.",
    "happiness": "The user is in a good mood. Be slightly more upbeat, but remain efficient.",
    "enthusiasm": "The user is in a good mood. Be slightly more upbeat, but remain efficient.",
}


def build_vector_provider(required: bool = False):
    """Создаёт Qdrant-провайдер. None, если плагина нет и он не обязателен.

    Вынесено отдельно, потому что векторный провайдер нужен в двух случаях:
    когда он выбран основным (`required=True`) и когда с него надо забрать
    память при переносе на `file` (тогда его отсутствие не критично).
    """
    plugins, plugin_errors = load_plugins_report("harness.memory_providers")
    if "qdrant" not in plugins:
        reason = (
            "; ".join(f"{k}: {v}" for k, v in plugin_errors.items())
            or "плагин не найден"
        )
        message = (
            "Установите пакет harness-qdrant-memory для работы с Qdrant.\n"
            f"Причина: {reason}\n"
            "Починить: uv pip install -e packages/harness-qdrant-memory"
        )
        if required:
            raise ImportError(message)
        logger.warning("Векторный провайдер недоступен: %s", message)
        return None

    QdrantProvider = plugins["qdrant"]
    return QdrantProvider(
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        embedding_url=os.getenv("EMBEDDING_URL", "http://127.0.0.1:9932/v1/embeddings"),
        reranker_url=os.getenv("RERANKER_URL", "http://127.0.0.1:9933/v1/rerank"),
        collection_name=os.getenv("QDRANT_COLLECTION", "memory"),
        tenant_id=os.getenv("MEMORY_TENANT_ID", "default"),
    )


def get_memory_provider():
    if not get_bool_env("ENABLE_MEMORY", True):
        print("🚫 Память (RAG) отключена.")
        return None

    provider_type = os.getenv("MEMORY_PROVIDER_TYPE", "file").lower()

    if provider_type == "http" and (url := os.getenv("MEMORY_HTTP_URL")):
        print(f"🧠 Используем внешний RAG: {url}")
        return HttpMemoryProvider(url, api_key=os.getenv("MEMORY_HTTP_API_KEY", ""))

    if provider_type == "vector":
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        print(f"🧠 Используем гибридный RAG (Qdrant): {qdrant_url}")
        return build_vector_provider(required=True)

    print("🧠 Используем локальный файловый поиск (cold_storage.jsonl)")
    return FileMemoryProvider(os.path.join(BASE_DIR, "cold_storage.jsonl"))


def sync_memory_on_provider_change(memory_provider):
    """Переносит память, если MEMORY_PROVIDER_TYPE изменился с прошлого запуска.

    Память лежит в двух разных местах: `cold_storage.jsonl` для `file` и
    коллекция Qdrant для `vector`. Без переноса смена провайдера оставляет
    агента с пустой памятью, и он об этом не сообщает.
    """
    if not get_bool_env("ENABLE_MEMORY", True):
        return
    if not get_bool_env("ENABLE_MEMORY_SYNC", True):
        print("⏭️  Перенос памяти отключён (ENABLE_MEMORY_SYNC=false).")
        return

    provider_type = os.getenv("MEMORY_PROVIDER_TYPE", "file").lower()
    jsonl_path = os.path.join(BASE_DIR, "cold_storage.jsonl")
    state_path = os.path.join(BASE_DIR, ".memory_provider_state.json")

    # Для переноса в ЛЮБУЮ сторону нужен доступ к Qdrant: на `vector` он пишет,
    # на `file` — читает. Если плагина нет, перенос молча пропускаем.
    vector_provider = memory_provider if provider_type == "vector" else None
    if vector_provider is None:
        vector_provider = build_vector_provider(required=False)

    report = sync_memory(
        provider_type=provider_type,
        jsonl_path=jsonl_path,
        vector_provider=vector_provider,
        state_path=state_path,
    )

    if report.get("error"):
        print(f"⚠️  Память не перенесена: {report['error']}")
    elif report.get("direction"):
        print(
            f"🔄 Память перенесена ({report['direction']}): {report['transferred']} записей."
        )
    elif report.get("skipped") == "first_run":
        print(f"📌 Провайдер памяти зафиксирован: {provider_type}.")


def get_static_instruction(context) -> str:
    if get_bool_env("ENABLE_PROMPT_FILE", True):
        prompt_path = pathlib.Path(BASE_DIR) / "prompts" / "agent_instruction.md"
        if prompt_path.exists():
            try:
                print(f"📄 Загружена инструкция из файла: {prompt_path}")
                return prompt_path.read_text(encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                print(
                    f"⚠️ Ошибка чтения файла промпта: {e}. Используем дефолтную инструкцию."
                )
        else:
            print(
                f"⚠️ Файл промпта не найден: {prompt_path}. Используем дефолтную инструкцию."
            )

    hitl_instruction = ""
    if get_bool_env("ENABLE_HITL", True):
        hitl_instruction = (
            "CRITICAL: Before executing `run_shell_command` or `write_file`, you MUST ask the user for permission. "
            "When you try to call one of these tools, the system will block it and return a 'confirmation_required' message with an `args_hash`. "
            "You must then output a message asking the user: 'Can I execute this command/write this file?'. "
            "If the user says 'yes' or 'разрешаю', you must call `approve_action` with the tool name and hash, and then call the original tool again. "
        )

    return (
        "You are an autonomous AI coding assistant running in a token-expensive environment. "
        "You have access to specialized skills (tools) and a shell command executor. "
        "You can read files using `read_file`, write code to files using `write_file`, "
        "and execute them using `run_shell_command` (e.g., `python script.py`). "
        f"{hitl_instruction}"
        "Если при работе с инструментами памяти или базами данных возникают ошибки подключения, вызови `list_podman_containers`, чтобы проверить статус. При необходимости перезапусти стек через `manage_rag_stack('restart')`. "
        "When given a task, write the code, run it to test it, and if there are errors, read the file, fix the errors, and try again. "
        "CRITICAL: NEVER write to system files, hidden config files, or outside the current project directory. "
        "CRITICAL: NEVER use 'find /' or search the whole filesystem. "
        "Keep your thoughts short. Minimize the number of tokens in your responses."
    )


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

analyzer = EmotionAnalyzer() if get_bool_env("ENABLE_EMOTION", True) else None
sparsifier = TextSparsifier() if get_bool_env("ENABLE_SPARSIFIER", True) else None
storage = ColdStorage(BASE_DIR) if get_bool_env("ENABLE_STORAGE", True) else None

if get_bool_env("ENABLE_WINDOW", True):
    window = SlidingWindow(
        max_messages=10,
        max_tokens=12_000,
        max_message_tokens=1_500,
    )
else:
    window = None

shell_guard = ShellCommandGuard() if get_bool_env("ENABLE_GUARD", True) else None
guards_list = [shell_guard] if shell_guard else []

file_tools = FileTools(BASE_DIR)
infra_tools = InfrastructureTools(BASE_DIR)
web_tools = WebTools()


def list_podman_containers() -> str:
    """Возвращает список всех Podman-контейнеров (имя, статус, порты). Используйте, чтобы проверить, запущен ли RAG-стек (Qdrant, Embedding, Reranker)."""
    return infra_tools.list_containers()


def manage_rag_stack(action: str) -> str:
    """Управляет RAG-стеком (Qdrant, BGE-M3, Reranker).
    Args:
        action: Одно из 'up' (запустить), 'down' (остановить), 'restart' (перезапустить).
    """
    return _manage_rag_stack_impl(action)


# Идемпотентность инструментов: повторный вызов с тем же действием
# не выполняет управление стеком второй раз (например, повторный 'up').
_rag_stack_registry = IdempotencyRegistry(
    ttl_seconds=float(os.getenv("TOOL_IDEMPOTENCY_TTL_SECONDS", "300")),
)


@idempotent(
    _rag_stack_registry,
    key_fn=lambda action, **kw: f"manage_rag_stack:{action}",
)
def _manage_rag_stack_impl(action: str) -> str:
    return infra_tools.manage_compose(action)


def fetch_url(url: str) -> str:
    """Скачивает текст по указанному URL для чтения документации или скиллов.
    Ограничен SSRF-защитой (не работает для localhost и приватных сетей).
    Args:
        url: Полный адрес страницы (например, https://skills.qdrant.tech/search?query=...).
    """
    return web_tools.fetch_url(url)


memory_provider = get_memory_provider()
# Провайдер мог смениться с прошлого запуска — переносим память в его сторону.
sync_memory_on_provider_change(memory_provider)

if get_bool_env("ENABLE_FACTS", True):
    fact_memory = FactMemoryProvider(os.path.join(BASE_DIR, "facts.jsonl"))
    print("🧠 Память фактов (facts.jsonl) включена.")
else:
    fact_memory = None

if get_bool_env("ENABLE_SECRET_EDITOR", True):
    allowlist_path = os.getenv("SECRET_ALLOWLIST_PATH")
    if allowlist_path and not os.path.isabs(allowlist_path):
        allowlist_path = os.path.join(BASE_DIR, allowlist_path)
    secret_editor = SecretEditor(allowlist_path=allowlist_path)
else:
    secret_editor = None

prompt_guard = None
if get_bool_env("ENABLE_PROMPT_GUARD", True):
    guard_plugins, guard_errors = load_plugins_report("harness.guards")
    if "prompt_guard" in guard_plugins:
        prompt_guard = guard_plugins["prompt_guard"]()
        prompt_guard.load_system_prompt(get_static_instruction(None))
        print("🛡️ Локальная защита от prompt injection включена.")
    else:
        # Защита запрошена явно, но её нет. Молча продолжать нельзя: агент
        # работал бы без защиты, а в логе была бы одна строчка.
        # HARNESS_ALLOW_DEGRADED=true разрешает осознанно работать без неё.
        reason = (
            "; ".join(f"{k}: {v}" for k, v in guard_errors.items())
            or "плагин не найден"
        )
        message = (
            f"Плагин harness-prompt-guard не загрузился ({reason}).\n"
            "Защита от prompt injection выключена.\n"
            "Починить: uv pip install -e packages/harness-prompt-guard\n"
            "Либо осознанно работать без неё: HARNESS_ALLOW_DEGRADED=true"
        )
        if get_bool_env("HARNESS_ALLOW_DEGRADED", False):
            print(f"⚠️ {message}")
        else:
            raise RuntimeError(message)

callbacks = ADKAgentCallbacks(
    analyzer=analyzer,
    sparsifier=sparsifier,
    storage=storage,
    window=window,
    tone_hints=TONE_HINTS,
    guards=guards_list,
    secret_editor=secret_editor,
    enable_hitl=get_bool_env("ENABLE_HITL", True),
    memory_provider=memory_provider,
    fact_memory_provider=fact_memory,
    prompt_guard=prompt_guard,
)


def approve_action(tool_name: str, args_hash: str, tool_context: ToolContext) -> str:
    state_key = f"hitl_approved_{tool_name}_{args_hash}"
    tool_context.state[state_key] = True
    return f"✅ Действие '{tool_name}' с хэшем {args_hash} одобрено пользователем. Вы можете снова вызвать этот инструмент."


def remember_fact(fact: str, tool_context: ToolContext) -> str:
    if fact_memory is None:
        return "❌ Память фактов отключена."
    fact_memory.add_fact(fact, source="agent")
    return f"✅ Факт запомнен: {fact}"


skills_dir = pathlib.Path(BASE_DIR) / "skills"
tools_list = [
    make_sandbox_tool(base_dir=BASE_DIR),
    file_tools.write_file,
    file_tools.read_file,
    list_podman_containers,
    manage_rag_stack,
    fetch_url,
]

if get_bool_env("ENABLE_HITL", True):
    tools_list.append(approve_action)

if fact_memory is not None:
    tools_list.append(remember_fact)

if skills_dir.exists():
    print(f"📦 Загрузка навыков из {skills_dir}...")
    try:
        my_skill_toolset = build_safe_skill_toolset(skills_dir)
        tools_list.append(my_skill_toolset)
        print("✅ Навыки успешно загружены и проверены!")
    except Exception as e:  # noqa: BLE001
        print(f"❌ Ошибка при загрузке навыков: {e}")


def _build_llm_with_fallback(settings: dict | None = None):
    """Собирает модель (из настроек или .env) и оборачивает в circuit breaker."""
    llm_model = build_llm_model(settings=settings)
    logger.info("Используется модель: %s", getattr(llm_model, "model", llm_model))

    # Circuit breaker вокруг LLM: после N ошибок подряд не долбим провайдера,
    # а пробуем резервный (fallback). Ошибка провайдера не роняет агента.
    breaker = CircuitBreaker(
        "llm",
        failure_threshold=int(os.getenv("LLM_CIRCUIT_FAILURE_THRESHOLD", "3")),
        cooldown_seconds=float(os.getenv("LLM_CIRCUIT_COOLDOWN_SECONDS", "60")),
    )

    _fallback_model = None
    if get_bool_env("ENABLE_LLM_FALLBACK", False):
        try:
            _fallback_model = build_llm_model(
                provider=os.getenv("LLM_FALLBACK_PROVIDER", "selectel_router")
            )
            logger.info(
                "🔁 Резервная модель: %s",
                getattr(_fallback_model, "model", _fallback_model),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Резервная модель недоступна (%s), fallback отключён", exc)

    if _fallback_model is not None:
        llm_model = CircuitBreakerLlm(
            llm_model, breaker, fallback_model=_fallback_model
        )
        logger.info(
            "🛡️ Circuit breaker для LLM включён (порог=%d, cooldown=%ss)",
            breaker.failure_threshold,
            breaker.cooldown_seconds,
        )
    return llm_model


def build_root_agent(settings: dict | None = None) -> Agent:
    """Собирает корневого агента под профиль настроек.

    `settings=None` — старое поведение из .env (для `adk web` и обратной
    совместимости). С настройками модель и провайдер берутся из settings.json.
    """
    llm_model = _build_llm_with_fallback(settings)
    return Agent(
        model=llm_model,
        name="harness_test_agent",
        description="Autonomous AI coding agent with universal harness, skills, feature flags, RAG and facts memory.",
        instruction=get_static_instruction,
        tools=tools_list,
        before_model_callback=callbacks.before_model,
        after_model_callback=callbacks.after_model,
        before_tool_callback=callbacks.before_tool,
    )


def _load_initial_settings() -> dict | None:
    """Настройки из settings.json; при ошибке — None (откат на .env)."""
    try:
        from harness import load_settings

        return load_settings()
    except Exception as exc:  # noqa: BLE001 — нет configs/ или невалидный профиль
        logger.warning(
            "Настройки из settings.json не загружены (%s), используем .env", exc
        )
        return None


root_agent = build_root_agent(_load_initial_settings())
