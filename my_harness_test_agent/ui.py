import streamlit as st
import os
import uuid
import requests
from dotenv import load_dotenv, set_key
from pathlib import Path

from agent import root_agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(ENV_PATH)

APP_NAME = "my_harness_test_agent"
USER_ID = "streamlit_user"

st.set_page_config(page_title="Agent Harness UI", page_icon="🤖", layout="wide")

# --- Боковая панель: Настройка модели ---
with st.sidebar:
    st.header("⚙️ Настройки модели")

    base_url = st.text_input(
        "Base URL (OpenAI-compatible)",
        value=os.getenv("OPENAI_COMPATIBLE_BASE_URL", ""),
    )
    api_key = st.text_input(
        "API Key", value=os.getenv("OPENAI_COMPATIBLE_API_KEY", ""), type="password"
    )

    if st.button("Загрузить список моделей"):
        if base_url and api_key:
            try:
                # Обращаемся к функции из harness напрямую
                from harness.modules.llm_factory import fetch_available_models

                models = fetch_available_models(base_url, api_key)
                st.session_state["available_models"] = models
                st.success(f"Загружено {len(models)} моделей.")
            except Exception as e:
                st.error(f"Ошибка: {e}")
        else:
            st.warning("Введите URL и API ключ.")

    available_models = st.session_state.get("available_models", [])
    current_model = os.getenv("OPENAI_COMPATIBLE_MODEL", "")

    if available_models:
        selected_model = st.selectbox(
            "Выберите модель",
            available_models,
            index=available_models.index(current_model)
            if current_model in available_models
            else 0,
        )
    else:
        selected_model = st.text_input("Имя модели (вручную)", value=current_model)

    if st.button("Применить модель"):
        if selected_model:
            set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_BASE_URL", base_url)
            set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_API_KEY", api_key)
            set_key(str(ENV_PATH), "OPENAI_COMPATIBLE_MODEL", selected_model)
            set_key(str(ENV_PATH), "AI_PROVIDER", "openai_compatible")
            st.success(
                f"Модель {selected_model} применена. Перезапустите сервер агента для применения."
            )
        else:
            st.warning("Выберите модель.")

# --- Главное окно: Чат ---
st.title("🤖 Универсальный Harness")

# Инициализация истории чата
if "messages" not in st.session_state:
    st.session_state.messages = []

# Отображение истории
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Поле ввода
if prompt := st.chat_input("Напишите сообщение агенту..."):
    # Добавляем сообщение пользователя
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- РЕАЛЬНЫЙ ВЫЗОВ АГЕНТА ---
    with st.chat_message("assistant"):
        with st.spinner("Агент думает..."):
            try:
                # Runner создаём один раз на сессию Streamlit
                if "runner" not in st.session_state:
                    st.session_state.runner = Runner(
                        agent=root_agent,
                        app_name=APP_NAME,
                        session_service=InMemorySessionService(),
                        # Сессию создаёт сам Runner при первом запросе
                        auto_create_session=True,
                    )
                    # id сессии генерируем заранее: Runner.run требует его явно
                    st.session_state.session_id = str(uuid.uuid4())

                runner = st.session_state.runner
                new_message = types.Content(
                    role="user", parts=[types.Part(text=prompt)]
                )

                # run() — синхронная обёртка над run_async, отдаёт генератор событий
                events = runner.run(
                    user_id=USER_ID,
                    session_id=st.session_state.session_id,
                    new_message=new_message,
                )

                # Агент отдаёт несколько событий, нужен финальный текст
                response_text = ""
                for event in events:
                    if event.is_final_response():
                        if event.content and event.content.parts:
                            response_text += "".join(
                                part.text
                                for part in event.content.parts
                                if getattr(part, "text", None)
                            )

                if not response_text:
                    response_text = "Агент не вернул текстового ответа."

                st.markdown(response_text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response_text}
                )

            except Exception as e:
                st.error(f"Ошибка агента: {e}")
