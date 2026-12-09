"""Инструменты для безопасного чтения внешних страниц.

Агенту нужно скачивать документацию и скиллы по ссылкам, но обычный
`requests.get` по URL из аргументов инструмента — это готовый SSRF: модель
может попросить `http://169.254.169.254/` и получить метаданные облака.
Поэтому каждый запрос проходит через `is_safe_url`, редиректы отключены
(иначе проверку можно обойти через 302), а объём ответа ограничен.
"""

import logging

import requests

from .ssrf import is_safe_url

logger = logging.getLogger(__name__)

# Сколько байт читаем за одну итерацию
_CHUNK_SIZE = 8192

# Таймаут на соединение и чтение, секунды
_TIMEOUT = 10


class WebTools:
    """Скачивание текста по URL с SSRF-защитой и лимитом размера."""

    def fetch_url(self, url: str, max_bytes: int = 50_000) -> str:
        """
        Скачивает текст (HTML/Markdown) по указанному URL.

        Args:
            url: Полный адрес страницы.
            max_bytes: Предельный размер ответа в байтах.

        Returns:
            Текст ответа либо строка с описанием ошибки.
        """
        if not is_safe_url(url):
            logger.warning(
                "fetch_url: URL заблокирован SSRF-фильтром: %s",
                url,
                extra={"kind": "ssrf_block", "url": url},
            )
            return "Ошибка: URL заблокирован SSRF-фильтром (localhost, приватные сети или не-HTTP схемы)."

        try:
            response = requests.get(
                url,
                timeout=_TIMEOUT,
                stream=True,
                allow_redirects=False,
            )
            response.raise_for_status()

            chunks: list[bytes] = []
            total = 0
            truncated = False

            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    truncated = True
                    break

            encoding = response.encoding or "utf-8"
            text = b"".join(chunks).decode(encoding, errors="replace")

            if truncated:
                text += f"\n\n...[текст обрезан, превышен лимит в {max_bytes} байт]..."

            return text
        except requests.RequestException as e:
            logger.warning(
                "fetch_url: ошибка сети при запросе %s: %s",
                url,
                e,
                extra={"kind": "fetch_url_network_error", "url": url},
            )
            return f"Ошибка сети: {e}"
