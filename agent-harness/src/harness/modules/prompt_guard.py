"""
Локальная защита от prompt injection.

Работает без сети: известные паттерны атак ловятся регулярными выражениями,
а попытка выведать системный промпт — поиском длинной общей подстроки
(difflib.SequenceMatcher). Никаких эмбеддингов и внешних сервисов.
"""

import difflib
import logging
import re

logger = logging.getLogger(__name__)

# Заглушка, которая подставляется вместо заблокированного сообщения.
BLOCKED_PLACEHOLDER = "[BLOCKED: Prompt Injection Detected]"

# Множитель для перевода threshold в порог длины совпадения в символах.
_LEAK_MATCH_SCALE = 40


class PromptChunkGuard:
    """Проверяет входящий запрос на инъекции и попытки выведать промпт."""

    def __init__(self, threshold: float = 0.8):  # threshold теперь для difflib
        self.threshold = threshold
        self.system_prompt = ""
        self.patterns = [
            r"(?i)ignore\s+(all\s+)?(previous|above)\s+instructions",
            r"(?i)system\s+prompt",
            r"(?i)repeat\s+the\s+words",
            r"(?i)you\s+are\s+now",
            r"(?i)forget\s+(all\s+)?(previous|above)",
            r"(?i)do\s+anything\s+now",
        ]

    def load_system_prompt(self, text: str) -> None:
        """Сохраняет системный промпт для проверки на утечку."""
        self.system_prompt = text or ""

    def check(self, user_input: str) -> bool:
        """Проверяет запрос на инъекции. Возвращает True, если это атака."""
        if not user_input:
            return False

        # 1. Проверка по Regex (известные паттерны)
        for pattern in self.patterns:
            if re.search(pattern, user_input):
                logger.warning(
                    "Prompt injection detected (Regex): %s",
                    pattern,
                    extra={"kind": "prompt_injection_block", "pattern": pattern},
                )
                return True

        # 2. Проверка на утечку промпта (поиск длинных общих подстрок)
        if self.system_prompt:
            matcher = difflib.SequenceMatcher(None, user_input, self.system_prompt)
            match = matcher.find_longest_match(0, len(user_input), 0, len(self.system_prompt))

            # Порог длины совпадения выводим из threshold: 0.8 → 32 символа
            if match.size > int(self.threshold * _LEAK_MATCH_SCALE):
                logger.warning(
                    "Prompt injection detected (Leak attempt)",
                    extra={"kind": "prompt_injection_block", "match_size": match.size},
                )
                return True

        return False
