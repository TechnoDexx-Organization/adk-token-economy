from google.genai.types import Content, Part


class ToneHintStep:
    """Вставляет tone hint в последнее сообщение пользователя."""

    def __init__(self, tone_hints: dict | None = None, analyzer=None):
        self.tone_hints = tone_hints or {}
        self.analyzer = analyzer

    def apply(self, new_contents: list, callback_context) -> None:
        if not self.analyzer or not self.tone_hints:
            return
        emotion = callback_context.state.get("current_emotion", "neutral")
        tone_hint = self.tone_hints.get(emotion)
        if tone_hint and new_contents and new_contents[-1].role == "user" and new_contents[-1].parts:
            part = new_contents[-1].parts[0]
            prefix = f"{part.text}\n\n" if part.text else ""
            new_part = Part(text=f"{prefix}[Tone hint: {tone_hint}]")
            new_parts = [new_part] + new_contents[-1].parts[1:]
            new_contents[-1] = Content(role="user", parts=new_parts)
