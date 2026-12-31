import logging

from app.services.base import SpeechRecognizer, Translator
from app.services.limits import WaitTooLong, is_retryable

log = logging.getLogger("vija.fallback")


class FallbackRecognizer(SpeechRecognizer):
    """Attempt primary recognizer; on WaitTooLong or 429/5xx, fallback to secondary."""

    def __init__(self, primary: SpeechRecognizer, secondary: SpeechRecognizer):
        self.primary, self.secondary = primary, secondary

    @property
    def model(self):
        return getattr(self.primary, "model", None)

    def transcribe(self, audio: bytes, mime: str, language: str) -> str:
        try:
            return self.primary.transcribe(audio, mime, language)
        except Exception as exc:
            if isinstance(exc, WaitTooLong) or is_retryable(exc):
                log.warning(
                    "Primary recognizer failed (%s: %s), falling back to %s",
                    type(exc).__name__,
                    exc,
                    type(self.secondary).__name__,
                )
                return self.secondary.transcribe(audio, mime, language)
            raise


class FallbackTranslator(Translator):
    """Attempt primary translator; on failure (429, 503, queue timeout...), fallback to secondary."""

    def __init__(self, primary: Translator, secondary: Translator, tone: str | None = None):
        self.primary, self.secondary = primary, secondary
        self.tone = tone or getattr(primary, "tone", "auto")

    def translate(self, text, src, dst, context=None, tone: str | None = None):
        active_tone = tone or self.tone
        try:
            return self.primary.translate(text, src, dst, context, tone=active_tone)
        except Exception as exc:
            log.warning("Primary translator failed (%s: %s), falling back to secondary", type(exc).__name__, exc)
            return self.secondary.translate(text, src, dst, context, tone=active_tone)
