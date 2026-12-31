"""Per-language ASR routing and provider helpers."""
import logging

from app.services.base import SpeechRecognizer

log = logging.getLogger("vija.routing")

LANGUAGE_ALIASES = {
    "vi": "vi",
    "vietnamese": "vi",
    "vie": "vi",
    "vi-vn": "vi",
    "ja": "ja",
    "japanese": "ja",
    "jpn": "ja",
    "ja-jp": "ja",
    "en": "en",
    "english": "en",
    "eng": "en",
    "en-us": "en",
    "en-gb": "en",
}

PER_LANGUAGE_PROVIDERS = {"per_language", "perlanguage"}


def normalize_language(language: str) -> str:
    """Map a language name or ISO tag (e.g. Japanese, ja-JP) to a short code."""
    raw = (language or "").strip().lower().replace("_", "-")
    if not raw:
        return ""
    if raw in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[raw]
    return LANGUAGE_ALIASES.get(raw.split("-", 1)[0], raw)


def normalize_provider(provider: str | None) -> str:
    """Normalize provider names, accepting hyphen/underscore/case variants."""
    return (provider or "").strip().lower().replace("-", "_")


def is_per_language_provider(provider: str | None) -> bool:
    return normalize_provider(provider) in PER_LANGUAGE_PROVIDERS


def provider_uses_groq(provider: str | None) -> bool:
    normalized = normalize_provider(provider)
    return normalized == "groq" or normalized in PER_LANGUAGE_PROVIDERS


class PerLanguageRecognizer(SpeechRecognizer):
    """Dispatch ``transcribe`` to a recognizer selected by language."""

    def __init__(
        self,
        recognizers: dict[str, SpeechRecognizer],
        *,
        default: str | None = None,
        providers: dict[str, str] | None = None,
    ):
        if not recognizers:
            raise ValueError("At least one per-language ASR recognizer is required")
        self.recognizers: dict[str, SpeechRecognizer] = {}
        for language, recognizer in recognizers.items():
            code = normalize_language(language)
            if not code:
                raise ValueError("Language route must not be empty")
            if code in self.recognizers:
                raise ValueError(f"Duplicate ASR route for language {code!r}")
            self.recognizers[code] = recognizer
        self.providers: dict[str, str] = {}
        if providers:
            for language, provider in providers.items():
                code = normalize_language(language)
                if code in self.recognizers:
                    self.providers[code] = normalize_provider(provider)
        self.default = normalize_language(default) if default else None
        if self.default is not None and self.default not in self.recognizers:
            raise ValueError(
                f"Default language {self.default!r} has no recognizer "
                f"(configured: {sorted(self.recognizers)})"
            )

    def recognizer_for(self, language: str) -> SpeechRecognizer:
        code = normalize_language(language)
        recognizer = self.recognizers.get(code)
        if recognizer is not None:
            return recognizer
        if self.default is not None:
            return self.recognizers[self.default]
        raise ValueError(
            f"No ASR recognizer configured for language {language!r} "
            f"(configured: {sorted(self.recognizers)})"
        )

    def transcribe(self, audio: bytes, mime: str, language: str) -> str:
        recognizer = self.recognizer_for(language)
        log.info("ASR route language=%s recognizer=%s", language, type(recognizer).__name__)
        return recognizer.transcribe(audio, mime, language)

    @property
    def model(self):
        parts = []
        for code, recognizer in self.recognizers.items():
            model = getattr(recognizer, "model", None) or type(recognizer).__name__
            parts.append(f"{code}={model}")
        return ", ".join(parts)

    def close(self) -> None:
        seen: set[int] = set()
        for recognizer in self.recognizers.values():
            if id(recognizer) in seen:
                continue
            seen.add(id(recognizer))
            close = getattr(recognizer, "close", None)
            if callable(close):
                close()


def uses_groq_asr(recognizer, language: str) -> bool:
    """Return True when the recognizer selected for ``language`` uses Groq.

    Unknown/custom recognizers (for example lightweight test doubles without a
    ``provider`` attribute) default to True to preserve the original behavior
    where the shared Groq admission bucket gated all audio when enabled.
    """
    if recognizer is None:
        return False
    from app.services.fallback import FallbackRecognizer

    if isinstance(recognizer, FallbackRecognizer):
        return uses_groq_asr(recognizer.primary, language)
    if isinstance(recognizer, PerLanguageRecognizer):
        code = normalize_language(language)
        if code in recognizer.providers:
            return recognizer.providers[code] == "groq"
        try:
            selected = recognizer.recognizer_for(language)
        except ValueError:
            return False
        return uses_groq_asr(selected, language)
    provider = getattr(recognizer, "provider", None)
    if provider is not None:
        return normalize_provider(provider) == "groq"
    return True
