import unittest

from app.services.base import SpeechRecognizer
from app.services.fallback import FallbackRecognizer
from app.services.groq import ApiError, GroqRecognizer
from app.services.limits import WaitTooLong
from app.services.routing import (
    PerLanguageRecognizer,
    normalize_language,
    provider_uses_groq,
    uses_groq_asr,
)


class FakeASR(SpeechRecognizer):
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, 0

    def transcribe(self, audio, mime, language):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result


class CloseableASR(FakeASR):
    def __init__(self, result=None):
        super().__init__(result)
        self.closed = 0

    def close(self):
        self.closed += 1


class PerLanguageRecognizerTests(unittest.TestCase):
    def test_routes_by_language_code_or_name(self):
        vi, ja = FakeASR("xin chào"), FakeASR("こんにちは")
        router = PerLanguageRecognizer({"vi": vi, "ja": ja})

        self.assertEqual(router.transcribe(b"a", "audio/wav", "Vietnamese"), "xin chào")
        self.assertEqual(router.transcribe(b"b", "audio/wav", "vi"), "xin chào")
        self.assertEqual(router.transcribe(b"c", "audio/wav", "Japanese"), "こんにちは")
        self.assertEqual(router.transcribe(b"d", "audio/wav", "ja-JP"), "こんにちは")
        self.assertEqual((vi.calls, ja.calls), (2, 2))

    def test_unknown_language_can_use_optional_default_or_raises(self):
        vi, ja = FakeASR("vi"), FakeASR("ja")
        router = PerLanguageRecognizer({"Vietnamese": vi, "Japanese": ja}, default="ja")
        self.assertEqual(router.transcribe(b"a", "audio/wav", "English"), "ja")

        strict = PerLanguageRecognizer({"vi": vi, "ja": ja})
        with self.assertRaises(ValueError) as cm:
            strict.transcribe(b"a", "audio/wav", "English")
        self.assertIn("configured", str(cm.exception))

    def test_rejects_empty_duplicate_or_invalid_default_routes(self):
        vi = FakeASR("vi")
        with self.assertRaises(ValueError):
            PerLanguageRecognizer({})
        with self.assertRaises(ValueError):
            PerLanguageRecognizer({"vi": vi, "Vietnamese": vi})
        with self.assertRaises(ValueError):
            PerLanguageRecognizer({"vi": vi}, default="ja")

    def test_providers_metadata_and_close(self):
        vi = CloseableASR("vi")
        router = PerLanguageRecognizer(
            {"vi": vi, "ja": vi},
            providers={"vi": "tinyasr", "ja": "groq"},
        )
        self.assertEqual(router.providers, {"vi": "tinyasr", "ja": "groq"})
        self.assertIn("vi=", router.model)
        self.assertIn("ja=", router.model)
        router.close()
        self.assertEqual(vi.closed, 1)

    def test_normalize_language_handles_case_underscores_and_names(self):
        self.assertEqual(normalize_language("Vietnamese"), "vi")
        self.assertEqual(normalize_language(" JA_jp "), "ja")
        self.assertEqual(normalize_language(""), "")


class RoutingGroqDetectionTests(unittest.TestCase):
    def test_provider_uses_groq_recognizes_aliases(self):
        self.assertTrue(provider_uses_groq("groq"))
        self.assertTrue(provider_uses_groq("per_language"))
        self.assertTrue(provider_uses_groq("per-language"))
        self.assertFalse(provider_uses_groq("tinyasr"))

    def test_uses_groq_asr_routes_ja_to_groq_and_vi_to_tinyasr(self):
        vi = FakeASR("vi")
        vi.provider = "tinyasr"
        ja = GroqRecognizer(http=object(), rpm=10)
        router = PerLanguageRecognizer({"vi": vi, "ja": ja})
        self.assertFalse(uses_groq_asr(router, "Vietnamese"))
        self.assertTrue(uses_groq_asr(router, "Japanese"))

        fallback = FakeASR("fallback")
        wrapped = FallbackRecognizer(router, fallback)
        self.assertFalse(uses_groq_asr(wrapped, "vi"))
        self.assertTrue(uses_groq_asr(wrapped, "ja"))

    def test_uses_groq_asr_trusts_provider_metadata_for_wrapped_routes(self):
        router = PerLanguageRecognizer(
            {"vi": object(), "ja": object()},
            providers={"vi": "tinyasr", "ja": "groq"},
        )
        self.assertTrue(uses_groq_asr(router, "Japanese"))
        self.assertFalse(uses_groq_asr(router, "Vietnamese"))


class RoutedFallbackTests(unittest.TestCase):
    def test_fallback_only_applies_to_the_failing_language_route(self):
        vi = FakeASR("vi")
        ja = FakeASR(error=ApiError(429, "requests per day (RPD): Limit 100", retry_after="3600"))
        fallback = FakeASR("fallback")
        wrapped = FallbackRecognizer(PerLanguageRecognizer({"vi": vi, "ja": ja}), fallback)

        self.assertEqual(wrapped.transcribe(b"a", "audio/wav", "Vietnamese"), "vi")
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(wrapped.transcribe(b"a", "audio/wav", "Japanese"), "fallback")
        self.assertEqual(fallback.calls, 1)

    def test_wait_too_long_on_ja_route_uses_fallback(self):
        ja = FakeASR(error=WaitTooLong("busy"))
        fallback = FakeASR("fallback")
        wrapped = FallbackRecognizer(PerLanguageRecognizer({"ja": ja}), fallback)
        self.assertEqual(wrapped.transcribe(b"a", "audio/wav", "Japanese"), "fallback")


if __name__ == "__main__":
    unittest.main()
