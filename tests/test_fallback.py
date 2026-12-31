import unittest

from app.services.base import SpeechRecognizer, Translator
from app.services.fallback import FallbackRecognizer, FallbackTranslator
from app.services.groq import ApiError, GroqRecognizer
from app.services.limits import WaitTooLong


class Fake(Translator):
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, 0
        self.last_tone = None

    def translate(self, text, src, dst, context=None, tone=None):
        self.calls += 1
        self.last_tone = tone
        if self.error:
            raise self.error
        return self.result


class FallbackTests(unittest.TestCase):
    def test_primary_ok_secondary_untouched(self):
        a, b = Fake("A"), Fake("B")
        self.assertEqual(FallbackTranslator(a, b).translate("x", "vi", "ja"), "A")
        self.assertEqual(b.calls, 0)
        self.assertEqual(a.last_tone, "auto")

    def test_primary_error_uses_secondary(self):
        a, b = Fake(error=RuntimeError("503")), Fake("B")
        self.assertEqual(FallbackTranslator(a, b).translate("x", "vi", "ja"), "B")

    def test_both_fail_raises_secondary_error(self):
        a, b = Fake(error=RuntimeError("a")), Fake(error=ValueError("b"))
        with self.assertRaises(ValueError):
            FallbackTranslator(a, b).translate("x", "vi", "ja")

    def test_primary_type_error_is_not_retried(self):
        a, b = Fake(error=TypeError("bug inside primary")), Fake("B")
        self.assertEqual(FallbackTranslator(a, b, tone="polite").translate("x", "vi", "ja"), "B")
        self.assertEqual(a.calls, 1)
        self.assertEqual(b.calls, 1)
        self.assertEqual(b.last_tone, "polite")


class FakeASR(SpeechRecognizer):
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, 0

    def transcribe(self, audio, mime, language):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result


class FallbackRecognizerTests(unittest.TestCase):
    def test_primary_ok_secondary_untouched(self):
        a, b = FakeASR("A"), FakeASR("B")
        self.assertEqual(FallbackRecognizer(a, b).transcribe(b"x", "audio/wav", "Vietnamese"), "A")
        self.assertEqual((a.calls, b.calls), (1, 0))

    def test_wait_too_long_uses_secondary(self):
        a, b = FakeASR(error=WaitTooLong("busy")), FakeASR("B")
        self.assertEqual(FallbackRecognizer(a, b).transcribe(b"x", "audio/wav", "Vietnamese"), "B")
        self.assertEqual((a.calls, b.calls), (1, 1))

    def test_429_and_5xx_use_secondary(self):
        for code in (429, 500, 502, 503, 504):
            with self.subTest(code=code):
                a, b = FakeASR(error=ApiError(code, "err")), FakeASR("B")
                self.assertEqual(FallbackRecognizer(a, b).transcribe(b"x", "audio/wav", "Vietnamese"), "B")

    def test_non_retryable_error_is_raised_without_fallback(self):
        a, b = FakeASR(error=ApiError(400, "bad")), FakeASR("B")
        with self.assertRaises(ApiError):
            FallbackRecognizer(a, b).transcribe(b"x", "audio/wav", "Vietnamese")
        self.assertEqual(b.calls, 0)

    def test_secondary_error_propagates(self):
        a, b = FakeASR(error=ApiError(503, "down")), FakeASR(error=RuntimeError("secondary"))
        with self.assertRaises(RuntimeError):
            FallbackRecognizer(a, b).transcribe(b"x", "audio/wav", "Vietnamese")

    def test_model_property_delegates_to_primary(self):
        a = FakeASR("A")
        a.model = "whisper-large-v3"
        self.assertEqual(FallbackRecognizer(a, FakeASR("B")).model, "whisper-large-v3")

    def test_daily_rpd_429_falls_back_without_waiting_futile_retry(self):
        class RpdHTTP:
            def __init__(self):
                self.calls = 0

            def post(self, path, **kw):
                self.calls += 1
                raise ApiError(
                    429,
                    "Rate limit reached ... requests per day (RPD): Limit 100, Used 100",
                    retry_after="3600",
                )

        http = RpdHTTP()
        primary = GroqRecognizer(http=http)
        secondary = FakeASR("B")
        out = FallbackRecognizer(primary, secondary).transcribe(
            b"x", "audio/wav", "Japanese"
        )
        self.assertEqual(out, "B")
        self.assertEqual(http.calls, 1)
        self.assertEqual(secondary.calls, 1)


if __name__ == "__main__":
    unittest.main()
