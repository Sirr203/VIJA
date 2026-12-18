import unittest

from app.services.base import Translator
from app.services.fallback import FallbackTranslator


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


if __name__ == "__main__":
    unittest.main()
