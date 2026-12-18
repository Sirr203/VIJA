import inspect
import unittest

from app.services.fallback import FallbackTranslator
from app.services.gemini import GeminiTranslator
from app.services.groq import GroqTranslator


class TranslatorSignatureTests(unittest.TestCase):
    def assert_unified_signature(self, cls):
        params = list(inspect.signature(cls.translate).parameters.values())
        self.assertEqual([p.name for p in params], ["self", "text", "src", "dst", "context", "tone"])
        self.assertIsNone(params[4].default)
        self.assertIsNone(params[5].default)

    def test_all_translators_share_signature(self):
        for cls in (GroqTranslator, GeminiTranslator, FallbackTranslator):
            with self.subTest(cls=cls.__name__):
                self.assert_unified_signature(cls)


if __name__ == "__main__":
    unittest.main()
