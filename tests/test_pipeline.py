import unittest

from app.services.base import SpeechRecognizer, Translator
from app.services.pipeline import TwoStepInterpreter


class FakeASR(SpeechRecognizer):
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio, mime, language):
        return self.text


class FakeMT(Translator):
    def __init__(self):
        self.calls = []

    def translate(self, text, src, dst, context=None, tone=None):
        self.calls.append((text, src, dst, context, tone))
        return f"[{dst}] {text}"


class TypeExplodingMT(Translator):
    def __init__(self):
        self.calls = 0

    def translate(self, text, src, dst, context=None, tone=None):
        self.calls += 1
        raise TypeError("real bug inside translator")


class PipelineTests(unittest.TestCase):
    def test_passes_text_and_context_to_translator(self):
        mt = FakeMT()
        r = TwoStepInterpreter(FakeASR("xin chào"), mt).interpret(b"x", "audio/wav", "vi", "ja", ["câu trước"])
        self.assertEqual((r.original, r.translated), ("xin chào", "[ja] xin chào"))
        self.assertEqual(mt.calls[0][3], ["câu trước"])
        self.assertEqual(mt.calls[0][4], "auto")
        self.assertIn("total", r.timings_ms)

    def test_silence_skips_translation(self):
        mt = FakeMT()
        r = TwoStepInterpreter(FakeASR(""), mt).interpret(b"x", "audio/wav", "vi", "ja")
        self.assertEqual(r.original, "")
        self.assertEqual(mt.calls, [])  # không tốn request dịch

    def test_internal_type_error_is_not_retried(self):
        mt = TypeExplodingMT()
        with self.assertRaises(TypeError):
            TwoStepInterpreter(FakeASR("xin chào"), mt).interpret(b"x", "audio/wav", "vi", "ja")
        self.assertEqual(mt.calls, 1)


if __name__ == "__main__":
    unittest.main()
