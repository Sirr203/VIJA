import importlib.util
import io
import os
import struct
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.services.local import (
    DEFAULT_LOCAL_MT_MODEL,
    LocalRecognizer,
    LocalTranslator,
)


class FakeSegment:
    def __init__(self, text, no_speech_prob=0.01, avg_logprob=-0.2, compression_ratio=1.1):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob
        self.compression_ratio = compression_ratio


class FakeWhisperModel:
    def __init__(self, name="small", segments=None):
        self.name = name
        self.segments = segments if segments is not None else [FakeSegment(" Xin chào.")]
        self.calls = []
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def transcribe(self, audio, language=None, vad_filter=False, **kwargs):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            data = audio.read() if hasattr(audio, "read") else audio
            self.calls.append({
                "audio": data,
                "language": language,
                "vad_filter": vad_filter,
                **kwargs,
            })
            time.sleep(0.01)
            return iter(self.segments), object()
        finally:
            with self._guard:
                self.active -= 1


class FakeCT2Translator:
    def __init__(self, tokens=None):
        self.tokens = tokens if tokens is not None else ["jpn_Jpan", "▁こんにちは"]
        self.calls = []
        self.init_args = None

    def translate_batch(self, source, target_prefix=None, **kwargs):
        self.calls.append({"source": source, "target_prefix": target_prefix, **kwargs})
        return [SimpleNamespace(hypotheses=[self.tokens])]


class FakeTokenizer:
    def __init__(self):
        self.src_lang = None
        self.decoded = "こんにちは"

    def encode(self, text):
        return [256193, 10, 11]

    def convert_ids_to_tokens(self, ids):
        return ["vie_Latn", "▁Xin", "▁chào"]

    def convert_tokens_to_ids(self, tokens):
        return list(range(len(tokens)))

    def decode(self, ids, skip_special_tokens=True):
        return self.decoded


class LocalRecognizerLogicTests(unittest.TestCase):
    def test_uses_cpu_int8_language_vad_and_filters_hallucinations(self):
        created = []
        fake = FakeWhisperModel(segments=[
            FakeSegment(" Xin chào."),
            FakeSegment(" Hãy subscribe cho kênh", no_speech_prob=0.9, avg_logprob=-1.5),
            FakeSegment(" la la la", compression_ratio=3.0),
        ])

        def factory(name, device, compute_type):
            created.append((name, device, compute_type))
            return fake

        asr = LocalRecognizer(model_factory=factory)
        out = asr.transcribe(b"RIFF-audio", "audio/wav", "Vietnamese")
        self.assertEqual(out, "Xin chào.")
        self.assertEqual(created, [("small", "cpu", "int8")])
        call = fake.calls[0]
        self.assertEqual(call["audio"], b"RIFF-audio")
        self.assertEqual(call["language"], "vi")
        self.assertTrue(call["vad_filter"])
        self.assertEqual(call["temperature"], 0)

        # Model is loaded once and reused; second call is still serialized safely.
        asr.transcribe(b"RIFF-audio", "audio/wav", "Japanese")
        self.assertEqual(len(created), 1)
        self.assertEqual(fake.calls[1]["language"], "ja")

    def test_per_language_model_override_from_env(self):
        created = []
        models = {}

        def factory(name, device, compute_type):
            created.append(name)
            models[name] = FakeWhisperModel(name)
            return models[name]

        env = {"LOCAL_ASR_MODEL": "small", "LOCAL_ASR_MODEL_VI": "vi-finetuned", "LOCAL_ASR_MODEL_JA": "ja-model"}
        with patch.dict(os.environ, env, clear=True):
            asr = LocalRecognizer(model_factory=factory)
        asr.transcribe(b"x", "audio/wav", "Vietnamese")
        asr.transcribe(b"x", "audio/wav", "Japanese")
        asr.transcribe(b"x", "audio/wav", "Vietnamese")
        self.assertEqual(created, ["vi-finetuned", "ja-model"])

    def test_vad_filter_can_be_disabled(self):
        fake = FakeWhisperModel()
        asr = LocalRecognizer(model_factory=lambda *a: fake, vad_filter=False)
        asr.transcribe(b"x", "audio/wav", "Vietnamese")
        self.assertFalse(fake.calls[0]["vad_filter"])

    def test_concurrent_calls_are_serialized_and_load_once(self):
        created = []

        def factory(name, device, compute_type):
            time.sleep(0.02)
            created.append(name)
            return FakeWhisperModel(name)

        asr = LocalRecognizer(model_factory=factory)
        errors = []

        def worker():
            try:
                asr.transcribe(b"x", "audio/wav", "Vietnamese")
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(created, ["small"])
        self.assertEqual(asr._models["small"].max_active, 1)

    def test_missing_faster_whisper_raises_clear_error(self):
        with patch("app.services.local.importlib.util.find_spec", return_value=None):
            with self.assertRaises(ImportError) as cm:
                LocalRecognizer()
        self.assertIn("faster-whisper", str(cm.exception))
        self.assertIn("requirements-local.txt", str(cm.exception))


class LocalTranslatorLogicTests(unittest.TestCase):
    def test_translates_vi_to_ja_with_nllb_codes_and_int8_config(self):
        tr, tok = FakeCT2Translator(), FakeTokenizer()
        translator = LocalTranslator(translator=tr, tokenizer=tok)
        out = translator.translate(
            "Xin chào", "Vietnamese", "Japanese",
            context=["previous sentence"], tone="polite",
        )
        self.assertEqual(out, "こんにちは")
        self.assertEqual(tok.src_lang, "vie_Latn")
        call = tr.calls[0]
        self.assertEqual(call["target_prefix"], [["jpn_Jpan"]])
        self.assertEqual(call["source"], [["vie_Latn", "▁Xin", "▁chào"]])
        self.assertEqual(call["beam_size"], 2)

    def test_reverse_direction_and_blank_text(self):
        tr, tok = FakeCT2Translator(["vie_Latn", "▁Xin", "▁chào"]), FakeTokenizer()
        tok.decoded = " Xin chào "
        translator = LocalTranslator(translator=tr, tokenizer=tok)
        self.assertEqual(translator.translate("こんにちは", "Japanese", "Vietnamese"), "Xin chào")
        self.assertEqual(tok.src_lang, "jpn_Jpan")
        self.assertEqual(tr.calls[0]["target_prefix"], [["vie_Latn"]])
        self.assertEqual(translator.translate("   ", "Vietnamese", "Japanese"), "")
        self.assertEqual(len(tr.calls), 1)

    def test_factories_used_once_with_cpu_int8(self):
        created = []
        tok = FakeTokenizer()

        def tr_factory(model_path, device, compute_type, intra_threads):
            created.append(("tr", model_path, device, compute_type, intra_threads))
            return FakeCT2Translator()

        def tok_factory(model_path):
            created.append(("tok", model_path))
            return tok

        translator = LocalTranslator(
            model_path="fake-model-dir",
            translator_factory=tr_factory,
            tokenizer_factory=tok_factory,
        )
        translator.translate("Xin chào", "Vietnamese", "Japanese")
        translator.translate("Xin chào", "Vietnamese", "Japanese")
        self.assertEqual(len([c for c in created if c[0] == "tr"]), 1)
        self.assertEqual(len([c for c in created if c[0] == "tok"]), 1)
        self.assertEqual(created[0], ("tr", "fake-model-dir", "cpu", "int8", 0))

    def test_unknown_language_raises(self):
        translator = LocalTranslator(translator=FakeCT2Translator(), tokenizer=FakeTokenizer())
        with self.assertRaises(ValueError):
            translator.translate("hello", "French", "Japanese")

    def test_missing_dependencies_raise_clear_error(self):
        with patch("app.services.local.importlib.util.find_spec", return_value=None):
            with self.assertRaises(ImportError) as cm:
                LocalTranslator()
        self.assertIn("ctranslate2", str(cm.exception))
        self.assertIn("requirements-local.txt", str(cm.exception))

    def test_missing_model_path_raises_clear_error(self):
        with patch("app.services.local._require_module"), \
             patch("app.services.local.Path.is_dir", return_value=False):
            with self.assertRaises(FileNotFoundError) as cm:
                LocalTranslator(model_path="missing-model")
        self.assertIn("JustFrederik/nllb-200-distilled-600M-ct2-int8", str(cm.exception))


RUN_LOCAL_MODEL_TESTS = os.getenv("RUN_LOCAL_MODEL_TESTS") == "1"


@unittest.skipUnless(RUN_LOCAL_MODEL_TESTS, "set RUN_LOCAL_MODEL_TESTS=1 to run real local model tests")
class LocalModelIntegrationTests(unittest.TestCase):
    def test_real_local_mt_vi_ja_roundtrip(self):
        model_path = os.getenv("LOCAL_MT_MODEL", DEFAULT_LOCAL_MT_MODEL)
        if not Path(model_path).is_dir():
            self.skipTest(f"local model directory not found: {model_path}")
        translator = LocalTranslator(model_path=model_path)
        ja = translator.translate("Xin chào, hôm nay thời tiết đẹp quá.", "Vietnamese", "Japanese")
        self.assertTrue(ja.strip())
        self.assertTrue(any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in ja), ja)
        vi = translator.translate("ありがとうございます。", "Japanese", "Vietnamese")
        self.assertTrue(vi.strip(), vi)

    def test_real_local_asr_returns_string(self):
        if importlib.util.find_spec("faster_whisper") is None:
            self.skipTest("faster-whisper not installed")
        rate = 16000
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"".join(struct.pack("<h", 0) for _ in range(rate)))
        asr = LocalRecognizer()
        out = asr.transcribe(buf.getvalue(), "audio/wav", "Vietnamese")
        self.assertIsInstance(out, str)
        self.assertEqual(len(asr._models), 1)


if __name__ == "__main__":
    unittest.main()
