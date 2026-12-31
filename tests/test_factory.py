import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.base import SpeechRecognizer
from app.services.factory import build_interpreter
from app.services.fallback import FallbackRecognizer
from app.services.groq import GroqRecognizer, GroqTranslator
from app.services.pipeline import TwoStepInterpreter
from app.services.routing import PerLanguageRecognizer

try:
    from google import genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


class FactoryDefaultsTests(unittest.TestCase):
    @patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=True)
    def test_default_providers_are_groq(self):
        # When ASR_PROVIDER, MT_PROVIDER, MT_FALLBACK are unset -> defaults to Groq, fallback none
        interp = build_interpreter()
        self.assertIsInstance(interp, TwoStepInterpreter)
        self.assertIsInstance(interp.recognizer, GroqRecognizer)
        self.assertIsInstance(interp.translator, GroqTranslator)
        self.assertEqual(interp.tone, "auto")

    @patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"})
    def test_factory_passes_tone(self):
        interp = build_interpreter(tone="polite")
        self.assertEqual(interp.tone, "polite")
        self.assertEqual(interp.translator.tone, "polite")

    @unittest.skipUnless(HAS_GEMINI, "google-genai is not installed in this environment")
    def test_gemini_provider_when_installed(self):
        with patch.dict(os.environ, {"ASR_PROVIDER": "gemini", "MT_PROVIDER": "gemini", "GEMINI_API_KEY": "dummy_key"}):
            from app.services.gemini import GeminiRecognizer, GeminiTranslator
            interp = build_interpreter()
            self.assertIsInstance(interp.recognizer, GeminiRecognizer)
            self.assertIsInstance(interp.translator, GeminiTranslator)

    def test_asr_fallback_wraps_recognizers_and_passes_asr_max_wait(self):
        primary = object()
        secondary = object()
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "gsk_test",
            "ASR_PROVIDER": "groq",
            "ASR_FALLBACK": "gemini",
            "ASR_MAX_WAIT": "2.5",
        }, clear=True), patch("app.services.factory._recognizer", side_effect=[primary, secondary]) as mock_rec:
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, FallbackRecognizer)
        self.assertIs(interp.recognizer.primary, primary)
        self.assertIs(interp.recognizer.secondary, secondary)
        self.assertEqual(mock_rec.call_args_list[0].args, ("groq",))
        self.assertEqual(mock_rec.call_args_list[0].kwargs, {"max_wait": 2.5})
        self.assertEqual(mock_rec.call_args_list[1].args, ("gemini",))

    def test_asr_fallback_same_as_primary_is_ignored(self):
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "gsk_test",
            "ASR_PROVIDER": "groq",
            "ASR_FALLBACK": "groq",
        }, clear=True):
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, GroqRecognizer)
        self.assertIsNone(interp.recognizer.max_wait)

    def test_asr_fallback_env_defaults_to_none(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=True):
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, GroqRecognizer)
        self.assertIsNone(interp.recognizer.max_wait)

    def test_local_providers_are_registered_lazily(self):
        asr_sentinel, mt_sentinel = object(), object()
        with patch.dict(os.environ, {
            "ASR_PROVIDER": "local",
            "MT_PROVIDER": "local",
            "GROQ_API_KEY": "",
        }, clear=True), \
             patch("app.services.local.LocalRecognizer", return_value=asr_sentinel) as asr_cls, \
             patch("app.services.local.LocalTranslator", return_value=mt_sentinel) as mt_cls:
            interp = build_interpreter(tone="polite")
        self.assertIs(interp.recognizer, asr_sentinel)
        self.assertIs(interp.translator, mt_sentinel)
        asr_cls.assert_called_once_with()
        mt_cls.assert_called_once_with(tone="polite")

    def test_tinyasr_provider_is_registered_lazily(self):
        asr_sentinel = object()
        with patch.dict(os.environ, {
            "ASR_PROVIDER": "tinyasr",
            "MT_PROVIDER": "groq",
            "GROQ_API_KEY": "gsk_test",
        }, clear=True), \
             patch("app.services.tinyasr.TinyAsrRecognizer", return_value=asr_sentinel) as asr_cls:
            interp = build_interpreter()
        self.assertIs(interp.recognizer, asr_sentinel)
        asr_cls.assert_called_once_with()

    def test_tinyasr_is_not_default_asr_provider(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=True):
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, GroqRecognizer)

    def test_local_asr_can_be_asr_fallback(self):
        primary, secondary = object(), object()
        with patch.dict(os.environ, {
            "ASR_PROVIDER": "groq",
            "ASR_FALLBACK": "local",
            "GROQ_API_KEY": "gsk_test",
            "MT_PROVIDER": "groq",
            "MT_FALLBACK": "none",
        }, clear=True), \
             patch("app.services.factory._recognizer", side_effect=[primary, secondary]) as mock_rec:
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, FallbackRecognizer)
        self.assertEqual(mock_rec.call_args_list[1].args, ("local",))

    def test_per_language_asr_routes_vi_to_tinyasr_beam4_threads4_and_ja_to_groq(self):
        vi_rec, ja_rec, mt_rec = object(), object(), object()
        with patch.dict(os.environ, {
            "ASR_PROVIDER": "per_language",
            "MT_PROVIDER": "local",
            "GROQ_API_KEY": "",
        }, clear=True), \
             patch("app.services.tinyasr.TinyAsrRecognizer", return_value=vi_rec) as tiny_cls, \
             patch("app.services.groq.GroqRecognizer", return_value=ja_rec) as groq_cls, \
             patch("app.services.local.LocalTranslator", return_value=mt_rec):
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, PerLanguageRecognizer)
        self.assertIs(interp.recognizer.recognizer_for("vi"), vi_rec)
        self.assertIs(interp.recognizer.recognizer_for("Japanese"), ja_rec)
        self.assertEqual(interp.recognizer.providers, {"vi": "tinyasr", "ja": "groq"})
        tiny_cls.assert_called_once_with(beam=4, threads=4)
        groq_cls.assert_called_once_with(max_wait=None)

    def test_per_language_provider_accepts_hyphen_alias(self):
        vi_rec, ja_rec, mt_rec = object(), object(), object()
        with patch.dict(os.environ, {
            "ASR_PROVIDER": "per-language",
            "MT_PROVIDER": "local",
            "GROQ_API_KEY": "",
        }, clear=True), \
             patch("app.services.tinyasr.TinyAsrRecognizer", return_value=vi_rec), \
             patch("app.services.groq.GroqRecognizer", return_value=ja_rec), \
             patch("app.services.local.LocalTranslator", return_value=mt_rec):
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, PerLanguageRecognizer)
        self.assertIs(interp.recognizer.recognizer_for("vi"), vi_rec)
        self.assertIs(interp.recognizer.recognizer_for("ja"), ja_rec)

    def test_per_language_asr_fallback_wraps_router_and_passes_max_wait(self):
        vi_rec, fallback_rec, ja_rec, mt_rec = object(), object(), object(), object()
        with patch.dict(os.environ, {
            "ASR_PROVIDER": "per_language",
            "ASR_FALLBACK": "tinyasr",
            "ASR_MAX_WAIT": "2.5",
            "MT_PROVIDER": "local",
            "GROQ_API_KEY": "",
        }, clear=True), \
             patch("app.services.tinyasr.TinyAsrRecognizer", side_effect=[vi_rec, fallback_rec]) as tiny_cls, \
             patch("app.services.groq.GroqRecognizer", return_value=ja_rec) as groq_cls, \
             patch("app.services.local.LocalTranslator", return_value=mt_rec):
            interp = build_interpreter()
        self.assertIsInstance(interp.recognizer, FallbackRecognizer)
        self.assertIsInstance(interp.recognizer.primary, PerLanguageRecognizer)
        self.assertIs(interp.recognizer.primary.recognizer_for("vi"), vi_rec)
        self.assertIs(interp.recognizer.primary.recognizer_for("ja"), ja_rec)
        self.assertIs(interp.recognizer.secondary, fallback_rec)
        self.assertEqual(tiny_cls.call_args_list[0].kwargs, {"beam": 4, "threads": 4})
        self.assertEqual(tiny_cls.call_args_list[1].kwargs, {})
        groq_cls.assert_called_once_with(max_wait=2.5)


class HealthzEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_healthz_response_format(self):
        res = self.client.get("/healthz")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data.get("ok"))
        self.assertIn("asr_provider", data)
        self.assertIn("asr_model", data)
        self.assertIn("mt_provider", data)
        self.assertIn("mt_model", data)
        self.assertIn("mt_fallback", data)
        self.assertIsInstance(data.get("has_password"), bool)
        self.assertIsInstance(data.get("online_count"), int)

        # Ensure password or API key is not leaked
        raw_text = res.text
        password = os.getenv("ACCESS_PASSWORD", "")
        if password:
            self.assertNotIn(password, raw_text)

    def test_static_files_served(self):
        res1 = self.client.get("/static/handsfree.js")
        self.assertEqual(res1.status_code, 200)
        self.assertIn("class Segmenter", res1.text)

        res2 = self.client.get("/handsfree.js")
        self.assertEqual(res2.status_code, 200)
        self.assertIn("class Segmenter", res2.text)


if __name__ == "__main__":
    unittest.main()
