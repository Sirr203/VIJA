import os
import unittest
from unittest.mock import patch

import httpx

from app.services.groq import BASE_URL, GroqHTTP, GroqRecognizer, GroqTranslator


class BaseUrlHTTPTests(unittest.TestCase):
    def test_custom_base_url_with_empty_key_sends_request_to_local_url(self):
        seen = []

        def handler(request):
            seen.append(request)
            return httpx.Response(200, json={"text": "xin chào"})

        with patch.dict(os.environ, {}, clear=True):
            http = GroqHTTP(
                base_url="http://127.0.0.1:9000/v1",
                transport=httpx.MockTransport(handler),
            )
            self.assertEqual(http.post("/audio/transcriptions", data={}), {"text": "xin chào"})

        self.assertEqual(str(seen[0].url), "http://127.0.0.1:9000/v1/audio/transcriptions")
        self.assertNotIn("authorization", {k.lower(): v for k, v in seen[0].headers.items()})

    def test_groq_default_url_without_key_raises_clear_error(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=True):
            with self.assertRaises(ValueError) as cm:
                GroqHTTP()
        self.assertIn("GROQ_API_KEY", str(cm.exception))

    def test_explicit_groq_url_still_requires_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as cm:
                GroqHTTP(base_url=BASE_URL)
        self.assertIn("GROQ_API_KEY", str(cm.exception))

    def test_groq_url_with_key_uses_bearer_header(self):
        seen = []

        def handler(request):
            seen.append(request)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        with patch.dict(os.environ, {}, clear=True):
            http = GroqHTTP(
                base_url=BASE_URL,
                api_key="gsk_test",
                transport=httpx.MockTransport(handler),
            )
            http.post("/chat/completions", json={})

        self.assertEqual(str(seen[0].url), "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(seen[0].headers["authorization"], "Bearer gsk_test")


class EnvBaseUrlWiringTests(unittest.TestCase):
    def test_asr_and_mt_env_base_urls_reach_http_client(self):
        real_client = httpx.Client
        seen = []

        def handler(request):
            seen.append(str(request.url))
            if request.url.path.endswith("/audio/transcriptions"):
                return httpx.Response(200, json={"text": "xin chào"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "こんにちは"}}]})

        def make_client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_client(*args, **kwargs)

        env = {
            "GROQ_ASR_BASE_URL": "http://127.0.0.1:9100/v1",
            "GROQ_MT_BASE_URL": "http://127.0.0.1:9101/v1",
            "GROQ_API_KEY": "",
        }
        with patch.dict(os.environ, env, clear=True), patch("httpx.Client", side_effect=make_client):
            asr = GroqRecognizer()
            mt = GroqTranslator()
            self.assertEqual(asr.transcribe(b"x", "audio/wav", "Vietnamese"), "xin chào")
            self.assertEqual(mt.translate("xin chào", "Vietnamese", "Japanese"), "こんにちは")

        self.assertEqual(seen, [
            "http://127.0.0.1:9100/v1/audio/transcriptions",
            "http://127.0.0.1:9101/v1/chat/completions",
        ])


if __name__ == "__main__":
    unittest.main()
