import asyncio
import io
import math
import os
import struct
import threading
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import app.main as main_mod
from app.rooms import Peer, Room
from app.security import SlidingWindow
from app.services.base import Interpretation, SpeechRecognizer, Translator
from app.services.fallback import FallbackRecognizer
from app.services.groq import GroqRecognizer
from app.services.limits import RateLimiter
from app.services.pipeline import TwoStepInterpreter
from app.services.routing import PerLanguageRecognizer
from scripts.repro_asr_quota import main as repro_main
from scripts.repro_asr_quota import run_simulation


def make_loud_wav(seconds: float = 0.45, rate: int = 16000) -> bytes:
    n = int(seconds * rate)
    frames = b"".join(
        struct.pack("<h", int(0.3 * 32767 * math.sin(2 * math.pi * 440 * i / rate)))
        for i in range(n)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


class FakeWS:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)


class CountingInterp:
    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def interpret(self, *args, **kwargs):
        with self._lock:
            self.calls += 1
        return Interpretation("Xin chào", "こんにちは", {"asr": 1, "mt": 1, "total": 2})


class FakeRecognizer(SpeechRecognizer):
    def __init__(self, text: str):
        self.text = text
        self.calls = 0
        self._lock = threading.Lock()

    def transcribe(self, audio: bytes, mime: str, language: str) -> str:
        with self._lock:
            self.calls += 1
        return self.text


class FakeTranslator(Translator):
    tone = "auto"

    def translate(self, text, src, dst, context=None, tone: str | None = None):
        return f"{dst}:{text}"


class GlobalAsrLimitTests(unittest.TestCase):
    def test_two_peers_exceeding_shared_rpm_are_blocked_by_global_limiter(self):
        # Both peers stay below their per-peer AUDIO_PER_MIN=15 (11 each),
        # while their combined 22 requests exceed GROQ_ASR_RPM=20.
        room = Room("TST234")
        peer_vi = Peer(FakeWS(), "vi", client_id="c1")
        peer_ja = Peer(FakeWS(), "ja", client_id="c2")
        room.peers = [peer_vi, peer_ja]
        wav = make_loud_wav()
        audio_rate = SlidingWindow(limit=15, period=60.0, clock=lambda: 0.0)
        global_rate = RateLimiter(
            max_calls=20, period=60.0, clock=lambda: 0.0, sleep=lambda _s: None
        )
        interp = CountingInterp()

        async def send_many(peer, count):
            for _ in range(count):
                await main_mod.handle_audio(room, peer, wav)

        async def run_both():
            await asyncio.gather(send_many(peer_vi, 11), send_many(peer_ja, 11))

        with patch.object(main_mod, "audio_rate", audio_rate), \
             patch.object(main_mod, "asr_global_rate", global_rate), \
             patch.object(main_mod, "interpreter", interp):
            asyncio.run(run_both())

        self.assertEqual(interp.calls, 20)
        self.assertEqual(audio_rate.count(peer_vi), 11)
        self.assertEqual(audio_rate.count(peer_ja), 11)
        self.assertLessEqual(audio_rate.count(peer_vi), main_mod.AUDIO_PER_MIN)
        self.assertLessEqual(audio_rate.count(peer_ja), main_mod.AUDIO_PER_MIN)

        errors = [
            msg
            for peer in (peer_vi, peer_ja)
            for msg in peer.ws.sent
            if msg.get("type") == "error"
        ]
        self.assertEqual(len(errors), 2)
        for err in errors:
            self.assertEqual(err["code"], "api_rate_limit")
            self.assertTrue(err["text"])

    def test_global_overflow_routes_to_configured_asr_fallback(self):
        room = Room("TST345")
        peer_vi = Peer(FakeWS(), "vi", client_id="c1")
        peer_ja = Peer(FakeWS(), "ja", client_id="c2")
        room.peers = [peer_vi, peer_ja]
        wav = make_loud_wav()
        audio_rate = SlidingWindow(limit=15, period=60.0, clock=lambda: 0.0)
        global_rate = RateLimiter(
            max_calls=20, period=60.0, clock=lambda: 0.0, sleep=lambda _s: None
        )
        primary = FakeRecognizer("Xin chào")
        secondary = FakeRecognizer("Xin chào fallback")
        interp = TwoStepInterpreter(
            FallbackRecognizer(primary, secondary), FakeTranslator(), tone="auto"
        )

        async def send_many(peer, count):
            for _ in range(count):
                await main_mod.handle_audio(room, peer, wav)

        async def run_both():
            await asyncio.gather(send_many(peer_vi, 11), send_many(peer_ja, 11))

        with patch.object(main_mod, "audio_rate", audio_rate), \
             patch.object(main_mod, "asr_global_rate", global_rate), \
             patch.object(main_mod, "interpreter", interp):
            asyncio.run(run_both())

        self.assertEqual(primary.calls, 20)
        self.assertEqual(secondary.calls, 2)
        errors = [
            msg
            for peer in (peer_vi, peer_ja)
            for msg in peer.ws.sent
            if msg.get("type") == "error"
        ]
        self.assertEqual(errors, [])

    def test_global_limiter_is_configurable_from_groq_asr_rpm_default_10(self):
        expected = int(os.getenv("GROQ_ASR_RPM", "10"))
        self.assertEqual(main_mod.GROQ_ASR_RPM, expected)
        self.assertIsNotNone(main_mod.asr_global_rate)
        self.assertEqual(main_mod.asr_global_rate.max_calls, expected)
        self.assertEqual(expected, 10)  # GROQ_ASR_RPM is unset in the test environment

    def test_global_limiter_only_gates_languages_routed_to_groq(self):
        room = Room("TST456")
        peer_vi = Peer(FakeWS(), "vi", client_id="c1")
        peer_ja = Peer(FakeWS(), "ja", client_id="c2")
        room.peers = [peer_vi, peer_ja]
        wav = make_loud_wav()
        audio_rate = SlidingWindow(limit=15, period=60.0, clock=lambda: 0.0)
        global_rate = RateLimiter(
            max_calls=1, period=60.0, clock=lambda: 0.0, sleep=lambda _s: None
        )

        class GroqHTTPStub:
            def __init__(self):
                self.calls = 0

            def post(self, path, **kw):
                self.calls += 1
                return {"text": "こんにちは"}

        http = GroqHTTPStub()
        vi_rec = FakeRecognizer("Xin chào")
        ja_rec = GroqRecognizer(http=http, rpm=10)
        router = PerLanguageRecognizer(
            {"vi": vi_rec, "ja": ja_rec},
            providers={"vi": "tinyasr", "ja": "groq"},
        )
        fallback = FakeRecognizer("Xin chào fallback")
        interp = TwoStepInterpreter(
            FallbackRecognizer(router, fallback), FakeTranslator(), tone="auto"
        )

        async def run():
            await main_mod.handle_audio(room, peer_vi, wav)
            await main_mod.handle_audio(room, peer_vi, wav)
            await main_mod.handle_audio(room, peer_ja, wav)
            await main_mod.handle_audio(room, peer_ja, wav)

        with patch.object(main_mod, "audio_rate", audio_rate), \
             patch.object(main_mod, "asr_global_rate", global_rate), \
             patch.object(main_mod, "interpreter", interp):
            asyncio.run(run())

        # vi (tinyasr route) never consumes the Groq bucket; ja consumes one slot
        # and the next ja request is routed to the fallback interpreter.
        self.assertEqual(vi_rec.calls, 2)
        self.assertEqual(http.calls, 1)
        self.assertEqual(fallback.calls, 1)
        errors = [
            msg
            for peer in (peer_vi, peer_ja)
            for msg in peer.ws.sent
            if msg.get("type") == "error"
        ]
        self.assertEqual(errors, [])


class GlobalBucketReproTests(unittest.TestCase):
    def test_repro_compares_with_and_without_global_bucket_and_delay_is_applied(self):
        common = dict(
            peers=2, per_peer=15, interval_s=4.0, rpm=20,
            use_fallback=True, max_wait=3.0, fallback_latency_ms=1500.0,
        )
        without_bucket = run_simulation(use_global_bucket=False, **common)
        with_bucket = run_simulation(use_global_bucket=True, **common)

        # No shared bucket: per-peer limiters let all 30 requests hit primary.
        self.assertEqual(without_bucket["total_requests"], 30)
        self.assertEqual(without_bucket["primary_calls"], 30)
        self.assertEqual(without_bucket["fallback_calls"], 0)
        self.assertEqual(without_bucket["fallback_rate_pct"], 0.0)

        # Shared bucket caps primary at 20/min and routes the remaining 10 to fallback.
        self.assertEqual(with_bucket["total_requests"], 30)
        self.assertEqual(with_bucket["primary_calls"], 20)
        self.assertEqual(with_bucket["fallback_calls"], 10)
        self.assertAlmostEqual(with_bucket["fallback_rate_pct"], 33.33, places=2)
        # Simulated fallback latency must reflect 1500 ms, not a fake 0 ms.
        self.assertGreaterEqual(with_bucket["latency_ms"]["p90"], 1500.0)
        self.assertGreaterEqual(with_bucket["latency_ms"]["max"], 1500.0)
        self.assertLess(with_bucket["latency_ms"]["max"], 1600.0)
        self.assertGreater(with_bucket["latency_ms"]["mean"], 0.0)

    def test_repro_cli_rejects_non_positive_fallback_latency(self):
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                repro_main(["--fallback", "--fallback-latency-ms", "0"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
