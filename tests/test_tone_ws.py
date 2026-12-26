import contextlib
import io
import math
import os
import struct
import unittest
import wave
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as main_mod
from app.rooms import RoomManager
from app.security import SlidingWindow
from app.services.base import Interpretation


def make_loud_wav(seconds: float = 0.6, rate: int = 16000) -> bytes:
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


class RecordingInterp:
    def __init__(self):
        self.calls = []

    def interpret(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return Interpretation("Xin chào", "こんにちは", {"asr": 1, "mt": 1, "total": 2})


class HelloToneWebSocketTests(unittest.TestCase):
    def setUp(self):
        self.rooms = RoomManager(max_rooms=20, idle_ttl_s=300.0)
        self.auth_failures = SlidingWindow(limit=5, period=600.0)
        self.audio_rate = SlidingWindow(limit=100, period=60.0)
        # Enter the TestClient context so every websocket session shares one
        # event loop (as in production); otherwise cross-peer broadcasts can
        # race between separate portal loops.
        self._exit_stack = contextlib.ExitStack()
        # Keep the process-wide ASR limiter out of these WS behavior tests so
        # repeated/in-order runs cannot exhaust its budget.
        self._exit_stack.enter_context(patch.object(main_mod, "asr_global_rate", None))
        self.client = self._exit_stack.enter_context(TestClient(main_mod.app))
        self.wav = make_loud_wav()

    def tearDown(self):
        self._exit_stack.close()

    def _run_with_hello(self, hello_extra):
        interp = RecordingInterp()
        with patch.object(main_mod, "rooms", self.rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.object(main_mod, "audio_rate", self.audio_rate), \
             patch.object(main_mod, "interpreter", interp), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": ""}):
            code = self.client.post("/api/rooms").json()["code"]
            with self.client.websocket_connect(f"/ws?room={code}&lang=vi") as ws_vi, \
                 self.client.websocket_connect(f"/ws?room={code}&lang=ja") as ws_ja:
                # Finish peer 1's handshake before peer 2 joins so presence
                # broadcasts from the two connections cannot interleave.
                ws_vi.send_json({"type": "hello", "clientId": "c1", **hello_extra})
                self.assertEqual(ws_vi.receive_json()["count"], 1)
                ws_ja.send_json({"type": "hello", "clientId": "c2"})
                self.assertEqual(ws_vi.receive_json()["count"], 2)
                self.assertEqual(ws_ja.receive_json()["count"], 2)

                ws_vi.send_bytes(self.wav)
                self.assertEqual(ws_vi.receive_json()["code"], "processing")
                ws_vi.receive_json()  # message broadcast
                ws_ja.receive_json()
                self.assertEqual(ws_vi.receive_json()["code"], "done")
        return interp.calls

    def test_valid_tone_from_hello_is_passed_to_interpret(self):
        calls = self._run_with_hello({"tone": "polite"})
        self.assertEqual(calls[0][1]["tone"], "polite")

    def test_unknown_tone_falls_back_to_auto(self):
        calls = self._run_with_hello({"tone": "very-rude"})
        self.assertEqual(calls[0][1]["tone"], "auto")

    def test_old_client_without_tone_keeps_default_behavior(self):
        calls = self._run_with_hello({})
        # None lets the interpreter keep its configured TONE (no client override).
        self.assertIsNone(calls[0][1]["tone"])


if __name__ == "__main__":
    unittest.main()
