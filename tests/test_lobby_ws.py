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
from app.services.groq import ApiError
from app.services.limits import WaitTooLong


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


class LobbyAndRoomApiTests(unittest.TestCase):
    def setUp(self):
        self.now = [0.0]
        self.rooms = RoomManager(max_rooms=20, idle_ttl_s=300.0, clock=lambda: self.now[0])
        self.auth_failures = SlidingWindow(limit=main_mod.AUTH_MAX_FAILS, period=600.0, clock=lambda: self.now[0])
        self.audio_rate = SlidingWindow(limit=15, period=60.0, clock=lambda: self.now[0])
        # Enter the TestClient context so every websocket session shares one
        # event loop (as in production); otherwise cross-peer broadcasts can
        # race between separate portal loops.
        self._exit_stack = contextlib.ExitStack()
        # Keep the process-wide ASR limiter out of these WS behavior tests so
        # repeated/in-order runs cannot exhaust its budget.
        self._exit_stack.enter_context(patch.object(main_mod, "asr_global_rate", None))
        self.client = self._exit_stack.enter_context(TestClient(main_mod.app))

    def tearDown(self):
        self._exit_stack.close()

    def test_health_requires_no_password(self):
        with patch.dict(os.environ, {"ACCESS_PASSWORD": "secret"}):
            res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["has_password"])
        self.assertNotIn("secret", res.text)

    def test_rooms_api_requires_password_and_creates_lists_rooms(self):
        with patch.object(main_mod, "rooms", self.rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": "pass123"}):
            # Missing / wrong password -> 401
            self.assertEqual(self.client.get("/api/rooms").status_code, 401)
            self.assertEqual(
                self.client.post("/api/rooms", headers={"X-Access-Password": "wrong"}).status_code,
                401,
            )

            # Correct password -> create & list
            res_create = self.client.post("/api/rooms", headers={"X-Access-Password": "pass123"})
            self.assertEqual(res_create.status_code, 201)
            code = res_create.json()["code"]
            self.assertEqual(len(code), 6)

            res_list = self.client.get("/api/rooms", headers={"Authorization": "Bearer pass123"})
            self.assertEqual(res_list.status_code, 200)
            self.assertEqual(len(res_list.json()["rooms"]), 1)
            self.assertEqual(res_list.json()["rooms"][0]["code"], code)

    def test_create_join_reject_duplicate_and_leave_deletes_room(self):
        with patch.object(main_mod, "rooms", self.rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": "pw"}):
            code = self.client.post("/api/rooms", headers={"X-Access-Password": "pw"}).json()["code"]

            with self.client.websocket_connect(f"/ws?room={code}&lang=vi") as ws_vi:
                ws_vi.send_json({"type": "hello", "token": "pw", "clientId": "c-vi"})
                p1 = ws_vi.receive_json()
                self.assertEqual(p1["type"], "presence")
                self.assertEqual(p1["count"], 1)

                # Another clientId trying same language is rejected without kicking ws_vi
                with self.client.websocket_connect(f"/ws?room={code}&lang=vi") as ws_dup:
                    ws_dup.send_json({"type": "hello", "token": "pw", "clientId": "c-other"})
                    err = ws_dup.receive_json()
                    self.assertEqual(err["type"], "fatal")
                    self.assertEqual(err["code"], "lang_taken")

                # Second peer with ja joins successfully
                with self.client.websocket_connect(f"/ws?room={code}&lang=ja") as ws_ja:
                    ws_ja.send_json({"type": "hello", "token": "pw", "clientId": "c-ja"})
                    p2_vi = ws_vi.receive_json()
                    p2_ja = ws_ja.receive_json()
                    self.assertEqual(p2_vi["count"], 2)
                    self.assertEqual(p2_ja["count"], 2)

                # After ws_ja leaves, ws_vi receives presence 1/2
                p_after_ja_left = ws_vi.receive_json()
                self.assertEqual(p_after_ja_left["count"], 1)

            # After both leave, room is automatically deleted
            res_list = self.client.get("/api/rooms", headers={"X-Access-Password": "pw"})
            self.assertEqual(res_list.json()["rooms"], [])

    def test_same_client_id_replaces_old_ws_connection(self):
        with patch.object(main_mod, "rooms", self.rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": "pw"}):
            code = self.client.post("/api/rooms", headers={"X-Access-Password": "pw"}).json()["code"]

            with self.client.websocket_connect(f"/ws?room={code}&lang=vi") as ws_old:
                ws_old.send_json({"type": "hello", "token": "pw", "clientId": "tab-1"})
                self.assertEqual(ws_old.receive_json()["count"], 1)

                with self.client.websocket_connect(f"/ws?room={code}&lang=vi") as ws_new:
                    ws_new.send_json({"type": "hello", "token": "pw", "clientId": "tab-1"})
                    old_msg = ws_old.receive_json()
                    self.assertEqual(old_msg["type"], "fatal")
                    self.assertEqual(old_msg["code"], "session_replaced")
                    new_msg = ws_new.receive_json()
                    self.assertEqual(new_msg["type"], "presence")
                    self.assertEqual(new_msg["count"], 1)

    def test_max_rooms_and_idle_ttl_via_api(self):
        small_rooms = RoomManager(max_rooms=1, idle_ttl_s=300.0, clock=lambda: self.now[0])
        with patch.object(main_mod, "rooms", small_rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": "pw"}):
            r1 = self.client.post("/api/rooms", headers={"X-Access-Password": "pw"})
            self.assertEqual(r1.status_code, 201)
            r2 = self.client.post("/api/rooms", headers={"X-Access-Password": "pw"})
            self.assertEqual(r2.status_code, 503)

            # After 5 minutes (300s) with no WS join, room is purged and creating succeeds again
            self.now[0] = 300.0
            r3 = self.client.post("/api/rooms", headers={"X-Access-Password": "pw"})
            self.assertEqual(r3.status_code, 201)
            self.assertNotEqual(r1.json()["code"], r3.json()["code"])

    def test_trust_proxy_locks_real_xff_ip_on_password_failures(self):
        with patch.object(main_mod, "rooms", self.rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": "secret", "TRUST_PROXY": "1"}):
            attacker_headers = {
                "X-Access-Password": "bad",
                "X-Forwarded-For": "203.0.113.50, 10.0.0.1",
            }
            for _ in range(main_mod.AUTH_MAX_FAILS):
                res = self.client.get("/api/rooms", headers=attacker_headers)
                self.assertEqual(res.status_code, 401)

            # Attacker IP is now locked on both HTTP and WebSocket even with right password
            locked_http = self.client.get(
                "/api/rooms",
                headers={"X-Access-Password": "secret", "X-Forwarded-For": "203.0.113.50, 10.0.0.2"},
            )
            self.assertEqual(locked_http.status_code, 429)

            with self.client.websocket_connect(
                "/ws?room=ABC234&lang=vi",
                headers={"X-Forwarded-For": "203.0.113.50"},
            ) as ws_locked:
                msg = ws_locked.receive_json()
                self.assertEqual(msg["type"], "fatal")
                self.assertEqual(msg["code"], "auth_locked")

            # Another real client IP behind the same proxy is NOT locked
            ok_other = self.client.get(
                "/api/rooms",
                headers={"X-Access-Password": "secret", "X-Forwarded-For": "198.51.100.9, 10.0.0.1"},
            )
            self.assertEqual(ok_other.status_code, 200)

    def test_require_password_blocks_startup_when_empty(self):
        with patch.dict(os.environ, {"REQUIRE_PASSWORD": "1", "ACCESS_PASSWORD": ""}):
            with self.assertRaises(RuntimeError):
                with TestClient(main_mod.app):
                    pass

        with patch.dict(os.environ, {"RENDER": "true", "ACCESS_PASSWORD": ""}):
            with self.assertRaises(RuntimeError):
                with TestClient(main_mod.app):
                    pass

    def test_max_audio_bytes_rejected(self):
        with patch.object(main_mod, "rooms", self.rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.object(main_mod, "audio_rate", self.audio_rate), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": "pw"}):
            code = self.client.post("/api/rooms", headers={"X-Access-Password": "pw"}).json()["code"]
            with self.client.websocket_connect(f"/ws?room={code}&lang=vi") as ws_vi, \
                 self.client.websocket_connect(f"/ws?room={code}&lang=ja") as ws_ja:
                # Finish peer 1's handshake before peer 2 joins so presence
                # broadcasts from the two connections cannot interleave.
                ws_vi.send_json({"type": "hello", "token": "pw", "clientId": "c1"})
                self.assertEqual(ws_vi.receive_json()["count"], 1)
                ws_ja.send_json({"type": "hello", "token": "pw", "clientId": "c2"})
                self.assertEqual(ws_vi.receive_json()["count"], 2)
                self.assertEqual(ws_ja.receive_json()["count"], 2)

                oversized = b"\x00" * (main_mod.MAX_AUDIO_BYTES + 1)
                ws_vi.send_bytes(oversized)
                err = ws_vi.receive_json()
                self.assertEqual(err["type"], "error")
                self.assertEqual(err["code"], "audio_too_large")

    def test_groq_429_and_wait_too_long_send_friendly_error(self):
        class FakeRateLimitInterp:
            def __init__(self, exc):
                self.exc = exc

            def interpret(self, *args, **kwargs):
                raise self.exc

        wav = make_loud_wav()
        with patch.object(main_mod, "rooms", self.rooms), \
             patch.object(main_mod, "auth_failures", self.auth_failures), \
             patch.object(main_mod, "audio_rate", self.audio_rate), \
             patch.dict(os.environ, {"ACCESS_PASSWORD": "pw"}):
            code = self.client.post("/api/rooms", headers={"X-Access-Password": "pw"}).json()["code"]
            with self.client.websocket_connect(f"/ws?room={code}&lang=vi") as ws_vi, \
                 self.client.websocket_connect(f"/ws?room={code}&lang=ja") as ws_ja:
                # Finish peer 1's handshake before peer 2 joins so presence
                # broadcasts from the two connections cannot interleave.
                ws_vi.send_json({"type": "hello", "token": "pw", "clientId": "c1"})
                self.assertEqual(ws_vi.receive_json()["count"], 1)
                ws_ja.send_json({"type": "hello", "token": "pw", "clientId": "c2"})
                self.assertEqual(ws_vi.receive_json()["count"], 2)
                self.assertEqual(ws_ja.receive_json()["count"], 2)

                with patch.object(main_mod, "interpreter", FakeRateLimitInterp(ApiError(429, "limit", retry_after="4"))):
                    ws_vi.send_bytes(wav)
                    status = ws_vi.receive_json()
                    self.assertEqual(status["type"], "status")
                    err = ws_vi.receive_json()
                    self.assertEqual(err["type"], "error")
                    self.assertEqual(err["code"], "api_rate_limit")
                    self.assertIn("4", err["text"])

                with patch.object(main_mod, "interpreter", FakeRateLimitInterp(WaitTooLong("busy"))):
                    ws_vi.send_bytes(wav)
                    self.assertEqual(ws_vi.receive_json()["type"], "status")
                    err2 = ws_vi.receive_json()
                    self.assertEqual(err2["code"], "api_rate_limit")

                # Normal interpretation succeeds and sends status code="done"
                class FakeOkInterp:
                    def interpret(self, *args, **kwargs):
                        return Interpretation("Xin chào", "こんにちは", {"asr": 10, "mt": 10, "total": 20})

                with patch.object(main_mod, "interpreter", FakeOkInterp()):
                    ws_vi.send_bytes(wav)
                    self.assertEqual(ws_vi.receive_json()["code"], "processing")
                    msg_vi = ws_vi.receive_json()
                    msg_ja = ws_ja.receive_json()
                    self.assertEqual(msg_vi["type"], "message")
                    self.assertEqual(msg_ja["translated"], "こんにちは")
                    done = ws_vi.receive_json()
                    self.assertEqual(done["code"], "done")


if __name__ == "__main__":
    unittest.main()
