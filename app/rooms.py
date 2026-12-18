"""Room and peer session management. No AI/ML dependencies."""
from __future__ import annotations

import re
import secrets
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from fastapi import WebSocket

LANG_NAMES = {"vi": "Vietnamese", "ja": "Japanese"}
ROOM_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ROOM_CODE_LEN = 6
ROOM_CODE_RE = re.compile(r"^[A-Z0-9]{4,12}$")
DEFAULT_MAX_ROOMS = 20
DEFAULT_ROOM_IDLE_TTL_S = 300.0


@dataclass(eq=False)
class Peer:
    ws: WebSocket
    lang: str
    client_id: str = ""
    tone: str | None = None

    async def send(self, data: dict) -> None:
        try:
            await self.ws.send_json(data)
        except Exception:  # Connection already closed
            pass


class Room:
    def __init__(self, code: str, created_at: float = 0.0):
        self.code = code
        self.peers: list[Peer] = []
        self.created_at = created_at
        self._history: deque[str] = deque(maxlen=6)  # Conversation context for translation

    def other(self, peer: Peer) -> Peer | None:
        return next((p for p in self.peers if p is not peer), None)

    def langs(self) -> list[str]:
        return [p.lang for p in self.peers]

    def context(self) -> list[str]:
        return list(self._history)

    def remember(self, text: str) -> None:
        self._history.append(text)

    def to_summary(self) -> dict:
        langs = self.langs()
        return {
            "code": self.code,
            "count": len(self.peers),
            "langs": langs,
            "waiting": len(self.peers) < 2,
        }

    async def broadcast(self, data: dict) -> None:
        for p in list(self.peers):
            await p.send(data)


@dataclass
class JoinResult:
    ok: bool
    room: Room | None = None
    replaced: Peer | None = None
    error: str | None = None


class RoomManager:
    def __init__(
        self,
        max_rooms: int = DEFAULT_MAX_ROOMS,
        idle_ttl_s: float = DEFAULT_ROOM_IDLE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_rooms = max_rooms
        self.idle_ttl_s = idle_ttl_s
        self._clock = clock
        self._rooms: dict[str, Room] = {}

    @staticmethod
    def _normalize_code(code: str) -> str:
        return (code or "").strip().upper()

    def _generate_code(self) -> str:
        for _ in range(100):
            code = "".join(secrets.choice(ROOM_ALPHABET) for _ in range(ROOM_CODE_LEN))
            if code not in self._rooms:
                return code
        raise RuntimeError("Failed to generate unique room code")

    def purge_expired(self) -> int:
        """Delete empty pending rooms whose idle TTL has elapsed."""
        now = self._clock()
        expired = [
            code
            for code, room in self._rooms.items()
            if not room.peers and (now - room.created_at) >= self.idle_ttl_s
        ]
        for code in expired:
            self._rooms.pop(code, None)
        return len(expired)

    def create(self) -> Room | None:
        """Create a new room with a random code, or return None when max_rooms is reached."""
        self.purge_expired()
        if len(self._rooms) >= self.max_rooms:
            return None
        code = self._generate_code()
        room = Room(code, created_at=self._clock())
        self._rooms[code] = room
        return room

    def list_rooms(self) -> list[dict]:
        self.purge_expired()
        return [r.to_summary() for r in self._rooms.values()]

    def get(self, code: str) -> Room | None:
        self.purge_expired()
        return self._rooms.get(self._normalize_code(code))

    def join(self, code: str, peer: Peer, allow_create: bool = False) -> JoinResult:
        """Synchronously validate and join a room (no await inside to avoid race conditions)."""
        self.purge_expired()
        norm = self._normalize_code(code)
        if not ROOM_CODE_RE.match(norm):
            return JoinResult(ok=False, error="invalid_code")

        room = self._rooms.get(norm)
        if room is None:
            if not allow_create:
                return JoinResult(ok=False, error="room_not_found")
            if len(self._rooms) >= self.max_rooms:
                return JoinResult(ok=False, error="max_rooms")
            room = Room(norm, created_at=self._clock())
            self._rooms[norm] = room

        same_lang = next((p for p in room.peers if p.lang == peer.lang), None)
        if same_lang is not None:
            if peer.client_id and same_lang.client_id == peer.client_id:
                room.peers.remove(same_lang)
                room.peers.append(peer)
                return JoinResult(ok=True, room=room, replaced=same_lang)
            return JoinResult(ok=False, error="lang_taken")

        same_client = next((p for p in room.peers if peer.client_id and p.client_id == peer.client_id), None)
        if same_client is not None:
            room.peers.remove(same_client)
            room.peers.append(peer)
            return JoinResult(ok=True, room=room, replaced=same_client)

        if len(room.peers) >= 2:
            return JoinResult(ok=False, error="room_full")

        room.peers.append(peer)
        return JoinResult(ok=True, room=room, replaced=None)

    def leave(self, room: Room, peer: Peer) -> bool:
        removed = False
        if peer in room.peers:
            room.peers.remove(peer)
            removed = True
        if not room.peers and self._rooms.get(room.code) is room:
            self._rooms.pop(room.code, None)
        return removed
