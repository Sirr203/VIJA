"""Bidirectional conversation translation server (Vietnamese <-> Japanese)."""
import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Automatically load environment variables from .env
load_dotenv()

from app.audio import analyze_wav
from app.rooms import LANG_NAMES, Peer, Room, RoomManager
from app.security import (
    SlidingWindow,
    client_ip,
    password_ok,
    read_hello,
)
from app.services.factory import build_interpreter
from app.services.groq import DEFAULT_ASR_RPM
from app.services.limits import RateLimiter, WaitTooLong
from app.services.prompts import normalize_tone
from app.services.routing import provider_uses_groq, uses_groq_asr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("google_genai.models").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("vija")

MAX_AUDIO_BYTES = 5 * 1024 * 1024
MIN_SPEECH_S = float(os.getenv("MIN_SPEECH_S", "0.4"))
MIN_SPEECH_DBFS = float(os.getenv("MIN_SPEECH_DBFS", "-48"))
MAX_AUDIO_S = float(os.getenv("MAX_AUDIO_S", "30"))
# AUDIO_PER_MIN is a per-peer anti-spam limit. GROQ_ASR_RPM is a separate
# process-wide admission cap shared by every peer/room before a Groq ASR
# request is invoked, so multiple peers cannot collectively queue more than
# GROQ_ASR_RPM Groq ASR requests per minute. Default 10 matches the observed
# Groq free-tier Whisper limit (10 RPM; 100 RPD is enforced by the API).
AUDIO_PER_MIN = int(os.getenv("AUDIO_PER_MIN", "15"))
GROQ_ASR_RPM = int(os.getenv("GROQ_ASR_RPM", str(DEFAULT_ASR_RPM)))
AUTH_MAX_FAILS = int(os.getenv("AUTH_MAX_FAILS", "5"))
AUTH_FAIL_WINDOW_S = float(os.getenv("AUTH_FAIL_WINDOW_S", "600"))
MAX_ROOMS = int(os.getenv("MAX_ROOMS", "20"))
ROOM_IDLE_TTL_S = float(os.getenv("ROOM_IDLE_TTL_S", "300"))

STATIC = Path(__file__).parent / "static"

rooms = RoomManager(max_rooms=MAX_ROOMS, idle_ttl_s=ROOM_IDLE_TTL_S)
try:
    interpreter = build_interpreter()
except Exception as exc:
    log.warning("Interpreter not initialized at startup: %s", exc)
    interpreter = None
_interp_lock = asyncio.Lock()
auth_failures = SlidingWindow(limit=AUTH_MAX_FAILS, period=AUTH_FAIL_WINDOW_S)
audio_rate = SlidingWindow(limit=AUDIO_PER_MIN, period=60.0)
# Shared across all peers and rooms in this process; enforces the provider-wide
# Groq ASR RPM budget before a request reaches the interpreter/GroqRecognizer.
asr_global_rate = (
    RateLimiter(max_calls=GROQ_ASR_RPM, period=60.0)
    if provider_uses_groq(os.getenv("ASR_PROVIDER", "groq"))
    else None
)


def _access_password() -> str:
    return os.getenv("ACCESS_PASSWORD", "")


def _trust_proxy() -> bool:
    return os.getenv("TRUST_PROXY", "0") == "1"


def _require_password() -> bool:
    return os.getenv("REQUIRE_PASSWORD", "0") == "1" or bool(os.getenv("RENDER"))


def _fallback_only_interpreter(interp):
    """Build a TwoStepInterpreter using only the configured ASR fallback."""
    recognizer = getattr(interp, "recognizer", None)
    secondary = getattr(recognizer, "secondary", None)
    translator = getattr(interp, "translator", None)
    if secondary is None or translator is None:
        return None
    from app.services.pipeline import TwoStepInterpreter
    return TwoStepInterpreter(secondary, translator, tone=getattr(interp, "tone", None))


def _language_uses_groq(interp, language: str) -> bool:
    """Whether the primary ASR path for this language is Groq (needs shared cap)."""
    if not hasattr(interp, "recognizer"):
        return True  # lightweight test doubles with no recognizer: gate all audio
    return uses_groq_asr(getattr(interp, "recognizer", None), language)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if _require_password() and not _access_password():
        raise RuntimeError(
            "ACCESS_PASSWORD is required when REQUIRE_PASSWORD=1 or running on Render."
        )
    if not _access_password():
        log.warning("WARNING: ACCESS_PASSWORD is not set. Anyone can connect without a password!")

    stop_event = asyncio.Event()

    async def cleanup_loop():
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=60.0)
            except asyncio.TimeoutError:
                rooms.purge_expired()

    task = asyncio.create_task(cleanup_loop())
    try:
        yield
    finally:
        stop_event.set()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="vija", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_JOIN_ERRORS = {
    "invalid_code": "Mã phòng không hợp lệ. / ルームコードが無効です。",
    "room_not_found": "Phòng không tồn tại hoặc đã đóng. / ルームが見つからないか終了しました。",
    "room_full": "Phòng đã đủ 2 người. / このルームは満員です。",
    "lang_taken": "Ngôn ngữ này đã có người chọn trong phòng. / この言語はすでに他の参加者が使用中です。",
    "max_rooms": "Hệ thống đã đạt giới hạn số phòng tối đa. / 同時ルーム数の上限に達しました。",
}


def _check_http_auth(request: Request) -> JSONResponse | None:
    ip = client_ip(request.headers, request.client.host if request.client else None, _trust_proxy())
    if auth_failures.count(ip) >= AUTH_MAX_FAILS:
        return JSONResponse(
            status_code=429,
            content={
                "code": "auth_locked",
                "detail": "Quá nhiều lần thử sai, vui lòng đợi một lát. / 試行回数が上限を超えました。しばらくお待ちください。",
            },
        )
    token = request.headers.get("x-access-password")
    if token is None:
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not password_ok(_access_password(), token):
        auth_failures.add(ip)
        return JSONResponse(
            status_code=401,
            content={
                "code": "invalid_password",
                "detail": "Mật khẩu không đúng. / パスワードが正しくありません。",
            },
        )
    return None


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/handsfree.js")
async def handsfree_js():
    return FileResponse(STATIC / "handsfree.js", media_type="application/javascript")


@app.get("/health")
@app.get("/healthz")
async def health():
    asr_provider = os.getenv("ASR_PROVIDER", "groq")
    asr_model = (
        getattr(getattr(interpreter, "recognizer", None), "model", None)
        or os.getenv("GROQ_ASR_MODEL")
        or os.getenv("ASR_MODEL")
        or "whisper-large-v3"
    )
    mt_provider = os.getenv("MT_PROVIDER", "groq")
    mt_obj = getattr(interpreter, "translator", None)
    mt_model = (
        getattr(mt_obj, "model", None)
        or os.getenv("GROQ_MT_MODEL")
        or os.getenv("MT_MODEL")
        or "openai/gpt-oss-120b"
    )
    asr_fallback = os.getenv("ASR_FALLBACK", "none")
    mt_fallback = os.getenv("MT_FALLBACK", "none")

    room_list = rooms.list_rooms()
    return {
        "ok": True,
        "asr_provider": asr_provider,
        "asr_model": asr_model,
        "asr_fallback": asr_fallback,
        "mt_provider": mt_provider,
        "mt_model": mt_model,
        "mt_fallback": mt_fallback,
        "has_password": bool(_access_password()),
        "rooms_count": len(room_list),
        "online_count": sum(r["count"] for r in room_list),
    }


@app.get("/api/rooms")
async def list_rooms(request: Request):
    err = _check_http_auth(request)
    if err is not None:
        return err
    return {"rooms": rooms.list_rooms(), "max_rooms": rooms.max_rooms}


@app.post("/api/rooms")
async def create_room(request: Request):
    err = _check_http_auth(request)
    if err is not None:
        return err
    room = rooms.create()
    if room is None:
        return JSONResponse(
            status_code=503,
            content={"code": "max_rooms", "detail": _JOIN_ERRORS["max_rooms"]},
        )
    return JSONResponse(status_code=201, content={"code": room.code})


async def handle_audio(room: Room, peer: Peer, audio: bytes) -> None:
    other = room.other(peer)
    if other is None:
        await peer.send({
            "type": "error",
            "code": "waiting_peer",
            "text": "Đang chờ người kia kết nối. / 相手の接続を待っています。",
        })
        return

    if len(audio) > MAX_AUDIO_BYTES:
        await peer.send({
            "type": "error",
            "code": "audio_too_large",
            "text": "Đoạn ghi âm vượt quá giới hạn 5 MB. / 音声サイズが上限（5MB）を超えています。",
        })
        return

    if not audio_rate.allow(peer):
        await peer.send({
            "type": "error",
            "code": "rate_limited",
            "text": "Bạn gửi quá nhanh, vui lòng đợi một chút. / 送信回数が多すぎます。少しお待ちください。",
        })
        return

    duration, level = await asyncio.to_thread(analyze_wav, audio)
    log.info("audio %.1fs %.1f dBFS", duration, level)
    if duration > MAX_AUDIO_S:
        await peer.send({
            "type": "error",
            "code": "audio_too_long",
            "text": "Đoạn ghi âm quá dài. / 音声が長すぎます。",
        })
        return
    if duration < MIN_SPEECH_S or level < MIN_SPEECH_DBFS:
        await peer.send({
            "type": "status",
            "code": "no_speech",
            "text": "Không nghe thấy giọng nói. / 音声が検出されませんでした。",
        })
        return

    await peer.send({"type": "status", "code": "processing", "text": "Đang xử lý... / 処理中..."})
    try:
        global interpreter
        if interpreter is None:
            async with _interp_lock:
                if interpreter is None:
                    interpreter = build_interpreter()
        target = interpreter
        if asr_global_rate is not None and _language_uses_groq(
            interpreter, LANG_NAMES[peer.lang]
        ):
            try:
                # Fail fast when the process-wide Groq ASR budget is exhausted;
                # route to the configured ASR fallback when one exists.
                await asyncio.to_thread(asr_global_rate.acquire, 0.0)
            except WaitTooLong:
                fallback_interp = _fallback_only_interpreter(interpreter)
                if fallback_interp is None:
                    raise
                target = fallback_interp
                log.warning(
                    "Global ASR rate limit reached (GROQ_ASR_RPM=%d); using fallback ASR",
                    GROQ_ASR_RPM,
                )
        result = await asyncio.to_thread(
            target.interpret, audio, "audio/wav",
            LANG_NAMES[peer.lang], LANG_NAMES[other.lang], room.context(),
            tone=peer.tone,
        )
    except Exception as exc:
        if isinstance(exc, WaitTooLong) or getattr(exc, "code", None) == 429:
            log.warning("API rate limit (429): %s", exc)
            retry_after = getattr(exc, "retry_after", None)
            secs = max(1, int(round(retry_after))) if retry_after else None
            hint_vi = f" sau khoảng {secs} giây" if secs else " sau một lát"
            hint_ja = f"約{secs}秒" if secs else "しばらく"
            await peer.send({
                "type": "error",
                "code": "api_rate_limit",
                "text": (
                    f"Hệ thống AI đang quá tải (hết hạn mức), vui lòng thử lại{hint_vi}. / "
                    f"AIの利用制限（429）に達しました。{hint_ja}待ってからもう一度お試しください。"
                ),
            })
            return
        log.exception("pipeline failed: %s", exc)
        await peer.send({
            "type": "error",
            "code": "processing_error",
            "text": "Lỗi xử lý, vui lòng thử lại. / 処理エラーが発生しました。もう一度お試しください。",
        })
        return
    if not result.original:
        await peer.send({
            "type": "status",
            "code": "no_speech",
            "text": "Không nghe thấy giọng nói. / 音声が検出されませんでした。",
        })
        return

    log.info("room=%s %s->%s timings_ms=%s", room.code, peer.lang, other.lang, result.timings_ms)
    room.remember(result.original)
    await room.broadcast({
        "type": "message",
        "id": uuid.uuid4().hex[:8],
        "speaker": peer.lang,
        "original": result.original,
        "translated": result.translated,
        "timings_ms": result.timings_ms,
    })
    await peer.send({"type": "status", "code": "done", "text": ""})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket, room: str = "", lang: str = "vi", reconnect: int = 0):
    await ws.accept()
    ip = client_ip(ws.headers, ws.client.host if ws.client else None, _trust_proxy())

    # 1. Check if IP is currently rate-limited/locked
    if auth_failures.count(ip) >= AUTH_MAX_FAILS:
        await ws.send_json({
            "type": "fatal",
            "code": "auth_locked",
            "text": "Quá nhiều lần thử sai, vui lòng đợi một lát. / 試行回数が上限を超えました。しばらくお待ちください。",
        })
        await ws.close()
        return

    # 2. Check valid language
    if lang not in LANG_NAMES:
        await ws.send_json({
            "type": "fatal",
            "code": "invalid_lang",
            "text": "Ngôn ngữ không hợp lệ (chọn 'vi' hoặc 'ja'). / 無効な言語です（'vi' または 'ja'）。",
        })
        await ws.close()
        return

    # 3. Read first hello message
    hello = await read_hello(ws)
    if not hello:
        await ws.send_json({
            "type": "fatal",
            "code": "invalid_hello",
            "text": "Yêu cầu kết nối không hợp lệ. / 接続リクエストが無効です。",
        })
        await ws.close()
        return

    # 4. Check password token
    token = hello.get("token")
    if not password_ok(_access_password(), token):
        auth_failures.add(ip)
        await ws.send_json({
            "type": "fatal",
            "code": "invalid_password",
            "text": "Mật khẩu không đúng. / パスワードが正しくありません。",
        })
        await ws.close()
        return

    raw_cid = hello.get("clientId")
    cid = raw_cid.strip() if isinstance(raw_cid, str) else ""
    if not cid or len(cid) > 128:
        cid = f"_anon_{uuid.uuid4().hex}"

    # 5. Synchronous room validation and join (no await between check and add)
    raw_tone = hello.get("tone")
    tone = normalize_tone(raw_tone) if raw_tone is not None else None
    peer = Peer(ws, lang, client_id=cid, tone=tone)
    res = rooms.join(room, peer, allow_create=bool(reconnect))
    if not res.ok or res.room is None:
        err_code = res.error or "room_not_found"
        await ws.send_json({
            "type": "fatal",
            "code": err_code,
            "text": _JOIN_ERRORS.get(err_code, "Không thể vào phòng. / 入室できませんでした。"),
        })
        await ws.close()
        return

    joined_room = res.room
    if res.replaced is not None:
        await res.replaced.send({
            "type": "fatal",
            "code": "session_replaced",
            "text": "Phiên kết nối đã được thay thế. / 接続が新しいセッションに置き換えられました。",
        })
        try:
            await res.replaced.ws.close()
        except Exception:
            pass

    log.info("join room=%s lang=%s ip=%s", joined_room.code, lang, ip)
    await joined_room.broadcast({
        "type": "presence",
        "code": joined_room.code,
        "count": len(joined_room.peers),
        "langs": joined_room.langs(),
    })
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await handle_audio(joined_room, peer, msg["bytes"])
    finally:
        audio_rate.forget(peer)
        removed = rooms.leave(joined_room, peer)
        log.info("leave room=%s lang=%s", joined_room.code, lang)
        if removed and joined_room.peers:
            await joined_room.broadcast({
                "type": "presence",
                "code": joined_room.code,
                "count": len(joined_room.peers),
                "langs": joined_room.langs(),
            })


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
