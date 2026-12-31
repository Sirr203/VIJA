"""Reproduce shared Groq ASR quota contention with 2 peers (virtual clock).

Scenario: 2 peers each send 15 utterances/minute (per-peer AUDIO_PER_MIN=15,
4s apart), sharing a GROQ_ASR_RPM=10 quota (default; override with --rpm).

Modes:
  * --global-bucket (default): one process-wide RateLimiter(rpm, 60s) gates
    every peer before the primary recognizer. Excess requests either wait for
    the window to roll (no fallback) or fall back after max_wait (fallback on).
  * --no-global-bucket: no shared app-level bucket; each peer has its own
    per-peer GroqRecognizer limiter (15 <= rpm when rpm >= 15), so all 30
    requests hit the primary provider.

This is a deterministic virtual-clock simulation with a fake HTTP client that
returns instantly and a fake fallback recognizer whose configured latency is
simulated by advancing the virtual clock. It is NOT a real network/model
latency measurement.

Usage:
    python scripts/repro_asr_quota.py
    python scripts/repro_asr_quota.py --fallback --max-wait 3 --fallback-latency-ms 1500
    python scripts/repro_asr_quota.py --no-global-bucket --fallback --fallback-latency-ms 1500
"""
import argparse
import json
import statistics
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.base import SpeechRecognizer
from app.services.fallback import FallbackRecognizer
from app.services.groq import GroqRecognizer
from app.services.limits import RateLimiter, WaitTooLong


class FakeHTTP:
    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def post(self, path, **kwargs):
        with self._lock:
            self.calls += 1
        return {"text": "xin chào", "segments": []}


class VirtualClock:
    """Minimal virtual-time scheduler for sleeping worker threads."""

    def __init__(self, workers: int):
        self.cond = threading.Condition()
        self.now = 0.0
        self.active = workers
        self.waiting: dict[int, float] = {}

    def clock(self) -> float:
        with self.cond:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self.cond:
            target = self.now + seconds
        self.sleep_until(target)

    def sleep_until(self, target: float) -> None:
        with self.cond:
            if self.now >= target - 1e-9:
                return
            tid = threading.get_ident()
            self.waiting[tid] = target
            self.active -= 1
            try:
                while self.now < target - 1e-9:
                    if self.active == 0:
                        nxt = min(self.waiting.values())
                        if nxt > self.now:
                            self.now = nxt
                        self.cond.notify_all()
                        self.cond.wait(timeout=0.002)
                    else:
                        self.cond.wait(timeout=0.02)
            finally:
                self.waiting.pop(tid, None)
                self.active += 1
                self.cond.notify_all()

    def finish(self) -> None:
        with self.cond:
            self.active -= 1
            self.cond.notify_all()


class FakeFastRecognizer(SpeechRecognizer):
    """Simulated fallback ASR; its delay advances the virtual clock."""

    def __init__(self, clock: VirtualClock, delay_s: float = 0.0):
        self.clock = clock
        self.delay_s = delay_s
        self.calls = 0
        self._lock = threading.Lock()

    def transcribe(self, audio: bytes, mime: str, language: str) -> str:
        with self._lock:
            self.calls += 1
        if self.delay_s:
            self.clock.sleep(self.delay_s)
        return "xin chào"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def run_simulation(
    peers: int = 2,
    per_peer: int = 15,
    interval_s: float = 4.0,
    rpm: int = 10,
    use_fallback: bool = False,
    max_wait: float | None = 3.0,
    fallback_latency_ms: float = 1500.0,
    use_global_bucket: bool = True,
) -> dict:
    clock = VirtualClock(workers=peers)
    fake_http = FakeHTTP()
    effective_max_wait = max_wait if use_fallback else None
    secondary = FakeFastRecognizer(clock, delay_s=fallback_latency_ms / 1000.0)

    global_limiter = None
    peer_recognizers = None
    if use_global_bucket:
        # One shared bucket for every peer, replacing the provider limiter as
        # the source of truth in this simulation.
        global_limiter = RateLimiter(rpm, period=60.0, clock=clock.clock, sleep=clock.sleep)
        primary = GroqRecognizer(
            http=fake_http, model="whisper-large-v3", rpm=10**9, max_wait=None
        )
        primary._limiter = RateLimiter(
            10**9, period=60.0, clock=clock.clock, sleep=clock.sleep
        )
    else:
        # No global bucket: each peer has its own per-peer recognizer limiter.
        primary = None
        peer_recognizers = []
        for _ in range(peers):
            recognizer = GroqRecognizer(
                http=fake_http, model="whisper-large-v3", rpm=rpm, max_wait=effective_max_wait
            )
            recognizer._limiter = RateLimiter(
                rpm, period=60.0, clock=clock.clock, sleep=clock.sleep
            )
            if use_fallback:
                recognizer = FallbackRecognizer(recognizer, secondary)
            peer_recognizers.append(recognizer)

    results: list[dict] = []
    lock = threading.Lock()
    global_rejections = [0]
    rejection_lock = threading.Lock()

    def peer_worker(peer_idx: int) -> None:
        try:
            for i in range(per_peer):
                clock.sleep_until(i * interval_s)
                t0 = clock.clock()
                err = ""
                try:
                    if global_limiter is not None:
                        try:
                            global_limiter.acquire(effective_max_wait)
                        except WaitTooLong:
                            with rejection_lock:
                                global_rejections[0] += 1
                            if not use_fallback:
                                raise
                            secondary.transcribe(b"RIFF", "audio/wav", "Vietnamese")
                        else:
                            primary.transcribe(b"RIFF", "audio/wav", "Vietnamese")
                    else:
                        peer_recognizers[peer_idx].transcribe(b"RIFF", "audio/wav", "Vietnamese")
                except Exception as exc:  # pragma: no cover - diagnostic only
                    err = f"{type(exc).__name__}: {exc}"
                t1 = clock.clock()
                with lock:
                    results.append({
                        "peer": peer_idx,
                        "seq": i,
                        "arrival_s": round(t0, 3),
                        "done_s": round(t1, 3),
                        "latency_ms": round((t1 - t0) * 1000.0, 1),
                        "error": err,
                    })
        finally:
            clock.finish()

    threads = [threading.Thread(target=peer_worker, args=(i,)) for i in range(peers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    if any(t.is_alive() for t in threads):
        raise RuntimeError("simulation deadlocked")

    latencies = [r["latency_ms"] for r in results]
    waited = [r["latency_ms"] for r in results if r["latency_ms"] > 1.0]
    total = len(results)
    fallback_calls = secondary.calls
    return {
        "config": {
            "peers": peers,
            "per_peer": per_peer,
            "interval_s": interval_s,
            "rpm": rpm,
            "use_fallback": use_fallback,
            "max_wait": effective_max_wait,
            "fallback_latency_ms": fallback_latency_ms,
            "use_global_bucket": use_global_bucket,
        },
        "total_requests": total,
        "primary_calls": fake_http.calls,
        "fallback_calls": fallback_calls,
        "fallback_rate_pct": round(fallback_calls / total * 100.0, 2) if total else 0.0,
        "global_bucket_rejections": global_rejections[0],
        "waited_requests": len(waited),
        "latency_ms": {
            "median": round(statistics.median(latencies), 1),
            "p90": round(percentile(latencies, 90), 1),
            "max": round(max(latencies), 1),
            "mean": round(statistics.mean(latencies), 1),
        },
        "errors": [r["error"] for r in results if r["error"]],
        "samples": results,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--peers", type=int, default=2)
    ap.add_argument("--per-peer", type=int, default=15)
    ap.add_argument("--interval", type=float, default=4.0)
    ap.add_argument("--rpm", type=int, default=10)
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--max-wait", type=float, default=3.0)
    ap.add_argument("--fallback-latency-ms", type=float, default=1500.0)
    bucket_group = ap.add_mutually_exclusive_group()
    bucket_group.add_argument(
        "--global-bucket", dest="use_global_bucket", action="store_true",
        help="enable the shared process-wide ASR bucket (default)",
    )
    bucket_group.add_argument(
        "--no-global-bucket", dest="use_global_bucket", action="store_false",
        help="disable the shared bucket (per-peer limiters only)",
    )
    ap.set_defaults(use_global_bucket=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.fallback_latency_ms <= 0:
        ap.error("--fallback-latency-ms must be > 0 (e.g. 1500)")

    out = run_simulation(
        peers=args.peers,
        per_peer=args.per_peer,
        interval_s=args.interval,
        rpm=args.rpm,
        use_fallback=args.fallback,
        max_wait=args.max_wait,
        fallback_latency_ms=args.fallback_latency_ms,
        use_global_bucket=args.use_global_bucket,
    )
    out.pop("samples", None)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    cfg = out["config"]
    print("ASR quota contention simulation (virtual clock; NOT real network/model latency)")
    print(f"  peers={cfg['peers']} x {cfg['per_peer']} req ({cfg['interval_s']}s apart), shared RPM={cfg['rpm']}")
    print(
        f"  global_bucket={'ON' if cfg['use_global_bucket'] else 'OFF'} "
        f"fallback={'ON' if cfg['use_fallback'] else 'OFF'} max_wait={cfg['max_wait']} "
        f"fallback_latency_ms={cfg['fallback_latency_ms']}"
    )
    print(
        f"  total={out['total_requests']} primary={out['primary_calls']} "
        f"fallback={out['fallback_calls']} fallback_rate={out['fallback_rate_pct']:.2f}% "
        f"global_bucket_rejections={out['global_bucket_rejections']} "
        f"waited(>1ms)={out['waited_requests']}"
    )
    print(f"  latency ms: median={out['latency_ms']['median']} "
          f"p90={out['latency_ms']['p90']} max={out['latency_ms']['max']} mean={out['latency_ms']['mean']}")
    if out["errors"]:
        print(f"  errors={len(out['errors'])} first={out['errors'][0]}")


if __name__ == "__main__":
    main()
