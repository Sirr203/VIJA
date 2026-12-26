"""Benchmark Vietnamese <-> Japanese machine translation providers.

Measures chrF, per-request latency (median / p90) and peak process RAM.
Each provider runs in its own subprocess so peak RSS values do not blend.

    python bench_mt.py --providers groq,local
    python bench_mt.py --provider local --json-out bench_mt_local.json
    python bench_mt.py --provider groq --limit 5 --pace-groq 2.2

WARNING: data/mt_eval.json is a DRAFT pair set written by an AI, NOT reviewed
by a native speaker and NOT ground truth. chrF scores against these references
are a rough relative signal only, not a translation-quality verdict.

Optional benchmark dependency (not installed by default / Docker):
    pip install -r requirements-bench.txt
"""
import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Ensure UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT / "data" / "mt_eval.json"
DEFAULT_PROVIDERS = "groq,local"
DEFAULT_DIRECTIONS = ("vi-ja", "ja-vi")
# direction -> (source key, reference key, source language name, target language name)
DIRECTION_SPECS = {
    "vi-ja": ("vi", "ja", "Vietnamese", "Japanese"),
    "ja-vi": ("ja", "vi", "Japanese", "Vietnamese"),
}
DEFAULT_PACES = {"groq": 2.2, "local": 0.0}
BENCH_INSTALL_HINT = (
    "Install benchmark-only dependencies with: pip install -r requirements-bench.txt"
)
DRAFT_WARNING = (
    "WARNING: dataset status is draft_unverified — AI-drafted pairs, NOT reviewed "
    "by a native speaker and NOT ground truth. chrF here is only a rough relative "
    "signal; do not cite it as a quality verdict."
)


def load_eval_dataset(path: str | Path = DEFAULT_DATA_PATH) -> dict:
    """Load and validate data/mt_eval.json, preserving its metadata/warnings."""
    data_path = Path(path)
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{data_path}: expected a JSON object")
    pairs = raw.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"{data_path}: expected a non-empty 'pairs' list")
    declared_count = raw.get("count")
    if declared_count is not None and declared_count != len(pairs):
        raise ValueError(
            f"{data_path}: 'count' is {declared_count} but 'pairs' has {len(pairs)} items"
        )
    seen_ids = set()
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError(f"{data_path}: pair #{idx} is not an object")
        for key in ("id", "category", "vi", "ja"):
            value = pair.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{data_path}: pair #{idx} missing non-empty {key!r}")
        if pair["id"] in seen_ids:
            raise ValueError(f"{data_path}: duplicate pair id {pair['id']!r}")
        seen_ids.add(pair["id"])
    raw["_path"] = str(data_path)
    return raw


def load_eval_pairs(path: str | Path = DEFAULT_DATA_PATH) -> list[dict]:
    return load_eval_dataset(path)["pairs"]


def calculate_percentile(values: list[float], p: float) -> float:
    """p-th percentile (0-100) using linear interpolation (matches bench.py)."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(math.floor(k))
    c = int(math.ceil(k))
    if f == c:
        return float(s[f])
    return float(s[f] + (s[c] - s[f]) * (k - f))


def corpus_chrf(hyps: list[str], refs: list[str]) -> float:
    """Corpus chrF (0-100) via sacrebleu, imported lazily (benchmark-only dep)."""
    try:
        import sacrebleu
    except ImportError as exc:
        raise RuntimeError(f"sacrebleu is not installed. {BENCH_INSTALL_HINT}") from exc
    return float(sacrebleu.corpus_chrf(hyps, [refs]).score)


def evaluate_translator(
    translator,
    pairs: list[dict],
    directions: tuple[str, ...] | list[str] = DEFAULT_DIRECTIONS,
    pace_s: float = 0.0,
    chrf_fn=None,
    sleep=time.sleep,
    max_consecutive_errors: int | None = None,
):
    """Translate all pairs in each direction and aggregate chrF/latency/failures.

    Each provider is expected to implement translate(text, src, dst).
    Failed samples are excluded from chrF/latency and counted in `failed`.
    Pacing sleeps between requests (never after the last planned request).
    When `max_consecutive_errors` is reached, evaluation stops and reports why.
    """
    directions = tuple(directions)
    for direction in directions:
        if direction not in DIRECTION_SPECS:
            raise ValueError(
                f"Unknown direction {direction!r}; expected one of {sorted(DIRECTION_SPECS)}"
            )

    requests = []
    for direction in directions:
        src_key, ref_key, src_lang, dst_lang = DIRECTION_SPECS[direction]
        for pair in pairs:
            requests.append((direction, pair, src_key, ref_key, src_lang, dst_lang))

    buckets = {d: {"rows": [], "latencies_ms": []} for d in directions}
    consecutive_errors = 0
    aborted = False
    abort_reason = ""
    total_requests = len(requests)

    for idx, (direction, pair, src_key, ref_key, src_lang, dst_lang) in enumerate(requests):
        source_text = pair[src_key]
        reference = pair[ref_key]
        row = {
            "id": pair.get("id", ""),
            "category": pair.get("category", ""),
            "direction": direction,
            "source": source_text,
            "reference": reference,
            "hypothesis": "",
            "latency_ms": 0.0,
            "error": "",
        }
        t0 = time.perf_counter()
        try:
            hypothesis = translator.translate(source_text, src_lang, dst_lang)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            row["hypothesis"] = "" if hypothesis is None else str(hypothesis)
            row["latency_ms"] = round(elapsed_ms, 3)
            buckets[direction]["latencies_ms"].append(elapsed_ms)
            consecutive_errors = 0
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            row["latency_ms"] = round(elapsed_ms, 3)
            row["error"] = f"{type(exc).__name__}: {exc}"
            consecutive_errors += 1
        buckets[direction]["rows"].append(row)

        if max_consecutive_errors and consecutive_errors >= max_consecutive_errors:
            aborted = True
            abort_reason = (
                f"stopped after {consecutive_errors} consecutive errors: {row['error']}"
            )
            break

        if pace_s > 0 and idx < total_requests - 1:
            sleep(pace_s)

    chrf_calc = chrf_fn or corpus_chrf
    results = []
    for direction in directions:
        rows = buckets[direction]["rows"]
        ok_rows = [r for r in rows if not r["error"]]
        failed_rows = [r for r in rows if r["error"]]
        hyps = [r["hypothesis"] for r in ok_rows]
        refs = [r["reference"] for r in ok_rows]
        chrf = float(chrf_calc(hyps, refs)) if ok_rows else None
        latencies = buckets[direction]["latencies_ms"]
        results.append({
            "direction": direction,
            "source_language": DIRECTION_SPECS[direction][2],
            "target_language": DIRECTION_SPECS[direction][3],
            "planned": len(pairs),
            "attempted": len(rows),
            "ok": len(ok_rows),
            "failed": len(failed_rows),
            "chrf": chrf,
            "latency_ms_median": statistics.median(latencies) if latencies else None,
            "latency_ms_p90": calculate_percentile(latencies, 90) if latencies else None,
            "failures": [{"id": r["id"], "error": r["error"]} for r in failed_rows],
            "rows": rows,
        })

    return {
        "directions": {r["direction"]: r for r in results},
        "results": results,
        "aborted": aborted,
        "abort_reason": abort_reason,
    }


# ---------------------------------------------------------------------------
# Cross-platform memory helpers (stdlib only)
# ---------------------------------------------------------------------------
def _windows_memory_counters():
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        raise OSError("GetProcessMemoryInfo failed")
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def get_current_rss_bytes() -> int:
    """Current resident set size in bytes (0 if unavailable)."""
    if sys.platform == "win32":
        try:
            current, _peak = _windows_memory_counters()
            return current
        except Exception:
            return 0
    try:
        # Linux: /proc/self/statm field 2 is resident pages
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        pass
    try:
        import resource
        maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return maxrss * (1 if sys.platform == "darwin" else 1024)
    except Exception:
        return 0


def get_peak_rss_bytes() -> int:
    """Peak resident set size in bytes for this process (0 if unavailable)."""
    if sys.platform == "win32":
        try:
            _current, peak = _windows_memory_counters()
            return peak
        except Exception:
            return 0
    try:
        import resource
        maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak = maxrss * (1 if sys.platform == "darwin" else 1024)
        # Linux hiwater_rss can briefly lag the current RSS counter, so the
        # reported peak must never fall below the current resident size.
        return max(peak, get_current_rss_bytes())
    except Exception:
        return get_current_rss_bytes()


def get_total_ram_bytes() -> int:
    """Total physical RAM in bytes (0 if unavailable)."""
    if sys.platform == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except Exception:
            return 0
        return 0
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        except Exception:
            return 0
    return 0


def bytes_to_mb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return round(float(value) / (1024.0 * 1024.0), 1)


def collect_machine_info() -> dict:
    total_ram = get_total_ram_bytes()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 0,
        "total_ram_mb": bytes_to_mb(total_ram) if total_ram else None,
    }


# ---------------------------------------------------------------------------
# Provider worker / subprocess runner
# ---------------------------------------------------------------------------
def build_translator(provider: str, tone: str | None = None):
    from app.services.factory import _translator

    return _translator(provider.lower(), tone=tone)


def pace_for_provider(provider: str, args) -> float:
    if provider.lower() == "local":
        return float(args.pace_local)
    return float(args.pace_groq)


def translator_info(translator) -> dict:
    info = {"model": getattr(translator, "model", None)}
    for key in ("device", "compute_type", "beam_size"):
        if hasattr(translator, key):
            info[key] = getattr(translator, key)
    return info


def run_worker(args) -> dict:
    """Run one provider benchmark in-process and return a JSON-serializable dict."""
    provider = args.worker_provider.lower()
    payload = {
        "provider": provider,
        "error": "",
        "model_info": {},
        "baseline_rss_mb": None,
        "current_rss_mb": None,
        "peak_rss_mb": None,
        "delta_peak_rss_mb": None,
        "warmup_s": None,
        "evaluation": None,
    }
    try:
        dataset = load_eval_dataset(args.data)
        pairs = dataset["pairs"]
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit must be >= 1")
            pairs = pairs[: args.limit]
        directions = tuple(
            d.strip() for d in args.directions.split(",") if d.strip()
        )
        for direction in directions:
            if direction not in DIRECTION_SPECS:
                raise ValueError(
                    f"Unknown direction {direction!r}; expected one of {sorted(DIRECTION_SPECS)}"
                )

        baseline = get_current_rss_bytes()
        translator = build_translator(provider, tone=args.tone)
        payload["model_info"] = translator_info(translator)

        if provider == "local":
            t_warm0 = time.perf_counter()
            translator.translate("Xin chào.", "Vietnamese", "Japanese")
            payload["warmup_s"] = round(time.perf_counter() - t_warm0, 3)

        payload["evaluation"] = evaluate_translator(
            translator,
            pairs,
            directions=directions,
            pace_s=pace_for_provider(provider, args),
            max_consecutive_errors=args.max_consecutive_errors,
        )
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"

    current = get_current_rss_bytes()
    peak = get_peak_rss_bytes()
    payload["baseline_rss_mb"] = bytes_to_mb(baseline) if "baseline" in locals() else None
    payload["current_rss_mb"] = bytes_to_mb(current) if current else None
    payload["peak_rss_mb"] = bytes_to_mb(peak) if peak else None
    if "baseline" in locals() and peak:
        payload["delta_peak_rss_mb"] = bytes_to_mb(max(0, peak - baseline))
    return payload


def _worker_argv(provider: str, args) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-provider",
        provider,
        "--data",
        str(Path(args.data).resolve()),
        "--directions",
        args.directions,
        "--pace-groq",
        str(args.pace_groq),
        "--pace-local",
        str(args.pace_local),
        "--max-consecutive-errors",
        str(args.max_consecutive_errors),
    ]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.tone:
        cmd += ["--tone", args.tone]
    return cmd


def run_provider_subprocess(provider: str, args) -> dict:
    """Run one provider in a fresh subprocess to isolate peak RSS."""
    with tempfile.TemporaryDirectory(prefix="vija_bench_") as tmp:
        out_path = Path(tmp) / f"worker_{provider}.json"
        cmd = _worker_argv(provider, args) + ["--worker-json-out", str(out_path)]
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not out_path.exists():
            detail = (proc.stderr or proc.stdout or "").strip()
            if len(detail) > 800:
                detail = detail[-800:]
            return {
                "provider": provider,
                "error": f"worker exited with code {proc.returncode}: {detail}",
                "model_info": {},
                "baseline_rss_mb": None,
                "current_rss_mb": None,
                "peak_rss_mb": None,
                "delta_peak_rss_mb": None,
                "warmup_s": None,
                "evaluation": None,
            }
        try:
            return json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "provider": provider,
                "error": f"could not read worker JSON: {type(exc).__name__}: {exc}",
                "model_info": {},
                "baseline_rss_mb": None,
                "current_rss_mb": None,
                "peak_rss_mb": None,
                "delta_peak_rss_mb": None,
                "warmup_s": None,
                "evaluation": None,
            }


def parse_providers(args) -> list[str]:
    if args.provider:
        raw = args.provider
    elif args.providers:
        raw = args.providers
    else:
        raw = DEFAULT_PROVIDERS
    providers = []
    for item in raw.split(","):
        name = item.strip().lower()
        if name and name not in providers:
            providers.append(name)
    if not providers:
        raise ValueError("No providers specified")
    return providers


def run_benchmark(args) -> dict:
    dataset = load_eval_dataset(args.data)
    providers = parse_providers(args)
    total_pairs = len(dataset["pairs"])
    used_pairs = total_pairs if args.limit is None else min(args.limit, total_pairs)
    provider_results = [run_provider_subprocess(p, args) for p in providers]
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": {
            "path": str(args.data),
            "status": dataset.get("status", ""),
            "warning": dataset.get("warning", ""),
            "total_pairs": total_pairs,
            "used_pairs": used_pairs,
        },
        "machine": collect_machine_info(),
        "providers": provider_results,
    }


def _provider_has_success(provider_result: dict) -> bool:
    evaluation = provider_result.get("evaluation")
    if not evaluation:
        return False
    return any(r.get("ok", 0) > 0 for r in evaluation.get("results", []))


def format_report(report: dict) -> str:
    lines = []
    ds = report.get("dataset", {})
    lines.append("=" * 96)
    lines.append("MT BENCHMARK — Vietnamese <-> Japanese")
    lines.append("=" * 96)
    lines.append(
        f"Dataset: {ds.get('path')} (status={ds.get('status')}, "
        f"pairs used={ds.get('used_pairs')}/{ds.get('total_pairs')})"
    )
    if ds.get("status") != "draft_unverified":
        lines.append("NOTE: dataset is not marked draft_unverified; check reference provenance.")
    lines.append(DRAFT_WARNING)
    if ds.get("warning"):
        lines.append(f"  {ds['warning']}")

    machine = report.get("machine", {})
    lines.append("")
    lines.append(
        "Machine: "
        f"{machine.get('platform', 'unknown')} | python {machine.get('python', '?')} | "
        f"cpus {machine.get('cpu_count', '?')} | RAM {machine.get('total_ram_mb', '?')} MB"
    )
    lines.append("")
    header = (
        f"{'Provider':<9} {'Dir':<6} {'ok/att':<11} {'chrF*':>7} "
        f"{'median ms':>10} {'p90 ms':>9} {'peak MB':>9} {'delta MB':>9} {'failed':>6}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    any_rows = False
    for provider_result in report.get("providers", []):
        provider = provider_result.get("provider", "?")
        if provider_result.get("error"):
            lines.append(f"{provider:<9} FAILED: {provider_result['error']}")
            continue
        evaluation = provider_result.get("evaluation")
        if not evaluation:
            lines.append(f"{provider:<9} FAILED: no evaluation result")
            continue
        model_info = provider_result.get("model_info") or {}
        model_desc = ", ".join(f"{k}={v}" for k, v in model_info.items() if v is not None)
        if model_desc:
            lines.append(f"{provider}: {model_desc}")
        for row in evaluation.get("results", []):
            any_rows = True
            chrf = row.get("chrf")
            median = row.get("latency_ms_median")
            p90 = row.get("latency_ms_p90")
            peak = provider_result.get("peak_rss_mb")
            delta = provider_result.get("delta_peak_rss_mb")
            attempted = row.get("attempted", row.get("planned", 0))
            lines.append(
                f"{provider:<9} {row['direction']:<6} "
                f"{str(row['ok']) + '/' + str(attempted):<11} "
                f"{(f'{chrf:.2f}' if chrf is not None else 'n/a'):>7} "
                f"{(f'{median:.1f}' if median is not None else 'n/a'):>10} "
                f"{(f'{p90:.1f}' if p90 is not None else 'n/a'):>9} "
                f"{(f'{peak:.1f}' if peak is not None else 'n/a'):>9} "
                f"{(f'{delta:.1f}' if delta is not None else 'n/a'):>9} "
                f"{row['failed']:>6}"
            )
            for failure in row.get("failures", [])[:3]:
                lines.append(f"  failure {provider} {row['direction']} {failure['id']}: {failure['error']}")
            if len(row.get("failures", [])) > 3:
                lines.append(
                    f"  ... and {len(row['failures']) - 3} more failed samples in {row['direction']}"
                )
        if evaluation.get("aborted"):
            lines.append(f"  ({provider} {evaluation['abort_reason']})")
    if not any_rows:
        lines.append("(no successful provider results)")
    lines.append("")
    lines.append(
        "* chrF measured against DRAFT, non-native-reviewed references in data/mt_eval.json; "
        "treat as rough relative signal only."
    )
    return "\n".join(lines)


def print_report(report: dict, stream=None) -> None:
    stream = stream or sys.stdout
    print(format_report(report), file=stream)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Benchmark Vietnamese <-> Japanese MT quality (chrF), latency and peak RAM"
    )
    ap.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to mt_eval.json")
    ap.add_argument("--provider", default=None, help="Single provider (groq / local / gemini)")
    ap.add_argument(
        "--providers",
        default=None,
        help="Comma-separated providers (default: groq,local)",
    )
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N pairs")
    ap.add_argument(
        "--directions",
        default=",".join(DEFAULT_DIRECTIONS),
        help="Comma-separated directions (default: vi-ja,ja-vi)",
    )
    ap.add_argument(
        "--pace-groq",
        type=float,
        default=DEFAULT_PACES["groq"],
        help="Pause seconds between non-local requests (default: 2.2 for 30 RPM)",
    )
    ap.add_argument(
        "--pace-local",
        type=float,
        default=DEFAULT_PACES["local"],
        help="Pause seconds between local requests (default: 0)",
    )
    ap.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=3,
        help="Stop a provider after this many consecutive failed requests (default: 3)",
    )
    ap.add_argument("--tone", default=None, help="Optional tone passed to translator factory")
    ap.add_argument("--json-out", default=None, help="Write full JSON report to this path")
    ap.add_argument("--worker-provider", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-json-out", default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.worker_provider:
        payload = run_worker(args)
        out_path = args.worker_json_out
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if out_path:
            Path(out_path).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    try:
        report = run_benchmark(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print_report(report)
    if args.json_out:
        out_path = Path(args.json_out)
        if out_path.parent and not out_path.parent.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nJSON report written to: {out_path}")

    succeeded = any(_provider_has_success(p) for p in report.get("providers", []))
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
