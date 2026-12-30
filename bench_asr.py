"""Benchmark ASR providers on real audio recordings: WER (vi) / CER (ja), latency, RAM.

Providers:
  groq                  Groq Whisper via GroqRecognizer (requires GROQ_API_KEY)
  faster-whisper-small  faster-whisper model "small" via LocalRecognizer
  phowhisper-small      vinai/PhoWhisper-small via transformers + PyTorch CPU
  tinyasr               local tinyasr C ABI provider; runs beam=1/4 x threads=1/4

Real audio only: this script never generates, synthesizes, or substitutes audio.
Put your real recordings in --audio-dir (default: data/audio_eval) and provide a
JSON object mapping each audio filename to its reference transcript via --refs
(default candidates: <audio-dir>/refs_<lang>.json, <audio-dir>/refs.json).

Examples:
  python bench_asr.py --lang vi --audio-dir data/audio_eval --refs data/audio_eval/refs_vi.json
  python bench_asr.py --lang ja --audio-dir data/audio_eval --refs data/audio_eval/refs_ja.json \\
      --providers tinyasr --tinyasr-beams 1,4 --tinyasr-threads 1,4
  python bench_asr.py --lang vi --providers groq,faster-whisper-small,phowhisper-small,tinyasr \\
      --json-out bench_asr_vi.json

Each provider configuration runs in its own subprocess so peak RSS values do not
blend. Warmup (first clip, including model load for local providers) is recorded
separately and excluded from per-request latency stats. Results with fewer than
30 scored real samples print an explicit insufficient-sample warning.
"""
import argparse
import json
import mimetypes
import os
import statistics
import subprocess
import sys
import tempfile
import threading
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

from app.metrics import metric_for
from app.services.base import SpeechRecognizer
from bench_mt import (
    bytes_to_mb,
    calculate_percentile,
    collect_machine_info,
    get_current_rss_bytes,
    get_peak_rss_bytes,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIO_DIR = str(ROOT / "data" / "audio_eval")
KNOWN_PROVIDERS = ("groq", "faster-whisper-small", "phowhisper-small", "tinyasr")
DEFAULT_PROVIDERS = ",".join(KNOWN_PROVIDERS)
DEFAULT_TINYASR_BEAMS = "1,4"
DEFAULT_TINYASR_THREADS = "1,4"
LOW_N_THRESHOLD = 30
LANG_ALIASES = {
    "vi": ("vi", "Vietnamese"),
    "vietnamese": ("vi", "Vietnamese"),
    "ja": ("ja", "Japanese"),
    "japanese": ("ja", "Japanese"),
}


def normalize_language(lang: str) -> tuple[str, str]:
    raw = (lang or "").strip().lower()
    if raw not in LANG_ALIASES:
        raise ValueError(f"Unsupported --lang {lang!r}; expected vi or ja")
    return LANG_ALIASES[raw]


def parse_int_list(raw: str, name: str) -> list[int]:
    values = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid {name} value {part!r}; expected integer") from exc
        if value < 1:
            raise ValueError(f"Invalid {name} value {value}; expected >= 1")
        values.append(value)
    if not values:
        raise ValueError(f"{name} must contain at least one integer")
    return values


def build_provider_configs(
    providers_csv: str,
    tinyasr_beams: list[int] | tuple[int, ...] = (1, 4),
    tinyasr_threads: list[int] | tuple[int, ...] = (1, 4),
) -> list[dict]:
    configs: list[dict] = []
    seen: set[tuple] = set()
    for raw in (providers_csv or "").split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name == "tinyasr":
            for beam in tinyasr_beams:
                for threads in tinyasr_threads:
                    key = (name, beam, threads)
                    if key in seen:
                        continue
                    seen.add(key)
                    configs.append({
                        "provider": "tinyasr",
                        "label": f"tinyasr(b={beam},t={threads})",
                        "beam": beam,
                        "threads": threads,
                    })
        elif name in KNOWN_PROVIDERS:
            key = (name, None, None)
            if key in seen:
                continue
            seen.add(key)
            configs.append({
                "provider": name,
                "label": name,
                "beam": None,
                "threads": None,
            })
        else:
            raise ValueError(
                f"Unknown provider {name!r}; expected one of {', '.join(KNOWN_PROVIDERS)}"
            )
    if not configs:
        raise ValueError("No providers selected")
    return configs


def resolve_refs_path(audio_dir: str | Path, lang_key: str, refs: str | Path | None) -> Path:
    audio_dir = Path(audio_dir)
    if refs:
        path = Path(refs)
    else:
        candidates = [audio_dir / f"refs_{lang_key}.json", audio_dir / "refs.json"]
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    if not path.is_file():
        raise FileNotFoundError(
            f"Reference transcript JSON not found: {path}. Provide --refs PATH with a "
            "JSON object mapping audio filename -> reference transcript."
        )
    return path


def ensure_audio_dir(audio_dir: str | Path) -> Path:
    audio_dir = Path(audio_dir)
    if not audio_dir.is_dir():
        raise FileNotFoundError(
            f"Audio directory not found: {audio_dir}. Place real recordings there and "
            "provide a refs JSON; bench_asr.py never generates or substitutes audio."
        )
    return audio_dir


def load_eval_items(
    audio_dir: str | Path,
    refs_path: str | Path,
    limit: int | None = None,
) -> list[dict]:
    """Load real audio paths and references; never creates audio files."""
    audio_dir = ensure_audio_dir(audio_dir)
    if limit is not None and limit < 1:
        raise ValueError("--limit must be >= 1")
    raw = json.loads(Path(refs_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{refs_path}: expected a JSON object mapping filename -> reference")
    items: list[dict] = []
    missing: list[str] = []
    for name, reference in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{refs_path}: audio filename keys must be non-empty strings")
        if reference is not None and not isinstance(reference, str):
            raise ValueError(f"{refs_path}: reference for {name!r} must be a string")
        path = audio_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        mime = mimetypes.guess_type(name)[0] or "audio/wav"
        items.append({
            "name": name,
            "path": str(path),
            "reference": (reference or "").strip(),
            "mime": mime,
        })
    if missing:
        preview = ", ".join(missing[:5])
        more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"Missing audio files in {audio_dir} referenced by {refs_path}: {preview}{more}"
        )
    if not items:
        raise ValueError(f"{refs_path}: no audio entries to evaluate")
    if limit is not None:
        items = items[:limit]
    return items


def evaluate_recognizer(
    recognizer,
    items: list[dict],
    language_name: str,
    metric_fn,
    pace_s: float = 0.0,
    sleep_fn=time.sleep,
) -> list[dict]:
    rows: list[dict] = []
    for idx, item in enumerate(items):
        audio = item.get("audio")
        if audio is None:
            audio = Path(item["path"]).read_bytes()
        mime = item.get("mime") or "audio/wav"
        t0 = time.perf_counter()
        try:
            hypothesis = recognizer.transcribe(audio, mime, language_name)
            error = ""
        except Exception as exc:
            hypothesis = ""
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reference = (item.get("reference") or "").strip()
        score = None
        scored = False
        if not error and reference:
            score = round(float(metric_fn(reference, hypothesis)), 4)
            scored = True
        rows.append({
            "file": item.get("name") or f"item_{idx}",
            "reference": reference,
            "hypothesis": hypothesis,
            "error": error,
            "scored": scored,
            "score": score,
            "latency_ms": latency_ms,
        })
        if pace_s > 0 and idx < len(items) - 1:
            sleep_fn(pace_s)
    return rows


def summarize_rows(rows: list[dict], metric_name: str) -> dict:
    ok_rows = [row for row in rows if not row.get("error")]
    failed_rows = [row for row in rows if row.get("error")]
    scored_rows = [row for row in ok_rows if row.get("scored")]
    scores = [float(row["score"]) for row in scored_rows]
    latencies = [float(row["latency_ms"]) for row in ok_rows]
    n_scored = len(scored_rows)
    warning_low_n = n_scored < LOW_N_THRESHOLD
    warning = ""
    if warning_low_n:
        warning = (
            f"WARNING: n_scored = {n_scored} < {LOW_N_THRESHOLD}; "
            "not enough real samples to draw conclusions."
        )
    return {
        "metric_name": metric_name,
        "n_total": len(rows),
        "n_ok": len(ok_rows),
        "n_failed": len(failed_rows),
        "n_scored": n_scored,
        "mean_score": statistics.mean(scores) if scores else None,
        "latency_ms_median": statistics.median(latencies) if latencies else None,
        "latency_ms_p90": calculate_percentile(latencies, 90) if latencies else None,
        "warning_low_n": warning_low_n,
        "warning": warning,
    }


class PhoWhisperRecognizer(SpeechRecognizer):
    """vinai/PhoWhisper-small via transformers on CPU; heavy imports are lazy."""

    def __init__(self, model_id: str | None = None):
        self.model_id = model_id or os.getenv("PHOWHISPER_MODEL", "vinai/PhoWhisper-small")
        self.model = self.model_id
        self._processor = None
        self._model = None
        self._torch = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PhoWhisper-small requires torch and transformers; install them before "
                "benchmarking (for example: pip install torch transformers)."
            ) from exc
        try:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            raise ImportError(
                "PhoWhisper-small requires transformers; install it with: pip install transformers"
            ) from exc
        processor = WhisperProcessor.from_pretrained(self.model_id)
        model = WhisperForConditionalGeneration.from_pretrained(self.model_id)
        model.to("cpu")
        model.eval()
        self._torch = torch
        self._processor = processor
        self._model = model

    def transcribe(self, audio: bytes, mime: str, language: str) -> str:
        from app.services.tinyasr import decode_audio_to_pcm

        pcm = decode_audio_to_pcm(audio, mime)
        lang_key = "ja" if (language or "").strip().lower() in ("japanese", "ja") else "vi"
        with self._lock:
            self._ensure_loaded()
            inputs = self._processor(pcm, sampling_rate=16000, return_tensors="pt")
            generate_kwargs = {"language": lang_key, "task": "transcribe"}
            with self._torch.no_grad():
                token_ids = self._model.generate(inputs.input_features, **generate_kwargs)
            text = self._processor.batch_decode(token_ids, skip_special_tokens=True)[0]
        return (text or "").strip()


def build_recognizer(config: dict):
    provider = config["provider"]
    if provider == "groq":
        from app.services.groq import GroqRecognizer

        recognizer = GroqRecognizer()
        return recognizer, getattr(recognizer, "model", "whisper-large-v3")
    if provider == "faster-whisper-small":
        from app.services.local import LocalRecognizer

        recognizer = LocalRecognizer(model_name="small")
        return recognizer, "small"
    if provider == "phowhisper-small":
        recognizer = PhoWhisperRecognizer()
        return recognizer, recognizer.model_id
    if provider == "tinyasr":
        from app.services.tinyasr import TinyAsrRecognizer

        recognizer = TinyAsrRecognizer(beam=config.get("beam"), threads=config.get("threads"))
        return recognizer, f"tinyasr(beam={recognizer.beam},threads={recognizer.threads})"
    raise ValueError(f"Unknown provider {provider!r}")


def run_worker(args) -> dict:
    config = json.loads(args.worker_config)
    result = {
        "provider": config.get("provider", ""),
        "label": config.get("label", config.get("provider", "")),
        "config": config,
        "language": "",
        "language_name": "",
        "metric_name": "",
        "model": "",
        "warmup_ms": None,
        "rows": [],
        "error": "",
        "n_total": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_scored": 0,
        "mean_score": None,
        "latency_ms_median": None,
        "latency_ms_p90": None,
        "warning_low_n": True,
        "warning": "",
        "baseline_rss_mb": None,
        "current_rss_mb": None,
        "peak_rss_mb": None,
        "delta_peak_rss_mb": None,
    }
    baseline = get_current_rss_bytes()
    recognizer = None
    try:
        lang_key, language_name = normalize_language(args.lang)
        metric_name, metric_fn = metric_for(language_name)
        result.update({
            "language": lang_key,
            "language_name": language_name,
            "metric_name": metric_name,
        })
        ensure_audio_dir(args.audio_dir)
        refs_path = resolve_refs_path(args.audio_dir, lang_key, args.refs)
        items = load_eval_items(args.audio_dir, refs_path, args.limit)
        result["n_total"] = len(items)
        recognizer, model_name = build_recognizer(config)
        result["model"] = model_name
        if config["provider"] != "groq" and items:
            first = items[0]
            first_audio = Path(first["path"]).read_bytes()
            t0 = time.perf_counter()
            recognizer.transcribe(first_audio, first["mime"], language_name)
            result["warmup_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        pace = args.pace if config["provider"] == "groq" else 0.0
        rows = evaluate_recognizer(recognizer, items, language_name, metric_fn, pace_s=pace)
        result["rows"] = rows
        result.update(summarize_rows(rows, metric_name))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        close = getattr(recognizer, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
    current = get_current_rss_bytes()
    peak = get_peak_rss_bytes()
    result["baseline_rss_mb"] = bytes_to_mb(baseline) if baseline else None
    result["current_rss_mb"] = bytes_to_mb(current) if current else None
    result["peak_rss_mb"] = bytes_to_mb(peak) if peak else None
    if baseline:
        result["delta_peak_rss_mb"] = bytes_to_mb(max(0, peak - baseline))
    return result


def _error_payload(config: dict, message: str) -> dict:
    return {
        "provider": config.get("provider", ""),
        "label": config.get("label", config.get("provider", "")),
        "config": config,
        "rows": [],
        "error": message,
        "n_total": 0,
        "n_ok": 0,
        "n_failed": 0,
        "n_scored": 0,
        "mean_score": None,
        "latency_ms_median": None,
        "latency_ms_p90": None,
        "warning_low_n": True,
        "warning": "",
        "baseline_rss_mb": None,
        "current_rss_mb": None,
        "peak_rss_mb": None,
        "delta_peak_rss_mb": None,
    }


def run_config_subprocess(config: dict, args, lang_key: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="vija_bench_asr_") as tmp:
        out_path = Path(tmp) / "worker.json"
        refs_path = resolve_refs_path(args.audio_dir, lang_key, args.refs)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--lang", lang_key,
            "--audio-dir", str(Path(args.audio_dir).resolve()),
            "--refs", str(Path(refs_path).resolve()),
            "--worker-config", json.dumps(config, ensure_ascii=False),
            "--worker-json-out", str(out_path),
        ]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.pace is not None:
            cmd += ["--pace", str(args.pace)]
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not out_path.is_file():
            detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-800:]
            return _error_payload(
                config,
                f"worker exited with code {proc.returncode}: {detail or 'no output'}",
            )
        try:
            return json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return _error_payload(config, f"could not read worker JSON: {type(exc).__name__}: {exc}")


def format_percent(value) -> str:
    return "n/a" if value is None else f"{float(value) * 100.0:.2f}%"


def format_number(value, digits: int = 1) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def print_results(results: list[dict], lang_key: str, metric_name: str) -> None:
    print("\n" + "=" * 100)
    print(f"ASR BENCHMARK RESULTS (language={lang_key}, metric={metric_name})")
    print("=" * 100)
    header = (
        f"{'Provider':<34} {'n_ok/n':<10} {'n_scored':<9} {'mean':>8} "
        f"{'median ms':>10} {'p90 ms':>9} {'peak MB':>9} {'delta MB':>9}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        label = str(result.get("label") or result.get("provider") or "?")
        n_ok = result.get("n_ok", 0)
        n_total = result.get("n_total", 0)
        if result.get("error"):
            print(f"{label:<34} ERROR: {result['error']}")
            continue
        print(
            f"{label:<34} {f'{n_ok}/{n_total}':<10} {result.get('n_scored', 0):<9} "
            f"{format_percent(result.get('mean_score')):>8} "
            f"{format_number(result.get('latency_ms_median')):>10} "
            f"{format_number(result.get('latency_ms_p90')):>9} "
            f"{format_number(result.get('peak_rss_mb')):>9} "
            f"{format_number(result.get('delta_peak_rss_mb')):>9}"
        )
        if result.get("warning_low_n"):
            warning = result.get("warning") or (
                f"WARNING: n_scored = {result.get('n_scored', 0)} < {LOW_N_THRESHOLD}; "
                "not enough real samples to draw conclusions."
            )
            print(f"  {warning}")
    print("-" * len(header))
    print(
        f"Note: n_scored counts real clips with a non-empty reference transcript; "
        f"across all providers, n < {LOW_N_THRESHOLD} is insufficient to conclude which provider is better."
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", default="vi", help="Audio language: vi or ja (default: vi)")
    parser.add_argument("--audio-dir", default=DEFAULT_AUDIO_DIR, help="Directory with real audio recordings")
    parser.add_argument("--refs", default=None, help="JSON mapping filename -> reference transcript")
    parser.add_argument("--providers", default=DEFAULT_PROVIDERS, help=f"Comma-separated providers (default: {DEFAULT_PROVIDERS})")
    parser.add_argument("--tinyasr-beams", default=DEFAULT_TINYASR_BEAMS, help="Comma-separated beams for tinyasr (default: 1,4)")
    parser.add_argument("--tinyasr-threads", default=DEFAULT_TINYASR_THREADS, help="Comma-separated thread counts for tinyasr (default: 1,4)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of real clips")
    parser.add_argument("--pace", type=float, default=3.5, help="Seconds between Groq requests (default: 3.5)")
    parser.add_argument("--json-out", default=None, help="Write full JSON results to this path")
    parser.add_argument("--worker-config", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-json-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker_config:
        result = run_worker(args)
        if args.worker_json_out:
            Path(args.worker_json_out).write_text(
                json.dumps(result, ensure_ascii=False), encoding="utf-8"
            )
        return 0

    try:
        lang_key, language_name = normalize_language(args.lang)
        configs = build_provider_configs(
            args.providers,
            parse_int_list(args.tinyasr_beams, "--tinyasr-beams"),
            parse_int_list(args.tinyasr_threads, "--tinyasr-threads"),
        )
        ensure_audio_dir(args.audio_dir)
        refs_path = resolve_refs_path(args.audio_dir, lang_key, args.refs)
        load_eval_items(args.audio_dir, refs_path, args.limit)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    metric_name = metric_for(language_name)[0]
    results = []
    for config in configs:
        print(f"Running {config['label']} ...", file=sys.stderr)
        results.append(run_config_subprocess(config, args, lang_key))

    print_results(results, lang_key, metric_name)

    if args.json_out:
        payload = {
            "meta": collect_machine_info(),
            "language": lang_key,
            "language_name": language_name,
            "metric": metric_name,
            "audio_dir": str(Path(args.audio_dir).resolve()),
            "refs": str(Path(refs_path).resolve()),
            "low_n_threshold": LOW_N_THRESHOLD,
            "results": results,
        }
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"JSON results: {args.json_out}")
    return 0 if all(not result.get("error") for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
