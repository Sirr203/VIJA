import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_mt
from bench_mt import (
    DEFAULT_DATA_PATH,
    DRAFT_WARNING,
    calculate_percentile,
    collect_machine_info,
    corpus_chrf,
    evaluate_translator,
    format_report,
    get_current_rss_bytes,
    get_peak_rss_bytes,
    get_total_ram_bytes,
    load_eval_dataset,
    load_eval_pairs,
    parse_providers,
    run_worker,
)

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [
    {"id": "p1", "category": "daily", "vi": "Xin chào", "ja": "こんにちは"},
    {"id": "p2", "category": "short", "vi": "Cảm ơn", "ja": "ありがとう"},
]


class FakeTranslator:
    def __init__(self, outputs=None, fail_on=None, model="fake-model"):
        self.outputs = outputs or {}
        self.fail_on = set(fail_on or [])
        self.model = model
        self.calls = []

    def translate(self, text, src, dst):
        self.calls.append((text, src, dst))
        if text in self.fail_on:
            raise RuntimeError("boom")
        return self.outputs.get(text, f"{text}->{dst}")


class EvalDatasetTests(unittest.TestCase):
    def test_dataset_is_marked_draft_and_has_expected_pairs(self):
        dataset = load_eval_dataset(DEFAULT_DATA_PATH)
        self.assertEqual(dataset["status"], "draft_unverified")
        self.assertIn("draft", dataset["warning"].lower())
        self.assertIn("not ground truth", dataset["warning"].lower())
        self.assertNotIn("warning_vi", dataset)
        self.assertEqual(dataset["count"], 50)
        self.assertEqual(len(dataset["pairs"]), 50)

        categories = {p["category"] for p in dataset["pairs"]}
        self.assertEqual(
            categories,
            {"daily", "honorific", "numbers_time", "proper_names", "short"},
        )
        ids = [p["id"] for p in dataset["pairs"]]
        self.assertEqual(len(ids), len(set(ids)))
        for pair in dataset["pairs"]:
            self.assertTrue(pair["vi"].strip(), pair["id"])
            self.assertTrue(pair["ja"].strip(), pair["id"])
            self.assertTrue(
                any(
                    "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff"
                    for ch in pair["ja"]
                ),
                pair["id"],
            )
        pairs = load_eval_pairs(DEFAULT_DATA_PATH)
        self.assertEqual(len(pairs), 50)

    def test_loader_rejects_malformed_datasets(self):
        valid = {
            "status": "draft_unverified",
            "count": 1,
            "pairs": [
                {"id": "a", "category": "daily", "vi": "Xin chào", "ja": "こんにちは"}
            ],
        }
        bad_cases = [
            {"status": "draft_unverified", "count": 1},  # missing pairs
            {**valid, "count": 2},  # count mismatch
            {
                **valid,
                "pairs": valid["pairs"] + valid["pairs"],
                "count": 2,
            },  # duplicate id
            {
                **valid,
                "pairs": [{"id": "a", "category": "daily", "vi": " ", "ja": "hi"}],
            },  # empty text
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, payload in enumerate(bad_cases):
                path = Path(td) / f"bad_{idx}.json"
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_eval_dataset(path)


class MetricAndPercentileTests(unittest.TestCase):
    def test_percentile_interpolation_and_empty(self):
        self.assertEqual(calculate_percentile([], 90), 0.0)
        values = [float(i) for i in range(1, 11)]
        self.assertAlmostEqual(calculate_percentile(values, 50), 5.5)
        self.assertAlmostEqual(calculate_percentile(values, 90), 9.1)

    def test_missing_sacrebleu_raises_clear_error(self):
        with patch.dict(sys.modules, {"sacrebleu": None}):
            with self.assertRaises(RuntimeError) as cm:
                corpus_chrf(["こんにちは"], ["こんにちは"])
        self.assertIn("requirements-bench.txt", str(cm.exception))

    @unittest.skipUnless(
        importlib.util.find_spec("sacrebleu") is not None,
        "sacrebleu not installed (pip install -r requirements-bench.txt)",
    )
    def test_real_sacrebleu_corpus_chrf_range(self):
        self.assertAlmostEqual(corpus_chrf(["こんにちは"], ["こんにちは"]), 100.0, places=1)
        self.assertLess(corpus_chrf(["abc"], ["xyz"]), 50.0)


class EvaluateTranslatorTests(unittest.TestCase):
    def test_maps_directions_and_aggregates_chrf_latency(self):
        outputs = {
            "Xin chào": "JA1",
            "Cảm ơn": "JA2",
            "こんにちは": "VI1",
            "ありがとう": "VI2",
        }
        translator = FakeTranslator(outputs=outputs)
        chrf_calls = []

        def fake_chrf(hyps, refs):
            chrf_calls.append((list(hyps), list(refs)))
            return 50.0

        result = evaluate_translator(translator, PAIRS, chrf_fn=fake_chrf)

        self.assertEqual(
            translator.calls,
            [
                ("Xin chào", "Vietnamese", "Japanese"),
                ("Cảm ơn", "Vietnamese", "Japanese"),
                ("こんにちは", "Japanese", "Vietnamese"),
                ("ありがとう", "Japanese", "Vietnamese"),
            ],
        )
        self.assertEqual(
            chrf_calls,
            [
                (["JA1", "JA2"], ["こんにちは", "ありがとう"]),
                (["VI1", "VI2"], ["Xin chào", "Cảm ơn"]),
            ],
        )
        self.assertFalse(result["aborted"])
        vi_ja = result["directions"]["vi-ja"]
        ja_vi = result["directions"]["ja-vi"]
        self.assertEqual((vi_ja["ok"], vi_ja["failed"], vi_ja["planned"]), (2, 0, 2))
        self.assertEqual((ja_vi["ok"], ja_vi["failed"], ja_vi["planned"]), (2, 0, 2))
        self.assertEqual(vi_ja["chrf"], 50.0)
        self.assertEqual(ja_vi["chrf"], 50.0)
        self.assertIsNotNone(vi_ja["latency_ms_median"])
        self.assertGreaterEqual(vi_ja["latency_ms_p90"], vi_ja["latency_ms_median"])

    def test_pacing_sleeps_between_requests_only(self):
        translator = FakeTranslator()
        sleeps = []
        evaluate_translator(
            translator,
            PAIRS,
            pace_s=1.5,
            chrf_fn=lambda hyps, refs: 0.0,
            sleep=sleeps.append,
        )
        self.assertEqual(sleeps, [1.5, 1.5, 1.5])

    def test_failures_are_excluded_from_chrf_and_recorded(self):
        translator = FakeTranslator(fail_on={"Cảm ơn"})
        chrf_calls = []

        def fake_chrf(hyps, refs):
            chrf_calls.append((list(hyps), list(refs)))
            return 10.0

        result = evaluate_translator(translator, PAIRS, chrf_fn=fake_chrf)
        vi_ja = result["directions"]["vi-ja"]
        self.assertEqual((vi_ja["ok"], vi_ja["failed"], vi_ja["attempted"]), (1, 1, 2))
        self.assertEqual(vi_ja["failures"][0]["id"], "p2")
        self.assertIn("boom", vi_ja["failures"][0]["error"])
        self.assertEqual(chrf_calls[0][1], ["こんにちは"])
        self.assertEqual(len(chrf_calls[0][0]), 1)

    def test_aborts_after_consecutive_errors_without_chrf(self):
        translator = FakeTranslator()
        translator.translate = lambda text, src, dst: (_ for _ in ()).throw(
            RuntimeError("all failed")
        )
        chrf_calls = []

        def fake_chrf(hyps, refs):
            chrf_calls.append((hyps, refs))
            return 0.0

        result = evaluate_translator(
            translator,
            PAIRS,
            chrf_fn=fake_chrf,
            max_consecutive_errors=2,
        )
        self.assertTrue(result["aborted"])
        self.assertIn("2 consecutive errors", result["abort_reason"])
        self.assertEqual(chrf_calls, [])
        attempted = sum(r["attempted"] for r in result["results"])
        self.assertEqual(attempted, 2)
        self.assertTrue(all(r["chrf"] is None for r in result["results"]))

    def test_unknown_direction_raises(self):
        with self.assertRaises(ValueError):
            evaluate_translator(FakeTranslator(), PAIRS, directions=("vi-en",))


class MemoryHelperTests(unittest.TestCase):
    def test_memory_helpers_return_nonnegative_bytes(self):
        current = get_current_rss_bytes()
        peak = get_peak_rss_bytes()
        total = get_total_ram_bytes()
        self.assertIsInstance(current, int)
        self.assertIsInstance(peak, int)
        self.assertIsInstance(total, int)
        self.assertGreater(current, 0)
        self.assertGreater(peak, 0)
        self.assertGreaterEqual(peak, current)
        if sys.platform in ("win32", "linux"):
            self.assertGreater(total, 0)
        machine = collect_machine_info()
        self.assertEqual(machine["cpu_count"], os.cpu_count() or 0)
        self.assertEqual(machine["python"], bench_mt.platform.python_version())

    def test_peak_rss_never_below_current_when_hiwater_lags(self):
        fake_resource = SimpleNamespace(
            getrusage=lambda *_args: SimpleNamespace(ru_maxrss=100)
        )
        with patch.object(bench_mt.sys, "platform", "linux"), \
             patch.dict(sys.modules, {"resource": fake_resource}), \
             patch.object(bench_mt, "get_current_rss_bytes", return_value=200 * 1024):
            self.assertEqual(bench_mt.get_peak_rss_bytes(), 200 * 1024)


class ReportAndCliTests(unittest.TestCase):
    def _sample_report(self):
        dataset = load_eval_dataset(DEFAULT_DATA_PATH)
        return {
            "generated_at": "2026-01-01T00:00:00+0000",
            "dataset": {
                "path": str(DEFAULT_DATA_PATH),
                "status": dataset["status"],
                "warning": dataset["warning"],
                "total_pairs": 50,
                "used_pairs": 2,
            },
            "machine": {
                "platform": "TestOS",
                "python": "3.12.0",
                "cpu_count": 6,
                "total_ram_mb": 7549.3,
            },
            "providers": [
                {
                    "provider": "local",
                    "error": "",
                    "model_info": {"model": "nllb-test", "compute_type": "int8"},
                    "baseline_rss_mb": 80.0,
                    "peak_rss_mb": 701.5,
                    "delta_peak_rss_mb": 621.5,
                    "evaluation": {
                        "aborted": False,
                        "abort_reason": "",
                        "results": [
                            {
                                "direction": "vi-ja",
                                "ok": 2,
                                "planned": 2,
                                "attempted": 2,
                                "failed": 0,
                                "chrf": 33.333,
                                "latency_ms_median": 125.0,
                                "latency_ms_p90": 200.0,
                                "failures": [],
                            }
                        ],
                    },
                },
                {
                    "provider": "groq",
                    "error": "ValueError: GROQ_API_KEY is not set in environment or .env",
                    "model_info": {},
                    "evaluation": None,
                },
            ],
        }

    def test_format_report_includes_warnings_metrics_and_errors(self):
        report = self._sample_report()
        text = format_report(report)
        self.assertIn(DRAFT_WARNING, text)
        self.assertIn("draft_unverified", text)
        self.assertIn(report["dataset"]["warning"], text)
        self.assertNotIn("warning_vi", text)
        self.assertIn("local", text)
        self.assertIn("33.33", text)
        self.assertIn("125.0", text)
        self.assertIn("200.0", text)
        self.assertIn("701.5", text)
        self.assertIn("groq", text)
        self.assertIn("FAILED", text)
        self.assertIn("GROQ_API_KEY", text)
        json.dumps(report)

    def test_parse_providers_and_worker_error(self):
        args = SimpleNamespace(provider=None, providers="groq, local,groq")
        self.assertEqual(parse_providers(args), ["groq", "local"])
        args = SimpleNamespace(provider="local", providers="groq")
        self.assertEqual(parse_providers(args), ["local"])

        worker_args = SimpleNamespace(
            worker_provider="groq",
            data=str(DEFAULT_DATA_PATH),
            limit=1,
            directions="vi-ja",
            pace_groq=0.0,
            pace_local=0.0,
            max_consecutive_errors=3,
            tone=None,
        )
        with patch.object(bench_mt, "build_translator", side_effect=RuntimeError("no key")):
            payload = run_worker(worker_args)
        self.assertIn("no key", payload["error"])
        self.assertIsNone(payload["evaluation"])

    def test_worker_applies_limit_directions_and_warmup(self):
        worker_args = SimpleNamespace(
            worker_provider="local",
            data=str(DEFAULT_DATA_PATH),
            limit=1,
            directions="vi-ja",
            pace_groq=0.0,
            pace_local=0.0,
            max_consecutive_errors=3,
            tone=None,
        )
        translator = FakeTranslator(outputs={"Xin chào.": "warm", "Xin chào, bạn khỏe không?": "こんにちは"})
        # Sacrebleu is benchmark-only; keep this worker test runnable without it.
        with patch.object(bench_mt, "build_translator", return_value=translator), \
             patch.object(bench_mt, "corpus_chrf", return_value=50.0):
            payload = run_worker(worker_args)
        self.assertEqual(payload["error"], "")
        self.assertIsNotNone(payload["warmup_s"])
        results = payload["evaluation"]["results"]
        self.assertEqual([r["direction"] for r in results], ["vi-ja"])
        self.assertEqual(results[0]["planned"], 1)
        self.assertEqual(results[0]["ok"], 1)
        self.assertEqual(results[0]["chrf"], 50.0)
        self.assertEqual(translator.calls[0], ("Xin chào.", "Vietnamese", "Japanese"))
        self.assertEqual(len(translator.calls), 2)

    def test_cli_prints_draft_warning_and_handles_provider_error_offline(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "report.json"
            env = os.environ.copy()
            env["GROQ_API_KEY"] = ""
            env["GROQ_MT_BASE_URL"] = ""
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "bench_mt.py"),
                    "--provider",
                    "groq",
                    "--limit",
                    "1",
                    "--pace-groq",
                    "0",
                    "--max-consecutive-errors",
                    "1",
                    "--json-out",
                    str(out_path),
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            output = proc.stdout + proc.stderr
            self.assertEqual(proc.returncode, 1, output)
            self.assertIn("draft_unverified", proc.stdout)
            self.assertIn("WARNING", proc.stdout)
            self.assertIn("GROQ_API_KEY", output)
            self.assertTrue(out_path.exists())
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["providers"][0]["provider"], "groq")
            self.assertIn("GROQ_API_KEY", report["providers"][0]["error"])


if __name__ == "__main__":
    unittest.main()
