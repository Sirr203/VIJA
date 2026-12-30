import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench_asr
from app.metrics import metric_for


class ProviderConfigTests(unittest.TestCase):
    def test_default_providers_include_all_four_and_expand_tinyasr_matrix(self):
        configs = bench_asr.build_provider_configs(
            "groq,faster-whisper-small,phowhisper-small,tinyasr",
            [1, 4], [1, 4],
        )
        self.assertEqual(
            [c["label"] for c in configs],
            [
                "groq",
                "faster-whisper-small",
                "phowhisper-small",
                "tinyasr(b=1,t=1)",
                "tinyasr(b=1,t=4)",
                "tinyasr(b=4,t=1)",
                "tinyasr(b=4,t=4)",
            ],
        )
        tiny = [c for c in configs if c["provider"] == "tinyasr"]
        self.assertEqual({(c["beam"], c["threads"]) for c in tiny}, {(1, 1), (1, 4), (4, 1), (4, 4)})

    def test_unknown_provider_rejected(self):
        with self.assertRaises(ValueError):
            bench_asr.build_provider_configs("groq,unknown")

    def test_empty_provider_list_rejected(self):
        with self.assertRaises(ValueError):
            bench_asr.build_provider_configs(" , ")

    def test_language_aliases_and_invalid_language(self):
        self.assertEqual(bench_asr.normalize_language("Vietnamese"), ("vi", "Vietnamese"))
        self.assertEqual(bench_asr.normalize_language("vi"), ("vi", "Vietnamese"))
        self.assertEqual(bench_asr.normalize_language("Japanese"), ("ja", "Japanese"))
        with self.assertRaises(ValueError):
            bench_asr.normalize_language("English")

    def test_parse_int_list(self):
        self.assertEqual(bench_asr.parse_int_list("1, 4", "--tinyasr-beams"), [1, 4])
        with self.assertRaises(ValueError):
            bench_asr.parse_int_list("0,4", "--tinyasr-threads")
        with self.assertRaises(ValueError):
            bench_asr.parse_int_list("abc", "--tinyasr-threads")


class EvalItemsTests(unittest.TestCase):
    def test_missing_audio_dir_raises_and_is_not_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "data" / "audio_eval"
            refs = Path(tmp) / "refs.json"
            refs.write_text("{}", encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as cm:
                bench_asr.load_eval_items(missing, refs)
            self.assertIn("Audio directory not found", str(cm.exception))
            self.assertIn("never generates", str(cm.exception))
            self.assertFalse(missing.exists())

    def test_missing_audio_file_listed_in_refs_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio_dir = Path(tmp) / "audio_eval"
            audio_dir.mkdir()
            refs = Path(tmp) / "refs.json"
            refs.write_text('{"missing.wav": "Xin chào"}', encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as cm:
                bench_asr.load_eval_items(audio_dir, refs)
            self.assertIn("Missing audio files", str(cm.exception))
            self.assertIn("missing.wav", str(cm.exception))

    def test_main_fails_cleanly_when_real_audio_dir_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "audio_eval"
            stderr = io.StringIO()
            with patch("sys.stderr", stderr):
                code = bench_asr.main([
                    "--lang", "vi",
                    "--audio-dir", str(missing),
                    "--providers", "tinyasr",
                ])
            self.assertEqual(code, 1)
            self.assertIn("Audio directory not found", stderr.getvalue())
            self.assertFalse(missing.exists())


class EvaluateAndSummaryTests(unittest.TestCase):
    def test_evaluate_recognizer_scores_successes_and_records_errors(self):
        calls = []
        sleep_calls = []

        class FakeRecognizer:
            def __init__(self):
                self.outputs = ["Xin chào", RuntimeError("boom"), "Xin chao"]

            def transcribe(self, audio, mime, language):
                calls.append((audio, mime, language))
                out = self.outputs.pop(0)
                if isinstance(out, Exception):
                    raise out
                return out

        items = [
            {"name": "a.wav", "audio": b"a", "mime": "audio/wav", "reference": "Xin chào"},
            {"name": "b.wav", "audio": b"b", "mime": "audio/wav", "reference": "Tạm biệt"},
            {"name": "c.wav", "audio": b"c", "mime": "audio/wav", "reference": "Xin chào bạn"},
        ]
        metric_name, metric_fn = metric_for("Vietnamese")
        self.assertEqual(metric_name, "WER")

        rows = bench_asr.evaluate_recognizer(
            FakeRecognizer(), items, "Vietnamese", metric_fn,
            pace_s=1.5, sleep_fn=sleep_calls.append,
        )
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(call[2] == "Vietnamese" for call in calls))
        self.assertEqual([r["error"] for r in rows], ["", "RuntimeError: boom", ""])
        self.assertEqual(rows[0]["score"], 0.0)
        self.assertEqual(rows[1]["score"], None)
        self.assertFalse(rows[1]["scored"])
        self.assertGreater(rows[2]["score"], 0.0)
        self.assertEqual(sleep_calls, [1.5, 1.5])

        summary = bench_asr.summarize_rows(rows, "WER")
        self.assertEqual(summary["n_total"], 3)
        self.assertEqual(summary["n_ok"], 2)
        self.assertEqual(summary["n_failed"], 1)
        self.assertEqual(summary["n_scored"], 2)
        self.assertAlmostEqual(summary["mean_score"], rows[2]["score"] / 2)
        self.assertTrue(summary["warning_low_n"])
        self.assertIn("n_scored = 2 < 30", summary["warning"])

    def test_ja_uses_cer(self):
        metric_name, metric_fn = metric_for("Japanese")
        self.assertEqual(metric_name, "CER")
        self.assertEqual(metric_fn("こんにちは", "こんにちは"), 0.0)
        self.assertGreater(metric_fn("こんにちは", "こんばんは"), 0.0)

    def test_latency_median_p90_and_low_n_threshold(self):
        rows = []
        for i in range(30):
            rows.append({
                "error": "",
                "scored": True,
                "score": 0.1,
                "latency_ms": float(i + 1) * 100.0,
            })
        summary = bench_asr.summarize_rows(rows, "WER")
        self.assertEqual(summary["n_scored"], 30)
        self.assertFalse(summary["warning_low_n"])
        self.assertEqual(summary["warning"], "")
        self.assertEqual(summary["latency_ms_median"], 1550.0)
        self.assertAlmostEqual(summary["latency_ms_p90"], 2710.0)

        summary_29 = bench_asr.summarize_rows(rows[:29], "WER")
        self.assertTrue(summary_29["warning_low_n"])
        self.assertIn("n_scored = 29 < 30", summary_29["warning"])

    def test_summary_handles_empty_and_all_failed_rows(self):
        empty = bench_asr.summarize_rows([], "CER")
        self.assertEqual(empty["n_total"], 0)
        self.assertIsNone(empty["mean_score"])
        self.assertIsNone(empty["latency_ms_median"])
        self.assertIsNone(empty["latency_ms_p90"])
        self.assertTrue(empty["warning_low_n"])

        failed = bench_asr.summarize_rows([
            {"error": "X", "scored": False, "score": None, "latency_ms": 5.0},
        ], "WER")
        self.assertEqual(failed["n_ok"], 0)
        self.assertEqual(failed["n_failed"], 1)
        self.assertIsNone(failed["latency_ms_median"])

    def test_format_helpers(self):
        self.assertEqual(bench_asr.format_percent(None), "n/a")
        self.assertEqual(bench_asr.format_percent(0.094), "9.40%")
        self.assertEqual(bench_asr.format_number(None), "n/a")
        self.assertEqual(bench_asr.format_number(12.34, 1), "12.3")

    def test_unknown_worker_provider_rejected(self):
        with self.assertRaises(ValueError):
            bench_asr.build_recognizer({"provider": "does-not-exist"})


if __name__ == "__main__":
    unittest.main()
