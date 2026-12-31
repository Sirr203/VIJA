import ctypes
import io
import json
import os
import struct
import threading
import time
import unittest
import wave
from array import array
from pathlib import Path
from unittest.mock import patch

from app.services.tinyasr import TinyAsrRecognizer, words_to_text


class FakeTinyAsrLib:
    """In-memory fake of the tinyasr v10 C ABI used by TinyAsrRecognizer."""

    def __init__(
        self,
        langs_by_file=None,
        post_chunks_by_lang=None,
        pre_chunks_by_lang=None,
        load_delay=0.0,
        fail_load=None,
        fail_new=None,
    ):
        self.langs_by_file = langs_by_file or {
            "vi.tzf": [b"vi"],
            "ja.tzf": [b"ja", b"ja-Hira", b"ja-Kana"],
        }
        self.post_chunks_by_lang = post_chunks_by_lang or {
            "vi": [
                [
                    {"text": "Xin", "start": 0.0, "end": 0.2},
                    {"text": "chào", "start": 0.3, "end": 0.6},
                ],
                [
                    {"text": "!", "start": 0.6, "end": 0.7, "join": True},
                    {"text": "Bạn", "start": 0.8, "end": 1.0},
                ],
            ],
            "ja": [[{"text": "こんにちは", "start": 0.0, "end": 1.0}]],
        }
        self.pre_chunks_by_lang = pre_chunks_by_lang or {}
        self.load_delay = load_delay
        self.fail_load = fail_load
        self.fail_new = fail_new

        self._guard = threading.Lock()
        self.load_calls = []
        self.thread_calls = []
        self.file_new_calls = []
        self.freed_models = []
        self.files = {}
        self._model_langs = {}
        self._next_model = 100
        self._next_file = 1

    @staticmethod
    def _write_err(err_ptr, message):
        data = message.encode("utf-8") + b"\x00"
        ctypes.memmove(err_ptr, data, len(data))

    def tinyasr_load_file(self, asr_path, vad_path, err, err_len):
        path = asr_path.decode("utf-8")
        vad = vad_path.decode("utf-8")
        with self._guard:
            self.load_calls.append((path, vad))
        if self.load_delay:
            time.sleep(self.load_delay)
        if self.fail_load:
            self._write_err(err, self.fail_load)
            return None
        with self._guard:
            handle = self._next_model
            self._next_model += 1
            self._model_langs[handle] = list(self.langs_by_file.get(Path(path).name, []))
        return handle

    def tinyasr_free(self, handle):
        with self._guard:
            self.freed_models.append(handle)

    def tinyasr_set_threads(self, handle, threads):
        self.thread_calls.append((handle, threads))

    def tinyasr_lang_count(self, handle):
        return len(self._model_langs[handle])

    def tinyasr_lang(self, handle, index):
        return self._model_langs[handle][index]

    def tinyasr_file_new(self, model_handle, lang, beam, err, err_len):
        lang_s = lang.decode("utf-8")
        if self.fail_new:
            self._write_err(err, self.fail_new)
            return None
        codes = self._model_langs[model_handle]
        if lang_s not in [c.decode("utf-8") for c in codes]:
            self._write_err(err, f"language not in model: {lang_s}")
            return None
        with self._guard:
            fid = self._next_file
            self._next_file += 1
            tid = threading.get_ident()
            self.files[fid] = {
                "id": fid,
                "model": model_handle,
                "lang": lang_s,
                "beam": beam,
                "thread": tid,
                "ops": [],
                "pushed": None,
                "finished": False,
                "freed": False,
                "pre": list(self.pre_chunks_by_lang.get(lang_s, [])),
                "post": list(self.post_chunks_by_lang.get(lang_s, [])),
                "thread_mismatch": None,
            }
            self.file_new_calls.append({
                "id": fid, "model": model_handle, "lang": lang_s, "beam": beam,
            })
        return fid

    def _touch(self, fid, name):
        state = self.files[fid]
        tid = threading.get_ident()
        state["ops"].append((name, tid))
        if tid != state["thread"]:
            state["thread_mismatch"] = (state["thread"], tid)

    def tinyasr_file_push(self, fid, pcm, n):
        self._touch(fid, "push")
        state = self.files[fid]
        state["pushed"] = [float(pcm[i]) for i in range(n)] if pcm else []

    def tinyasr_file_finish(self, fid):
        self._touch(fid, "finish")
        self.files[fid]["finished"] = True

    def tinyasr_file_next(self, fid):
        self._touch(fid, "next")
        state = self.files[fid]
        queue = state["post"] if state["finished"] else state["pre"]
        if not queue:
            return None
        item = queue.pop(0)
        if isinstance(item, (bytes, bytearray)):
            return bytes(item)
        return json.dumps(item, ensure_ascii=False).encode("utf-8")

    def tinyasr_file_free(self, fid):
        self._touch(fid, "free")
        self.files[fid]["freed"] = True


def make_decoder(samples):
    calls = []

    def decode(audio, mime):
        calls.append((audio, mime))
        return array("f", samples)

    return decode, calls


def make_asr(lib, samples=(0.25, -0.5, 0.125), **kwargs):
    decode, decode_calls = make_decoder(samples)
    asr = TinyAsrRecognizer(
        lib_factory=lambda _path: lib,
        decode_audio=decode,
        **kwargs,
    )
    return asr, decode_calls


class TinyAsrLogicTests(unittest.TestCase):
    _ENV_KEYS = ("LOCAL_TINYASR_BEAM", "LOCAL_TINYASR_THREADS")

    def setUp(self):
        self._saved_env = {
            key: os.environ.pop(key) for key in self._ENV_KEYS if key in os.environ
        }

    def tearDown(self):
        os.environ.update(self._saved_env)

    def test_transcribe_vi_and_ja_load_each_model_once_and_use_tinyasr_lang(self):
        lib = FakeTinyAsrLib()
        asr, decode_calls = make_asr(lib, samples=(0.25, -0.5, 0.125))

        out = asr.transcribe(b"vi-audio", "audio/wav", "Vietnamese")
        self.assertEqual(out, "Xin chào! Bạn")
        self.assertEqual(lib.load_calls, [("models/vi.tzf", "models/silero_vad.onnx")])
        self.assertEqual(lib.thread_calls, [(lib.file_new_calls[0]["model"], 1)])
        self.assertEqual(lib.file_new_calls[0]["lang"], "vi")
        self.assertEqual(lib.file_new_calls[0]["beam"], 4)
        self.assertEqual(decode_calls[0], (b"vi-audio", "audio/wav"))

        state = lib.files[lib.file_new_calls[0]["id"]]
        self.assertEqual(state["pushed"], [0.25, -0.5, 0.125])
        self.assertTrue(state["finished"])
        self.assertTrue(state["freed"])
        self.assertIsNone(state["thread_mismatch"])
        self.assertEqual(
            [op for op, _tid in state["ops"]],
            ["push", "next", "finish", "next", "next", "next", "free"],
        )

        # Second language loads its own model once and uses exact code from tinyasr_lang.
        out_ja = asr.transcribe(b"ja-audio", "audio/mp4", "Japanese")
        self.assertEqual(out_ja, "こんにちは")
        self.assertEqual(lib.load_calls, [
            ("models/vi.tzf", "models/silero_vad.onnx"),
            ("models/ja.tzf", "models/silero_vad.onnx"),
        ])
        self.assertEqual(lib.file_new_calls[1]["lang"], "ja")
        self.assertNotEqual(lib.file_new_calls[0]["id"], lib.file_new_calls[1]["id"])

        # Reusing a language creates a new file object but does not reload the model.
        out_vi_again = asr.transcribe(b"vi-audio-2", "audio/wav", "vi")
        self.assertEqual(out_vi_again, "Xin chào! Bạn")
        self.assertEqual(len(lib.load_calls), 2)
        self.assertEqual([c["lang"] for c in lib.file_new_calls], ["vi", "ja", "vi"])
        self.assertEqual(len({c["id"] for c in lib.file_new_calls}), 3)
        self.assertTrue(all(state["freed"] for state in lib.files.values()))

    def test_language_code_is_taken_verbatim_from_tinyasr_lang(self):
        lib = FakeTinyAsrLib(langs_by_file={
            "vi.tzf": [b"vi-VN"],
            "ja.tzf": [b"ja-Hira", b"ja"],
        })
        asr, _ = make_asr(lib)

        asr.transcribe(b"a", "audio/wav", "Vietnamese")
        asr.transcribe(b"b", "audio/wav", "Japanese")
        # "vi-VN" comes from tinyasr_lang and is passed verbatim; "ja" wins as exact match.
        self.assertEqual([c["lang"] for c in lib.file_new_calls], ["vi-VN", "ja"])

    def test_model_without_matching_language_or_unsupported_language_raises(self):
        lib = FakeTinyAsrLib(langs_by_file={"vi.tzf": [b"vi"], "ja.tzf": [b"en"]})
        asr, _ = make_asr(lib)
        with self.assertRaises(ValueError):
            asr.transcribe(b"a", "audio/wav", "French")
        self.assertEqual(lib.load_calls, [])

        with self.assertRaises(ValueError) as cm:
            asr.transcribe(b"a", "audio/wav", "Japanese")
        self.assertIn("tinyasr_lang returned", str(cm.exception))
        self.assertEqual(lib.file_new_calls, [])

    def test_beam_and_threads_override_via_constructor_and_env(self):
        lib = FakeTinyAsrLib()
        with patch.dict(os.environ, {}, clear=True):
            asr, _ = make_asr(lib, beam=1, threads=4)
        asr.transcribe(b"a", "audio/wav", "Vietnamese")
        self.assertEqual(lib.thread_calls, [(lib.file_new_calls[0]["model"], 4)])
        self.assertEqual(lib.file_new_calls[0]["beam"], 1)

        lib2 = FakeTinyAsrLib()
        with patch.dict(os.environ, {"LOCAL_TINYASR_BEAM": "1", "LOCAL_TINYASR_THREADS": "4"}, clear=True):
            decode, _ = make_decoder([0.1])
            asr2 = TinyAsrRecognizer(lib_factory=lambda _p: lib2, decode_audio=decode)
        asr2.transcribe(b"a", "audio/wav", "Vietnamese")
        self.assertEqual(lib2.thread_calls[0][1], 4)
        self.assertEqual(lib2.file_new_calls[0]["beam"], 1)

    def test_pre_finish_ready_pieces_are_drained_too(self):
        lib = FakeTinyAsrLib(
            pre_chunks_by_lang={"vi": [[{"text": "ready", "start": 0.0, "end": 0.2}]]},
            post_chunks_by_lang={"vi": [[{"text": "later", "start": 0.3, "end": 0.5}]]},
        )
        asr, _ = make_asr(lib)
        self.assertEqual(asr.transcribe(b"a", "audio/wav", "Vietnamese"), "ready later")

    def test_load_failure_reports_error_buffer_and_retries_later(self):
        lib = FakeTinyAsrLib(fail_load="corrupted model file")
        asr, _ = make_asr(lib)
        with self.assertRaises(RuntimeError) as cm:
            asr.transcribe(b"a", "audio/wav", "Vietnamese")
        self.assertIn("corrupted model file", str(cm.exception))
        self.assertEqual(asr._models, {})

        lib.fail_load = None
        self.assertEqual(asr.transcribe(b"a", "audio/wav", "Vietnamese"), "Xin chào! Bạn")
        self.assertEqual(len(lib.load_calls), 2)

    def test_file_new_failure_reports_error_and_no_file_leaked(self):
        lib = FakeTinyAsrLib(fail_new="language not supported")
        asr, _ = make_asr(lib)
        with self.assertRaises(RuntimeError) as cm:
            asr.transcribe(b"a", "audio/wav", "Vietnamese")
        self.assertIn("language not supported", str(cm.exception))
        self.assertEqual(lib.files, {})

    def test_invalid_json_from_lib_still_frees_file(self):
        lib = FakeTinyAsrLib(post_chunks_by_lang={"vi": [b"not-json"]})
        asr, _ = make_asr(lib)
        with self.assertRaises(RuntimeError) as cm:
            asr.transcribe(b"a", "audio/wav", "Vietnamese")
        self.assertIn("invalid JSON", str(cm.exception))
        self.assertTrue(lib.files[1]["freed"])

    def test_concurrent_requests_share_model_but_use_separate_files_per_thread(self):
        lib = FakeTinyAsrLib(load_delay=0.02)
        asr, _ = make_asr(lib, samples=(0.1, 0.2))
        results = []
        errors = []

        def worker():
            try:
                results.append(asr.transcribe(b"audio", "audio/wav", "Vietnamese"))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(results, ["Xin chào! Bạn"] * 6)
        self.assertEqual(len(lib.load_calls), 1)
        self.assertEqual(len(lib.file_new_calls), 6)
        self.assertEqual(len({c["id"] for c in lib.file_new_calls}), 6)
        for state in lib.files.values():
            self.assertTrue(state["freed"])
            self.assertIsNone(state["thread_mismatch"])
            self.assertEqual(len(state["pushed"]), 2)
            self.assertAlmostEqual(state["pushed"][0], 0.1, places=6)
            self.assertAlmostEqual(state["pushed"][1], 0.2, places=6)

    def test_close_frees_loaded_models_once(self):
        lib = FakeTinyAsrLib()
        asr, _ = make_asr(lib)
        asr.transcribe(b"a", "audio/wav", "Vietnamese")
        asr.transcribe(b"b", "audio/wav", "Japanese")
        handles = sorted(lib._model_langs)
        asr.close()
        self.assertEqual(sorted(lib.freed_models), handles)
        self.assertEqual(asr._models, {})
        asr.close()
        self.assertEqual(sorted(lib.freed_models), handles)

    def test_missing_audio_decoder_dependency_raises_clear_error(self):
        with patch("app.services.tinyasr.importlib.util.find_spec", return_value=None):
            with self.assertRaises(ImportError) as cm:
                TinyAsrRecognizer(lib_factory=lambda _p: FakeTinyAsrLib())
        self.assertIn("av", str(cm.exception))
        self.assertIn("requirements-local.txt", str(cm.exception))

    def test_invalid_thread_or_beam_values_rejected(self):
        with self.assertRaises(ValueError):
            TinyAsrRecognizer(beam=-1, lib_factory=lambda _p: FakeTinyAsrLib(), decode_audio=lambda a, m: [])
        with self.assertRaises(ValueError):
            TinyAsrRecognizer(threads=-1, lib_factory=lambda _p: FakeTinyAsrLib(), decode_audio=lambda a, m: [])

    def test_words_to_text_handles_join_flag(self):
        self.assertEqual(
            words_to_text([
                {"text": "日本", "start": 0, "end": 1},
                {"text": "語", "start": 1, "end": 2, "join": True},
                {"text": "です", "start": 2, "end": 3, "join": True},
            ]),
            "日本語です",
        )
        self.assertEqual(words_to_text([]), "")


RUN_LOCAL_MODEL_TESTS = os.getenv("RUN_LOCAL_MODEL_TESTS") == "1"


@unittest.skipUnless(RUN_LOCAL_MODEL_TESTS, "set RUN_LOCAL_MODEL_TESTS=1 to run real local model tests")
class TinyAsrRealModelTests(unittest.TestCase):
    def test_real_tinyasr_loads_models_decodes_wav_and_transcribes_silence(self):
        rate = 16000
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"".join(struct.pack("<h", 0) for _ in range(rate)))
        asr = TinyAsrRecognizer()
        codes = {}
        try:
            out_vi = asr.transcribe(buf.getvalue(), "audio/wav", "Vietnamese")
            out_ja = asr.transcribe(buf.getvalue(), "audio/wav", "Japanese")
            codes = {key: model.codes for key, model in asr._models.items()}
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        finally:
            asr.close()
        self.assertIsInstance(out_vi, str)
        self.assertIsInstance(out_ja, str)
        self.assertIn("vi", codes.get("vi", []))
        self.assertIn("ja", codes.get("ja", []))
        self.assertEqual(asr._models, {})


if __name__ == "__main__":
    unittest.main()
