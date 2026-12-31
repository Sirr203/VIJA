"""Optional tinyasr local ASR provider (C ABI via ctypes).

Lazy and disabled by default: selected with ``ASR_PROVIDER=tinyasr``, as an
``ASR_FALLBACK=tinyasr``, or as the ``vi`` route of ``ASR_PROVIDER=per_language``.
Build the shared library from a local copy of https://github.com/dkaraush/tinyasr
with ``"cdylib"`` added to the Cargo.toml ``crate-type`` list, then run::

    cargo build --release --features c-api

Place the shared library and the decompressed model files under ``models/``
(``models/`` is gitignored)::

    models/vi.tzf
    models/ja.tzf
    models/silero_vad.onnx
    models/tinyasr.dll   (Windows; libtinyasr.so on Linux, libtinyasr.dylib on macOS)

Only Python stdlib is imported at module import time. PyAV/NumPy (audio
decoding) and the C library are loaded lazily on first use.

C ABI confirmed against upstream ``include/tinyasr.h`` and ``src/ffi.rs``
(library and model format version 10).
"""
import ctypes
import importlib.util
import io
import json
import logging
import os
import re
import sys
import threading
from pathlib import Path

from app.services.base import SpeechRecognizer

log = logging.getLogger("vija.tinyasr")

_LOCAL_INSTALL_HINT = (
    "Install optional local dependencies with: pip install -r requirements-local.txt"
)
_ERR_BUF_SIZE = 512
_LANG_KEYS = {
    "Vietnamese": "vi",
    "vi": "vi",
    "Japanese": "ja",
    "ja": "ja",
}
DEFAULT_TINYASR_MODEL_VI = "models/vi.tzf"
DEFAULT_TINYASR_MODEL_JA = "models/ja.tzf"
DEFAULT_TINYASR_VAD = "models/silero_vad.onnx"
DEFAULT_TINYASR_BEAM = 4
DEFAULT_TINYASR_THREADS = 1


def default_tinyasr_lib_path() -> str:
    if sys.platform == "win32":
        name = "tinyasr.dll"
    elif sys.platform == "darwin":
        name = "libtinyasr.dylib"
    else:
        name = "libtinyasr.so"
    return f"models/{name}"


def _require_module(module_name: str, import_name: str | None = None) -> None:
    if importlib.util.find_spec(import_name or module_name) is None:
        raise ImportError(f"{module_name} is not installed. {_LOCAL_INSTALL_HINT}")


def _load_tinyasr_library(path: str):
    """Load the tinyasr shared library and declare the C ABI from tinyasr.h/ffi.rs."""
    lib_file = Path(path)
    if not lib_file.is_file():
        raise FileNotFoundError(
            f"tinyasr shared library not found at {path!r}. Build it from a local copy of "
            "https://github.com/dkaraush/tinyasr with \"cdylib\" in Cargo.toml crate-type "
            "and `cargo build --release --features c-api`, then set LOCAL_TINYASR_LIB "
            "to the resulting library file."
        )
    lib = ctypes.CDLL(str(lib_file))
    lib.tinyasr_load_file.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.tinyasr_load_file.restype = ctypes.c_void_p
    lib.tinyasr_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_free.restype = None
    lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_set_threads.restype = None
    lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
    lib.tinyasr_lang_count.restype = ctypes.c_uint32
    lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_lang.restype = ctypes.c_char_p
    lib.tinyasr_file_new.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.tinyasr_file_new.restype = ctypes.c_void_p
    lib.tinyasr_file_push.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
    ]
    lib.tinyasr_file_push.restype = None
    lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_finish.restype = None
    lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_next.restype = ctypes.c_char_p
    lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_free.restype = None
    return lib


def decode_audio_to_pcm(audio: bytes, mime: str = "") -> "numpy.ndarray":
    """Decode any audio container to 16 kHz mono float32 PCM via PyAV (lazy imports)."""
    _require_module("av", "av")
    _require_module("numpy", "numpy")
    import av
    import numpy as np

    with av.open(io.BytesIO(audio)) as container:
        if not container.streams.audio:
            raise ValueError("tinyasr input has no audio stream")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks).astype(np.float32, copy=False))


def _parse_words_json(raw) -> list[dict]:
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8")
    else:
        text = str(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"tinyasr returned invalid JSON: {text[:120]!r}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"tinyasr returned unexpected JSON (expected array): {text[:120]!r}")
    return [item for item in data if isinstance(item, dict)]


def words_to_text(words: list[dict]) -> str:
    """Join tinyasr word objects; ``join: true`` means no space before the word."""
    parts: list[str] = []
    for item in words:
        text = item.get("text")
        if not isinstance(text, str) or not text:
            continue
        if parts and not item.get("join"):
            parts.append(" ")
        parts.append(text)
    return "".join(parts).strip()


def _float_buffer(pcm):
    n = len(pcm)
    if n == 0:
        return None, 0
    try:
        buf = (ctypes.c_float * n).from_buffer(pcm)
    except (TypeError, ValueError):
        buf = (ctypes.c_float * n)(*pcm)
    return buf, n


def _err_text(err_buf) -> str:
    value = err_buf.value
    if not value:
        return "unknown error"
    return value.decode("utf-8", errors="replace")


class _LoadedModel:
    __slots__ = ("handle", "codes", "path")

    def __init__(self, handle, codes: list[str], path: str):
        self.handle = handle
        self.codes = codes
        self.path = path


class TinyAsrRecognizer(SpeechRecognizer):
    """Local tinyasr recognizer using the version 10 C ABI via ctypes.

    The recognizer loads each language model once and reuses it. Every
    ``transcribe`` call creates a new ``tinyasr_file`` object on the calling
    thread (library objects are not thread-safe; a model may serve several
    independent files), passes exactly one language code returned by
    ``tinyasr_lang``, sends 16 kHz mono float32 PCM, drains the JSON word
    arrays returned by ``tinyasr_file_next`` and joins their text.

    Environment variables:
      LOCAL_TINYASR_LIB        shared library path (default: models/tinyasr.dll
                               on Windows, models/libtinyasr.so on Linux,
                               models/libtinyasr.dylib on macOS)
      LOCAL_TINYASR_MODEL_VI   Vietnamese model path (default: models/vi.tzf)
      LOCAL_TINYASR_MODEL_JA   Japanese model path (default: models/ja.tzf)
      LOCAL_TINYASR_VAD        Silero VAD ONNX path (default: models/silero_vad.onnx)
      LOCAL_TINYASR_BEAM       beam width for full-context passes (default: 4)
      LOCAL_TINYASR_THREADS    library worker threads (default: 1)
    """

    provider = "tinyasr"

    def __init__(
        self,
        *,
        lib_path: str | None = None,
        vad_path: str | None = None,
        model_paths: dict[str, str] | None = None,
        beam: int | None = None,
        threads: int | None = None,
        lib_factory=None,
        decode_audio=None,
    ):
        if model_paths is not None:
            self._model_paths = {str(k).lower(): str(v) for k, v in model_paths.items()}
        else:
            self._model_paths = {
                "vi": os.getenv("LOCAL_TINYASR_MODEL_VI", DEFAULT_TINYASR_MODEL_VI),
                "ja": os.getenv("LOCAL_TINYASR_MODEL_JA", DEFAULT_TINYASR_MODEL_JA),
            }
        self._vad_path = str(vad_path or os.getenv("LOCAL_TINYASR_VAD", DEFAULT_TINYASR_VAD))
        self._lib_path = str(
            lib_path or os.getenv("LOCAL_TINYASR_LIB", default_tinyasr_lib_path())
        )
        self.beam = int(
            beam if beam is not None else os.getenv("LOCAL_TINYASR_BEAM", str(DEFAULT_TINYASR_BEAM))
        )
        self.threads = int(
            threads
            if threads is not None
            else os.getenv("LOCAL_TINYASR_THREADS", str(DEFAULT_TINYASR_THREADS))
        )
        if self.beam < 0:
            raise ValueError(f"tinyasr beam must be >= 0, got {self.beam}")
        if self.threads < 0:
            raise ValueError(f"tinyasr threads must be >= 0, got {self.threads}")

        self.model = "tinyasr"
        self._check_model_files = lib_factory is None
        if lib_factory is None:
            lib_factory = _load_tinyasr_library
        if decode_audio is None:
            _require_module("av", "av")
            _require_module("numpy", "numpy")
            decode_audio = decode_audio_to_pcm
        self._lib_factory = lib_factory
        self._decode_audio = decode_audio
        self._lock = threading.RLock()
        self._lib = None
        self._models: dict[str, _LoadedModel] = {}

    def _language_key(self, language: str) -> str:
        raw = (language or "").strip()
        key = _LANG_KEYS.get(raw) or _LANG_KEYS.get(raw.lower())
        if key is None:
            key = raw.lower()[:2]
        if key not in self._model_paths:
            raise ValueError(
                f"Unsupported language for tinyasr: {language!r} "
                f"(supported: {sorted(self._model_paths)})"
            )
        return key

    def _model_for(self, lang_key: str) -> _LoadedModel:
        with self._lock:
            cached = self._models.get(lang_key)
            if cached is not None:
                return cached
            if self._lib is None:
                self._lib = self._lib_factory(self._lib_path)
            lib = self._lib
            path = self._model_paths[lang_key]
            if self._check_model_files:
                if not Path(path).is_file():
                    raise FileNotFoundError(
                        f"tinyasr model not found at {path!r}. Decompress vi.tzf.gz / "
                        "ja.tzf.gz into models/ (or set LOCAL_TINYASR_MODEL_VI/JA)."
                    )
                if not Path(self._vad_path).is_file():
                    raise FileNotFoundError(
                        f"tinyasr VAD model not found at {self._vad_path!r}. Decompress "
                        "silero_vad.onnx.gz into models/ (or set LOCAL_TINYASR_VAD)."
                    )
            err = ctypes.create_string_buffer(_ERR_BUF_SIZE)
            handle = lib.tinyasr_load_file(
                path.encode("utf-8"),
                self._vad_path.encode("utf-8"),
                ctypes.addressof(err),
                _ERR_BUF_SIZE,
            )
            if not handle:
                raise RuntimeError(
                    f"tinyasr_load_file failed for {path!r}: {_err_text(err)}"
                )
            try:
                lib.tinyasr_set_threads(handle, self.threads)
                count = int(lib.tinyasr_lang_count(handle))
                codes: list[str] = []
                for i in range(count):
                    raw = lib.tinyasr_lang(handle, i)
                    if raw:
                        code = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                        codes.append(code)
            except Exception:
                try:
                    lib.tinyasr_free(handle)
                except Exception:
                    pass
                raise
            if not codes:
                lib.tinyasr_free(handle)
                raise RuntimeError(
                    f"tinyasr model {path!r} reported no language codes via tinyasr_lang"
                )
            model = _LoadedModel(handle, codes, path)
            self._models[lang_key] = model
            log.info(
                "loaded tinyasr model %r (langs=%s, beam=%d, threads=%d)",
                path, codes, self.beam, self.threads,
            )
            return model

    @staticmethod
    def _resolve_lang_code(lang_key: str, model: _LoadedModel) -> str:
        for code in model.codes:
            if code.lower() == lang_key:
                return code
        for code in model.codes:
            base = re.split(r"[-_]", code.lower(), maxsplit=1)[0]
            if base == lang_key:
                return code
        raise ValueError(
            f"tinyasr model {model.path!r} has no language matching {lang_key!r}; "
            f"tinyasr_lang returned {model.codes}"
        )

    def transcribe(self, audio: bytes, mime: str, language: str) -> str:
        lang_key = self._language_key(language)
        model = self._model_for(lang_key)
        lib = self._lib
        lang_code = self._resolve_lang_code(lang_key, model)
        pcm = self._decode_audio(audio, mime)
        buf, count = _float_buffer(pcm)

        err = ctypes.create_string_buffer(_ERR_BUF_SIZE)
        file_handle = lib.tinyasr_file_new(
            model.handle,
            lang_code.encode("utf-8"),
            self.beam,
            ctypes.addressof(err),
            _ERR_BUF_SIZE,
        )
        if not file_handle:
            raise RuntimeError(
                f"tinyasr_file_new failed for language {lang_code!r}: {_err_text(err)}"
            )
        words: list[dict] = []
        try:
            if count:
                lib.tinyasr_file_push(file_handle, buf, count)
            self._drain_next(lib, file_handle, words)
            lib.tinyasr_file_finish(file_handle)
            self._drain_next(lib, file_handle, words)
        finally:
            lib.tinyasr_file_free(file_handle)
        return words_to_text(words)

    @staticmethod
    def _drain_next(lib, file_handle, words: list[dict]) -> None:
        while True:
            raw = lib.tinyasr_file_next(file_handle)
            if not raw:
                break
            words.extend(_parse_words_json(raw))

    def close(self) -> None:
        with self._lock:
            lib = self._lib
            models = list(self._models.values())
            self._models.clear()
            if lib is not None:
                for model in models:
                    try:
                        lib.tinyasr_free(model.handle)
                    except Exception:
                        log.exception("tinyasr_free failed")
            self._lib = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
