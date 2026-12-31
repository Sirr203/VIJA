"""Optional local providers (CPU, int8). Heavy dependencies are imported lazily.

Install optional dependencies with:
    pip install -r requirements-local.txt

These classes only use Python stdlib at import time, so importing the module (or
the rest of the app) never fails when the optional libraries are missing.
"""
import importlib.util
import io
import logging
import os
import threading
from pathlib import Path

from app.services.base import SpeechRecognizer, Translator
from app.services.groq import clean_transcript

log = logging.getLogger("vija.local")

_LOCAL_INSTALL_HINT = (
    "Install optional local dependencies with: pip install -r requirements-local.txt"
)
_ISO = {
    "Vietnamese": "vi",
    "Japanese": "ja",
    "English": "en",
    "vi": "vi",
    "ja": "ja",
    "en": "en",
}
_NLLB = {
    "Vietnamese": "vie_Latn",
    "Japanese": "jpn_Jpan",
    "English": "eng_Latn",
    "vi": "vie_Latn",
    "ja": "jpn_Jpan",
    "en": "eng_Latn",
}
DEFAULT_LOCAL_ASR_MODEL = "small"
DEFAULT_LOCAL_MT_MODEL = "models/nllb-200-distilled-600M-ct2-int8"


def _require_module(module_name: str, import_name: str | None = None) -> None:
    if importlib.util.find_spec(import_name or module_name) is None:
        raise ImportError(f"{module_name} is not installed. {_LOCAL_INSTALL_HINT}")


def _load_whisper_model(model_name: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device=device, compute_type=compute_type)


def _load_ct2_translator(model_path: str, device: str, compute_type: str, intra_threads: int):
    import ctranslate2

    return ctranslate2.Translator(
        model_path,
        device=device,
        compute_type=compute_type,
        intra_threads=intra_threads,
    )


def _load_nllb_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


class LocalRecognizer(SpeechRecognizer):
    """faster-whisper speech recognizer on CPU with int8 weights.

    Model loading is lazy, cached per model name, and protected by a lock because
    `interpret` is called from worker threads via `asyncio.to_thread`. VAD
    (`vad_filter`) and segment filtering (`no_speech_prob`, `avg_logprob`,
    `compression_ratio`) match the Groq Whisper path.

    Environment variables:
      LOCAL_ASR_MODEL        model name/path (default: small)
      LOCAL_ASR_MODEL_VI     optional Vietnamese-specific model override
      LOCAL_ASR_MODEL_JA     optional Japanese-specific model override
      LOCAL_ASR_DEVICE       device (default: cpu)
      LOCAL_ASR_COMPUTE_TYPE compute type (default: int8)
      LOCAL_ASR_VAD_FILTER   "1"/"0" (default: 1)
    """

    provider = "local"

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str | None = None,
        compute_type: str | None = None,
        vad_filter: bool | None = None,
        model_factory=None,
        language_models: dict[str, str] | None = None,
    ):
        self.model = model_name or os.getenv("LOCAL_ASR_MODEL", DEFAULT_LOCAL_ASR_MODEL)
        self.device = device or os.getenv("LOCAL_ASR_DEVICE", "cpu")
        self.compute_type = compute_type or os.getenv("LOCAL_ASR_COMPUTE_TYPE", "int8")
        if vad_filter is None:
            raw_vad = os.getenv("LOCAL_ASR_VAD_FILTER", "1").strip().lower()
            vad_filter = raw_vad not in ("0", "false", "no", "off", "")
        self.vad_filter = bool(vad_filter)

        if model_factory is None:
            _require_module("faster-whisper", "faster_whisper")
            model_factory = _load_whisper_model
        self._model_factory = model_factory
        self._models: dict[str, object] = {}
        self._lock = threading.Lock()
        if language_models is not None:
            self._language_models = {k: (v or "").strip() for k, v in language_models.items()}
        else:
            self._language_models = {
                "vi": (os.getenv("LOCAL_ASR_MODEL_VI") or "").strip(),
                "ja": (os.getenv("LOCAL_ASR_MODEL_JA") or "").strip(),
            }

    @staticmethod
    def _lang_code(language: str) -> str:
        mapped = _ISO.get(language)
        if mapped:
            return mapped
        return (language or "").strip().lower()[:2]

    def _model_name_for(self, lang_code: str) -> str:
        return self._language_models.get(lang_code) or self.model

    def _get_model(self, model_name: str):
        if model_name not in self._models:
            log.info("loading local ASR model %r (device=%s, compute_type=%s)", model_name, self.device, self.compute_type)
            self._models[model_name] = self._model_factory(model_name, self.device, self.compute_type)
        return self._models[model_name]

    def transcribe(self, audio: bytes, mime: str, language: str) -> str:
        lang_code = self._lang_code(language)
        model_name = self._model_name_for(lang_code)
        with self._lock:
            model = self._get_model(model_name)
            stream, _info = model.transcribe(
                io.BytesIO(audio),
                language=lang_code or None,
                vad_filter=self.vad_filter,
                temperature=0,
            )
            segments = []
            for seg in stream:
                if isinstance(seg, dict):
                    segments.append(seg)
                else:
                    segments.append({
                        "text": getattr(seg, "text", "") or "",
                        "no_speech_prob": getattr(seg, "no_speech_prob", 0.0) or 0.0,
                        "avg_logprob": getattr(seg, "avg_logprob", 0.0) or 0.0,
                        "compression_ratio": getattr(seg, "compression_ratio", 0.0) or 0.0,
                    })
            return clean_transcript({"segments": segments})


class LocalTranslator(Translator):
    """NLLB-200 distilled 600M translator via CTranslate2 int8 on CPU.

    LIMITATION: NLLB does not understand `tone` or conversation `context`.
    Both parameters are accepted for interface compatibility but intentionally
    ignored; only `text`, `src` and `dst` affect the translation.

    Environment variables:
      LOCAL_MT_MODEL         path to pre-converted CTranslate2 model directory
                             (default: models/nllb-200-distilled-600M-ct2-int8)
      LOCAL_MT_DEVICE        device (default: cpu)
      LOCAL_MT_COMPUTE_TYPE  compute type (default: int8)
      LOCAL_MT_THREADS       CTranslate2 intra_threads (default: 0 = library default)
      LOCAL_MT_BEAM_SIZE     beam size (default: 2)
      LOCAL_MT_MAX_DECODING_LENGTH maximum decoded tokens (default: 256)
    """

    def __init__(
        self,
        model_path: str | None = None,
        *,
        device: str | None = None,
        compute_type: str | None = None,
        intra_threads: int | None = None,
        beam_size: int | None = None,
        max_decoding_length: int | None = None,
        translator=None,
        tokenizer=None,
        translator_factory=None,
        tokenizer_factory=None,
        tone: str | None = None,
    ):
        self.model = model_path or os.getenv("LOCAL_MT_MODEL", DEFAULT_LOCAL_MT_MODEL)
        self.device = device or os.getenv("LOCAL_MT_DEVICE", "cpu")
        self.compute_type = compute_type or os.getenv("LOCAL_MT_COMPUTE_TYPE", "int8")
        self.intra_threads = (
            intra_threads if intra_threads is not None else int(os.getenv("LOCAL_MT_THREADS", "0"))
        )
        self.beam_size = beam_size if beam_size is not None else int(os.getenv("LOCAL_MT_BEAM_SIZE", "2"))
        self.max_decoding_length = (
            max_decoding_length
            if max_decoding_length is not None
            else int(os.getenv("LOCAL_MT_MAX_DECODING_LENGTH", "256"))
        )
        self.tone = tone or os.getenv("TONE", "auto")  # accepted for compatibility; not used by NLLB

        uses_real = (
            translator is None
            and tokenizer is None
            and translator_factory is None
            and tokenizer_factory is None
        )
        if translator is None and translator_factory is None:
            _require_module("ctranslate2")
            translator_factory = _load_ct2_translator
        if tokenizer is None and tokenizer_factory is None:
            _require_module("transformers")
            tokenizer_factory = _load_nllb_tokenizer
        if uses_real and not Path(self.model).is_dir():
            raise FileNotFoundError(
                f"Local NLLB CTranslate2 model not found at {self.model!r}. "
                "Download the pre-converted model: python -c \"from huggingface_hub import "
                "snapshot_download; snapshot_download('JustFrederik/nllb-200-distilled-600M-ct2-int8', "
                f"local_dir='{DEFAULT_LOCAL_MT_MODEL}')\" or set LOCAL_MT_MODEL to its directory."
            )

        self._translator_obj = translator
        self._tokenizer_obj = tokenizer
        self._translator_factory = translator_factory
        self._tokenizer_factory = tokenizer_factory
        self._lock = threading.Lock()

    @staticmethod
    def _nllb_code(language: str) -> str:
        code = _NLLB.get(language)
        if code:
            return code
        lowered = (language or "").strip().lower()
        for name, mapped in _NLLB.items():
            if name.lower() == lowered:
                return mapped
        raise ValueError(f"Unsupported language for local NLLB: {language!r}")

    def _ensure_loaded(self):
        if self._translator_obj is None:
            log.info(
                "loading local MT model %r (device=%s, compute_type=%s)",
                self.model, self.device, self.compute_type,
            )
            self._translator_obj = self._translator_factory(
                self.model, self.device, self.compute_type, self.intra_threads
            )
        if self._tokenizer_obj is None:
            self._tokenizer_obj = self._tokenizer_factory(self.model)
        return self._translator_obj, self._tokenizer_obj

    def translate(self, text: str, src: str, dst: str, context=None, tone: str | None = None) -> str:
        # NLLB has no tone/context conditioning; intentionally ignored.
        if not text or not text.strip():
            return ""
        src_code = self._nllb_code(src)
        dst_code = self._nllb_code(dst)
        with self._lock:
            translator, tokenizer = self._ensure_loaded()
            tokenizer.src_lang = src_code
            token_ids = tokenizer.encode(text)
            source_tokens = tokenizer.convert_ids_to_tokens(token_ids)
            results = translator.translate_batch(
                [source_tokens],
                target_prefix=[[dst_code]],
                beam_size=self.beam_size,
                max_decoding_length=self.max_decoding_length,
            )
            out_tokens = results[0].hypotheses[0]
            out_ids = tokenizer.convert_tokens_to_ids(out_tokens)
            return tokenizer.decode(out_ids, skip_special_tokens=True).strip()
