# Vija – Real-Time Bidirectional Speech Translation (Vietnamese ⇄ Japanese)

Real-time bidirectional speech translation system (Vietnamese ⇄ Japanese) between two client devices over WebSocket, featuring energy-based Voice Activity Detection (VAD), Whisper speech recognition (Groq), and context-aware LLM translation (Groq / Gemini) with low latency.

```mermaid
flowchart LR
    A["Browser A"] -->|WebSocket| WS["WebSocket Server"]
    WS --> VAD["Silence Detection (VAD)"]
    VAD --> ASR["Whisper (Groq)"]
    ASR --> MT["LLM Translation (Groq)"]
    MT -->|WebSocket| B["Browser B"]
```

<!-- TODO: Add actual demo image or GIF to docs/demo.gif
![Vija Demo](docs/demo.gif)
-->

---

## Getting Started (3 Steps)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(To use Gemini as an alternate provider, also install: `pip install -r requirements-gemini.txt`)*
   *(To use optional local CPU providers, also install: `pip install -r requirements-local.txt` — see [Local CPU providers](#local-cpu-providers-optional))*
   *(To run the MT benchmark script, also install benchmark-only dependencies: `pip install -r requirements-bench.txt`)*

2. **Configure environment:**
   Copy `.env.example` to `.env` and fill in your `GROQ_API_KEY` (available for free at [console.groq.com](https://console.groq.com)):
   ```bash
   copy .env.example .env    # Linux/macOS: cp .env.example .env
   ```

3. **Start the server:**
   - On Windows: Double-click `run.bat` (or run `.\run.ps1` in PowerShell).
   - Manual command:
     ```bash
     python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
     ```
   - Open browser at: `http://localhost:8000` (use Cloudflare Tunnel `.\cloudflared.exe tunnel --url http://localhost:8000` to test across mobile devices).

---

## Run with Docker

**Option 1: pull the prebuilt image (no Python needed)**

```bash
cp .env.example .env        # then fill in GROQ_API_KEY and ACCESS_PASSWORD
docker run --env-file .env -p 8000:8000 ghcr.io/sirr203/vija:v0.1.0
```
Open `http://localhost:8000`.

**Option 2: Docker Compose (Vija + Caddy reverse proxy + Cloudflare quick tunnel)**

```bash
cp .env.example .env        # set GROQ_API_KEY, ACCESS_PASSWORD, TRUST_PROXY=1
docker compose up -d
docker compose logs cloudflared | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```
The last command prints a temporary public HTTPS URL (it changes on every restart). Caddy is also reachable locally at `http://localhost:8080`. Stop everything with `docker compose down`.

The container runs as a non-root user, enforces `ACCESS_PASSWORD` (`REQUIRE_PASSWORD=1`), runs with `--workers 1`, and exposes `GET /health` for health checks (Caddy blocks `/healthz` from outside).

## Deploy to Render (Free Tier via Docker)

1. Push this repository to GitHub and create a new **Web Service** on [Render](https://render.com) connected to the repo.
2. Select **Docker** as the Runtime/Language (Render uses the root `Dockerfile`), and choose the **Free** instance type (**1 instance only** — rooms and conversation context are stored in RAM, so never scale beyond 1 instance or 1 worker).
3. Configure **Health Check Path** to `/health`.
4. Add the required **Environment Variables** in Render:
   - `GROQ_API_KEY`: your Groq API key.
   - `ACCESS_PASSWORD`: strong room password (**required** — the container refuses to start if empty when `REQUIRE_PASSWORD=1` or `RENDER` is set).
   - `TRUST_PROXY`: `1` (required behind Render's reverse proxy so password brute-force limits track the real client IP via `X-Forwarded-For`).
   - Optional: `MAX_ROOMS=20`, `ROOM_IDLE_TTL_S=300`, `TONE=auto`.
5. Deploy! Render injects `PORT` dynamically (handled by `Dockerfile` via `${PORT:-8000}` and `--workers 1`) and provides an `https://...onrender.com` URL so browser microphones work directly on phones and PCs.

> **Free-tier note:** Render Free instances sleep after ~15 minutes of inactivity. Waking up takes a few seconds and clears any in-memory rooms.

## Configuration Reference (.env)

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(Required for Groq)* | Groq API key for Whisper ASR and LLM MT. May be empty when both custom base URLs below target non-`api.groq.com` servers |
| `GROQ_ASR_BASE_URL` | `https://api.groq.com/openai/v1` | Optional OpenAI-compatible base URL for ASR (`/audio/transcriptions`) |
| `GROQ_MT_BASE_URL` | `https://api.groq.com/openai/v1` | Optional OpenAI-compatible base URL for MT (`/chat/completions`) |
| `GEMINI_API_KEY` | *(Optional)* | Google Gemini API key (optional when using Gemini provider) |
| `ASR_PROVIDER` | `groq` | Speech recognition provider (`groq` / `gemini` / `local` / `tinyasr` / `per_language`). `per_language` routes `vi` → `tinyasr` (beam 4, threads 4) and `ja` → `groq` |
| `ASR_FALLBACK` | `none` | Fallback recognizer when primary ASR hits `WaitTooLong` or HTTP 429/5xx (`none` / `groq` / `gemini` / `local` / `tinyasr` / `per_language`). For `ASR_PROVIDER=per_language`, `ASR_FALLBACK=local` is the recommended `ja` Groq fallback (`faster-whisper` small, CPU int8; measured JA n=30: CER 8.82%, median 4022 ms, p90 4780 ms) |
| `ASR_MAX_WAIT` | `3` | Maximum seconds to wait on ASR rate limit before falling back (when `ASR_FALLBACK` is enabled) |
| `MT_PROVIDER` | `groq` | Translation provider (`groq` / `gemini` / `local`) |
| `GROQ_MT_MODEL` | `openai/gpt-oss-120b` | Translation model on Groq |
| `GROQ_ASR_MODEL` | `whisper-large-v3` | Speech recognition model on Groq |
| `GROQ_ASR_RPM` | `10` | Process-wide Groq ASR admission cap (requests/minute) shared by all peers/rooms when Groq ASR is selected (`ASR_PROVIDER=groq`, or the `ja` route in `ASR_PROVIDER=per_language`); excess requests use `ASR_FALLBACK` if configured, otherwise fail fast with `api_rate_limit` |
| `MT_FALLBACK` | `none` | Fallback translator if primary service fails or times out (`none` / `groq` / `gemini` / `local`) |
| `LOCAL_ASR_MODEL` | `small` | faster-whisper model name/path for `ASR_PROVIDER=local` |
| `LOCAL_ASR_COMPUTE_TYPE` | `int8` | faster-whisper compute type (CPU) |
| `LOCAL_ASR_VAD_FILTER` | `1` | Enable Silero VAD filtering in faster-whisper |
| `LOCAL_TINYASR_LIB` | `models/tinyasr.dll` (Windows; `models/libtinyasr.so` Linux, `models/libtinyasr.dylib` macOS) | Path to locally built tinyasr shared library for `ASR_PROVIDER=tinyasr` |
| `LOCAL_TINYASR_MODEL_VI` | `models/vi.tzf` | Decompressed tinyasr Vietnamese model |
| `LOCAL_TINYASR_MODEL_JA` | `models/ja.tzf` | Decompressed tinyasr Japanese model |
| `LOCAL_TINYASR_VAD` | `models/silero_vad.onnx` | Decompressed Silero VAD ONNX model for tinyasr |
| `LOCAL_TINYASR_BEAM` | `4` | Beam width for tinyasr full-context passes |
| `LOCAL_TINYASR_THREADS` | `1` | tinyasr worker threads |
| `LOCAL_MT_MODEL` | `models/nllb-200-distilled-600M-ct2-int8` | Path to pre-converted NLLB-200 distilled 600M CTranslate2 int8 model |
| `LOCAL_MT_COMPUTE_TYPE` | `int8` | CTranslate2 compute type (CPU) |
| `LOCAL_MT_BEAM_SIZE` | `2` | Beam size for local NLLB translation |
| `TONE` | `auto` | Translation tone: `auto` (preserves original nuance), `polite` (polite style, です/ます), `casual` (informal style) |
| `ACCESS_PASSWORD` | *(Empty)* | Room & lobby API access password (mandatory when `REQUIRE_PASSWORD=1` or on Render) |
| `REQUIRE_PASSWORD` | `0` (`1` in Docker) | Refuse server startup if `ACCESS_PASSWORD` is empty |
| `TRUST_PROXY` | `0` | Set to `1` behind Render / Cloudflare Tunnel / Reverse Proxy to read client IP from `X-Forwarded-For` |
| `MAX_ROOMS` | `20` | Maximum concurrent active/pending rooms held in RAM |
| `ROOM_IDLE_TTL_S` | `300` | Seconds before an empty room created via `POST /api/rooms` with no WebSocket join expires |
| `AUDIO_PER_MIN` | `15` | Maximum number of voice segments allowed per minute per user |
| `MAX_AUDIO_S` | `30` | Maximum recording duration per utterance (seconds) |
| `MIN_SPEECH_DBFS`| `-48` | Minimum audio energy threshold (dBFS) for speech activity detection |

### Using a local OpenAI-compatible server (base URL override)

`GROQ_ASR_BASE_URL` and `GROQ_MT_BASE_URL` let the existing Groq HTTP client talk to any server exposing OpenAI-compatible endpoints (`POST /audio/transcriptions` for ASR and `POST /chat/completions` for MT). When the host is not `api.groq.com`, `GROQ_API_KEY` may be left empty; when using `api.groq.com` without a key, startup still fails with a clear `GROQ_API_KEY` error.

Example `.env` (point ASR and MT at local servers, or at the same server if it implements both endpoints):

```dotenv
GROQ_API_KEY=
GROQ_ASR_BASE_URL=http://127.0.0.1:8001/v1
GROQ_MT_BASE_URL=http://127.0.0.1:8002/v1
GROQ_ASR_MODEL=whisper-large-v3
GROQ_MT_MODEL=openai/gpt-oss-120b
```

> **Note:** Only the URL/key wiring is verified in this repository (with `httpx.MockTransport`). Compatibility with any specific local server implementation (e.g. llama.cpp server, whisper.cpp server, vLLM, LocalAI, Speaches, etc.) is **unverified**: the server must implement the exact OpenAI-compatible paths above. `bench.py`/`bench_mt.py` will use these URLs automatically through the same client.

### Local CPU providers (optional)

Local providers are **optional** and are not installed by default or in the Docker image. Install the Python dependencies with `pip install -r requirements-local.txt`. They run on CPU and target a ~8 GB RAM machine without GPU (NLLB-200 weights ~0.6 GB plus the selected ASR model; tinyasr INT4 models are ~35–40 MB each compressed).

**Local ASR (`ASR_PROVIDER=local`)** — `faster-whisper`:
- Default model: `small` (`LOCAL_ASR_MODEL`), `device=cpu`, `compute_type=int8`, `vad_filter` enabled (`LOCAL_ASR_VAD_FILTER=1`).
- The model is loaded lazily once per model name and reused; transcription is serialized with a thread lock because the pipeline calls `interpret` via `asyncio.to_thread`.
- `language` (ISO code like `vi`/`ja`), `vad_filter`, and `compute_type` are the documented `faster-whisper`/CTranslate2 parameters (verified with `faster-whisper 1.2.1`, `av 18.1.1`, `ctranslate2 4.9.4`). Segment filtering reuses the same `no_speech_prob`/`avg_logprob`/`compression_ratio` thresholds as `clean_transcript`.
- Per-language model override is supported via `LOCAL_ASR_MODEL_VI` / `LOCAL_ASR_MODEL_JA`; no specific fine-tuned Vietnamese/Japanese model has been verified yet, so no model path/conversion recipe is documented here.
- Recommended `ja` Groq fallback for `ASR_PROVIDER=per_language` (`ASR_FALLBACK=local`): measured on the JA eval set (`n=30`, `faster-whisper` small, CPU int8) at **CER 8.82%**, median latency **4021.985 ms**, p90 **4779.834 ms** (see the ASR benchmark below).
- Note: `requirements-local.txt` pins `av>=11,<19` because faster-whisper 1.2.1 calls `av.open(..., metadata_errors="ignore")`, which fails with PyAV 19.

**Local ASR candidate (`ASR_PROVIDER=tinyasr`)** — tinyasr (Apache-2.0, Rust, INT4 Zipformer):
- Disabled by default; `app/services/tinyasr.py` is imported lazily by the factory only when `ASR_PROVIDER=tinyasr`, `ASR_FALLBACK=tinyasr`, or `ASR_PROVIDER=per_language` (which routes `vi` → tinyasr beam 4 / threads 4 and `ja` → Groq). It uses Python stdlib at import time; PyAV/NumPy are used lazily to decode input audio to 16 kHz mono float32.
- Requires a shared library built from a **local copy** of <https://github.com/dkaraush/tinyasr> (do not edit the upstream repo). The C ABI was checked against upstream `include/tinyasr.h` and `src/ffi.rs` (version 10). In the local copy, add `"cdylib"` to `[lib] crate-type` in `Cargo.toml` (for example `crate-type = ["rlib", "staticlib", "cdylib"]`) and build:
  ```bash
  cargo build --release --features c-api
  ```
  Copy `target/release/tinyasr.dll` (Windows; `libtinyasr.so` on Linux, `libtinyasr.dylib` on macOS) into `models/` or set `LOCAL_TINYASR_LIB`.
- Decompress the upstream models `vi.tzf.gz`, `ja.tzf.gz`, and `silero_vad.onnx.gz` into plain files under `models/` (`models/` is gitignored): `models/vi.tzf`, `models/ja.tzf`, `models/silero_vad.onnx`. Build verified on Windows with Rust 1.101.0 (`x86_64-pc-windows-gnu`); `tinyasr_version()` returned `10`.
- Runtime behavior: each language model is loaded once and reused. Every `transcribe` call creates a fresh `tinyasr_file` object on the calling thread with **exactly one** language code obtained from `tinyasr_lang` (`vi.tzf` reports `vi`; `ja.tzf` reports `ja`, `ja-Hira`, `ja-Kana`, and `ja` is selected for Japanese requests). Audio is passed as 16 kHz mono float PCM; JSON word arrays returned by `tinyasr_file_next` are drained and joined into text (honoring the `join` flag), and the file object is always freed in a `finally` block. Model loading/freeing is locked; separate requests use separate file objects because library file/session objects are not thread-safe while a model may serve several sessions.
- Tests: mock unit tests always run; real model tests run only with `RUN_LOCAL_MODEL_TESTS=1`. The real test is a load/decode smoke test on silence, not an accuracy benchmark.
- **Measured on local eval audio only:** `data/audio_eval/` is not tracked in this repository. The benchmark below reports measured results on local eval audio (`n=30` clips per language, one podcast per language); rerun `bench_asr.py` on your own recordings before generalizing. Upstream model/license: Apache-2.0; Silero VAD: MIT.

**Local MT (`MT_PROVIDER=local`)** — NLLB-200 distilled 600M via CTranslate2 int8:
- Language codes used: `vie_Latn` (Vietnamese) and `jpn_Jpan` (Japanese).
- Pre-converted model used and tested: <https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8> (revision `302d78f00e6fdb50a1064059df7c392b735e9d05`, `model.bin` ≈ 622.6 MB, license `cc-by-nc-4.0`). Download command that was run:
  ```bash
  python -c "from huggingface_hub import snapshot_download; snapshot_download('JustFrederik/nllb-200-distilled-600M-ct2-int8', local_dir='models/nllb-200-distilled-600M-ct2-int8')"
  ```
- **Limitation:** NLLB-200 is not an LLM and does **not** understand `tone` or conversation `context`. Vija accepts both parameters for interface compatibility but intentionally ignores them for `MT_PROVIDER=local`; only `polite`/`casual`/`auto` prompts and prior-sentence context apply to Groq/Gemini. Translation quality/latency is measured in the Benchmark section; do not assume parity with Groq.
- Missing optional libraries raise a clear `ImportError` mentioning `requirements-local.txt`; importing `app.services.factory` or other modules does not crash when local dependencies are absent.

---

## Benchmark Results

### Machine Translation: local vs Groq (draft references)

`bench_mt.py` translates the 50 pairs in `data/mt_eval.json` in both directions and reports corpus chrF, per-request latency (median / p90), and peak process RSS. Each provider runs in its own subprocess so peak RAM is isolated.

> **Draft references — not ground truth:** `data/mt_eval.json` is AI-drafted Vietnamese–Japanese pairs, **not reviewed by a native speaker**, and is marked `"status": "draft_unverified"`. The chrF numbers below are only a rough relative signal and must **not** be cited as a quality verdict until a native speaker reviews the references.

Install the benchmark-only dependency (`sacrebleu`; not installed by default or in Docker), then run:

```bash
pip install -r requirements-bench.txt
python bench_mt.py --providers groq,local
```

Measured local run (2026-12-18; Windows 11 `10.0.26300`, Python 3.12.3, 6 logical CPUs, 7,549.3 MB RAM, CPU-only; `LOCAL_MT_MODEL=models/nllb-200-distilled-600M-ct2-int8`, `LOCAL_MT_COMPUTE_TYPE=int8`, `LOCAL_MT_BEAM_SIZE=2`):

```bash
python bench_mt.py --provider local --json-out C:\Users\ACER\AppData\Local\Temp\opencode\bench_mt_local.json
```

| Provider | Direction | n ok/att | chrF* (draft refs) | MT latency median / p90 | Peak RSS / delta | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| local — NLLB-200 distilled 600M, CTranslate2 int8, CPU | vi → ja | 50/50 | 36.81 | 566.0 / 723.6 ms | 999.0 MB / +978.2 MB | 7.6 s model warmup excluded from per-request timing |
| local — same model/process | ja → vi | 50/50 | 53.49 | 676.6 / 824.8 ms | 999.0 MB / +978.2 MB | 50 requests |
| Groq — `openai/gpt-oss-120b` | vi → ja | 1/1 (spot check) | n/a | 667.2 ms / n/a (single request) | not measured | Live key valid; only one translation request was run, not the 50-pair benchmark |

On 2026-12-26 the refreshed local Groq key returned HTTP 200 from `GET /openai/v1/models`, and a single live `GroqTranslator` call succeeded (667.2 ms; see the live spot check below). The full `bench_mt.py --provider groq` 50-pair run was not executed, so no Groq chrF score or benchmark distribution exists yet.

*Limitations:*
- `data/mt_eval.json` is a draft and has not been validated by native speakers; chrF is computed only against those draft references (n = 50 text pairs, not audio clips).
- Local latency and RSS are single-run measurements and vary slightly between runs on the same machine (an earlier run on this machine measured vi → ja 574.2 / 744.7 ms and ja → vi 669.1 / 881.4 ms median / p90).
- NLLB-200 is not an LLM and ignores `tone` and conversation `context` (see [Local CPU providers](#local-cpu-providers-optional)).
- Local latency/RAM numbers apply to this CPU-only machine and are not directly comparable to the single-request Groq spot check below.

### ASR providers benchmark (measured)

`bench_asr.py` measures WER (Vietnamese) / CER (Japanese), per-request latency (median / p90), and peak process RSS for `groq`, `faster-whisper-small`, `phowhisper-small`, and `tinyasr`. Each provider configuration runs in its own subprocess so peak RSS values do not blend. For tinyasr, the default run tests all four combinations of `beam=1`/`beam=4` and `threads=1`/`threads=4`.

Measured results below use **n=30** clips per language from **one podcast per language**, with **per-clip mean** WER/CER. References come from the podcast script and were **not manually verified**; **faster-whisper was used for QC**. Latency excludes warmup (`warmup_ms` in the JSON output). `data/audio_eval/` is not tracked in this repository.

| Language | Provider | Model / config | Metric | n ok/att | Mean (per-clip) | Latency median / p90 | Peak RSS / delta |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Vietnamese (`vi`) | Groq | `whisper-large-v3` | WER | 30/30 | 2.61% | 7001 / 7561 ms | 41.8 MB / +20.2 MB |
| Vietnamese (`vi`) | faster-whisper | `small` (CPU int8) | WER | 30/30 | 9.91% | 4285 / 6995 ms | 713.7 MB / +692.1 MB |
| Vietnamese (`vi`) | tinyasr | beam=1, threads=1 | WER | 30/30 | 3.66% | 684 / 978 ms | 125.5 MB / +103.9 MB |
| Vietnamese (`vi`) | tinyasr | beam=1, threads=4 | WER | 30/30 | 3.66% | 330 / 467 ms | 138.9 MB / +117.3 MB |
| Vietnamese (`vi`) | tinyasr | beam=4, threads=1 | WER | 30/30 | 3.21% | 765 / 1021 ms | 125.8 MB / +104.3 MB |
| Vietnamese (`vi`) | tinyasr | beam=4, threads=4 | WER | 30/30 | 3.21% | 441 / 530 ms | 138.5 MB / +117.0 MB |
| Japanese (`ja`) | Groq | `whisper-large-v3` | CER | 30/30 | 5.96% | 7049 / 7461 ms | 42.0 MB / +20.3 MB |
| Japanese (`ja`) | faster-whisper | `small` (CPU int8) | CER | 30/30 | 8.82% | 4022 / 4780 ms | 713.5 MB / +691.8 MB |
| Japanese (`ja`) | tinyasr | beam=1, threads=1 | CER | 30/30 | 22.46% | 756 / 898 ms | 133.4 MB / +111.7 MB |
| Japanese (`ja`) | tinyasr | beam=1, threads=4 | CER | 30/30 | 22.46% | 385 / 460 ms | 143.8 MB / +122.2 MB |
| Japanese (`ja`) | tinyasr | beam=4, threads=1 | CER | 30/30 | 25.41% | 844 / 989 ms | 133.2 MB / +111.6 MB |
| Japanese (`ja`) | tinyasr | beam=4, threads=4 | CER | 30/30 | 25.41% | 439 / 541 ms | 144.2 MB / +122.5 MB |

The script requires **real recordings** in `data/audio_eval/` plus a JSON object mapping filename to reference transcript (`data/audio_eval/refs_vi.json` or `refs_ja.json`, or pass `--refs`). It never generates or substitutes audio. `phowhisper-small` was not included in these measured runs.

```bash
python bench_asr.py --lang vi --audio-dir data/audio_eval --refs data/audio_eval/refs_vi.json
python bench_asr.py --lang ja --audio-dir data/audio_eval --refs data/audio_eval/refs_ja.json
```

- `phowhisper-small` uses `vinai/PhoWhisper-small` via `transformers` + PyTorch CPU (`PHOWHISPER_MODEL` overrides the model id); install `torch` and `transformers` first.
- `tinyasr` uses the locally built `LOCAL_TINYASR_LIB` and decompressed models described above; override the matrix with `--tinyasr-beams` / `--tinyasr-threads`.
- The first clip warms up local models (including model load; recorded separately as `warmup_ms`, excluded from latency stats). Fewer than 30 scored real clips prints an explicit insufficient-sample warning (`n < 30` is not enough to draw conclusions).
- Use `--json-out bench_asr_<lang>.json` for per-clip rows, summaries, and machine info.

### Live Groq spot check (2026-12-26)

A single live ASR request and a single live MT request were run on this machine with the refreshed Groq key (`GET /openai/v1/models` → HTTP 200). These are one-shot spot checks (`n = 1`), not a latency distribution or accuracy benchmark.

| Stage | Model | Input | Live latency | Observed result |
| :--- | :--- | :--- | :---: | :--- |
| ASR | `whisper-large-v3` | 0.6 s synthetic 440 Hz tone WAV generated by the helper in `tests/test_tone_ws.py` (not human speech) | 437.0 ms | HTTP 200; transcript `"Hãy subscribe cho kênh Ghiền Mì Gõ..."` is a known Whisper hallucination on non-speech audio, not valid recognition accuracy |
| MT (vi → ja) | `openai/gpt-oss-120b` | `"Xin chào, hôm nay thời tiết đẹp quá."` | 667.2 ms | `"こんにちは、今日は天気が…ですか？"` (output recorded verbatim) |

The earlier n = 20 historical Groq latency table (ASR/MT/end-to-end medians and p90s) is superseded by this live spot check because it could not be re-measured here: the original audio clips are not tracked in this repository. The WER/CER table below remains explicitly historical and is superseded by the measured ASR providers benchmark above.

### Recognition Accuracy (WER / CER — historical Groq run)

| Language | Metric | Whisper (Groq) | Notes |
| :--- | :---: | :---: | :--- |
| **Vietnamese** (`refs_vi.json`) | WER | 9.4% | historical CSV: n = 5 clips with non-empty references (15 of 20 refs empty); not re-measured |
| **Japanese** (`refs_ja.json`) | CER | Not measured | 0 of 20 references are non-empty; `bench_two_step_ja2vi_groq.csv` has 0 scored rows |

- The 9.4% Vietnamese WER is the mean of the 5 scored rows (`score` values 0.067, 0.129, 0.070, 0.068, 0.136) in `bench_two_step_vi2ja_groq.csv`; n = 5 is too small for statistical confidence.
- Audio clips are excluded from this repository (`audio/` is gitignored), so WER/CER cannot be re-measured here without local audio recordings. Run `python bench.py refs_vi.json ./audio --src Vietnamese --dst Japanese --tag groq` with your own audio if needed.
- Translation quality has not been evaluated by native speakers.

---

## Test Data

- **Data Source:** Audio clips were sampled from public videos/podcasts (one podcast per language for the measured ASR benchmark) for private testing and are excluded from the repository (`data/audio_eval/`, `eval_artifacts_backup/`, and `eval_results/` are enforced via `.gitignore`).
- **MT Evaluation Draft:** `data/mt_eval.json` contains 50 AI-drafted Vietnamese–Japanese text pairs, explicitly marked `draft_unverified` and not reviewed by a native speaker; it is used only by `bench_mt.py` for rough relative comparisons.
- **Latency Variability:** Clip durations vary, so latency figures are intended for general reference.
- **Metric Evaluation:** WER/CER accuracy scores are calculated solely for clips with valid ground truth references (clips with empty string `""` in reference files bypass error calculations and record timing only).

---

## Known Limitations

- **Hands-Free Mode:** Integrated AudioWorklet + VAD automatically segments utterances after ~0.8 s of silence. Using headphones is strongly recommended to prevent microphone acoustic feedback from device speakers.
- **No Text Streaming:** Translated text is delivered in full once LLM generation finishes; token-by-token streaming is currently not supported.
- **No Chunked Audio Streaming:** Voice segments are transmitted upon utterance completion rather than streamed incrementally.
- **Groq Free-Tier Rate Limits:** Observed Groq free-tier Whisper limits are **10 requests/minute and 100 requests/day**. Automated benchmarks should use pacing pauses between requests. `AUDIO_PER_MIN=15` remains a per-peer anti-spam limit. `GROQ_ASR_RPM=10` is enforced process-wide by a shared `RateLimiter` in `app/main.py` acquired before Groq ASR: with `ASR_PROVIDER=groq` all speech consumes the bucket; with `ASR_PROVIDER=per_language` only the `ja` (Groq) route consumes it, while `vi` (tinyasr) is local and not gated. Excess requests are routed to the configured `ASR_FALLBACK` (if available) or rejected immediately with `api_rate_limit` instead of queueing up to 60 s. Hitting the daily 100 RPD cap makes Groq return HTTP 429 (`requests per day (RPD)`); after bounded retries `FallbackRecognizer` routes to `ASR_FALLBACK` when configured (for example `ASR_FALLBACK=local` for the `ja` route, measured on JA n=30 at CER 8.82%, median 4021.985 ms, p90 4779.834 ms), otherwise the request ends with `api_rate_limit`. `ASR_MAX_WAIT` and the fallback inside `GroqRecognizer` still handle provider-side `WaitTooLong`/429 errors. The shared bucket is per process/uvicorn worker, so multi-worker deployments need external coordination.
- **iOS Safari Support:** Requires further testing regarding MediaStream AudioContext permission constraints in newer iOS Safari versions.
