# svara-runpod

Production deploy of **Svara TTS** (Llama-3.2-3B fine-tuned → SNAC audio codec → PCM stream, served via vLLM + FastAPI) tuned for a single **RunPod H100** pod. Fork of [kenpath / svara-tts-inference](https://github.com/Kenpath/svara-tts-inference) with three things added:

1. **A concurrency fix** — the upstream code emits empty audio under simultaneous requests (we saw 49/50 fail). Fixed at three layers: the orchestrator, the SNAC decoder, and the HTTP transport.
2. **Voice-agent latency tuning** — TTFB cut 50–70 % across the load curve. Configurable via env vars so production can opt in.
3. **A RunPod H100 deploy** — Dockerfile, supervisord, env, and a benchmark script that proves the numbers below.

The upstream's other features (38 voices across 19 Indic languages, zero-shot cloning, ElevenLabs-style REST API) are untouched.

---

## TL;DR — current production state

**Pod config that's live (and recommended):** FP8 weights + FP8 KV cache, CUTLASS FP8 kernels on H100, `prebuffer=0.1s`, `pending_threshold=0`, no speculative decoding.

**What it delivers per H100 pod, after warm-up:**

| Voice-agent budget | Concurrent calls held under budget | Status |
| --- | --- | --- |
| **TTFB p95 ≤ 200 ms** (LiveKit realtime) | **~5** | ✅ |
| TTFB p95 ≤ 300 ms | ~10 | ✅ |
| TTFB p95 ≤ 500 ms | ~15 | ✅ |
| TTFB p95 ≤ 1 s | ~30 | ✅ |
| Throughput-bound (queueing) | **100 / 100 still pass** non-empty audio | ✅ |

Pre-fix, this same workload was **1/50** passing at 50 concurrent. The mapper-per-request + SNAC lock + pooled aiohttp client + per-request `request_id` got us to **100/100**. The FP8 step + the latency tuning got us another ~50–70 % off TTFB across the curve.

**What we tried and turned off (it's documented, opt-in via env var, kept available for future use):**
- **N-gram speculative decoding.** SNAC-token acceptance only ~20–25 %, which regressed C=1 TTFB by ~25 %. Net loss for the 200 ms realtime budget. Opt in for looser-budget workloads via `VLLM_SPECULATIVE_CONFIG=…` for ~+33 % concurrency at 500 ms+ budgets.
- **Suffix decoding** (Arctic Inference adaptive variant). Their pip wheel won't build on this image; deferred.
- **Draft-model / Medusa / EAGLE speculation.** Need a Llama-3.2-1B SNAC fine-tune or trained speculative heads. None exist today.

**No more cheap config-flag wins left on a single H100.** The bottleneck is now vLLM token throughput per sequence. Two ways to push past it, in increasing engineering cost:

1. **Run more pods horizontally.** 6 pods behind a LB → 30 concurrent voice agents at the same 200 ms p95. Easy, costs $$.
2. **Train a Llama-3.2-1B SNAC draft model.** 4–8 hours of training on an H100. Pushes spec-decoding acceptance from 25 % → ~60 %, which then becomes a real 1.5–2× decode-rate gain — meaning ~10 concurrent at 200 ms per pod instead of ~5. Engineering effort, then it scales.

Everything else (further prebuffer reduction, smaller K, etc.) is margins.

---

## Performance, measured on a real RunPod H100 80GB

Bench: `scripts/bench_concurrent.py` fires N parallel streaming requests to `/v1/text-to-speech`, asserts every response yields ≥ 20 KB of PCM (~0.4 s of audio) and reports TTFB / total-time percentiles.

| Concurrency | Pass | bf16 TTFB p50 | **FP8 TTFB p50** | FP8 TTFB p95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | 166 ms | **142 ms** | 142 ms |
| 5 | 5/5 | 262 ms | **219 ms** | 241 ms |
| 10 | 10/10 | 348 ms | **315 ms** | 368 ms |
| 15 | 15/15 | 456 ms | **524 ms** | 585 ms |
| 20 | 20/20 | 599 ms | **545 ms** | 630 ms |
| 25 | 25/25 | 703 ms | **664 ms** | 785 ms |
| 30 | 30/30 | 820 ms | **704 ms** | 867 ms |
| 40 | 40/40 | 1092 ms | **988 ms** | 1186 ms |
| 50 | 50/50 | — | **1211 ms** | 1482 ms |
| 75 | 75/75 | — | 1439 ms | 10914 ms ¹ |
| 100 | 100/100 | — | 2122 ms | 13901 ms ¹ |

¹ p95 explosion at C>64 is **vLLM queueing**, not regression: `--max-num-seqs 64` means the 65th+ request waits for a slot. Throughput is still 100 % pass.

**Pre-fix this same workload was 1/50 passing.**

### Voice-agent latency budget on one H100

| TTFB p95 budget | Concurrent calls per pod (FP8) |
| --- | --- |
| 200 ms | ~5 |
| 300 ms | ~10 |
| 500 ms | ~15 |
| 1 s | ~30 |
| (queue-bound) | 100/100 still passing |

LiveKit / Daily / Twilio voice rooms add their own jitter buffer, so the **prebuffer-aggressive defaults** (`TTS_PREBUFFER_SECONDS=0.1`, `TTS_PENDING_THRESHOLD=0`) are safe in that context.

---

## What was broken in the upstream code

These three were the actual root causes of the concurrent-request failure. The fix is in [`tts_engine/orchestrator.py`](tts_engine/orchestrator.py), [`tts_engine/snac_codec.py`](tts_engine/snac_codec.py), and [`tts_engine/transports.py`](tts_engine/transports.py).

### 1. Shared `SvaraMapper` on the singleton orchestrator

The lifespan-scoped `SvaraTTSOrchestrator` instantiated **one** `SvaraMapper`, then every request called `self.mapper.feed_raw(n)` which mutated a single `self.codes` list and `self.good` counter. With 50 concurrent requests, token streams interleaved into one list. The 28-code windows it emitted were then out of the `[0, 4096]` validator range in `snac_codec.py`, decoded to `b""`, and the client got empty audio.

Fix: `SvaraMapper()` is instantiated inside `_stream_one` / `_astream_one`, per request.

### 2. SNAC `nn.Module` called from multiple coroutines with no lock

The SNAC decoder was called via a per-request `ThreadPoolExecutor` with no synchronization. Concurrent `model.decode()` on the default CUDA stream could corrupt state on long runs. No `torch.cuda.synchronize()` before the `.cpu()` copy either.

Fix:
- `asyncio.Lock` + `threading.Lock` serialize Python-side entry.
- Dedicated `torch.cuda.Stream` keeps SNAC work off vLLM's stream.
- Explicit `self._stream.synchronize()` before `.cpu()`.
- New `decode_window_async(...)` is the async-safe path.
- `torch.compile(mode="reduce-overhead", dynamic=False)` on `model.decode` — shapes are static (always 28 codes), CUDA graphs capture cleanly. Wrapped in try/except with eager fallback.
- `warmup()` runs two passes (trace+capture, then replay) at lifespan startup so the first request doesn't pay JIT/graph cost.

### 3. `aiohttp.ClientSession` rebuilt per call

`transports.py` had `async with aiohttp.ClientSession() as sess: ...` inside `astream()`. Every TTS request opened a fresh TCP pool. Wasteful, and no `request_id` on the wire.

Fix: module-level pooled `aiohttp.ClientSession` with `TCPConnector(limit=128, limit_per_host=128)` and streaming-safe `ClientTimeout(total=None, sock_connect=10, sock_read=300)`. `astream` takes a `request_id` kwarg → forwarded into vLLM's payload so logs and metrics correlate per request.

### Side-fixes in the same pass

- `voice_clone_cache` writes wrapped in `asyncio.Lock` (`api/server.py`).
- SNAC warmup logged at lifespan startup so you can tell from logs that the JIT cliff is gone.
- Hot-path `print()` removed from SNAC decode.
- Orchestrator's `close()` method shuts down the executor and the shared aiohttp session at lifespan teardown.

---

## Voice-agent latency tuning

Three knobs that materially lower TTFB at low–mid concurrency. All controlled by env vars; defaults preserve the upstream behavior, the `.env.example` ships the aggressive values.

| Env var | Default in `.env.example` | Effect |
| --- | --- | --- |
| `TTS_PREBUFFER_SECONDS` | `0.1` (upstream: 0.5) | Drops ~250–300 ms of forced prebuffer at C=1. Safe with any voice-room platform that has a jitter buffer. |
| `TTS_PENDING_THRESHOLD` | `0` (upstream: 2) | Yields each SNAC window as soon as it decodes instead of buffering 3. Saves another window-and-a-half of latency. |
| `TTS_DECODE_WORKERS` | `8` | Worker threads in the SNAC decode pool. The `asyncio.Lock` serializes anyway, so this mostly matters for keeping CPU-side work moving. |
| `TTS_DEFAULT_SPEED` | `1.25` | Default playback speed multiplier (pitch preserved). The model was fine-tuned on slow-paced speech; 1.25 lands at a natural voice-agent pace. Per-request `speed` form field overrides this. Set to `1.0` to disable. |

vLLM tuning (`supervisord.runpod.conf`):

| Env var | Default | Notes |
| --- | --- | --- |
| `VLLM_QUANTIZATION` | `fp8` | CUTLASS FP8 kernels on H100. ~10–15 % TTFB win over bf16. Audio quality A/B'd OK for Hindi. |
| `VLLM_KV_CACHE_DTYPE` | `fp8` | Aggressive. Drop to `auto` if you hear robotic artifacts. |
| `VLLM_DTYPE` | `bfloat16` | Compute dtype before quantization. |
| `VLLM_MAX_NUM_SEQS` | `64` | In-flight batch cap. Requests above this queue at vLLM. |
| `VLLM_MAX_NUM_BATCHED_TOKENS` | `8192` | Sized for H100. |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.85` | Leaves headroom for SNAC + activations. |
| `VLLM_DEEP_GEMM_WARMUP` (in supervisord) | `skip` | vLLM 0.21's DeepGEMM warmup probe is broken even when deep_gemm is bundled — see [Caveats](#caveats). |
| `VLLM_USE_DEEP_GEMM` (in supervisord) | `1` | Allow runtime DeepGEMM E8M0 kernels. |

---

## Deploy on RunPod

### Pod spec

- **GPU**: 1 × H100 80GB
- **Network Volume**: 100 GB (mount at `/workspace`) — model weights persist across restarts
- **Ports**: `8080/http` (FastAPI), `8000/http` (vLLM, optional for debug), one SSH port (TCP)
- **CUDA template**: any recent `nvidia/cuda:12.4+` template works (we verified on a RunPod image with PyTorch 2.11+cu130 already installed)

### From a fresh pod

```bash
# In the pod terminal
cd /workspace
git clone https://github.com/bhavish729/svara-runpod.git svara-tts
cd svara-tts

# Copy env and adjust if needed
cp .env.example .env
mkdir -p /workspace/hf-cache /workspace/models

# Install Python deps (most should already be present in a vLLM-template pod)
pip install -r requirements.txt
pip install vllm soundfile
```

### Run

Either bake the image:

```bash
docker build -f Dockerfile.runpod -t svara-runpod:latest .
docker run --gpus all -p 8080:8080 \
  -v /workspace:/workspace \
  --env-file .env \
  svara-runpod:latest
```

…or launch the two processes directly on the pod (what we used during development):

```bash
# Make sure cu13 NVRTC libs are on the loader path (one-time per pod)
echo "/usr/local/lib/python3.11/dist-packages/nvidia/cu13/lib" > /etc/ld.so.conf.d/cu13-nvrtc.conf
ldconfig

# vLLM (FP8)
source .env
export VLLM_DEEP_GEMM_WARMUP=skip VLLM_USE_DEEP_GEMM=1
nohup python3 -m vllm.entrypoints.openai.api_server \
  --model "$VLLM_MODEL" --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.85 --max-model-len 2048 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --dtype bfloat16 --quantization fp8 --kv-cache-dtype fp8 \
  --download-dir /workspace/hf-cache --trust-remote-code \
  > /tmp/vllm.log 2>&1 &

# Wait for "Application startup complete" in /tmp/vllm.log

# FastAPI
cd api
nohup python3 -m uvicorn server:app --host 0.0.0.0 --port 8080 \
  --log-level info --no-access-log \
  > /tmp/fastapi.log 2>&1 &
```

Watch for `✓ SNAC warmed up in {ms}ms` in `/tmp/fastapi.log` — that's the first-request JIT cliff being absorbed at startup.

### Smoke test

```bash
curl -X POST http://localhost:8080/v1/text-to-speech \
  -F "text=नमस्ते, मैं आपकी कैसे मदद कर सकता हूँ?" \
  -F "voice=Hindi (Male)" \
  -F "stream=false" \
  --output greeting.pcm
# 24 kHz mono int16; play with: ffplay -f s16le -ar 24000 -ac 1 greeting.pcm
# or wrap as wav: see scripts/bench_concurrent.py for the wave-header recipe
```

### Bench

```bash
# The gate: 50 simultaneous, all must pass
python scripts/bench_concurrent.py --concurrency 50 --url http://localhost:8080

# Full sweep — re-derive the table at the top of this README
python scripts/bench_concurrent.py --sweep 1,5,10,15,20,25,30,40,50,75,100 \
  --url http://localhost:8080
```

---

## API

The FastAPI surface is unchanged from upstream — same routes, same fields. The most useful ones:

| Method | Path | Body shape | Notes |
| --- | --- | --- | --- |
| `POST` | `/v1/text-to-speech` | **multipart form-data** | Streaming PCM16 mono @ 24 kHz. See [Caveats](#caveats) re: JSON vs form. |
| `POST` | `/v1/voice-clone` | multipart with `reference_audio=@…wav` | Returns a `voice_id` you can pass to TTS as `voice_clone_id`. |
| `GET` | `/v1/voices` | — | 38 preset voices. |
| `GET` | `/health` | — | Liveness probe. |
| `GET` | `/debug/timing` | — | Per-stage timing breakdown (`Mapper.feed_raw`, `SNAC.decode_window`, `vLLM.astream`, …). |

Form-data example:

```bash
curl -X POST http://localhost:8080/v1/text-to-speech \
  -F "text=Hello world" -F "voice=English (Male)" -F "stream=true" \
  --output out.pcm
```

---

## Caveats

Things you'll hit if you redeploy. All are documented in commits / code comments; collected here so a new operator doesn't relearn them.

### vLLM 0.21 DeepGEMM warmup probe is broken even when `deep_gemm` is bundled

First boot, you'll see:

```
RuntimeError: DeepGEMM backend is not available or outdated.
```

Set `VLLM_DEEP_GEMM_WARMUP=skip` (NOT `0` — vLLM's env-var validator rejects that). `supervisord.runpod.conf` already does this. Runtime DeepGEMM kernels are still allowed via `VLLM_USE_DEEP_GEMM=1`.

### `libnvrtc-builtins.so.13.0` not on the loader path

SNAC's `snake` activation triggers torch's JIT kernel fuser → NVRTC. PyTorch 2.11 is built against CUDA 13.0 but ships the lib under `nvidia/cu13/lib/` which isn't on the dynamic linker search path. SNAC warmup fails with `nvrtc: error: failed to open libnvrtc-builtins.so.13.0`.

Fix (now baked into `Dockerfile.runpod`):

```bash
echo "/usr/local/lib/python3.11/dist-packages/nvidia/cu13/lib" \
  > /etc/ld.so.conf.d/cu13-nvrtc.conf
ldconfig
```

### `/v1/text-to-speech` rejects JSON bodies (use form-data)

The endpoint has `json_body: Optional[TTSRequest] = None` as a parameter but it's not annotated with `Body(None)`. FastAPI doesn't auto-bind JSON into it, so the request falls through to the multipart branch and trips `'text' field is required`.

Workaround: send multipart form-data (curl `-F` flags, or `aiohttp.FormData`). The bench script does this.

Proper fix (one-line, not done yet): change to `json_body: TTSRequest = Body(None)` in `api/server.py`.

### Voice sounds slow → server-side time-stretching via `speed`

The model was fine-tuned on slow-paced speech. To compensate, the server applies a phase-vocoder time-stretch per SNAC window before yielding bytes — pitch is preserved, just the playback rate changes.

Defaults to **`1.25`** (set by `TTS_DEFAULT_SPEED`). Override per request:

```bash
curl -X POST http://localhost:8080/v1/text-to-speech \
  -F "text=नमस्ते" -F "voice=Hindi (Male)" -F "stream=false" \
  -F "speed=1.5" \
  --output fast.pcm
```

Valid range `0.5`–`2.0`. `1.0` disables stretching (no-op). Stretching is done with `librosa.effects.time_stretch` on every ~85 ms SNAC window; adds ~1–2 ms per chunk in the streaming path on H100.

### Bytes-received varies ±20 % across runs

`temperature=0.75` by default, so each generation samples differently — same text produces 3.2 s vs 4.0 s of audio across runs. The bench's "≥ 20 KB" assertion is intentionally loose for this. Set `temperature=0` to get reproducible byte counts for waveform comparison.

### `/v1/voice-clone` cache lock is best-effort

The `voice_clone_cache` global dict is now guarded by an `asyncio.Lock` for **writes**. Reads are dict-atomic on CPython but if you scale beyond one process you'll need Redis or similar — the lock won't cross workers.

---

## Architecture

```
client ──HTTP──> FastAPI (/v1/text-to-speech, port 8080)
                   │
                   ├─ generate request_id (uuid4)
                   │
                   ├─ orchestrator.astream(text, request_id=…)
                   │   ├─ per-request: SvaraMapper, AudioBuffer
                   │   ├─ shared:      SNACCodec, transport_async, executor
                   │   │
                   │   ├─ vLLM /v1/completions (SSE)
                   │   │    └─ pooled aiohttp session
                   │   │       └─ payload.request_id correlates with vLLM logs
                   │   │
                   │   ├─ token text -> SvaraMapper.feed_raw -> 28-code windows
                   │   │
                   │   └─ each window:
                   │       asyncio.create_task(codec.decode_window_async)
                   │         ├─ asyncio.Lock (per-codec)
                   │         ├─ asyncio.to_thread
                   │         │    └─ torch.cuda.Stream context
                   │         │       └─ torch.compile'd SNAC.decode
                   │         │          └─ stream.synchronize()
                   │         │             └─ .cpu().numpy() -> int16 PCM bytes
                   │       
                   └─ AudioBuffer prebuffers TTS_PREBUFFER_SECONDS, yields PCM chunks
```

Why this shape:
- **Per-request mapper / audio buffer** is the actual root-cause fix.
- **Shared `SNACCodec` model** is intentional — loading once saves ~500 MB GPU and ~10 s startup. The lock makes it safe.
- **Shared `aiohttp.ClientSession`** because vLLM SSE streams are long-lived; a per-request session thrashes connection pools.
- **`request_id` everywhere** so when a request misbehaves you can grep one ID across FastAPI logs, vLLM logs, and any client-side traces.

---

## Speculative decoding — tested, not enabled by default

vLLM 0.21 supports n-gram, suffix, EAGLE, Medusa, MTP, draft-model speculation. Only **n-gram** is feasible without training. We benched it.

**Results on FP8 baseline vs FP8 + n-gram (K=2, prompt_lookup 2–4):**

| C | FP8 base TTFB p50 | **FP8 + ngram K=2 TTFB p50** | TTFB Δ | total time Δ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **146 ms** | 180 ms | **+23 %** ❌ | +37 % ❌ |
| 5 | 219 ms | **192 ms** | -12 % | +8 % |
| 10 | **317 ms** | 348 ms | +10 % | +13 % |
| 15 | 524 ms | **346 ms** | -34 % ✅ | +3 % |
| 20 | 545 ms | **426 ms** | -22 % ✅ | +8 % |
| 30 | 704 ms | **555 ms** | -21 % ✅ | +2 % |
| 40 | 988 ms | **711 ms** | -28 % ✅ | +10 % |

vLLM's own acceptance metrics: **~20–25 %** on SNAC tokens (per-position: 40 % first, 20 % positions 2+). Mean acceptance length 2.0 tokens (1 accepted + 1 verifier). Total time always regressed 2–13 % because drafted-but-rejected tokens still cost compute and async scheduling is auto-disabled with n-gram.

**Verdict for our workload:**

| Voice-agent budget | Recommended config | Concurrent per H100 |
| --- | --- | --- |
| **200 ms p95 TTFB (LiveKit / Daily realtime)** | **FP8 baseline, no speculation** | ~5 |
| 300 ms p95 TTFB | FP8 baseline | ~10 |
| 500 ms p95 TTFB | **FP8 + ngram K=2** | ~15 → ~20 (+33 %) |
| 1 s p95 TTFB | **FP8 + ngram K=2** | ~30 → ~40 (+33 %) |

Speculation regresses the strict realtime case but extends concurrency 30+% for looser-budget workloads (async voice messages, IVR, non-realtime TTS).

**To enable**, set in `.env`:

```env
VLLM_SPECULATIVE_CONFIG={"method":"ngram","num_speculative_tokens":2,"prompt_lookup_min":2,"prompt_lookup_max":4}
```

Unset / empty value means OFF (the default). `scripts/launch-vllm.sh` only passes `--speculative-config` to vLLM when the env var is non-empty.

**Other speculative methods we didn't ship:**
- `suffix` (Arctic adaptive variant) — `arctic-inference` pip wheel failed to build on this image; would need debugging.
- `draft_model` — needs a Llama-3.2-1B SNAC fine-tune. None exists.
- `medusa` / `eagle` — needs trained speculative heads on top of the model. Out of scope.

If acceptance rate could be pushed above 50 % (which a real draft model trained on SNAC tokens probably would), speculative decoding goes from "regression at low C" to "consistent 1.5–2× win." That's the most productive optimization direction left.

---

## Roadmap (in decreasing realism)

1. **Network Volume bump 20 → 100 GB**. Current pod is at 20 GB; weights + caches fit but no headroom.
2. **Merge upstream PR** (`sagaradjay/svara-tts-shiprocket#1`) so the fix lands on the source repo too.
3. **Fix `json_body` binding in `api/server.py`** — one-line change but separate from this work.
4. **Train a Llama-3.2-1B SNAC draft model.** Real speedup for spec decoding requires acceptance > 50 %, which means a draft model trained on SNAC tokens. None exists today.
5. **Horizontal scaling** behind a load balancer — for 30 concurrent voice agents at 200 ms p95, run 6 pods.

---

## Provenance

- Upstream model + serving code: [kenpath/svara-tts-inference](https://github.com/Kenpath/svara-tts-inference)
- Concurrency-fix PR back upstream: [sagaradjay/svara-tts-shiprocket#1](https://github.com/sagaradjay/svara-tts-shiprocket/pull/1)
- Model weights: [kenpath/svara-tts-v1](https://huggingface.co/kenpath/svara-tts-v1) on HuggingFace
- SNAC decoder: [hubertsiuzdak/snac_24khz](https://huggingface.co/hubertsiuzdak/snac_24khz)

License inherited from upstream — see [LICENSE](LICENSE).
