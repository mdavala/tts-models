"""
VibeVoice-Realtime-0.5B TTS API — fixed lock scope for streaming.
Lock must be held INSIDE the generator, not around the StreamingResponse constructor.
"""
import asyncio, copy, glob, io, json, logging, os, sys, threading, time
from contextlib import asynccontextmanager
from typing import Any, Dict, Iterator, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, Form, HTTPException, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.websockets import WebSocketDisconnect, WebSocketState
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast

sys.path.insert(0, "/app/vibevoice-src")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
VOICES_DIR  = "/app/vibevoice-src/demo/voices/streaming_model"

_model       = None
_processor   = None
_voice_cache : Dict[str, Any] = {}
_voice_map   : Dict[str, str] = {}
_http_lock   = asyncio.Lock()


def _build_voice_map():
    vm = {}
    for pt in glob.glob(os.path.join(VOICES_DIR, "**", "*.pt"), recursive=True):
        name = os.path.splitext(os.path.basename(pt))[0].lower()
        vm[name] = os.path.abspath(pt)
    logger.info(f"Found {len(vm)} voices: {', '.join(sorted(vm))}")
    return dict(sorted(vm.items()))


def _resolve_voice(requested: str) -> str:
    key = requested.lower()
    if key in _voice_map:
        return key
    for k in _voice_map:
        if key in k or k in key:
            return k
    default = next(iter(_voice_map))
    logger.warning(f"Voice '{requested}' not found, using '{default}'")
    return default


def _load_prefilled(voice_key: str):
    if voice_key not in _voice_cache:
        path = _voice_map[voice_key]
        with torch.serialization.safe_globals([BaseModelOutputWithPast, DynamicCache]):
            _voice_cache[voice_key] = torch.load(
                path, map_location="cuda", weights_only=True)
        logger.info(f"Loaded voice: {voice_key}")
    return _voice_cache[voice_key]


def _stream_audio(
    text: str,
    voice_key: str,
    cfg_scale: float = 1.5,
    stop_event: Optional[threading.Event] = None,
) -> Iterator[np.ndarray]:
    from vibevoice.modular.streamer import AudioStreamer

    prefilled = _load_prefilled(voice_key)
    inputs = _processor.process_input_with_cached_prompt(
        text=text.strip(),
        cached_prompt=prefilled,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to("cuda")

    streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=None)
    errors    = []
    stop_ev   = stop_event or threading.Event()

    def _generate():
        try:
            _model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg_scale,
                tokenizer=_processor.tokenizer,
                generation_config={"do_sample": False},
                audio_streamer=streamer,
                stop_check_fn=stop_ev.is_set,
                verbose=False,
                all_prefilled_outputs=copy.deepcopy(prefilled),
            )
        except Exception as e:
            errors.append(e)
        finally:
            streamer.end()

    t = threading.Thread(target=_generate, daemon=True)
    t.start()

    try:
        for chunk in streamer.get_stream(0):
            if stop_ev.is_set():
                break
            if torch.is_tensor(chunk):
                chunk = chunk.detach().cpu().to(torch.float32).numpy()
            else:
                chunk = np.asarray(chunk, dtype=np.float32)
            if chunk.ndim > 1:
                chunk = chunk.reshape(-1)
            peak = np.max(np.abs(chunk)) if chunk.size else 0.0
            if peak > 1.0:
                chunk = chunk / peak
            yield chunk
    finally:
        stop_ev.set()
        streamer.end()
        t.join()
        if errors:
            raise errors[0]


def _to_pcm16(chunk: np.ndarray) -> bytes:
    return (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _processor, _voice_map

    from vibevoice import (
        VibeVoiceStreamingForConditionalGenerationInference,
        VibeVoiceStreamingProcessor,
    )

    logger.info("Loading processor...")
    _processor = VibeVoiceStreamingProcessor.from_pretrained(
        "microsoft/VibeVoice-Realtime-0.5B")

    logger.info("Loading model...")
    try:
        _model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            "microsoft/VibeVoice-Realtime-0.5B",
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="flash_attention_2",
        )
    except Exception as e:
        logger.warning(f"flash_attention_2 failed ({e}), using sdpa")
        _model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            "microsoft/VibeVoice-Realtime-0.5B",
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )

    _model.eval()
    _model.set_ddpm_inference_steps(num_steps=5)
    # NOTE: do NOT reassign noise_scheduler — sde-dpmsolver++ causes IndexError at step boundary

    _voice_map = _build_voice_map()

    if _voice_map:
        first_key = _resolve_voice("en-carter_man")
        logger.info(f"Warmup with voice: {first_key}")
        chunks = list(_stream_audio("Hello warmup.", first_key))
        total_s = sum(len(c) for c in chunks) / SAMPLE_RATE
        logger.info(f"✓ Warmup OK: {total_s:.2f}s audio, {len(chunks)} chunks")

    logger.info("✓ VibeVoice-Realtime-0.5B ready")
    yield


app = FastAPI(title="VibeVoice-Realtime-0.5B API", lifespan=lifespan)


@app.get("/health")
async def health():
    return JSONResponse({
        "status": "healthy" if _model else "loading",
        "model": "microsoft/VibeVoice-Realtime-0.5B",
        "voices": list(_voice_map.keys()),
        "streaming": True,
    })


@app.get("/v1/voices")
async def list_voices():
    return {"voices": list(_voice_map.keys())}


@app.post("/v1/text-to-speech")
async def tts_http(
    text: str = Form(...),
    voice: str = Form(default="en-carter_man"),
    cfg_scale: float = Form(default=1.5),
    stream: str = Form(default="true"),
):
    if not _model:
        raise HTTPException(503, "Model not loaded")

    voice_key = _resolve_voice(voice)

    if stream.lower() == "false":
        # ── Non-streaming: collect all, return WAV ────────────────────────
        async with _http_lock:
            t0 = time.perf_counter()
            all_chunks = list(_stream_audio(text, voice_key, cfg_scale))
            ms = (time.perf_counter() - t0) * 1000

        audio = np.concatenate(all_chunks) if all_chunks else np.zeros(0, np.float32)
        dur = len(audio) / SAMPLE_RATE
        logger.info(f"Non-streaming: {dur:.2f}s in {ms:.0f}ms RTF={ms/1000/max(dur,1e-3):.3f}")

        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return Response(content=buf.read(), media_type="audio/wav",
                        headers={"X-Gen-Ms": f"{ms:.0f}",
                                 "X-Audio-S": f"{dur:.2f}"})

    else:
        # ── Streaming: lock INSIDE generator so it's held for full stream ──
        # This is the critical fix — returning StreamingResponse releases
        # the outer 'async with' immediately. The lock MUST live inside the
        # generator to serialise concurrent requests properly.
        async def pcm_stream():
            async with _http_lock:          # ← held for ENTIRE stream duration
                stop_ev = threading.Event()
                t0 = time.perf_counter()
                first = True
                gen = _stream_audio(text, voice_key, cfg_scale, stop_ev)
                try:
                    for chunk in gen:
                        if first:
                            logger.info(
                                f"First chunk TTFB: {(time.perf_counter()-t0)*1000:.0f}ms")
                            first = False
                        yield _to_pcm16(chunk)
                        await asyncio.sleep(0)
                finally:
                    stop_ev.set()

        return StreamingResponse(
            pcm_stream(),
            media_type="audio/pcm",
            headers={"X-Sample-Rate": str(SAMPLE_RATE), "X-Voice": voice_key},
        )


@app.websocket("/stream")
async def ws_stream(ws: WebSocket):
    await ws.accept()
    text      = ws.query_params.get("text", "")
    voice_key = _resolve_voice(ws.query_params.get("voice", "en-carter_man"))
    try:
        cfg = float(ws.query_params.get("cfg", "1.5"))
    except ValueError:
        cfg = 1.5

    stop_ev = threading.Event()
    logger.info(f"WS: '{text[:40]}' voice={voice_key}")
    try:
        first = True
        for chunk in _stream_audio(text, voice_key, cfg, stop_ev):
            if ws.client_state != WebSocketState.CONNECTED:
                break
            if first:
                logger.info("WS: first chunk sent")
                first = False
            await ws.send_bytes(_to_pcm16(chunk))
        await ws.close()
    except WebSocketDisconnect:
        stop_ev.set()
    except Exception as e:
        logger.error(f"WS error: {e}", exc_info=True)
        stop_ev.set()
