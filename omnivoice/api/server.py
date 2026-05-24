"""OmniVoice TTS API — voice design mode, serialized with lock (model not thread-safe)."""
import io, time, logging, asyncio
from contextlib import asynccontextmanager
from typing import Optional
import soundfile as sf
import torch
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import Response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_model = None
_lock  = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    logger.info("Loading OmniVoice...")
    from omnivoice import OmniVoice
    _model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map="cuda:0",
        dtype=torch.float16,
    )
    logger.info("Warmup pass...")
    _model.generate(text="Warmup.", instruct="male, indian accent")
    logger.info("✓ OmniVoice ready")
    yield


app = FastAPI(title="OmniVoice API", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "healthy" if _model else "loading",
            "model": "k2-fsa/OmniVoice"}


@app.post("/v1/text-to-speech")
async def tts(
    text: str = Form(...),
    voice: str = Form(default="en_male"),
    instruct: Optional[str] = Form(default="male, indian accent"),
    num_step: int = Form(default=32),
    speed: float = Form(default=1.0),
    stream: str = Form(default="false"),
):
    if not _model:
        raise HTTPException(503, "Model not loaded")
    try:
        t0 = time.perf_counter()
        async with _lock:
            audio_list = await asyncio.to_thread(
                _model.generate,
                text=text,
                instruct=instruct,
                num_step=num_step,
                speed=speed,
            )
        audio = audio_list[0]
        ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Generated {len(audio)/24000:.2f}s audio in {ms:.0f}ms")
    except Exception as e:
        logger.error(f"Generation error: {e}", exc_info=True)
        raise HTTPException(500, str(e))

    buf = io.BytesIO()
    sf.write(buf, audio, 24000, format="WAV", subtype="PCM_16")
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"X-Gen-Ms": f"{ms:.0f}",
                 "X-Audio-S": f"{len(audio)/24000:.2f}"},
    )
