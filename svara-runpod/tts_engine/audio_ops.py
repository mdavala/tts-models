"""Audio post-processing utilities for the TTS engine.

`time_stretch_pcm` is the one the orchestrator calls in the hot path. It
takes a PCM16 mono chunk and returns a faster/slower version at the same
sample rate, with pitch preserved (phase-vocoder time-scale modification).

Notes:
- librosa is imported lazily because it pulls in numba which is slow to
  import at module load. First call eats ~200ms; subsequent calls are
  sub-millisecond on a single SNAC window.
- We operate per-window (~85 ms at 24 kHz, one SNAC window). The phase
  vocoder window inside librosa is shorter (n_fft=2048 → ~85 ms), so each
  call produces a clean stretch but can introduce subtle phase
  discontinuities at chunk boundaries. For voice agents this is usually
  inaudible; bump prebuffer + batch larger chunks if you need a cleaner
  stretch.
"""
from __future__ import annotations

import numpy as np

# Lazy import — librosa+numba is heavy.
_librosa = None


def _get_librosa():
    global _librosa
    if _librosa is None:
        import librosa  # type: ignore
        _librosa = librosa
    return _librosa


def time_stretch_pcm(pcm_bytes: bytes, speed: float, sample_rate: int = 24000) -> bytes:
    """Time-stretch PCM16 mono audio by `speed` factor, preserving pitch.

    Args:
        pcm_bytes: Little-endian int16 mono samples.
        speed: Multiplier. `>1` = faster (shorter output); `<1` = slower (longer).
            `1.0` is a no-op and returns the input unchanged.
        sample_rate: Sample rate of `pcm_bytes`. Default 24 kHz (SNAC native).

    Returns:
        PCM16 mono bytes at the same sample rate, time-stretched by `speed`.
        Empty bytes if input is empty.
    """
    if speed == 1.0 or not pcm_bytes:
        return pcm_bytes
    librosa = _get_librosa()

    # int16 → float32 in [-1, 1] for librosa
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return pcm_bytes

    # librosa's `rate` param is the speed multiplier (>1 faster, <1 slower).
    stretched = librosa.effects.time_stretch(y=samples, rate=float(speed))

    # Back to PCM16
    pcm = (np.clip(stretched, -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm.tobytes()
