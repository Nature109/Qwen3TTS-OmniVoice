"""FastAPI wrapper around OmniVoice (Phase 2).

This service isolates the ``transformers>=5.3.0`` dependency required
by OmniVoice from the ``transformers==4.57.3`` pinned by Qwen3-TTS. The
orchestrator calls ``/clone`` with a reference audio produced by the
Qwen3-TTS service, plus a target language drawn from OmniVoice's
646-language inventory.

Run in production (requires GPU + ``omnivoice`` installed):
    OMNIVOICE_SKELETON=0 \
    uvicorn services.omnivoice.main:app --host 0.0.0.0 --port 8002

Run in skeleton mode (no model load, inference endpoints return 503):
    uvicorn services.omnivoice.main:app --host 0.0.0.0 --port 8002

For unit tests, call ``set_backend(FakeOmniVoiceBackend())`` instead of
letting the lifespan load a real model.
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException

from shared.schemas import (
    AudioPayload,
    ErrorResponse,
    OmniCloneRequest,
    OmniDesignRequest,
    OmniResponse,
)

from .backend import OmniVoiceBackend

logger = logging.getLogger(__name__)

MODEL_PATH = os.environ.get("OMNIVOICE_MODEL_PATH", "k2-fsa/OmniVoice")
DEVICE = os.environ.get("OMNIVOICE_DEVICE", "cuda:0")
DTYPE = os.environ.get("OMNIVOICE_DTYPE", "float16")

# Module-level backend handle; populated by either ``set_backend`` (tests)
# or the ``lifespan`` handler (production).
_backend: Optional[OmniVoiceBackend] = None


def set_backend(backend: Optional[OmniVoiceBackend]) -> None:
    """Install (or clear) the backend explicitly.

    Tests call this to inject a ``FakeOmniVoiceBackend``. In production
    the lifespan handler loads ``RealOmniVoiceBackend`` instead.
    """
    global _backend
    _backend = backend


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the real OmniVoice model unless skeleton mode is active.

    State machine mirrors the Qwen3-TTS service:
        1. ``_backend`` already set (via ``set_backend``): leave alone.
        2. ``OMNIVOICE_SKELETON=1`` (default): do not load anything.
        3. Otherwise: construct ``RealOmniVoiceBackend`` from env vars.
    """
    global _backend
    skeleton = os.environ.get("OMNIVOICE_SKELETON", "1") == "1"

    if _backend is not None:
        logger.info("lifespan: using pre-installed backend, skipping load")
    elif skeleton:
        logger.warning(
            "lifespan: skeleton mode (OMNIVOICE_SKELETON=1); "
            "/clone and /design return 503 until a backend is installed"
        )
    else:
        from .backend import RealOmniVoiceBackend

        _backend = RealOmniVoiceBackend(
            model_path=MODEL_PATH,
            device=DEVICE,
            dtype_str=DTYPE,
        )

    try:
        yield
    finally:
        # Keep the model loaded for the process lifetime; tests clear
        # it explicitly via set_backend(None).
        pass


app = FastAPI(
    title="OmniVoice Service",
    version="0.2.0",
    description="Multilingual zero-shot voice cloning across 600+ languages.",
    lifespan=lifespan,
    responses={503: {"model": ErrorResponse}},
)


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "backend_loaded": _backend is not None,
        "model_path": MODEL_PATH,
        "device": DEVICE,
    }


@app.post(
    "/clone",
    response_model=OmniResponse,
    responses={503: {"model": ErrorResponse}},
)
async def clone(req: OmniCloneRequest) -> OmniResponse:
    """Clone the voice of the reference audio and synthesize ``req.text``.

    This is the "output side" of the integration: ``req.ref_audio`` is
    whatever Qwen3-TTS produced from the user's free-form voice design,
    and ``req.language`` can be any of OmniVoice's 646 languages (or
    ``None`` for language-agnostic mode).

    Note: unlike the Qwen3-TTS service, this endpoint does NOT filter
    ``language`` against a whitelist — OmniVoice supports a very wide
    set and validating client-side would block legitimate languages
    we haven't enumerated.
    """
    backend = _backend
    if backend is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "OmniVoice backend not loaded. Set OMNIVOICE_SKELETON=0 and "
                "install 'omnivoice' to enable real inference, or call "
                "set_backend() from tests."
            ),
        )

    ref_wav, ref_sr = _payload_to_wav(req.ref_audio)

    wav, sr = await asyncio.to_thread(
        backend.clone,
        req.text,
        (ref_wav, ref_sr),
        req.language,
        req.ref_text,
        req.speed,
        req.duration_sec,
        req.guidance_scale,
        req.position_temperature,
        req.class_temperature,
    )
    return OmniResponse(audio=_wav_to_payload(wav, sr))


@app.post(
    "/design",
    response_model=OmniResponse,
    responses={503: {"model": ErrorResponse}},
)
async def design(req: OmniDesignRequest) -> OmniResponse:
    """OmniVoice's built-in attribute-based voice design.

    Kept for completeness / fallback. The main integration pathway
    uses ``/clone`` with a Qwen3-TTS-generated reference for higher
    expressive freedom.
    """
    backend = _backend
    if backend is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "OmniVoice backend not loaded. Set OMNIVOICE_SKELETON=0 and "
                "install 'omnivoice' to enable real inference."
            ),
        )

    wav, sr = await asyncio.to_thread(
        backend.design,
        req.text,
        req.instruct,
        req.language,
        req.speed,
    )
    return OmniResponse(audio=_wav_to_payload(wav, sr))


# ---------------------------------------------------------------------------
# Audio codec helpers (lazy soundfile import lets the module load cleanly
# without ML deps during static analysis)
# ---------------------------------------------------------------------------


def _payload_to_wav(payload: AudioPayload) -> Tuple[np.ndarray, int]:
    """Decode an :class:`AudioPayload` into ``(waveform, sample_rate)``."""
    import soundfile as sf

    wav_bytes = base64.b64decode(payload.wav_base64)
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    return data, int(sr)


def _wav_to_payload(wav, sr: int) -> AudioPayload:
    """Serialise a numpy waveform into an :class:`AudioPayload`."""
    import soundfile as sf

    arr = np.asarray(wav)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV")
    data = buf.getvalue()
    return AudioPayload(
        wav_base64=base64.b64encode(data).decode("ascii"),
        sample_rate=sr,
        duration_sec=float(len(arr)) / float(sr),
    )
