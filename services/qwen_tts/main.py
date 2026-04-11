"""FastAPI wrapper around the Qwen3-TTS VoiceDesign model (Phase 2).

This service isolates the ``transformers==4.57.3`` dependency required
by Qwen3-TTS from the ``transformers>=5.3.0`` required by OmniVoice. The
orchestrator calls it over HTTP.

Run in production (requires GPU + ``qwen-tts`` installed):
    QWEN_TTS_SKELETON=0 \
    uvicorn services.qwen_tts.main:app --host 0.0.0.0 --port 8001

Run in skeleton mode (no model load, all /design calls return 503):
    uvicorn services.qwen_tts.main:app --host 0.0.0.0 --port 8001

For unit tests, call ``set_backend(FakeQwen3TTSBackend())`` instead of
letting the lifespan load a real model.
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException

from shared.schemas import (
    AudioPayload,
    ErrorResponse,
    QWEN_SUPPORTED_LANGUAGES,
    QwenDesignRequest,
    QwenDesignResponse,
)

from .backend import Qwen3TTSBackend

logger = logging.getLogger(__name__)

MODEL_PATH = os.environ.get(
    "QWEN_TTS_MODEL_PATH", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
)
DEVICE = os.environ.get("QWEN_TTS_DEVICE", "cuda:0")
DTYPE = os.environ.get("QWEN_TTS_DTYPE", "bfloat16")
ATTN_IMPL = os.environ.get("QWEN_TTS_ATTN_IMPL", "flash_attention_2")

# Module-level backend handle. Populated by either ``set_backend`` (tests)
# or the ``lifespan`` handler (production).
_backend: Optional[Qwen3TTSBackend] = None


def set_backend(backend: Optional[Qwen3TTSBackend]) -> None:
    """Install (or clear) the backend explicitly.

    Tests call this to inject a ``FakeQwen3TTSBackend``. In production
    the lifespan handler loads ``RealQwen3TTSBackend`` instead.
    """
    global _backend
    _backend = backend


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the real Qwen3-TTS model unless skeleton mode is active.

    Respects three states:
        1. ``_backend`` already set (via ``set_backend``): leave it alone.
        2. ``QWEN_TTS_SKELETON=1`` (default): do not load anything.
        3. Otherwise: construct ``RealQwen3TTSBackend`` from env vars.
    """
    global _backend
    skeleton = os.environ.get("QWEN_TTS_SKELETON", "1") == "1"

    if _backend is not None:
        logger.info("lifespan: using pre-installed backend, skipping load")
    elif skeleton:
        logger.warning(
            "lifespan: skeleton mode (QWEN_TTS_SKELETON=1); "
            "/design will return 503 until a backend is installed"
        )
    else:
        # Import the real backend lazily so the module stays importable
        # on CPU-only hosts where torch / qwen-tts are absent.
        from .backend import RealQwen3TTSBackend

        _backend = RealQwen3TTSBackend(
            model_path=MODEL_PATH,
            device=DEVICE,
            dtype_str=DTYPE,
            attn_implementation=ATTN_IMPL,
        )

    try:
        yield
    finally:
        # The model is expensive to reload; keep it loaded for the entire
        # process lifetime. Tests clear it explicitly via set_backend(None).
        pass


app = FastAPI(
    title="Qwen3-TTS Service",
    version="0.2.0",
    description="Free-form natural-language voice design using Qwen3-TTS.",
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
        "supported_languages": sorted(QWEN_SUPPORTED_LANGUAGES),
    }


@app.post(
    "/design",
    response_model=QwenDesignResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def design(req: QwenDesignRequest) -> QwenDesignResponse:
    """Generate speech from a free-form natural-language voice description.

    This is the core of the integration: the orchestrator calls this
    endpoint to produce a short reference audio that will later be
    passed to OmniVoice's voice cloning.
    """
    if req.language not in QWEN_SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Language '{req.language}' not supported by Qwen3-TTS. "
                f"Supported: {sorted(QWEN_SUPPORTED_LANGUAGES)}"
            ),
        )

    backend = _backend
    if backend is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Qwen3-TTS backend not loaded. Set QWEN_TTS_SKELETON=0 and "
                "install 'qwen-tts' to enable real inference, or call "
                "set_backend() from tests."
            ),
        )

    # Qwen3-TTS inference is a synchronous / blocking CUDA call; run it
    # on the default executor so the FastAPI event loop stays responsive
    # when multiple requests queue up.
    wav, sr = await asyncio.to_thread(
        backend.generate_voice_design,
        req.text,
        req.language,
        req.instruct,
        req.seed,
    )
    return QwenDesignResponse(audio=_wav_to_payload(wav, sr))


def _wav_to_payload(wav, sr: int) -> AudioPayload:
    """Serialise a numpy waveform into an :class:`AudioPayload`."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    data = buf.getvalue()
    return AudioPayload(
        wav_base64=base64.b64encode(data).decode("ascii"),
        sample_rate=sr,
        duration_sec=float(len(wav)) / float(sr),
    )
