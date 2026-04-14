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
    QwenCloneRefineRequest,
    QwenCloneRefineResponse,
    QwenDesignEmbeddingRequest,
    QwenDesignEmbeddingResponse,
    QwenDesignRequest,
    QwenDesignResponse,
    QwenExtractEmbeddingRequest,
    QwenExtractEmbeddingResponse,
)

from .backend import Qwen3TTSBackend

logger = logging.getLogger(__name__)

MODEL_PATH = os.environ.get(
    "QWEN_TTS_MODEL_PATH", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
)
DEVICE = os.environ.get("QWEN_TTS_DEVICE", "cuda:0")
DTYPE = os.environ.get("QWEN_TTS_DTYPE", "bfloat16")
ATTN_IMPL = os.environ.get("QWEN_TTS_ATTN_IMPL", "flash_attention_2")

# Option E — clone-refine (extract + CustomVoice inject) config.
CLONE_REFINE_ENABLED = os.environ.get(
    "QWEN_TTS_CLONE_REFINE_ENABLED", "0"
) == "1"
BASE_MODEL_PATH = os.environ.get(
    "QWEN_TTS_BASE_MODEL_PATH", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
)
CUSTOM_VOICE_MODEL_PATH = os.environ.get(
    "QWEN_TTS_CUSTOM_VOICE_MODEL_PATH", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
)
SLOT_POOL_START = int(
    os.environ.get("QWEN_TTS_CLONE_REFINE_SLOT_POOL_START", "3000")
)
SLOT_POOL_SIZE = int(
    os.environ.get("QWEN_TTS_CLONE_REFINE_SLOT_POOL_SIZE", "100")
)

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
            clone_refine_enabled=CLONE_REFINE_ENABLED,
            base_model_path=BASE_MODEL_PATH,
            custom_voice_model_path=CUSTOM_VOICE_MODEL_PATH,
            slot_pool_start=SLOT_POOL_START,
            slot_pool_size=SLOT_POOL_SIZE,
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
    capabilities = {"voice_design": False, "clone_refine": False}
    backend = _backend
    if backend is not None:
        # Fake backends may or may not implement capability_report; fall
        # back to assuming voice_design is available.
        reporter = getattr(backend, "capability_report", None)
        if callable(reporter):
            reported = reporter()
            capabilities["voice_design"] = bool(reported.get("voice_design", True))
            capabilities["clone_refine"] = bool(reported.get("clone_refine", False))
        else:
            capabilities["voice_design"] = True
            capabilities["clone_refine"] = bool(
                getattr(backend, "clone_refine_enabled", False)
            )
    return {
        "status": "ok",
        "backend_loaded": backend is not None,
        "model_path": MODEL_PATH,
        "device": DEVICE,
        "supported_languages": sorted(QWEN_SUPPORTED_LANGUAGES),
        "capabilities": capabilities,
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


@app.post(
    "/design_embedding",
    response_model=QwenDesignEmbeddingResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def design_embedding(
    req: QwenDesignEmbeddingRequest,
) -> QwenDesignEmbeddingResponse:
    """Generate styled speech via VoiceDesign and return its speaker embedding.

    Combines /design + /extract_speaker_embedding in one round-trip.
    Used by the orchestrator's style-blending path to obtain a styled
    embedding that gets interpolated with a user's real embedding.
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
        raise HTTPException(status_code=503, detail="Qwen3-TTS backend not loaded.")

    extract = getattr(backend, "design_and_extract_embedding", None)
    if not callable(extract):
        raise HTTPException(
            status_code=503,
            detail="Backend does not support design_and_extract_embedding.",
        )

    try:
        emb = await asyncio.to_thread(
            extract, req.text, req.language, req.instruct,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QwenDesignEmbeddingResponse(
        speaker_embedding_b64=_embedding_to_b64(emb),
        dim=int(emb.shape[0]),
    )


@app.post(
    "/extract_speaker_embedding",
    response_model=QwenExtractEmbeddingResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def extract_speaker_embedding(
    req: QwenExtractEmbeddingRequest,
) -> QwenExtractEmbeddingResponse:
    """Extract a speaker embedding from a user-uploaded reference audio.

    Used by Upload-source sessions: the orchestrator calls this once on
    session create, stores the returned embedding, and forwards it on
    every subsequent ``/clone_refine`` call. The embedding is an
    ECAPA-TDNN vector produced by the Qwen3-TTS Base model's speaker
    encoder.
    """
    backend = _backend
    if backend is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Qwen3-TTS backend not loaded. Set QWEN_TTS_SKELETON=0 and "
                "QWEN_TTS_CLONE_REFINE_ENABLED=1 to enable the clone-refine path."
            ),
        )

    extract = getattr(backend, "extract_speaker_embedding", None)
    if not callable(extract):
        raise HTTPException(
            status_code=503,
            detail="Backend does not implement extract_speaker_embedding.",
        )

    try:
        wav, sr = _payload_to_wav(req.ref_audio, target_sr=24000)
        emb = await asyncio.to_thread(extract, wav, sr)
    except ValueError as exc:  # e.g. wrong sample rate propagated from backend
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:  # e.g. clone_refine path not enabled
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QwenExtractEmbeddingResponse(
        speaker_embedding_b64=_embedding_to_b64(emb),
        dim=int(emb.shape[0]),
    )


@app.post(
    "/clone_refine",
    response_model=QwenCloneRefineResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def clone_refine(req: QwenCloneRefineRequest) -> QwenCloneRefineResponse:
    """Synthesize speech from a stored speaker embedding + free-form instruct.

    Implements the Option E core: the backend temporarily registers the
    embedding as a custom speaker slot in the CustomVoice model and
    runs ``generate_custom_voice(speaker=slot, instruct=...)``. The
    resulting audio is the new "styled reference audio" the orchestrator
    caches on the session.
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
                "QWEN_TTS_CLONE_REFINE_ENABLED=1 to enable clone_refine."
            ),
        )

    refine = getattr(backend, "clone_refine", None)
    if not callable(refine):
        raise HTTPException(
            status_code=503,
            detail="Backend does not implement clone_refine.",
        )

    try:
        emb = _embedding_from_b64(req.speaker_embedding_b64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    decode_kwargs = {}
    if req.do_sample is not None:
        decode_kwargs["do_sample"] = req.do_sample
    if req.temperature is not None:
        decode_kwargs["temperature"] = req.temperature
    if req.top_k is not None:
        decode_kwargs["top_k"] = req.top_k
    if req.top_p is not None:
        decode_kwargs["top_p"] = req.top_p

    try:
        wav, sr = await asyncio.to_thread(
            refine,
            req.text,
            req.language,
            req.instruct,
            emb,
            req.seed,
            **decode_kwargs,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return QwenCloneRefineResponse(audio=_wav_to_payload(wav, sr))


# ---------------------------------------------------------------------------
# Codec helpers
# ---------------------------------------------------------------------------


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


def _payload_to_wav(payload: AudioPayload, target_sr: int = 24000):
    """Decode an :class:`AudioPayload` into ``(waveform, sample_rate)``.

    The reference audio for ``/extract_speaker_embedding`` must be 24 kHz
    mono. Anything that isn't 24 kHz is resampled; multi-channel input
    is downmixed by averaging channels.
    """
    import numpy as np
    import soundfile as sf

    wav_bytes = base64.b64decode(payload.wav_base64)
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    if data.ndim == 2:
        # Downmix (T, C) or (C, T) to mono.
        if data.shape[0] < data.shape[1]:
            data = data.mean(axis=0)
        else:
            data = data.mean(axis=1)
    if sr != target_sr:
        # Simple linear resample via numpy; torchaudio/librosa would be
        # higher quality but adds an import we don't strictly need here
        # since the speaker encoder is robust to coarse resampling.
        ratio = target_sr / float(sr)
        n_out = int(round(len(data) * ratio))
        if n_out <= 0:
            raise ValueError(
                f"reference audio is too short to resample from {sr} to {target_sr}"
            )
        x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
        data = np.interp(x_new, x_old, data).astype(np.float32)
        sr = target_sr
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _embedding_to_b64(emb) -> str:
    """Encode a 1-D numpy float32 embedding as raw little-endian bytes."""
    import numpy as np

    arr = np.ascontiguousarray(np.asarray(emb, dtype=np.float32))
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _embedding_from_b64(b64: str):
    """Decode a base64 string into a 1-D numpy float32 array."""
    import numpy as np

    try:
        raw = base64.b64decode(b64, validate=False)
    except Exception as exc:
        raise ValueError(f"speaker_embedding_b64 is not valid base64: {exc}") from exc
    if len(raw) % 4 != 0:
        raise ValueError(
            "speaker_embedding_b64 byte length must be a multiple of 4 (float32)"
        )
    return np.frombuffer(raw, dtype=np.float32).copy()
