"""FastAPI wrapper around OmniVoice for multilingual voice cloning.

This service isolates the ``transformers>=5.3.0`` dependency required by
OmniVoice. The orchestrator calls ``/clone`` with a reference audio
produced by the Qwen3-TTS service, plus a target language drawn from
OmniVoice's 646-language inventory.

Run:
    uvicorn services.omnivoice.main:app --host 0.0.0.0 --port 8002

Phase 1 note: model loading and inference are TODO placeholders so the
skeleton can be reviewed and tested without a GPU.
"""
from __future__ import annotations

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
    OmniCloneRequest,
    OmniDesignRequest,
    OmniResponse,
)

logger = logging.getLogger(__name__)

MODEL_PATH = os.environ.get("OMNIVOICE_MODEL_PATH", "k2-fsa/OmniVoice")
DEVICE = os.environ.get("OMNIVOICE_DEVICE", "cuda:0")

# Populated in the lifespan; ``None`` in skeleton mode.
_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    if os.environ.get("OMNIVOICE_SKELETON", "1") == "1":
        logger.warning(
            "omnivoice service started in skeleton mode "
            "(OMNIVOICE_SKELETON=1). Model is NOT loaded."
        )
        yield
        return

    # Phase 2 — real loader.
    #
    # import torch
    # from omnivoice import OmniVoice
    # _model = OmniVoice.from_pretrained(
    #     MODEL_PATH, device_map=DEVICE, dtype=torch.float16,
    # )
    # logger.info("OmniVoice model loaded from %s", MODEL_PATH)
    raise RuntimeError(
        "Phase 2 loader not yet implemented. Set OMNIVOICE_SKELETON=1 to "
        "run in skeleton mode."
    )
    yield  # pragma: no cover
    _model = None


app = FastAPI(
    title="OmniVoice Service",
    version="0.1.0",
    description="Multilingual zero-shot voice cloning across 600+ languages.",
    lifespan=lifespan,
    responses={503: {"model": ErrorResponse}},
)


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_path": MODEL_PATH,
    }


@app.post(
    "/clone",
    response_model=OmniResponse,
    responses={501: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def clone(req: OmniCloneRequest) -> OmniResponse:
    """Clone the voice of the reference audio and synthesize ``req.text``.

    This is the "output side" of the integration: ``req.ref_audio`` is
    whatever Qwen3-TTS produced from the user's free-form voice design,
    and ``req.language`` can be any of OmniVoice's 646 languages.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded (skeleton mode). Set OMNIVOICE_SKELETON=0 "
                   "and install omnivoice to enable real inference.",
        )

    # Phase 2 — real inference.
    #
    # import torch, torchaudio
    # ref_tensor, ref_sr = _payload_to_tensor(req.ref_audio)
    # prompt = _model.create_voice_clone_prompt(
    #     ref_audio=(ref_tensor, ref_sr),
    #     ref_text=req.ref_text,  # None is fine — Whisper handles it.
    # )
    # audios = _model.generate(
    #     text=req.text,
    #     language=req.language,
    #     voice_clone_prompt=prompt,
    #     speed=req.speed,
    #     duration=req.duration_sec,
    # )
    # return OmniResponse(audio=_tensor_to_payload(audios[0], 24000))
    raise HTTPException(
        status_code=501,
        detail="Phase 2 inference path not yet implemented.",
    )


@app.post(
    "/design",
    response_model=OmniResponse,
    responses={501: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def design(req: OmniDesignRequest) -> OmniResponse:
    """OmniVoice's built-in attribute-based voice design.

    Kept for completeness / fallback. The main integration uses ``/clone``
    with a Qwen3-TTS-generated reference for higher expressive freedom.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded (skeleton mode).",
        )
    raise HTTPException(
        status_code=501,
        detail="Phase 2 inference path not yet implemented.",
    )


# ---------------------------------------------------------------------------
# Audio codec helpers (imported lazily inside functions to avoid forcing
# torch/torchaudio on the skeleton)
# ---------------------------------------------------------------------------


def _payload_to_tensor(payload: AudioPayload):
    """Decode an ``AudioPayload`` into a ``(waveform, sample_rate)`` tuple."""
    import soundfile as sf
    import torch

    wav_bytes = base64.b64decode(payload.wav_base64)
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    if data.ndim == 1:
        tensor = torch.from_numpy(data).unsqueeze(0)
    else:
        tensor = torch.from_numpy(data.T)
    return tensor, sr


def _tensor_to_payload(waveform, sr: int) -> AudioPayload:
    """Encode a ``torch.Tensor`` waveform into an ``AudioPayload``."""
    import soundfile as sf

    arr = waveform.detach().cpu().numpy()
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
