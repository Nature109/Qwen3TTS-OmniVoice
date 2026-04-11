"""FastAPI wrapper around the Qwen3-TTS VoiceDesign model.

This service exists to isolate the ``transformers==4.57.3`` dependency
required by Qwen3-TTS from the ``transformers>=5.3.0`` required by
OmniVoice. The orchestrator calls this service over HTTP.

Run:
    uvicorn services.qwen_tts.main:app --host 0.0.0.0 --port 8001

Phase 1 note: the FastAPI routing and response marshalling are wired up,
but the model loading and generate calls are TODO placeholders so the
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
    QWEN_SUPPORTED_LANGUAGES,
    QwenDesignRequest,
    QwenDesignResponse,
)

logger = logging.getLogger(__name__)

MODEL_PATH = os.environ.get(
    "QWEN_TTS_MODEL_PATH", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
)
DEVICE = os.environ.get("QWEN_TTS_DEVICE", "cuda:0")

# Populated in the lifespan; ``None`` in skeleton mode.
_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    if os.environ.get("QWEN_TTS_SKELETON", "1") == "1":
        logger.warning(
            "qwen_tts service started in skeleton mode "
            "(QWEN_TTS_SKELETON=1). Model is NOT loaded."
        )
        yield
        return

    # Phase 2 — real loader. Kept commented so the skeleton runs without
    # torch / transformers installed.
    #
    # import torch
    # from qwen_tts import Qwen3TTSModel
    # _model = Qwen3TTSModel.from_pretrained(
    #     MODEL_PATH,
    #     device_map=DEVICE,
    #     dtype=torch.bfloat16,
    #     attn_implementation="flash_attention_2",
    # )
    # logger.info("Qwen3-TTS VoiceDesign model loaded from %s", MODEL_PATH)
    raise RuntimeError(
        "Phase 2 loader not yet implemented. Set QWEN_TTS_SKELETON=1 to "
        "run in skeleton mode."
    )
    yield  # pragma: no cover
    _model = None


app = FastAPI(
    title="Qwen3-TTS Service",
    version="0.1.0",
    description="Free-form natural-language voice design using Qwen3-TTS.",
    lifespan=lifespan,
    responses={503: {"model": ErrorResponse}},
)


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_path": MODEL_PATH,
        "supported_languages": sorted(QWEN_SUPPORTED_LANGUAGES),
    }


@app.post(
    "/design",
    response_model=QwenDesignResponse,
    responses={
        400: {"model": ErrorResponse},
        501: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def design(req: QwenDesignRequest) -> QwenDesignResponse:
    """Generate speech from a free-form natural-language voice description.

    This is the core of the integration: the orchestrator calls this
    endpoint to produce a short reference audio that will later be passed
    to OmniVoice's voice cloning.
    """
    if req.language not in QWEN_SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Language '{req.language}' not supported by Qwen3-TTS. "
                f"Supported: {sorted(QWEN_SUPPORTED_LANGUAGES)}"
            ),
        )

    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded (skeleton mode). Set QWEN_TTS_SKELETON=0 "
                   "and install qwen-tts to enable real inference.",
        )

    # Phase 2 — real inference. The imports are lazy to keep the module
    # importable without torch installed.
    #
    # import torch
    # generate_kwargs = {}
    # if req.seed is not None:
    #     torch.manual_seed(req.seed)
    # wavs, sr = _model.generate_voice_design(
    #     text=req.text,
    #     language=req.language,
    #     instruct=req.instruct,
    #     **generate_kwargs,
    # )
    # return QwenDesignResponse(
    #     audio=_wav_to_payload(wavs[0], sr),
    # )
    raise HTTPException(
        status_code=501,
        detail="Phase 2 inference path not yet implemented.",
    )


def _wav_to_payload(wav, sr: int) -> AudioPayload:
    """Serialise a numpy waveform into an ``AudioPayload``.

    Imported lazily to avoid requiring soundfile/numpy at skeleton time.
    """
    import numpy as np  # noqa: F401
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    data = buf.getvalue()
    return AudioPayload(
        wav_base64=base64.b64encode(data).decode("ascii"),
        sample_rate=sr,
        duration_sec=float(len(wav)) / float(sr),
    )
