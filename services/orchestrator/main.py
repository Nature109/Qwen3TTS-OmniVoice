"""Orchestrator service: the integration brain.

Responsibilities:
    1. Accept free-form natural-language voice design requests from users.
    2. Call the Qwen3-TTS service to synthesize a short reference audio
       that captures the requested voice characteristics.
    3. Cache that reference audio on a ``VoiceSession``.
    4. For each synthesis request against the session, call OmniVoice
       with the cached reference + a target language (any of 646).
    5. Apply additive "refine" prompts ("make it more energetic") by
       re-running Qwen3-TTS with the accumulated instruct.

Run:
    uvicorn services.orchestrator.main:app --host 0.0.0.0 --port 8000

The Qwen3-TTS / OmniVoice backends are reached via HTTP; default URLs
point to the docker-compose service names.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException

from shared.schemas import (
    ErrorResponse,
    OmniCloneRequest,
    QWEN_SUPPORTED_LANGUAGES,
    QwenCloneRefineRequest,
    QwenDesignEmbeddingRequest,
    QwenDesignRequest,
    QwenDesignResponse,
    QwenExtractEmbeddingRequest,
    SynthesizeResponse,
    VoiceSession,
    VoiceSessionCreateRequest,
    VoiceSessionRefineRequest,
    VoiceSessionResponse,
    VoiceSessionSynthesizeRequest,
    VoiceSessionUploadRequest,
)

from .clients import (
    HttpOmniVoiceClient,
    HttpQwenTTSClient,
    OmniVoiceClient,
    QwenTTSClient,
)
from .prompt_compiler import compile_instruct
from .session_store import (
    DEFAULT_SESSION_TTL_SECONDS,
    InMemorySessionStore,
    RedisSessionStore,
    SessionStore,
)

logger = logging.getLogger(__name__)


def _blend_embeddings_b64(
    user_b64: str,
    styled_b64: str,
    neutral_b64: str,
    strength: float,
) -> str:
    """Apply a style delta to a user embedding.

    Computes: ``user + strength * (styled - neutral)``

    Instead of interpolating between two identities (which creates a
    third, unrelated identity), this extracts the *direction* of the
    style change in embedding space and applies it as a perturbation
    to the user's own embedding. This preserves identity far better
    because the user embedding stays as the anchor point.

    strength=0 → pure user (no style), strength=1 → full style delta.
    Values >1 are allowed for exaggeration.
    """
    import base64

    import numpy as np

    user = np.frombuffer(base64.b64decode(user_b64), dtype=np.float32).copy()
    styled = np.frombuffer(base64.b64decode(styled_b64), dtype=np.float32).copy()
    neutral = np.frombuffer(base64.b64decode(neutral_b64), dtype=np.float32).copy()
    if user.shape != styled.shape or user.shape != neutral.shape:
        raise ValueError(
            f"Embedding dimension mismatch: user={user.shape}, "
            f"styled={styled.shape}, neutral={neutral.shape}"
        )
    strength = max(0.0, strength)
    style_delta = styled - neutral
    blended = user + strength * style_delta
    return base64.b64encode(blended.astype(np.float32).tobytes()).decode("ascii")

QWEN_URL = os.environ.get("QWEN_TTS_URL", "http://qwen_tts:8001")
OMNIVOICE_URL = os.environ.get("OMNIVOICE_URL", "http://omnivoice:8002")
SESSION_STORE = os.environ.get("SESSION_STORE", "memory").lower()
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
SESSION_TTL_SECONDS = int(
    os.environ.get("SESSION_TTL_SECONDS", str(DEFAULT_SESSION_TTL_SECONDS))
)


# ---------------------------------------------------------------------------
# Dependency wiring
# ---------------------------------------------------------------------------


def _build_session_store() -> SessionStore:
    """Pick a session store implementation based on ``SESSION_STORE`` env.

    Redis is imported lazily so unit tests and in-memory deployments
    don't have to install it.
    """
    if SESSION_STORE == "redis":
        import redis  # noqa: WPS433 — deferred dependency

        client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        logger.info(
            "session_store=redis url=%s ttl=%ds", REDIS_URL, SESSION_TTL_SECONDS
        )
        return RedisSessionStore(client, ttl_seconds=SESSION_TTL_SECONDS)

    if SESSION_STORE != "memory":
        logger.warning(
            "Unknown SESSION_STORE=%r; falling back to in-memory", SESSION_STORE
        )
    logger.info("session_store=memory (state lost on restart)")
    return InMemorySessionStore()


class AppState:
    def __init__(
        self,
        *,
        qwen: Optional[QwenTTSClient] = None,
        omnivoice: Optional[OmniVoiceClient] = None,
        store: Optional[SessionStore] = None,
    ):
        self.qwen: QwenTTSClient = qwen or HttpQwenTTSClient(QWEN_URL)
        self.omnivoice: OmniVoiceClient = (
            omnivoice or HttpOmniVoiceClient(OMNIVOICE_URL)
        )
        self.store: SessionStore = store if store is not None else _build_session_store()


_state: Optional[AppState] = None


def get_state() -> AppState:
    assert _state is not None, "AppState not initialised"
    return _state


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _state
    _state = AppState()
    logger.info(
        "orchestrator ready: qwen=%s omnivoice=%s", QWEN_URL, OMNIVOICE_URL
    )
    yield
    _state = None


app = FastAPI(
    title="Voice Design Orchestrator",
    version="0.1.0",
    description="Bridges Qwen3-TTS (free-form voice design) and OmniVoice "
                "(600+ language zero-shot cloning).",
    lifespan=lifespan,
    responses={503: {"model": ErrorResponse}},
)


@app.get("/healthz")
def healthz():
    store_kind = "redis" if SESSION_STORE == "redis" else "memory"
    return {
        "status": "ok",
        "qwen_tts_url": QWEN_URL,
        "omnivoice_url": OMNIVOICE_URL,
        "session_store": store_kind,
        "session_ttl_seconds": SESSION_TTL_SECONDS,
    }


# ---------------------------------------------------------------------------
# Session endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/voice/sessions",
    response_model=VoiceSessionResponse,
    responses={400: {"model": ErrorResponse}},
)
async def create_session(
    req: VoiceSessionCreateRequest,
    state: AppState = Depends(get_state),
) -> VoiceSessionResponse:
    """Create a new voice design session.

    Flow:
        1. Call Qwen3-TTS /design with the user's free-form instruct and
           a short neutral sample text.
        2. Store the resulting audio as the session's reference audio.
        3. Return the session metadata.
    """
    if req.bridge_language not in QWEN_SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"bridge_language '{req.bridge_language}' not supported by "
                f"Qwen3-TTS. Supported: {sorted(QWEN_SUPPORTED_LANGUAGES)}"
            ),
        )

    qwen_resp = await state.qwen.design(
        QwenDesignRequest(
            text=req.bridge_sample_text,
            instruct=req.instruct,
            language=req.bridge_language,
            seed=req.seed,
        )
    )
    session = state.store.create(
        base_instruct=req.instruct,
        bridge_language=req.bridge_language,
        bridge_sample_text=req.bridge_sample_text,
        ref_audio=qwen_resp.audio,
        seed=req.seed,
        source="design",
    )
    return VoiceSessionResponse(session=session)


@app.post(
    "/voice/sessions/upload",
    response_model=VoiceSessionResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def create_upload_session(
    req: VoiceSessionUploadRequest,
    state: AppState = Depends(get_state),
) -> VoiceSessionResponse:
    """Create a new Upload-source voice session from a user-uploaded ref audio.

    Flow (Option E):
        1. Call Qwen3-TTS /extract_speaker_embedding with the user's audio.
        2. Call Qwen3-TTS /clone_refine with the stored embedding + the
           user's ``base_instruct`` (possibly empty) to produce a styled
           reference audio that OmniVoice will clone from.
        3. Store both the embedding and the styled reference audio on a
           new session whose ``source`` is ``"upload"``.
    """
    if req.bridge_language not in QWEN_SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"bridge_language '{req.bridge_language}' not supported by "
                f"Qwen3-TTS. Supported: {sorted(QWEN_SUPPORTED_LANGUAGES)}"
            ),
        )

    # Step 1: extract the speaker embedding.
    extract_resp = await state.qwen.extract_speaker_embedding(
        QwenExtractEmbeddingRequest(ref_audio=req.ref_audio)
    )

    # Step 2: generate the initial styled reference audio. An empty
    # base_instruct is forwarded as None so CustomVoice skips its
    # style-control path and produces a faithful clone.
    import random

    upload_seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
    initial_instruct = req.base_instruct.strip() or None
    refine_resp = await state.qwen.clone_refine(
        QwenCloneRefineRequest(
            text=req.bridge_sample_text,
            language=req.bridge_language,
            instruct=initial_instruct,
            speaker_embedding_b64=extract_resp.speaker_embedding_b64,
            seed=upload_seed,
        )
    )

    # Step 3: create the session with source='upload' and the cached embedding.
    session = state.store.create(
        base_instruct=req.base_instruct,
        bridge_language=req.bridge_language,
        bridge_sample_text=req.bridge_sample_text,
        ref_audio=refine_resp.audio,
        seed=upload_seed,
        source="upload",
        speaker_embedding_b64=extract_resp.speaker_embedding_b64,
    )
    return VoiceSessionResponse(session=session)


@app.get(
    "/voice/sessions/{session_id}",
    response_model=VoiceSessionResponse,
    responses={404: {"model": ErrorResponse}},
)
async def get_session(
    session_id: str,
    state: AppState = Depends(get_state),
) -> VoiceSessionResponse:
    session = state.store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return VoiceSessionResponse(session=session)


@app.get(
    "/voice/sessions/{session_id}/ref_audio",
    response_model=QwenDesignResponse,
    responses={404: {"model": ErrorResponse}},
)
async def get_session_ref_audio(
    session_id: str,
    state: AppState = Depends(get_state),
) -> QwenDesignResponse:
    """Return the cached Qwen3-TTS reference audio for a session.

    Used by the Gradio UI (and any client that wants to listen to the
    Qwen stage alone, without routing through OmniVoice). Reuses the
    :class:`QwenDesignResponse` envelope since the payload shape is
    identical: a single :class:`AudioPayload`.
    """
    session = state.store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    ref_audio = state.store.get_ref_audio(session.ref_audio_id)
    if ref_audio is None:
        raise HTTPException(
            status_code=500,
            detail="Session is missing its reference audio (store corruption).",
        )
    return QwenDesignResponse(audio=ref_audio)


@app.post(
    "/voice/sessions/{session_id}/refine",
    response_model=VoiceSessionResponse,
    responses={404: {"model": ErrorResponse}},
)
async def refine_session(
    session_id: str,
    req: VoiceSessionRefineRequest,
    state: AppState = Depends(get_state),
) -> VoiceSessionResponse:
    """Apply an additive modifier prompt to an existing session.

    Dispatches on ``session.source``:

    - ``design``: re-runs Qwen3-TTS VoiceDesign with the accumulated
      instruct to regenerate the reference audio. Seed is preserved so
      the speaker identity stays stable across refines.
    - ``upload``: re-runs Qwen3-TTS CustomVoice (via clone_refine) with
      the session's stored speaker embedding and the accumulated
      instruct. The user's voice identity is preserved by the embedding
      on every call.
    """
    session = state.store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    candidate = session.model_copy(
        update={"modifier_stack": [*session.modifier_stack, req.modifier]}
    )

    if session.source == "upload":
        if not session.speaker_embedding_b64:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Upload session is missing its speaker embedding "
                    "(store corruption)."
                ),
            )

        # TODO(style-compiler): re-enable once the style_plan → canonical
        # render compiler is ready. The broad regex compiler was disabled
        # because it caused multi-match instruct bloat and broke existing
        # working instructs (see HANDOFF § 4b).
        #
        # For now, Upload sessions use raw instruct directly — same as
        # before the compiler was introduced.
        instruct = candidate.effective_instruct.strip() or None

        refine_resp = await state.qwen.clone_refine(
            QwenCloneRefineRequest(
                text=session.bridge_sample_text,
                language=session.bridge_language,
                instruct=instruct,
                speaker_embedding_b64=session.speaker_embedding_b64,
                seed=session.seed,
            )
        )
        new_ref_audio = refine_resp.audio
    else:
        qwen_resp = await state.qwen.design(
            QwenDesignRequest(
                text=session.bridge_sample_text,
                instruct=candidate.effective_instruct,
                language=session.bridge_language,
                seed=session.seed,
            )
        )
        new_ref_audio = qwen_resp.audio

    updated = state.store.push_modifier(
        session_id=session_id,
        modifier=req.modifier,
        new_ref_audio=new_ref_audio,
    )
    return VoiceSessionResponse(session=updated)


@app.post(
    "/voice/sessions/{session_id}/synthesize",
    response_model=SynthesizeResponse,
    responses={404: {"model": ErrorResponse}},
)
async def synthesize(
    session_id: str,
    req: VoiceSessionSynthesizeRequest,
    state: AppState = Depends(get_state),
) -> SynthesizeResponse:
    """Synthesize ``req.text`` in ``req.language`` using the session voice."""
    session = state.store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    ref_audio = state.store.get_ref_audio(session.ref_audio_id)
    if ref_audio is None:
        # This shouldn't happen — a session always owns a ref audio.
        raise HTTPException(
            status_code=500,
            detail="Session is missing its reference audio (store corruption).",
        )

    omni_resp = await state.omnivoice.clone(
        OmniCloneRequest(
            text=req.text,
            language=req.language,
            ref_audio=ref_audio,
            ref_text=session.bridge_sample_text,
            speed=req.speed,
            duration_sec=req.duration_sec,
            guidance_scale=req.guidance_scale,
        )
    )
    return SynthesizeResponse(
        session_id=session_id,
        language=req.language,
        audio=omni_resp.audio,
    )


@app.delete(
    "/voice/sessions/{session_id}",
    responses={404: {"model": ErrorResponse}},
)
async def delete_session(
    session_id: str,
    state: AppState = Depends(get_state),
):
    if not state.store.delete(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted", "session_id": session_id}
