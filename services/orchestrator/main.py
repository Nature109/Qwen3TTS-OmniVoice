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
    QwenDesignRequest,
    SynthesizeResponse,
    VoiceSession,
    VoiceSessionCreateRequest,
    VoiceSessionRefineRequest,
    VoiceSessionResponse,
    VoiceSessionSynthesizeRequest,
)

from .clients import (
    HttpOmniVoiceClient,
    HttpQwenTTSClient,
    OmniVoiceClient,
    QwenTTSClient,
)
from .session_store import (
    DEFAULT_SESSION_TTL_SECONDS,
    InMemorySessionStore,
    RedisSessionStore,
    SessionStore,
)

logger = logging.getLogger(__name__)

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

    Re-runs Qwen3-TTS with ``base_instruct`` concatenated with every
    previously accumulated modifier plus the new one, so the effect is
    cumulative. Seed is preserved to keep the speaker identity stable.
    """
    session = state.store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    candidate = session.model_copy(
        update={"modifier_stack": [*session.modifier_stack, req.modifier]}
    )
    qwen_resp = await state.qwen.design(
        QwenDesignRequest(
            text=session.bridge_sample_text,
            instruct=candidate.effective_instruct,
            language=session.bridge_language,
            seed=session.seed,
        )
    )
    updated = state.store.push_modifier(
        session_id=session_id,
        modifier=req.modifier,
        new_ref_audio=qwen_resp.audio,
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
