"""End-to-end orchestrator tests with fake Qwen3-TTS / OmniVoice clients.

Verifies the session lifecycle (create → refine → synthesize → delete)
and the bridge semantics (ref audio cached, modifier stack accumulating)
without requiring any ML dependencies.

Run:
    cd voice-design-research
    pip install fastapi httpx pydantic pytest pytest-asyncio
    pytest tests/
"""
from __future__ import annotations

from typing import List

import pytest
from fastapi.testclient import TestClient

from services.orchestrator import main as orch_main
from services.orchestrator.main import AppState, get_state
from services.orchestrator.session_store import InMemorySessionStore
from shared.schemas import (
    AudioPayload,
    OmniCloneRequest,
    OmniResponse,
    QwenCloneRefineRequest,
    QwenCloneRefineResponse,
    QwenDesignEmbeddingRequest,
    QwenDesignEmbeddingResponse,
    QwenDesignRequest,
    QwenDesignResponse,
    QwenExtractEmbeddingRequest,
    QwenExtractEmbeddingResponse,
)


# ---------------------------------------------------------------------------
# Fake backends — capture every call so the test can assert bridge semantics.
# ---------------------------------------------------------------------------


class FakeQwenClient:
    def __init__(self):
        self.calls: List[QwenDesignRequest] = []
        self.extract_calls: List[QwenExtractEmbeddingRequest] = []
        self.clone_refine_calls: List[QwenCloneRefineRequest] = []
        self.design_embedding_calls: List[QwenDesignEmbeddingRequest] = []
        self._counter = 0
        self._emb_counter = 0
        self._clone_counter = 0

    async def design(self, req: QwenDesignRequest) -> QwenDesignResponse:
        self.calls.append(req)
        self._counter += 1
        # Return a deterministic fake payload so assertions can compare.
        return QwenDesignResponse(
            audio=AudioPayload(
                wav_base64=f"FAKE_QWEN_REF_{self._counter}",
                sample_rate=24000,
                duration_sec=2.0,
            )
        )

    async def extract_speaker_embedding(
        self, req: QwenExtractEmbeddingRequest
    ) -> QwenExtractEmbeddingResponse:
        import base64
        import numpy as np

        self.extract_calls.append(req)
        self._emb_counter += 1
        emb = np.ones(192, dtype=np.float32) * float(self._emb_counter)
        return QwenExtractEmbeddingResponse(
            speaker_embedding_b64=base64.b64encode(emb.tobytes()).decode(),
            dim=192,
        )

    async def clone_refine(
        self, req: QwenCloneRefineRequest
    ) -> QwenCloneRefineResponse:
        self.clone_refine_calls.append(req)
        self._clone_counter += 1
        return QwenCloneRefineResponse(
            audio=AudioPayload(
                wav_base64=f"FAKE_CLONE_REFINE_{self._clone_counter}",
                sample_rate=24000,
                duration_sec=2.0,
            )
        )

    async def design_embedding(
        self, req: QwenDesignEmbeddingRequest
    ) -> QwenDesignEmbeddingResponse:
        self.design_embedding_calls.append(req)
        import base64
        import numpy as np
        emb = np.ones(192, dtype=np.float32) * 0.5
        return QwenDesignEmbeddingResponse(
            speaker_embedding_b64=base64.b64encode(emb.tobytes()).decode(),
            dim=192,
        )


class FakeOmniClient:
    def __init__(self):
        self.calls: List[OmniCloneRequest] = []

    async def clone(self, req: OmniCloneRequest) -> OmniResponse:
        self.calls.append(req)
        return OmniResponse(
            audio=AudioPayload(
                wav_base64=f"FAKE_OMNI_OUT_{req.language}",
                sample_rate=24000,
                duration_sec=1.5,
            )
        )


@pytest.fixture
def client():
    """FastAPI TestClient with both backends stubbed out.

    Uses FastAPI's dependency_overrides instead of touching the module's
    private ``_state`` singleton, which would otherwise be clobbered by
    the lifespan handler when TestClient enters its context manager.
    """
    qwen = FakeQwenClient()
    omni = FakeOmniClient()

    state = AppState.__new__(AppState)
    state.qwen = qwen
    state.omnivoice = omni
    state.store = InMemorySessionStore()

    orch_main.app.dependency_overrides[get_state] = lambda: state
    try:
        test_client = TestClient(orch_main.app)
        # Attach handles so tests can assert on call history.
        test_client.qwen = qwen  # type: ignore[attr-defined]
        test_client.omni = omni  # type: ignore[attr-defined]
        yield test_client
    finally:
        orch_main.app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_create_session_calls_qwen_and_caches_ref_audio(client):
    resp = client.post(
        "/voice/sessions",
        json={
            "instruct": "Male, 17, tenor, gaining confidence",
            "bridge_language": "English",
            "bridge_sample_text": "Hello, sample.",
            "seed": 42,
        },
    )
    assert resp.status_code == 200, resp.text
    session = resp.json()["session"]
    assert session["base_instruct"] == "Male, 17, tenor, gaining confidence"
    assert session["modifier_stack"] == []
    assert session["ref_audio_id"].startswith("ref_")
    assert session["session_id"].startswith("sess_")

    # Qwen was called exactly once with the right payload.
    assert len(client.qwen.calls) == 1
    qcall = client.qwen.calls[0]
    assert qcall.instruct == "Male, 17, tenor, gaining confidence"
    assert qcall.language == "English"
    assert qcall.seed == 42


def test_create_session_rejects_unsupported_bridge_language(client):
    resp = client.post(
        "/voice/sessions",
        json={
            "instruct": "anything",
            "bridge_language": "Swahili",  # Not in Qwen's 10 languages.
        },
    )
    assert resp.status_code == 400
    assert "not supported" in resp.json()["detail"]


def test_synthesize_uses_cached_ref_audio_and_forwards_language(client):
    create = client.post(
        "/voice/sessions",
        json={"instruct": "young female, energetic"},
    ).json()
    session_id = create["session"]["session_id"]
    qwen_refs_before = len(client.qwen.calls)

    resp = client.post(
        f"/voice/sessions/{session_id}/synthesize",
        json={"text": "Jambo, habari yako?", "language": "sw"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["language"] == "sw"
    assert body["audio"]["wav_base64"] == "FAKE_OMNI_OUT_sw"

    # Qwen must NOT be called again — just reuse the cached ref audio.
    assert len(client.qwen.calls) == qwen_refs_before

    # OmniVoice got the cached ref audio (produced by the create step).
    assert len(client.omni.calls) == 1
    ocall = client.omni.calls[0]
    assert ocall.language == "sw"
    assert ocall.text == "Jambo, habari yako?"
    assert ocall.ref_audio.wav_base64 == "FAKE_QWEN_REF_1"


def test_refine_accumulates_modifiers_and_regenerates_ref(client):
    create = client.post(
        "/voice/sessions",
        json={"instruct": "calm narrator"},
    ).json()
    session_id = create["session"]["session_id"]

    r1 = client.post(
        f"/voice/sessions/{session_id}/refine",
        json={"modifier": "make it more energetic"},
    )
    assert r1.status_code == 200, r1.text
    s1 = r1.json()["session"]
    assert s1["modifier_stack"] == ["make it more energetic"]

    r2 = client.post(
        f"/voice/sessions/{session_id}/refine",
        json={"modifier": "slightly faster"},
    )
    assert r2.status_code == 200, r2.text
    s2 = r2.json()["session"]
    assert s2["modifier_stack"] == ["make it more energetic", "slightly faster"]

    # Qwen was re-invoked with the accumulated instruct each time.
    assert len(client.qwen.calls) == 3  # create + 2 refines
    assert client.qwen.calls[1].instruct == "calm narrator make it more energetic"
    assert client.qwen.calls[2].instruct == (
        "calm narrator make it more energetic slightly faster"
    )

    # The session now points at the newest ref audio.
    resp = client.post(
        f"/voice/sessions/{session_id}/synthesize",
        json={"text": "Hola mundo", "language": "es"},
    )
    assert resp.status_code == 200
    assert client.omni.calls[-1].ref_audio.wav_base64 == "FAKE_QWEN_REF_3"


def test_get_and_delete_session(client):
    create = client.post(
        "/voice/sessions", json={"instruct": "test"}
    ).json()
    session_id = create["session"]["session_id"]

    got = client.get(f"/voice/sessions/{session_id}")
    assert got.status_code == 200
    assert got.json()["session"]["session_id"] == session_id

    deleted = client.delete(f"/voice/sessions/{session_id}")
    assert deleted.status_code == 200

    gone = client.get(f"/voice/sessions/{session_id}")
    assert gone.status_code == 404


_FAKE_REF_AUDIO_PAYLOAD = {
    "wav_base64": "RkFLRV9VU0VSX1dBVg==",  # "FAKE_USER_WAV"
    "sample_rate": 24000,
    "duration_sec": 2.0,
}


def test_get_session_ref_audio_returns_cached_audio(client):
    create = client.post(
        "/voice/sessions",
        json={"instruct": "calm narrator"},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.get(f"/voice/sessions/{session_id}/ref_audio")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    # ref audio came from Qwen, not from OmniVoice
    assert body["audio"]["wav_base64"] == "FAKE_QWEN_REF_1"
    # OmniVoice was NOT called — ref_audio bypasses it.
    assert len(client.omni.calls) == 0


def test_get_session_ref_audio_on_upload_session(client):
    create = client.post(
        "/voice/sessions/upload",
        json={"ref_audio": _FAKE_REF_AUDIO_PAYLOAD, "base_instruct": ""},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.get(f"/voice/sessions/{session_id}/ref_audio")
    assert resp.status_code == 200, resp.text
    # Upload sessions cache the clone_refine output as the ref audio.
    assert resp.json()["audio"]["wav_base64"] == "FAKE_CLONE_REFINE_1"


def test_get_session_ref_audio_unknown_session_404(client):
    resp = client.get("/voice/sessions/sess_doesnotexist/ref_audio")
    assert resp.status_code == 404


def test_synthesize_on_unknown_session_returns_404(client):
    resp = client.post(
        "/voice/sessions/sess_doesnotexist/synthesize",
        json={"text": "hi", "language": "en"},
    )
    assert resp.status_code == 404


def test_effective_instruct_concatenation():
    """Unit check for VoiceSession.effective_instruct.

    Guards against whitespace/ordering regressions that would change the
    prompt sent to Qwen3-TTS during refinement.
    """
    from shared.schemas import VoiceSession

    s = VoiceSession(
        session_id="sess_x",
        base_instruct="calm narrator",
        modifier_stack=["more energetic", "slightly faster"],
        bridge_language="English",
        bridge_sample_text="...",
        seed=None,
        ref_audio_id="ref_x",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    assert s.effective_instruct == (
        "calm narrator more energetic slightly faster"
    )


# ---------------------------------------------------------------------------
# Option E — Upload-source session flow
# ---------------------------------------------------------------------------


def test_upload_session_extracts_embedding_and_calls_clone_refine(client):
    resp = client.post(
        "/voice/sessions/upload",
        json={
            "ref_audio": _FAKE_REF_AUDIO_PAYLOAD,
            "base_instruct": "calm narrator",
            "bridge_language": "English",
            "bridge_sample_text": "Hello.",
        },
    )
    assert resp.status_code == 200, resp.text
    session = resp.json()["session"]

    # Session metadata reflects the upload source + stored embedding.
    assert session["source"] == "upload"
    assert len(session["speaker_embedding_b64"]) > 0
    assert session["base_instruct"] == "calm narrator"
    assert session["modifier_stack"] == []
    # Upload sessions always have a baseline anchor.
    assert session["baseline_ref_audio_id"] is not None

    # Qwen design path must NOT have been called.
    assert len(client.qwen.calls) == 0
    # Extract called once. clone_refine called twice:
    # 1st = baseline (instruct=None), 2nd = styled ("calm narrator").
    assert len(client.qwen.extract_calls) == 1
    assert len(client.qwen.clone_refine_calls) == 2
    baseline_cr = client.qwen.clone_refine_calls[0]
    assert baseline_cr.instruct is None  # baseline is always neutral
    styled_cr = client.qwen.clone_refine_calls[1]
    assert styled_cr.instruct == "calm narrator"


def test_upload_session_with_empty_base_instruct_creates_baseline_only(client):
    resp = client.post(
        "/voice/sessions/upload",
        json={"ref_audio": _FAKE_REF_AUDIO_PAYLOAD, "base_instruct": ""},
    )
    assert resp.status_code == 200
    # Empty base_instruct → only baseline (instruct=None), no styled call.
    assert len(client.qwen.clone_refine_calls) == 1
    assert client.qwen.clone_refine_calls[0].instruct is None


def test_upload_session_rejects_unsupported_bridge_language(client):
    resp = client.post(
        "/voice/sessions/upload",
        json={
            "ref_audio": _FAKE_REF_AUDIO_PAYLOAD,
            "base_instruct": "",
            "bridge_language": "Swahili",
        },
    )
    assert resp.status_code == 400
    # Must short-circuit before hitting the Qwen client at all.
    assert len(client.qwen.extract_calls) == 0
    assert len(client.qwen.clone_refine_calls) == 0


def test_upload_session_refine_uses_clone_refine_not_design(client):
    create = client.post(
        "/voice/sessions/upload",
        json={"ref_audio": _FAKE_REF_AUDIO_PAYLOAD, "base_instruct": "calm"},
    ).json()
    session_id = create["session"]["session_id"]

    # Upload create: extract + baseline (None) + styled ("calm") = 2 clone_refine calls
    assert len(client.qwen.clone_refine_calls) == 2
    assert len(client.qwen.calls) == 0

    calls_before = len(client.qwen.clone_refine_calls)
    r = client.post(
        f"/voice/sessions/{session_id}/refine",
        json={"modifier": "more husky"},
    )
    assert r.status_code == 200, r.text
    updated = r.json()["session"]
    assert updated["modifier_stack"] == ["more husky"]
    assert updated["source"] == "upload"

    # Refine generates N=3 candidates (one per seed in bank).
    assert len(client.qwen.calls) == 0
    new_calls = len(client.qwen.clone_refine_calls) - calls_before
    assert new_calls == 3  # N=3 seed bank

    # Response includes candidates info.
    resp_body = r.json()
    assert resp_body.get("candidates") is not None
    assert len(resp_body["candidates"]) == 3


def test_refine_dispatches_on_source(client):
    # Two sessions side by side: one design, one upload.
    design = client.post(
        "/voice/sessions", json={"instruct": "calm narrator"}
    ).json()
    upload = client.post(
        "/voice/sessions/upload",
        json={"ref_audio": _FAKE_REF_AUDIO_PAYLOAD, "base_instruct": "smooth"},
    ).json()

    design_id = design["session"]["session_id"]
    upload_id = upload["session"]["session_id"]

    design_calls_before = len(client.qwen.calls)
    clone_calls_before = len(client.qwen.clone_refine_calls)

    # Refine the design session → Qwen design path (single call).
    client.post(
        f"/voice/sessions/{design_id}/refine",
        json={"modifier": "more energetic"},
    )
    assert len(client.qwen.calls) == design_calls_before + 1
    assert len(client.qwen.clone_refine_calls) == clone_calls_before

    # Refine the upload session → N=3 clone_refine candidates.
    client.post(
        f"/voice/sessions/{upload_id}/refine",
        json={"modifier": "more husky"},
    )
    assert len(client.qwen.calls) == design_calls_before + 1
    # N=3 candidates generated (one per seed in bank)
    assert len(client.qwen.clone_refine_calls) == clone_calls_before + 3


def test_upload_session_synthesize_uses_cached_ref_audio(client):
    create = client.post(
        "/voice/sessions/upload",
        json={"ref_audio": _FAKE_REF_AUDIO_PAYLOAD, "base_instruct": ""},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.post(
        f"/voice/sessions/{session_id}/synthesize",
        json={"text": "Hola mundo", "language": "sw"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["audio"]["wav_base64"] == "FAKE_OMNI_OUT_sw"

    # OmniVoice was given the ref audio produced by clone_refine, NOT the
    # raw uploaded audio. The orchestrator abstracts that over the store.
    assert len(client.omni.calls) == 1
    ocall = client.omni.calls[0]
    assert ocall.ref_audio.wav_base64 == "FAKE_CLONE_REFINE_1"


# ---------------------------------------------------------------------------
# guidance_scale passthrough
# ---------------------------------------------------------------------------


def test_synthesize_forwards_guidance_scale_to_omnivoice(client):
    create = client.post(
        "/voice/sessions",
        json={"instruct": "calm narrator"},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.post(
        f"/voice/sessions/{session_id}/synthesize",
        json={"text": "Hello", "language": "en", "guidance_scale": 5.0},
    )
    assert resp.status_code == 200, resp.text
    assert client.omni.calls[-1].guidance_scale == 5.0


def test_synthesize_omits_guidance_scale_when_none(client):
    create = client.post(
        "/voice/sessions",
        json={"instruct": "calm narrator"},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.post(
        f"/voice/sessions/{session_id}/synthesize",
        json={"text": "Hello", "language": "en"},
    )
    assert resp.status_code == 200
    assert client.omni.calls[-1].guidance_scale is None


# ---------------------------------------------------------------------------
# style_strength — embedding interpolation
# ---------------------------------------------------------------------------


def test_upload_refine_sends_raw_instruct(client):
    """Upload session refine sends the raw accumulated instruct to
    clone_refine (compiler is disabled pending style_plan redesign)."""
    create = client.post(
        "/voice/sessions/upload",
        json={"ref_audio": _FAKE_REF_AUDIO_PAYLOAD, "base_instruct": ""},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.post(
        f"/voice/sessions/{session_id}/refine",
        json={"modifier": "angry and forceful", "style_strength": 0.9},
    )
    assert resp.status_code == 200, resp.text
    cr = client.qwen.clone_refine_calls[-1]
    # Raw instruct passed through — no compilation.
    assert "angry" in cr.instruct


def test_upload_refine_passthrough_for_non_emotion(client):
    """Non-emotion instructs pass through unchanged."""
    create = client.post(
        "/voice/sessions/upload",
        json={"ref_audio": _FAKE_REF_AUDIO_PAYLOAD, "base_instruct": ""},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.post(
        f"/voice/sessions/{session_id}/refine",
        json={"modifier": "more husky"},
    )
    assert resp.status_code == 200
    cr = client.qwen.clone_refine_calls[-1]
    assert "husky" in cr.instruct


def test_style_strength_ignored_for_design_session(client):
    """style_strength should be ignored for design-source sessions."""
    create = client.post(
        "/voice/sessions",
        json={"instruct": "calm narrator"},
    ).json()
    session_id = create["session"]["session_id"]

    resp = client.post(
        f"/voice/sessions/{session_id}/refine",
        json={"modifier": "angry", "style_strength": 0.5},
    )
    assert resp.status_code == 200
    assert len(client.qwen.calls) == 2  # create + refine
    assert "angry" in client.qwen.calls[1].instruct  # raw, not rewritten


def test_upload_create_baseline_then_styled(client):
    """Upload session creation always creates baseline (None) first,
    then styled if base_instruct is non-empty."""
    resp = client.post(
        "/voice/sessions/upload",
        json={
            "ref_audio": _FAKE_REF_AUDIO_PAYLOAD,
            "base_instruct": "angry narrator",
        },
    )
    assert resp.status_code == 200, resp.text
    # First call: baseline (instruct=None)
    assert client.qwen.clone_refine_calls[0].instruct is None
    # Second call: styled with raw base_instruct
    assert client.qwen.clone_refine_calls[1].instruct == "angry narrator"
    # Both use low_entropy decode
    assert client.qwen.clone_refine_calls[0].temperature == 0.3
    assert client.qwen.clone_refine_calls[1].temperature == 0.3
