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
    QwenDesignRequest,
    QwenDesignResponse,
)


# ---------------------------------------------------------------------------
# Fake backends — capture every call so the test can assert bridge semantics.
# ---------------------------------------------------------------------------


class FakeQwenClient:
    def __init__(self):
        self.calls: List[QwenDesignRequest] = []
        self._counter = 0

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
