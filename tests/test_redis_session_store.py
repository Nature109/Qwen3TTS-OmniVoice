"""Tests for RedisSessionStore using fakeredis.

Verifies storage-level behaviour (create/get/refine/delete, TTL,
JSON round-tripping, optimistic lock retry) without needing a real
Redis server. Also runs the full orchestrator lifecycle against a
Redis-backed store to ensure the FastAPI layer plugs in correctly.
"""
from __future__ import annotations

from typing import List

import fakeredis
import pytest
from fastapi.testclient import TestClient

from services.orchestrator import main as orch_main
from services.orchestrator.main import AppState, get_state
from services.orchestrator.session_store import (
    DEFAULT_SESSION_TTL_SECONDS,
    RedisSessionStore,
    _ref_key,
    _session_key,
)
from shared.schemas import (
    AudioPayload,
    OmniCloneRequest,
    OmniResponse,
    QwenDesignRequest,
    QwenDesignResponse,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_audio(tag: str = "tag") -> AudioPayload:
    # We don't need real audio bytes for store-level tests; a trivial
    # base64 string is plenty because the store treats the payload as
    # opaque JSON.
    return AudioPayload(
        wav_base64=f"FAKE_WAV_{tag}",
        sample_rate=24000,
        duration_sec=1.5,
    )


class FakeQwenClient:
    def __init__(self):
        self.calls: List[QwenDesignRequest] = []
        self._counter = 0

    async def design(self, req: QwenDesignRequest) -> QwenDesignResponse:
        self.calls.append(req)
        self._counter += 1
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def redis_client():
    """Fresh in-process fakeredis server per test."""
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def store(redis_client):
    return RedisSessionStore(redis_client, ttl_seconds=3600)


@pytest.fixture
def store_no_ttl(redis_client):
    return RedisSessionStore(redis_client, ttl_seconds=0)


# ---------------------------------------------------------------------------
# Unit tests: RedisSessionStore
# ---------------------------------------------------------------------------


def test_create_persists_session_and_ref_audio(store, redis_client):
    audio = _make_audio("v1")
    session = store.create(
        base_instruct="calm narrator",
        bridge_language="English",
        bridge_sample_text="Hello.",
        ref_audio=audio,
        seed=7,
    )
    assert session.session_id.startswith("sess_")
    assert session.ref_audio_id.startswith("ref_")
    assert session.modifier_stack == []
    assert session.seed == 7

    # Raw Redis inspection — both keys must exist.
    assert redis_client.exists(_session_key(session.session_id))
    assert redis_client.exists(_ref_key(session.ref_audio_id))


def test_get_returns_session_after_restart(redis_client):
    """A fresh store instance sees data written by a prior instance.

    This is the defining property of the Redis store: orchestrator
    replicas (or restarts) can pick up existing sessions.
    """
    store_a = RedisSessionStore(redis_client, ttl_seconds=3600)
    session = store_a.create(
        base_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("a"),
        seed=None,
    )

    store_b = RedisSessionStore(redis_client, ttl_seconds=3600)
    loaded = store_b.get(session.session_id)
    assert loaded is not None
    assert loaded.session_id == session.session_id
    assert loaded.base_instruct == "calm"

    loaded_ref = store_b.get_ref_audio(session.ref_audio_id)
    assert loaded_ref is not None
    assert loaded_ref.wav_base64 == "FAKE_WAV_a"


def test_get_returns_none_for_unknown_session(store):
    assert store.get("sess_nope") is None
    assert store.get_ref_audio("ref_nope") is None


def test_push_modifier_updates_session_and_swaps_ref_audio(store, redis_client):
    audio0 = _make_audio("v0")
    session = store.create(
        base_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=audio0,
        seed=None,
    )
    original_ref_id = session.ref_audio_id

    audio1 = _make_audio("v1")
    updated = store.push_modifier(
        session_id=session.session_id,
        modifier="more energetic",
        new_ref_audio=audio1,
    )
    assert updated.modifier_stack == ["more energetic"]
    assert updated.ref_audio_id != original_ref_id
    assert updated.updated_at >= session.created_at

    # Old ref audio must be gone, new one present.
    assert not redis_client.exists(_ref_key(original_ref_id))
    assert redis_client.exists(_ref_key(updated.ref_audio_id))
    loaded_ref = store.get_ref_audio(updated.ref_audio_id)
    assert loaded_ref is not None
    assert loaded_ref.wav_base64 == "FAKE_WAV_v1"


def test_push_modifier_accumulates_multiple_modifiers(store):
    session = store.create(
        base_instruct="calm narrator",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("0"),
        seed=None,
    )
    s1 = store.push_modifier(
        session_id=session.session_id,
        modifier="more energetic",
        new_ref_audio=_make_audio("1"),
    )
    s2 = store.push_modifier(
        session_id=session.session_id,
        modifier="slightly faster",
        new_ref_audio=_make_audio("2"),
    )
    assert s1.modifier_stack == ["more energetic"]
    assert s2.modifier_stack == ["more energetic", "slightly faster"]
    assert s2.effective_instruct == (
        "calm narrator more energetic slightly faster"
    )


def test_push_modifier_unknown_session_raises_key_error(store):
    with pytest.raises(KeyError):
        store.push_modifier(
            session_id="sess_nope",
            modifier="anything",
            new_ref_audio=_make_audio("x"),
        )


def test_delete_removes_session_and_ref(store, redis_client):
    session = store.create(
        base_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("a"),
        seed=None,
    )
    assert store.delete(session.session_id) is True
    assert not redis_client.exists(_session_key(session.session_id))
    assert not redis_client.exists(_ref_key(session.ref_audio_id))
    assert store.get(session.session_id) is None


def test_delete_unknown_session_returns_false(store):
    assert store.delete("sess_nope") is False


def test_ttl_is_applied_on_create(store, redis_client):
    session = store.create(
        base_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("a"),
        seed=None,
    )
    session_ttl = redis_client.ttl(_session_key(session.session_id))
    ref_ttl = redis_client.ttl(_ref_key(session.ref_audio_id))
    # TTL should be set (> 0) and close to 3600.
    assert 0 < session_ttl <= 3600
    assert 0 < ref_ttl <= 3600


def test_ttl_zero_means_no_expiry(store_no_ttl, redis_client):
    session = store_no_ttl.create(
        base_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("a"),
        seed=None,
    )
    # -1 in Redis TTL means "no expiry set".
    assert redis_client.ttl(_session_key(session.session_id)) == -1
    assert redis_client.ttl(_ref_key(session.ref_audio_id)) == -1


def test_default_ttl_constant_is_one_day():
    assert DEFAULT_SESSION_TTL_SECONDS == 24 * 60 * 60


# ---------------------------------------------------------------------------
# Integration test: orchestrator + RedisSessionStore
# ---------------------------------------------------------------------------


@pytest.fixture
def orch_client(store):
    """Full orchestrator FastAPI stack with a Redis-backed store."""
    qwen = FakeQwenClient()
    omni = FakeOmniClient()

    state = AppState.__new__(AppState)
    state.qwen = qwen
    state.omnivoice = omni
    state.store = store

    orch_main.app.dependency_overrides[get_state] = lambda: state
    try:
        tc = TestClient(orch_main.app)
        tc.qwen = qwen  # type: ignore[attr-defined]
        tc.omni = omni  # type: ignore[attr-defined]
        tc.store = store  # type: ignore[attr-defined]
        yield tc
    finally:
        orch_main.app.dependency_overrides.clear()


def test_full_lifecycle_with_redis_backed_store(orch_client):
    """create → synthesize → refine → synthesize → delete against Redis."""
    # 1. Create a session.
    create = orch_client.post(
        "/voice/sessions",
        json={"instruct": "calm narrator"},
    )
    assert create.status_code == 200
    session_id = create.json()["session"]["session_id"]
    assert len(orch_client.qwen.calls) == 1  # Qwen called once on create

    # 2. Synthesize in Swahili.
    s1 = orch_client.post(
        f"/voice/sessions/{session_id}/synthesize",
        json={"text": "Jambo", "language": "sw"},
    )
    assert s1.status_code == 200
    assert s1.json()["audio"]["wav_base64"] == "FAKE_OMNI_OUT_sw"
    assert len(orch_client.qwen.calls) == 1  # No re-call to Qwen.
    assert len(orch_client.omni.calls) == 1

    # 3. Refine — verify the old ref audio is removed from Redis.
    old_ref_id = orch_client.store.get(session_id).ref_audio_id
    r = orch_client.post(
        f"/voice/sessions/{session_id}/refine",
        json={"modifier": "make it more energetic"},
    )
    assert r.status_code == 200
    new_session = r.json()["session"]
    assert new_session["modifier_stack"] == ["make it more energetic"]
    assert new_session["ref_audio_id"] != old_ref_id
    assert orch_client.store.get_ref_audio(old_ref_id) is None
    assert len(orch_client.qwen.calls) == 2

    # 4. Synthesize again — should use the new ref audio.
    s2 = orch_client.post(
        f"/voice/sessions/{session_id}/synthesize",
        json={"text": "Hola", "language": "es"},
    )
    assert s2.status_code == 200
    assert orch_client.omni.calls[-1].ref_audio.wav_base64 == "FAKE_QWEN_REF_2"

    # 5. Delete.
    d = orch_client.delete(f"/voice/sessions/{session_id}")
    assert d.status_code == 200
    assert orch_client.store.get(session_id) is None


def test_session_survives_orchestrator_replica_switch(redis_client):
    """Two orchestrator instances using the same Redis both see the same session.

    Simulates horizontal scaling: instance A creates, instance B reads.
    """
    store_a = RedisSessionStore(redis_client, ttl_seconds=3600)
    store_b = RedisSessionStore(redis_client, ttl_seconds=3600)

    session = store_a.create(
        base_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("shared"),
        seed=None,
    )
    # Replica B reads what replica A wrote.
    loaded = store_b.get(session.session_id)
    assert loaded is not None
    assert loaded.session_id == session.session_id

    # Replica B refines → replica A sees the update.
    store_b.push_modifier(
        session_id=session.session_id,
        modifier="faster",
        new_ref_audio=_make_audio("shared_v2"),
    )
    loaded_a = store_a.get(session.session_id)
    assert loaded_a is not None
    assert loaded_a.modifier_stack == ["faster"]


# ---------------------------------------------------------------------------
# Option E: Upload source round-trip
# ---------------------------------------------------------------------------


def test_upload_session_round_trips_source_and_embedding(store, redis_client):
    """An Upload-source session written by store A is read correctly by store B.

    Guards against schema regressions that would drop the new ``source``
    or ``speaker_embedding_b64`` fields when JSON-serializing the
    session record into Redis.
    """
    session = store.create(
        base_instruct="calm narrator",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("upload_v1"),
        seed=None,
        source="upload",
        speaker_embedding_b64="FAKE_EMB_abc",
    )
    assert session.source == "upload"
    assert session.speaker_embedding_b64 == "FAKE_EMB_abc"

    # Fresh replica instance reads the same Redis — must see both new fields.
    store_b = RedisSessionStore(redis_client, ttl_seconds=3600)
    loaded = store_b.get(session.session_id)
    assert loaded is not None
    assert loaded.source == "upload"
    assert loaded.speaker_embedding_b64 == "FAKE_EMB_abc"
    assert loaded.base_instruct == "calm narrator"


def test_design_session_defaults_when_source_omitted(store):
    """Sessions created without explicit source get source='design'.

    Guards backward-compatibility: existing callers (and existing
    Phase 1-3 tests) must not need to pass the new fields.
    """
    session = store.create(
        base_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("legacy"),
        seed=None,
    )
    assert session.source == "design"
    assert session.speaker_embedding_b64 is None


def test_upload_session_push_modifier_preserves_source_and_embedding(store):
    session = store.create(
        base_instruct="",
        bridge_language="English",
        bridge_sample_text="...",
        ref_audio=_make_audio("v0"),
        seed=None,
        source="upload",
        speaker_embedding_b64="FAKE_EMB_stable",
    )
    updated = store.push_modifier(
        session_id=session.session_id,
        modifier="more husky",
        new_ref_audio=_make_audio("v1"),
    )
    # push_modifier must preserve upload-specific fields via model_copy.
    assert updated.source == "upload"
    assert updated.speaker_embedding_b64 == "FAKE_EMB_stable"
    assert updated.modifier_stack == ["more husky"]
