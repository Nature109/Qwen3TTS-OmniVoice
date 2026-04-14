"""Session stores for the orchestrator.

Two implementations live behind the ``SessionStore`` Protocol:

- :class:`InMemorySessionStore` — process-local, used by tests and
  single-node development. State is lost on restart.
- :class:`RedisSessionStore` — persistent and safe across multiple
  orchestrator replicas. Uses Redis for both the ``VoiceSession``
  metadata and the cached reference audio, with a shared TTL.

Switching between them happens in ``main.AppState``, driven by the
``SESSION_STORE`` environment variable. The HTTP handlers are
unaware which one is active.
"""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Protocol

from shared.schemas import AudioPayload, VoiceSession, VoiceSessionSource


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class SessionStore(Protocol):
    def create(
        self,
        *,
        base_instruct: str,
        bridge_language: str,
        bridge_sample_text: str,
        ref_audio: AudioPayload,
        seed: Optional[int],
        source: VoiceSessionSource = "design",
        speaker_embedding_b64: Optional[str] = None,
        baseline_ref_audio_id: Optional[str] = None,
        baseline_ref_audio: Optional[AudioPayload] = None,
    ) -> VoiceSession: ...

    def get(self, session_id: str) -> Optional[VoiceSession]: ...

    def get_ref_audio(self, ref_audio_id: str) -> Optional[AudioPayload]: ...

    def push_modifier(
        self,
        session_id: str,
        modifier: str,
        new_ref_audio: AudioPayload,
    ) -> VoiceSession: ...

    def delete(self, session_id: str) -> bool: ...


# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------


class InMemorySessionStore:
    """Thread-safe, process-local store.

    Fine for unit tests and single-node PoC runs. State is lost on
    restart and cannot be shared across orchestrator replicas — use
    :class:`RedisSessionStore` for anything beyond that.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._sessions: Dict[str, VoiceSession] = {}
        self._ref_audios: Dict[str, AudioPayload] = {}

    def create(
        self,
        *,
        base_instruct: str,
        bridge_language: str,
        bridge_sample_text: str,
        ref_audio: AudioPayload,
        seed: Optional[int],
        source: VoiceSessionSource = "design",
        speaker_embedding_b64: Optional[str] = None,
        baseline_ref_audio_id: Optional[str] = None,
        baseline_ref_audio: Optional[AudioPayload] = None,
    ) -> VoiceSession:
        now = _now_iso()
        session_id = _new_id("sess")
        ref_audio_id = _new_id("ref")
        session = VoiceSession(
            session_id=session_id,
            base_instruct=base_instruct,
            modifier_stack=[],
            bridge_language=bridge_language,
            bridge_sample_text=bridge_sample_text,
            seed=seed,
            ref_audio_id=ref_audio_id,
            source=source,
            speaker_embedding_b64=speaker_embedding_b64,
            baseline_ref_audio_id=baseline_ref_audio_id,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._sessions[session_id] = session
            self._ref_audios[ref_audio_id] = ref_audio
            if baseline_ref_audio_id and baseline_ref_audio:
                self._ref_audios[baseline_ref_audio_id] = baseline_ref_audio
        return session

    def get(self, session_id: str) -> Optional[VoiceSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def get_ref_audio(self, ref_audio_id: str) -> Optional[AudioPayload]:
        with self._lock:
            return self._ref_audios.get(ref_audio_id)

    def push_modifier(
        self,
        session_id: str,
        modifier: str,
        new_ref_audio: AudioPayload,
    ) -> VoiceSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(session_id)
            # Retire the old reference audio; store the new one.
            self._ref_audios.pop(session.ref_audio_id, None)
            new_ref_audio_id = _new_id("ref")
            self._ref_audios[new_ref_audio_id] = new_ref_audio

            updated = session.model_copy(
                update={
                    "modifier_stack": [*session.modifier_stack, modifier],
                    "ref_audio_id": new_ref_audio_id,
                    "updated_at": _now_iso(),
                }
            )
            self._sessions[session_id] = updated
            return updated

    def delete(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is None:
                return False
            self._ref_audios.pop(session.ref_audio_id, None)
            return True


# ---------------------------------------------------------------------------
# Redis-backed store
# ---------------------------------------------------------------------------


_SESSION_KEY_PREFIX = "voice_session:"
_REF_KEY_PREFIX = "voice_ref:"

DEFAULT_SESSION_TTL_SECONDS = 24 * 60 * 60  # 1 day


def _session_key(session_id: str) -> str:
    return f"{_SESSION_KEY_PREFIX}{session_id}"


def _ref_key(ref_audio_id: str) -> str:
    return f"{_REF_KEY_PREFIX}{ref_audio_id}"


class RedisSessionStore:
    """Redis-backed session store for multi-replica orchestrators.

    Layout:
        ``voice_session:{session_id}`` → JSON of ``VoiceSession``
        ``voice_ref:{ref_audio_id}``   → JSON of ``AudioPayload``

    Both keys share the same TTL, which is refreshed on every
    ``push_modifier`` call so that active sessions don't expire while
    the user is still refining. The Redis client is injected rather
    than constructed internally, so tests can pass a ``fakeredis``
    instance without needing a real Redis server.

    Arguments:
        redis_client:
            Any redis-py compatible client instantiated with
            ``decode_responses=True``. ``fakeredis.FakeRedis`` works.
        ttl_seconds:
            Expiry applied to every key on create/refine. Set to 0 or
            negative to disable expiry.
    """

    def __init__(self, redis_client: Any, ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS):
        self._r = redis_client
        self._ttl = ttl_seconds if ttl_seconds and ttl_seconds > 0 else None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set(self, pipe_or_client: Any, key: str, value: str) -> None:
        if self._ttl is not None:
            pipe_or_client.set(key, value, ex=self._ttl)
        else:
            pipe_or_client.set(key, value)

    def _load_session(self, session_id: str) -> Optional[VoiceSession]:
        raw = self._r.get(_session_key(session_id))
        if raw is None:
            return None
        return VoiceSession.model_validate_json(raw)

    # ------------------------------------------------------------------
    # SessionStore Protocol
    # ------------------------------------------------------------------

    def create(
        self,
        *,
        base_instruct: str,
        bridge_language: str,
        bridge_sample_text: str,
        ref_audio: AudioPayload,
        seed: Optional[int],
        source: VoiceSessionSource = "design",
        speaker_embedding_b64: Optional[str] = None,
        baseline_ref_audio_id: Optional[str] = None,
        baseline_ref_audio: Optional[AudioPayload] = None,
    ) -> VoiceSession:
        now = _now_iso()
        session_id = _new_id("sess")
        ref_audio_id = _new_id("ref")
        session = VoiceSession(
            session_id=session_id,
            base_instruct=base_instruct,
            modifier_stack=[],
            bridge_language=bridge_language,
            bridge_sample_text=bridge_sample_text,
            seed=seed,
            ref_audio_id=ref_audio_id,
            source=source,
            speaker_embedding_b64=speaker_embedding_b64,
            baseline_ref_audio_id=baseline_ref_audio_id,
            created_at=now,
            updated_at=now,
        )
        pipe = self._r.pipeline()
        self._set(pipe, _session_key(session_id), session.model_dump_json())
        self._set(pipe, _ref_key(ref_audio_id), ref_audio.model_dump_json())
        if baseline_ref_audio_id and baseline_ref_audio:
            self._set(pipe, _ref_key(baseline_ref_audio_id), baseline_ref_audio.model_dump_json())
        pipe.execute()
        return session

    def get(self, session_id: str) -> Optional[VoiceSession]:
        return self._load_session(session_id)

    def get_ref_audio(self, ref_audio_id: str) -> Optional[AudioPayload]:
        raw = self._r.get(_ref_key(ref_audio_id))
        if raw is None:
            return None
        return AudioPayload.model_validate_json(raw)

    def push_modifier(
        self,
        session_id: str,
        modifier: str,
        new_ref_audio: AudioPayload,
    ) -> VoiceSession:
        """Append a modifier and swap in a freshly generated ref audio.

        Uses ``WATCH``/``MULTI``/``EXEC`` to guard against lost updates
        when two replicas apply a refinement to the same session at the
        same time. The loop retries a bounded number of times before
        giving up.
        """
        for _ in range(10):
            with self._r.pipeline() as pipe:
                try:
                    pipe.watch(_session_key(session_id))
                    raw = pipe.get(_session_key(session_id))
                    if raw is None:
                        pipe.unwatch()
                        raise KeyError(session_id)
                    session = VoiceSession.model_validate_json(raw)

                    new_ref_id = _new_id("ref")
                    updated = session.model_copy(
                        update={
                            "modifier_stack": [
                                *session.modifier_stack,
                                modifier,
                            ],
                            "ref_audio_id": new_ref_id,
                            "updated_at": _now_iso(),
                        }
                    )

                    pipe.multi()
                    self._set(
                        pipe,
                        _session_key(session_id),
                        updated.model_dump_json(),
                    )
                    self._set(
                        pipe,
                        _ref_key(new_ref_id),
                        new_ref_audio.model_dump_json(),
                    )
                    pipe.delete(_ref_key(session.ref_audio_id))
                    pipe.execute()
                    return updated
                except _watch_error_class(self._r):
                    # Another writer committed between WATCH and EXEC;
                    # retry from the top.
                    continue
        raise RuntimeError(
            f"push_modifier: optimistic lock contention on {session_id} "
            "exceeded retry budget"
        )

    def delete(self, session_id: str) -> bool:
        session = self._load_session(session_id)
        if session is None:
            return False
        pipe = self._r.pipeline()
        pipe.delete(_session_key(session_id))
        pipe.delete(_ref_key(session.ref_audio_id))
        pipe.execute()
        return True


def _watch_error_class(redis_client: Any) -> type:
    """Resolve the ``WatchError`` class for whichever redis lib is loaded.

    Deferred so the module can be imported without ``redis`` / ``fakeredis``
    installed. Both libraries raise the same class (``redis.WatchError``),
    but importing it unconditionally would force the dependency onto
    test environments that only use ``InMemorySessionStore``.
    """
    try:
        import redis  # type: ignore

        return redis.exceptions.WatchError
    except ImportError:  # pragma: no cover — fakeredis always ships redis
        # Fall back to a class that no real code raises, so the except
        # clause never matches. Callers should have a real redis-py at
        # this point since they already constructed a pipeline.
        return type("_NoWatchError", (Exception,), {})
