"""In-memory session store for the orchestrator.

Kept behind a tiny Protocol so it can be swapped for Redis / Postgres
later without touching the HTTP handlers.
"""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional, Protocol

from shared.schemas import AudioPayload, VoiceSession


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


class InMemorySessionStore:
    """Thread-safe, process-local store.

    Ref audio payloads are stored alongside the session rather than on
    disk, which is fine for Phase 1 PoC loads (single process, handful of
    concurrent sessions).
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
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._sessions[session_id] = session
            self._ref_audios[ref_audio_id] = ref_audio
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
