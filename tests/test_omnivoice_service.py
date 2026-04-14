"""Tests for the OmniVoice FastAPI service using an in-process fake backend.

Exercises the real HTTP handler / lifespan / error paths in
``services/omnivoice/main.py`` — only the actual model inference is
stubbed out. The FakeOmniVoiceBackend is deterministic so the suite
can round-trip WAV bytes without torch.

Verified contracts:
    - /healthz reports backend state.
    - /clone decodes the base64 ref audio and forwards the decoded
      ``(waveform, sample_rate)`` tuple to the backend.
    - /clone returns a valid WAV response that decodes cleanly.
    - /clone forwards speed and duration_sec.
    - /clone does NOT apply a language whitelist (OmniVoice supports
      646 languages, including long-tail ones we don't enumerate).
    - /design calls the backend with text/instruct/language/speed.
    - Both endpoints return 503 when no backend is installed.
"""
from __future__ import annotations

import base64
import io
from typing import List, Optional, Tuple

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from services.omnivoice import main as omni_main


# ---------------------------------------------------------------------------
# Fake backend
# ---------------------------------------------------------------------------


class FakeOmniVoiceBackend:
    """Deterministic sine-wave backend that records every call."""

    def __init__(self, sample_rate: int = 24000, duration_sec: float = 1.5):
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec
        self.clone_calls: List[dict] = []
        self.design_calls: List[dict] = []

    def _synth(self, freq: float) -> Tuple[np.ndarray, int]:
        n = int(self.sample_rate * self.duration_sec)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        wav = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        return wav, self.sample_rate

    def clone(
        self,
        text: str,
        ref_audio: Tuple[np.ndarray, int],
        language: Optional[str] = None,
        ref_text: Optional[str] = None,
        speed: Optional[float] = None,
        duration_sec: Optional[float] = None,
        guidance_scale: Optional[float] = None,
        position_temperature: Optional[float] = None,
        class_temperature: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        self.clone_calls.append(
            {
                "text": text,
                "ref_audio_shape": tuple(ref_audio[0].shape),
                "ref_audio_sr": ref_audio[1],
                "ref_audio_dtype": str(ref_audio[0].dtype),
                "language": language,
                "ref_text": ref_text,
                "speed": speed,
                "duration_sec": duration_sec,
                "guidance_scale": guidance_scale,
                "position_temperature": position_temperature,
                "class_temperature": class_temperature,
            }
        )
        # Encode the language into the frequency so round-trip tests
        # have a way to distinguish calls in the audio bytes too.
        freq = 440.0 if language is None else 440.0 + (len(language) * 10)
        return self._synth(freq)

    def design(
        self,
        text: str,
        instruct: str,
        language: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        self.design_calls.append(
            {
                "text": text,
                "instruct": instruct,
                "language": language,
                "speed": speed,
            }
        )
        return self._synth(300.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_wav_payload(
    duration_sec: float = 2.0,
    sample_rate: int = 24000,
    freq: float = 220.0,
) -> dict:
    """Create a base64-encoded WAV payload suitable for ``OmniCloneRequest``."""
    n = int(sample_rate * duration_sec)
    t = np.arange(n, dtype=np.float32) / sample_rate
    wav = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sample_rate, format="WAV")
    return {
        "wav_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "sample_rate": sample_rate,
        "duration_sec": duration_sec,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    backend = FakeOmniVoiceBackend()
    omni_main.set_backend(backend)
    try:
        tc = TestClient(omni_main.app)
        tc.backend = backend  # type: ignore[attr-defined]
        yield tc
    finally:
        omni_main.set_backend(None)


@pytest.fixture
def empty_client():
    omni_main.set_backend(None)
    try:
        yield TestClient(omni_main.app)
    finally:
        omni_main.set_backend(None)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_healthz_reports_backend(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend_loaded"] is True


def test_clone_happy_path_decodes_ref_and_roundtrips_output(client):
    payload = _make_wav_payload(duration_sec=2.0, sample_rate=24000)
    resp = client.post(
        "/clone",
        json={
            "text": "Jambo, habari yako?",
            "language": "sw",
            "ref_audio": payload,
            "ref_text": "Hello, sample.",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    audio = body["audio"]
    assert audio["sample_rate"] == 24000

    # Decode the output WAV and verify shape / amplitude.
    wav_bytes = base64.b64decode(audio["wav_base64"])
    wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    assert sr == 24000
    assert wav.shape[0] > 0
    assert float(np.max(np.abs(wav))) > 0.1

    # Backend was called once with the decoded ref audio and other fields.
    assert len(client.backend.clone_calls) == 1
    call = client.backend.clone_calls[0]
    assert call["text"] == "Jambo, habari yako?"
    assert call["language"] == "sw"
    assert call["ref_text"] == "Hello, sample."
    assert call["ref_audio_sr"] == 24000
    assert call["ref_audio_shape"] == (48000,)  # 2.0 s × 24000 Hz, 1-D
    assert call["ref_audio_dtype"] == "float32"
    assert call["speed"] is None
    assert call["duration_sec"] is None


def test_clone_forwards_speed_and_duration(client):
    payload = _make_wav_payload()
    resp = client.post(
        "/clone",
        json={
            "text": "Hola mundo",
            "language": "es",
            "ref_audio": payload,
            "speed": 1.25,
            "duration_sec": 3.0,
        },
    )
    assert resp.status_code == 200, resp.text
    call = client.backend.clone_calls[0]
    assert call["speed"] == 1.25
    assert call["duration_sec"] == 3.0


@pytest.mark.parametrize(
    "language", ["English", "sw", "qxu", "zh", None]
)
def test_clone_accepts_any_language_without_filtering(client, language):
    """OmniVoice supports 646 languages; we must NOT apply a whitelist.

    Guards against regressions where the Qwen-style language validation
    accidentally gets copy-pasted into this service.
    """
    payload = _make_wav_payload()
    body = {
        "text": "test",
        "ref_audio": payload,
    }
    if language is not None:
        body["language"] = language
    resp = client.post("/clone", json=body)
    assert resp.status_code == 200, f"failed for language={language}: {resp.text}"


def test_clone_auto_transcribes_when_ref_text_omitted(client):
    """``ref_text`` is optional — OmniVoice uses Whisper when absent."""
    payload = _make_wav_payload()
    resp = client.post(
        "/clone",
        json={
            "text": "Hi",
            "language": "English",
            "ref_audio": payload,
            # ref_text intentionally omitted
        },
    )
    assert resp.status_code == 200
    call = client.backend.clone_calls[0]
    assert call["ref_text"] is None


def test_design_happy_path(client):
    resp = client.post(
        "/design",
        json={
            "text": "Hello world",
            "instruct": "female, young adult, high pitch, british accent",
            "language": "English",
            "speed": 0.95,
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(client.backend.design_calls) == 1
    call = client.backend.design_calls[0]
    assert call["text"] == "Hello world"
    assert call["instruct"] == "female, young adult, high pitch, british accent"
    assert call["language"] == "English"
    assert call["speed"] == 0.95


def test_clone_returns_503_without_backend(empty_client):
    payload = _make_wav_payload()
    resp = empty_client.post(
        "/clone",
        json={
            "text": "Hi",
            "ref_audio": payload,
        },
    )
    assert resp.status_code == 503
    assert "not loaded" in resp.json()["detail"]


def test_design_returns_503_without_backend(empty_client):
    resp = empty_client.post(
        "/design",
        json={"text": "Hi", "instruct": "female"},
    )
    assert resp.status_code == 503


def test_healthz_reports_unloaded_backend(empty_client):
    resp = empty_client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["backend_loaded"] is False
