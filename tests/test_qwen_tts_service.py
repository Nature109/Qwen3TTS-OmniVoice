"""Tests for the Qwen3-TTS FastAPI service using an in-process fake backend.

These tests exercise the real HTTP handler / lifespan / error paths
exposed in ``services/qwen_tts/main.py`` — the only thing stubbed out
is the actual Qwen3-TTS inference, which is replaced with a
deterministic sine-wave generator so the suite runs on CPU.

Verified contracts:
    - /healthz reports backend state + supported language list.
    - /design happy path: backend is called with the exact request
      fields and the response contains a decodable WAV of the right
      duration & sample rate.
    - seed is forwarded end-to-end.
    - Unsupported languages short-circuit with 400 *before* hitting
      the backend.
    - 503 is returned when no backend is installed.
"""
from __future__ import annotations

import base64
import io
from typing import List, Optional, Tuple

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from services.qwen_tts import main as qwen_main


# ---------------------------------------------------------------------------
# Fake backend
# ---------------------------------------------------------------------------


class FakeQwen3TTSBackend:
    """Deterministic sine-wave backend for unit tests.

    Behaves like a real Qwen3TTSBackend but generates a fixed-duration
    sine wave whose frequency depends on the seed (for round-trip
    assertions without needing torch).
    """

    def __init__(self, sample_rate: int = 24000, duration_sec: float = 1.0):
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec
        self.calls: List[dict] = []

    def generate_voice_design(
        self,
        text: str,
        language: str,
        instruct: str,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        self.calls.append(
            {
                "text": text,
                "language": language,
                "instruct": instruct,
                "seed": seed,
            }
        )
        freq = 440.0 if seed is None else float(400 + (seed % 100))
        n = int(self.sample_rate * self.duration_sec)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        wav = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        return wav, self.sample_rate


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    backend = FakeQwen3TTSBackend()
    qwen_main.set_backend(backend)
    try:
        tc = TestClient(qwen_main.app)
        tc.backend = backend  # type: ignore[attr-defined]
        yield tc
    finally:
        qwen_main.set_backend(None)


@pytest.fixture
def empty_client():
    """Client with no backend installed (503 path)."""
    qwen_main.set_backend(None)
    try:
        yield TestClient(qwen_main.app)
    finally:
        qwen_main.set_backend(None)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_healthz_reports_backend_and_languages(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend_loaded"] is True
    assert "English" in body["supported_languages"]
    assert "Japanese" in body["supported_languages"]
    # Spot-check that the 600+ OmniVoice languages are NOT in scope here.
    assert "Swahili" not in body["supported_languages"]


def test_design_happy_path_roundtrips_audio(client):
    resp = client.post(
        "/design",
        json={
            "text": "Hello world.",
            "instruct": "Male, 17, tenor, confident",
            "language": "English",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    audio = body["audio"]
    assert audio["sample_rate"] == 24000
    assert audio["duration_sec"] == pytest.approx(1.0, abs=0.05)

    # Decode the base64 WAV and verify it parses back to the expected shape.
    wav_bytes = base64.b64decode(audio["wav_base64"])
    wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    assert sr == 24000
    assert wav.shape == (24000,)
    # Not silence — at least one sample should be >0.1 after round-trip.
    assert float(np.max(np.abs(wav))) > 0.1

    # Backend was called exactly once with the right payload.
    assert len(client.backend.calls) == 1
    call = client.backend.calls[0]
    assert call["text"] == "Hello world."
    assert call["language"] == "English"
    assert call["instruct"] == "Male, 17, tenor, confident"
    assert call["seed"] is None


def test_design_forwards_seed(client):
    resp = client.post(
        "/design",
        json={
            "text": "Anything",
            "instruct": "Whatever",
            "language": "English",
            "seed": 42,
        },
    )
    assert resp.status_code == 200
    assert client.backend.calls[0]["seed"] == 42


def test_unsupported_language_returns_400_without_hitting_backend(client):
    resp = client.post(
        "/design",
        json={
            "text": "Jambo",
            "instruct": "",
            "language": "Swahili",
        },
    )
    assert resp.status_code == 400
    assert "not supported" in resp.json()["detail"]
    # 400 must short-circuit before the backend is invoked.
    assert len(client.backend.calls) == 0


def test_design_returns_503_without_backend(empty_client):
    resp = empty_client.post(
        "/design",
        json={
            "text": "Hi",
            "instruct": "",
            "language": "English",
        },
    )
    assert resp.status_code == 503
    assert "not loaded" in resp.json()["detail"]


def test_healthz_reports_unloaded_backend(empty_client):
    resp = empty_client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["backend_loaded"] is False
