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


EMBEDDING_DIM = 192


class FakeQwen3TTSBackend:
    """Deterministic sine-wave backend for unit tests.

    Behaves like a real Qwen3TTSBackend but generates a fixed-duration
    sine wave whose frequency depends on the seed (for round-trip
    assertions without needing torch).

    Also implements the Option E clone-refine methods so tests can
    exercise the upload flow end-to-end: ``extract_speaker_embedding``
    returns a deterministic float32 vector (derived from the number of
    ref_audio samples), and ``clone_refine`` returns a sine wave whose
    frequency depends on the instruct string so assertions can verify
    param forwarding via the audio content if needed.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        duration_sec: float = 1.0,
        clone_refine_enabled: bool = True,
    ):
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec
        self.calls: List[dict] = []
        self.embedding_calls: List[dict] = []
        self.clone_refine_calls: List[dict] = []
        self._clone_refine_enabled = clone_refine_enabled

    @property
    def clone_refine_enabled(self) -> bool:
        return self._clone_refine_enabled

    def capability_report(self) -> dict:
        return {
            "voice_design": True,
            "clone_refine": self._clone_refine_enabled,
        }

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

    def extract_speaker_embedding(
        self, wav: np.ndarray, sr: int
    ) -> np.ndarray:
        self.embedding_calls.append(
            {
                "wav_shape": tuple(wav.shape),
                "wav_dtype": str(wav.dtype),
                "sr": int(sr),
            }
        )
        if not self._clone_refine_enabled:
            raise RuntimeError("clone_refine path not enabled in fake backend")
        if sr != 24000:
            raise ValueError(f"extract_speaker_embedding requires 24 kHz, got {sr}")
        # Deterministic embedding based on the waveform length so tests can
        # tell different ref audios apart.
        seed_val = int(np.sum(wav != 0.0)) % 1000
        rng = np.random.default_rng(seed_val)
        return rng.standard_normal(EMBEDDING_DIM).astype(np.float32)

    def clone_refine(
        self,
        text: str,
        language: str,
        instruct: Optional[str],
        speaker_embedding: np.ndarray,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        self.clone_refine_calls.append(
            {
                "text": text,
                "language": language,
                "instruct": instruct,
                "speaker_embedding_shape": tuple(speaker_embedding.shape),
                "speaker_embedding_dtype": str(speaker_embedding.dtype),
                "seed": seed,
            }
        )
        if not self._clone_refine_enabled:
            raise RuntimeError("clone_refine path not enabled in fake backend")
        # Frequency depends on the instruct length so the output audio
        # bytes differ between refine calls.
        freq = 220.0 + float(len(instruct or "") % 50) * 5.0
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


def test_healthz_reports_clone_refine_capability(client):
    resp = client.get("/healthz")
    body = resp.json()
    assert "capabilities" in body
    assert body["capabilities"]["voice_design"] is True
    assert body["capabilities"]["clone_refine"] is True


# ---------------------------------------------------------------------------
# Option E: /extract_speaker_embedding + /clone_refine
# ---------------------------------------------------------------------------


def _make_wav_payload(
    duration_sec: float = 2.0,
    sample_rate: int = 24000,
    freq: float = 220.0,
) -> dict:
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


def test_extract_speaker_embedding_happy_path(client):
    resp = client.post(
        "/extract_speaker_embedding",
        json={"ref_audio": _make_wav_payload()},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "speaker_embedding_b64" in body
    assert body["dim"] == 192

    # Decode and verify the embedding is float32 of the right length.
    raw = base64.b64decode(body["speaker_embedding_b64"])
    assert len(raw) == 192 * 4  # float32 = 4 bytes
    arr = np.frombuffer(raw, dtype=np.float32)
    assert arr.shape == (192,)

    # Backend was invoked with a 24 kHz mono waveform.
    assert len(client.backend.embedding_calls) == 1
    call = client.backend.embedding_calls[0]
    assert call["sr"] == 24000
    assert call["wav_dtype"] == "float32"


def test_extract_speaker_embedding_resamples_non_24k_input(client):
    # Upload a 16 kHz payload — the service should resample to 24 kHz
    # before the backend sees it.
    resp = client.post(
        "/extract_speaker_embedding",
        json={"ref_audio": _make_wav_payload(sample_rate=16000)},
    )
    assert resp.status_code == 200, resp.text
    call = client.backend.embedding_calls[0]
    assert call["sr"] == 24000


def test_extract_speaker_embedding_returns_503_without_backend(empty_client):
    resp = empty_client.post(
        "/extract_speaker_embedding",
        json={"ref_audio": _make_wav_payload()},
    )
    assert resp.status_code == 503


def test_clone_refine_happy_path_forwards_params(client):
    # First extract an embedding to get a valid b64 blob.
    ext = client.post(
        "/extract_speaker_embedding",
        json={"ref_audio": _make_wav_payload()},
    ).json()

    resp = client.post(
        "/clone_refine",
        json={
            "text": "Hello world",
            "language": "English",
            "instruct": "more husky, slightly faster",
            "speaker_embedding_b64": ext["speaker_embedding_b64"],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    audio = body["audio"]
    assert audio["sample_rate"] == 24000

    # Output WAV decodes.
    wav_bytes = base64.b64decode(audio["wav_base64"])
    wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    assert sr == 24000
    assert wav.shape[0] > 0

    # Backend saw the forwarded params + the decoded 192-d float32 embedding.
    assert len(client.backend.clone_refine_calls) == 1
    call = client.backend.clone_refine_calls[0]
    assert call["text"] == "Hello world"
    assert call["language"] == "English"
    assert call["instruct"] == "more husky, slightly faster"
    assert call["speaker_embedding_shape"] == (192,)
    assert call["speaker_embedding_dtype"] == "float32"


def test_clone_refine_rejects_unsupported_language(client):
    ext = client.post(
        "/extract_speaker_embedding",
        json={"ref_audio": _make_wav_payload()},
    ).json()
    resp = client.post(
        "/clone_refine",
        json={
            "text": "Jambo",
            "language": "Swahili",
            "instruct": None,
            "speaker_embedding_b64": ext["speaker_embedding_b64"],
        },
    )
    assert resp.status_code == 400
    assert "not supported" in resp.json()["detail"]
    # Must short-circuit before hitting clone_refine.
    assert len(client.backend.clone_refine_calls) == 0


def test_clone_refine_returns_503_without_backend(empty_client):
    resp = empty_client.post(
        "/clone_refine",
        json={
            "text": "Hi",
            "language": "English",
            "instruct": None,
            "speaker_embedding_b64": base64.b64encode(
                np.zeros(192, dtype=np.float32).tobytes()
            ).decode("ascii"),
        },
    )
    assert resp.status_code == 503


def test_clone_refine_rejects_garbage_embedding(client):
    resp = client.post(
        "/clone_refine",
        json={
            "text": "Hi",
            "language": "English",
            "instruct": None,
            # Base64 that decodes to 3 bytes — not a multiple of 4, so
            # decoding as float32 must fail with 400.
            "speaker_embedding_b64": base64.b64encode(b"abc").decode("ascii"),
        },
    )
    assert resp.status_code == 400
