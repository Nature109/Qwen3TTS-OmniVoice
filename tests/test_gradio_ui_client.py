"""Unit tests for ``services/gradio_ui/client.py``.

The Gradio UI itself requires ``gradio`` to be installed, but the
pure-Python helpers it depends on (HTTP orchestrator client, audio
encode/decode, and the ``generate()`` event handler) live in
``client.py`` and can be imported without ``gradio``.

Tests exercise the handler against a ``FakeOrchestratorClient`` that
returns canned responses, so we verify the dispatch logic between
Design/Upload source modes and Qwen-only/full-pipeline output modes
without needing a running orchestrator.
"""
from __future__ import annotations

import base64
import io
import os
import tempfile

import numpy as np
import pytest
import soundfile as sf

from services.gradio_ui.client import (
    OMNI_COMMON_LANGUAGES,
    OMNI_LABEL_TO_CODE,
    OMNI_OTHER_LABEL,
    OUTPUT_FULL_PIPELINE,
    OUTPUT_QWEN_ONLY,
    QWEN_BRIDGE_LANGUAGES,
    SOURCE_DESIGN,
    SOURCE_UPLOAD,
    audio_payload_from_file,
    audio_payload_to_file,
    effective_instruct_preview,
    generate,
)


# ---------------------------------------------------------------------------
# Language-table sanity
# ---------------------------------------------------------------------------


def test_qwen_bridge_languages_matches_schema():
    """The UI dropdown must stay in sync with QWEN_SUPPORTED_LANGUAGES."""
    from shared.schemas import QWEN_SUPPORTED_LANGUAGES

    assert set(QWEN_BRIDGE_LANGUAGES) == set(QWEN_SUPPORTED_LANGUAGES)


def test_omni_common_languages_well_formed():
    labels = [lbl for lbl, _ in OMNI_COMMON_LANGUAGES]
    # No duplicates.
    assert len(labels) == len(set(labels))
    # "Other" sentinel exists and maps to an empty code.
    assert OMNI_OTHER_LABEL in OMNI_LABEL_TO_CODE
    assert OMNI_LABEL_TO_CODE[OMNI_OTHER_LABEL] == ""
    # Every other entry has a non-empty ISO code.
    for label, code in OMNI_COMMON_LANGUAGES:
        if label == OMNI_OTHER_LABEL:
            continue
        assert code, f"{label} must have a non-empty code"


def test_omni_common_languages_have_japanese_annotations():
    """Each non-sentinel label must include a Japanese gloss in parens.

    The Gradio UI request was to append '「フランス語」「ドイツ語」' etc. so
    bilingual users can scan the dropdown quickly. This test pins that
    contract so future edits don't silently drop the annotations.
    """
    for label, _ in OMNI_COMMON_LANGUAGES:
        if label == OMNI_OTHER_LABEL:
            continue
        assert "(" in label and ")" in label, (
            f"{label!r} is missing its Japanese annotation in parens"
        )
        # At least one CJK char in the parenthetical → crude but
        # effective guard against accidentally reverting to English-only.
        inside = label[label.index("(") + 1 : label.rindex(")")]
        assert any("\u3000" <= ch <= "\u9fff" for ch in inside), (
            f"{label!r} parenthetical has no Japanese characters"
        )


# ---------------------------------------------------------------------------
# WAV payload helpers
# ---------------------------------------------------------------------------


def _make_temp_wav(duration_sec: float = 1.0, sample_rate: int = 24000) -> str:
    n = int(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate
    wav = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="pytest_")
    os.close(fd)
    sf.write(path, wav, sample_rate, format="WAV")
    return path


def test_audio_payload_round_trip():
    src_path = _make_temp_wav(sample_rate=16000)
    try:
        payload = audio_payload_from_file(src_path)
    finally:
        os.unlink(src_path)

    assert payload["sample_rate"] == 16000
    assert payload["duration_sec"] == pytest.approx(1.0, rel=0.02)
    assert isinstance(payload["wav_base64"], str)
    # Sanity: decodes back into a real WAV.
    raw = base64.b64decode(payload["wav_base64"])
    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    assert sr == 16000
    assert data.shape[0] > 0

    # Write to disk and verify it round-trips a third time.
    out_path = audio_payload_to_file(payload)
    try:
        data2, sr2 = sf.read(out_path, dtype="float32")
        assert sr2 == 16000
        np.testing.assert_allclose(data, data2, rtol=1e-4, atol=1e-4)
    finally:
        os.unlink(out_path)


def test_audio_payload_from_stereo_downmixes_to_mono():
    # 2-channel audio — helper must average into mono before encoding.
    n = 2400
    left = np.zeros(n, dtype=np.float32)
    right = np.ones(n, dtype=np.float32) * 0.5
    stereo = np.stack([left, right], axis=1)  # (T, 2)
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="pytest_stereo_")
    os.close(fd)
    sf.write(path, stereo, 24000, format="WAV")
    try:
        payload = audio_payload_from_file(path)
    finally:
        os.unlink(path)

    raw = base64.b64decode(payload["wav_base64"])
    data, _ = sf.read(io.BytesIO(raw), dtype="float32")
    assert data.ndim == 1, "stereo input must be downmixed to mono"
    # Mean of left (0) + right (0.5) = 0.25
    np.testing.assert_allclose(data, 0.25, atol=1e-5)


# ---------------------------------------------------------------------------
# effective_instruct_preview
# ---------------------------------------------------------------------------


def test_effective_instruct_preview_joins_base_and_modifiers():
    session = {
        "base_instruct": "calm narrator",
        "modifier_stack": ["more energetic", "slightly faster"],
    }
    assert effective_instruct_preview(session) == (
        "calm narrator more energetic slightly faster"
    )


def test_effective_instruct_preview_empty_falls_back():
    assert effective_instruct_preview({}) == "(none)"
    assert effective_instruct_preview(
        {"base_instruct": "", "modifier_stack": []}
    ) == "(none)"


# ---------------------------------------------------------------------------
# FakeOrchestratorClient — stubs the three endpoints generate() touches
# ---------------------------------------------------------------------------


class FakeOrchestratorClient:
    def __init__(self):
        self.base_url = "http://fake"
        self.design_calls = []
        self.upload_calls = []
        self.ref_audio_fetches = []
        self.synthesize_calls = []
        self._id_counter = 0

    def _next_session(self, source: str, base_instruct: str) -> dict:
        self._id_counter += 1
        return {
            "session_id": f"sess_{self._id_counter}",
            "base_instruct": base_instruct,
            "modifier_stack": [],
            "bridge_language": "English",
            "bridge_sample_text": "...",
            "seed": None,
            "ref_audio_id": f"ref_{self._id_counter}",
            "source": source,
            "speaker_embedding_b64": (
                "FAKE_EMB" if source == "upload" else None
            ),
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
        }

    def _wav_payload(self, tag: str) -> dict:
        # Encode a tiny deterministic WAV so audio_payload_to_file can
        # round-trip it on the consumer side.
        n = 240
        wav = np.zeros(n, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, wav, 24000, format="WAV")
        return {
            "wav_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "sample_rate": 24000,
            "duration_sec": 0.01,
        }

    def create_design_session(self, **kwargs) -> dict:
        self.design_calls.append(kwargs)
        return {"session": self._next_session("design", kwargs["instruct"])}

    def create_upload_session(self, **kwargs) -> dict:
        self.upload_calls.append(kwargs)
        return {
            "session": self._next_session("upload", kwargs["base_instruct"]),
        }

    def get_session_ref_audio(self, session_id: str) -> dict:
        self.ref_audio_fetches.append(session_id)
        return {"audio": self._wav_payload(f"ref:{session_id}")}

    def synthesize(self, session_id: str, *, text: str, language: str) -> dict:
        self.synthesize_calls.append(
            {"session_id": session_id, "text": text, "language": language}
        )
        return {"audio": self._wav_payload(f"synth:{session_id}:{language}")}


# ---------------------------------------------------------------------------
# generate() — dispatch matrix
# ---------------------------------------------------------------------------


def test_generate_design_qwen_only():
    client = FakeOrchestratorClient()
    audio_path, session, status = generate(
        client,
        source_mode=SOURCE_DESIGN,
        design_instruct="calm narrator",
        design_seed=42,
        bridge_language="English",
        bridge_sample_text="Hello sample.",
        output_mode=OUTPUT_QWEN_ONLY,
    )
    try:
        assert audio_path is not None
        assert os.path.exists(audio_path)
    finally:
        if audio_path:
            os.unlink(audio_path)
    assert session["source"] == "design"
    assert "Success" in status
    assert "Qwen3-TTS reference audio" in status
    assert "English" in status

    # Correct client methods were hit.
    assert len(client.design_calls) == 1
    assert client.design_calls[0]["instruct"] == "calm narrator"
    assert client.design_calls[0]["seed"] == 42
    assert client.ref_audio_fetches == [session["session_id"]]
    assert client.synthesize_calls == []
    assert client.upload_calls == []


def test_generate_design_full_pipeline_picks_dropdown_code():
    client = FakeOrchestratorClient()
    audio_path, session, status = generate(
        client,
        source_mode=SOURCE_DESIGN,
        design_instruct="calm narrator",
        bridge_language="English",
        bridge_sample_text="Hi.",
        output_mode=OUTPUT_FULL_PIPELINE,
        target_text="Jambo!",
        target_language_label="Swahili (スワヒリ語)",
    )
    try:
        assert audio_path is not None
    finally:
        if audio_path:
            os.unlink(audio_path)
    assert session["source"] == "design"
    assert len(client.synthesize_calls) == 1
    assert client.synthesize_calls[0]["language"] == "sw"
    assert client.synthesize_calls[0]["text"] == "Jambo!"
    assert "OmniVoice multilingual output (sw)" in status
    # ref_audio fetch must NOT have been called in full-pipeline mode.
    assert client.ref_audio_fetches == []


def test_generate_design_full_pipeline_other_language_override():
    client = FakeOrchestratorClient()
    audio_path, _, status = generate(
        client,
        source_mode=SOURCE_DESIGN,
        design_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        output_mode=OUTPUT_FULL_PIPELINE,
        target_text="Sanibonani!",
        target_language_label=OMNI_OTHER_LABEL,
        target_language_free="zu",
    )
    try:
        assert audio_path is not None
    finally:
        if audio_path:
            os.unlink(audio_path)
    assert client.synthesize_calls[0]["language"] == "zu"
    assert "(zu)" in status


def test_generate_upload_qwen_only_reads_ref_audio():
    client = FakeOrchestratorClient()
    ref_path = _make_temp_wav(duration_sec=2.0, sample_rate=16000)
    try:
        audio_path, session, status = generate(
            client,
            source_mode=SOURCE_UPLOAD,
            upload_ref_audio_path=ref_path,
            upload_base_instruct="calm narrator",
            bridge_language="English",
            bridge_sample_text="Sample.",
            output_mode=OUTPUT_QWEN_ONLY,
        )
    finally:
        os.unlink(ref_path)

    try:
        assert audio_path is not None
        assert os.path.exists(audio_path)
    finally:
        if audio_path:
            os.unlink(audio_path)

    assert session["source"] == "upload"
    assert len(client.upload_calls) == 1
    up = client.upload_calls[0]
    assert up["base_instruct"] == "calm narrator"
    # The orchestrator client received a fully-formed ref_audio dict.
    assert up["ref_audio"]["sample_rate"] == 16000
    assert client.design_calls == []
    assert client.ref_audio_fetches == [session["session_id"]]
    assert client.synthesize_calls == []


def test_generate_upload_full_pipeline():
    client = FakeOrchestratorClient()
    ref_path = _make_temp_wav()
    try:
        audio_path, session, _ = generate(
            client,
            source_mode=SOURCE_UPLOAD,
            upload_ref_audio_path=ref_path,
            upload_base_instruct="",
            bridge_language="English",
            bridge_sample_text="Sample.",
            output_mode=OUTPUT_FULL_PIPELINE,
            target_text="Hola mundo",
            target_language_label="Spanish (スペイン語)",
        )
    finally:
        os.unlink(ref_path)

    try:
        assert audio_path is not None
    finally:
        if audio_path:
            os.unlink(audio_path)

    assert session["source"] == "upload"
    assert len(client.upload_calls) == 1
    assert client.upload_calls[0]["base_instruct"] == ""
    assert client.synthesize_calls[0]["language"] == "es"
    assert client.synthesize_calls[0]["text"] == "Hola mundo"


# ---------------------------------------------------------------------------
# Error paths — generate() must return (None, ..., error_md) not raise
# ---------------------------------------------------------------------------


def test_generate_design_empty_instruct_returns_error():
    client = FakeOrchestratorClient()
    audio, session, status = generate(
        client,
        source_mode=SOURCE_DESIGN,
        design_instruct="   ",
        bridge_language="English",
        output_mode=OUTPUT_QWEN_ONLY,
    )
    assert audio is None
    assert session == {}
    assert "Error" in status
    assert client.design_calls == []


def test_generate_upload_without_file_returns_error():
    client = FakeOrchestratorClient()
    audio, session, status = generate(
        client,
        source_mode=SOURCE_UPLOAD,
        upload_ref_audio_path=None,
        bridge_language="English",
        output_mode=OUTPUT_QWEN_ONLY,
    )
    assert audio is None
    assert "Error" in status
    assert client.upload_calls == []


def test_generate_full_pipeline_empty_target_text_returns_error():
    client = FakeOrchestratorClient()
    audio, session, status = generate(
        client,
        source_mode=SOURCE_DESIGN,
        design_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        output_mode=OUTPUT_FULL_PIPELINE,
        target_text="",
        target_language_label="English (英語)",
    )
    assert audio is None
    # The session was created but synthesize was never called.
    assert session["source"] == "design"
    assert client.synthesize_calls == []
    assert "target text" in status.lower()


def test_generate_full_pipeline_other_lang_without_override_returns_error():
    client = FakeOrchestratorClient()
    audio, _, status = generate(
        client,
        source_mode=SOURCE_DESIGN,
        design_instruct="calm",
        bridge_language="English",
        bridge_sample_text="...",
        output_mode=OUTPUT_FULL_PIPELINE,
        target_text="Hi",
        target_language_label=OMNI_OTHER_LABEL,
        target_language_free="   ",
    )
    assert audio is None
    assert client.synthesize_calls == []
    assert "target language is empty" in status.lower()


def test_generate_unknown_source_mode_returns_error():
    client = FakeOrchestratorClient()
    audio, session, status = generate(
        client,
        source_mode="Nonsense",
        bridge_language="English",
        output_mode=OUTPUT_QWEN_ONLY,
    )
    assert audio is None
    assert session == {}
    assert "Unknown source mode" in status
