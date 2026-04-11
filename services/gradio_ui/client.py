"""Pure-Python helpers used by the Gradio UI.

Kept in a separate module so they can be unit-tested without installing
``gradio`` — the helpers only depend on ``httpx``, ``soundfile``, and
``numpy``. The Gradio ``app.py`` imports everything from here and only
adds the UI glue on top.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import tempfile
from typing import Any, Optional, Tuple

import httpx
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Language tables
# ---------------------------------------------------------------------------


# The 10 languages Qwen3-TTS (all three variants) supports. Used both
# for the "Bridge language" dropdown and — when output mode is
# "Qwen only" — as the final target language.
QWEN_BRIDGE_LANGUAGES = [
    "English", "Chinese", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
]

# A curated subset of OmniVoice's 646 supported languages. Listing
# every language in a dropdown is unreadable, so we expose the most
# common ones plus an "Other (free input)" option so power users can
# type any ISO code / OmniVoice language name directly.
#
# Each label keeps its English name (which the orchestrator passes
# through to OmniVoice via the ISO code on the right) and appends a
# Japanese gloss so bilingual users can scan the dropdown quickly.
OMNI_COMMON_LANGUAGES: list[tuple[str, str]] = [
    ("English (英語)", "en"),
    ("Japanese (日本語)", "ja"),
    ("Mandarin Chinese (中国語)", "zh"),
    ("Korean (韓国語)", "ko"),
    ("Spanish (スペイン語)", "es"),
    ("French (フランス語)", "fr"),
    ("German (ドイツ語)", "de"),
    ("Italian (イタリア語)", "it"),
    ("Portuguese (ポルトガル語)", "pt"),
    ("Russian (ロシア語)", "ru"),
    ("Arabic (アラビア語)", "ar"),
    ("Hindi (ヒンディー語)", "hi"),
    ("Bengali (ベンガル語)", "bn"),
    ("Vietnamese (ベトナム語)", "vi"),
    ("Thai (タイ語)", "th"),
    ("Indonesian (インドネシア語)", "id"),
    ("Malay (マレー語)", "ms"),
    ("Turkish (トルコ語)", "tr"),
    ("Dutch (オランダ語)", "nl"),
    ("Polish (ポーランド語)", "pl"),
    ("Ukrainian (ウクライナ語)", "uk"),
    ("Swedish (スウェーデン語)", "sv"),
    ("Czech (チェコ語)", "cs"),
    ("Finnish (フィンランド語)", "fi"),
    ("Greek (ギリシャ語)", "el"),
    ("Hebrew (ヘブライ語)", "he"),
    ("Persian (ペルシア語)", "fa"),
    ("Urdu (ウルドゥー語)", "ur"),
    ("Tamil (タミル語)", "ta"),
    ("Swahili (スワヒリ語)", "sw"),
    ("Zulu (ズールー語)", "zu"),
    ("Yoruba (ヨルバ語)", "yo"),
    ("Hausa (ハウサ語)", "ha"),
    ("Amharic (アムハラ語)", "am"),
    ("Other / その他 (free input)", ""),
]

OMNI_LABEL_TO_CODE = {label: code for label, code in OMNI_COMMON_LANGUAGES}

# Sentinel label for the free-input override in the Target language
# dropdown. Kept as a module constant so tests + app.py don't hard-code
# the string and drift if the label is ever reworded.
OMNI_OTHER_LABEL = "Other / その他 (free input)"

# Radio button value constants (exported for the tests + app.py so the
# two stay in sync without fragile string duplication).
SOURCE_DESIGN = "Design (zero-shot)"
SOURCE_UPLOAD = "Upload (reference audio)"
OUTPUT_QWEN_ONLY = "Qwen only (reference audio)"
OUTPUT_FULL_PIPELINE = "Full pipeline (Qwen → OmniVoice)"


# ---------------------------------------------------------------------------
# WAV <-> AudioPayload helpers
# ---------------------------------------------------------------------------


def audio_payload_from_file(path: str) -> dict:
    """Read a WAV file from disk and build an ``AudioPayload`` dict.

    Gradio's ``gr.Audio(type="filepath")`` hands us a path to a
    temporary file on disk. We downmix stereo → mono here because the
    Qwen3-TTS speaker encoder only accepts mono. Sample-rate conversion
    is left to the qwen_tts service, which already has a resampler.
    """
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim == 2:
        # Downmix (T, C) or (C, T) to mono.
        if data.shape[0] < data.shape[1]:
            data = data.mean(axis=0)
        else:
            data = data.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return {
        "wav_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "sample_rate": int(sr),
        "duration_sec": float(len(data)) / float(sr) if sr else None,
    }


def audio_payload_to_file(payload: dict, out_dir: Optional[str] = None) -> str:
    """Materialise an ``AudioPayload`` dict onto disk and return the path.

    Gradio's ``gr.Audio`` output accepts numpy ``(sr, data)`` tuples
    OR filepaths; we use filepaths here so the player works uniformly
    across browsers and the download button is correct.
    """
    raw = base64.b64decode(payload["wav_base64"])
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    fd, out_path = tempfile.mkstemp(
        suffix=".wav", prefix="voicedesign_", dir=out_dir
    )
    os.close(fd)
    sf.write(out_path, data, sr, format="WAV")
    return out_path


# ---------------------------------------------------------------------------
# Orchestrator client
# ---------------------------------------------------------------------------


class OrchestratorClient:
    """Thin httpx wrapper around the orchestrator REST API.

    Exposes only the endpoints the Gradio UI needs. Synchronous so the
    Gradio event handler stays simple; Gradio already runs handlers on
    a worker thread.
    """

    def __init__(self, base_url: str, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=self.timeout)

    def create_design_session(
        self,
        *,
        instruct: str,
        bridge_language: str,
        bridge_sample_text: str,
        seed: Optional[int] = None,
    ) -> dict:
        body: dict[str, Any] = {
            "instruct": instruct,
            "bridge_language": bridge_language,
            "bridge_sample_text": bridge_sample_text,
        }
        if seed is not None:
            body["seed"] = int(seed)
        with self._client() as c:
            resp = c.post(f"{self.base_url}/voice/sessions", json=body)
            resp.raise_for_status()
            return resp.json()

    def create_upload_session(
        self,
        *,
        ref_audio: dict,
        base_instruct: str,
        bridge_language: str,
        bridge_sample_text: str,
    ) -> dict:
        body: dict[str, Any] = {
            "ref_audio": ref_audio,
            "base_instruct": base_instruct,
            "bridge_language": bridge_language,
            "bridge_sample_text": bridge_sample_text,
        }
        with self._client() as c:
            resp = c.post(f"{self.base_url}/voice/sessions/upload", json=body)
            resp.raise_for_status()
            return resp.json()

    def get_session_ref_audio(self, session_id: str) -> dict:
        with self._client() as c:
            resp = c.get(
                f"{self.base_url}/voice/sessions/{session_id}/ref_audio"
            )
            resp.raise_for_status()
            return resp.json()

    def synthesize(
        self,
        session_id: str,
        *,
        text: str,
        language: str,
    ) -> dict:
        body: dict[str, Any] = {"text": text, "language": language}
        with self._client() as c:
            resp = c.post(
                f"{self.base_url}/voice/sessions/{session_id}/synthesize",
                json=body,
            )
            resp.raise_for_status()
            return resp.json()


# ---------------------------------------------------------------------------
# Generate handler — framework-independent
# ---------------------------------------------------------------------------


def effective_instruct_preview(session: dict) -> str:
    parts = [session.get("base_instruct", "")]
    parts.extend(session.get("modifier_stack", []) or [])
    joined = " ".join(p.strip() for p in parts if p and p.strip())
    return joined or "(none)"


def extract_detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except Exception:
        return resp.text
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])
    return str(body)


def generate(
    client: OrchestratorClient,
    *,
    source_mode: str,
    design_instruct: str = "",
    design_seed: Optional[int] = None,
    upload_ref_audio_path: Optional[str] = None,
    upload_base_instruct: str = "",
    bridge_language: str = "English",
    bridge_sample_text: str = "",
    output_mode: str = OUTPUT_FULL_PIPELINE,
    target_text: str = "",
    target_language_label: str = "English",
    target_language_free: str = "",
) -> Tuple[Optional[str], dict, str]:
    """Drive the orchestrator end-to-end based on the form state.

    Returns ``(audio_path, session_json, status_markdown)`` so the
    caller can feed each element into the corresponding Gradio output
    component. ``audio_path`` is ``None`` on error.
    """
    try:
        # ------- Step 1: create the session via the chosen source ----
        if source_mode == SOURCE_DESIGN:
            if not design_instruct.strip():
                return (
                    None,
                    {},
                    "**Error:** Design instruct is empty. Please describe"
                    " the voice you want.",
                )
            session_resp = client.create_design_session(
                instruct=design_instruct.strip(),
                bridge_language=bridge_language,
                bridge_sample_text=bridge_sample_text,
                seed=int(design_seed) if design_seed not in (None, "") else None,
            )

        elif source_mode == SOURCE_UPLOAD:
            if not upload_ref_audio_path:
                return (
                    None,
                    {},
                    "**Error:** Please upload a reference audio file"
                    " before generating.",
                )
            ref_payload = audio_payload_from_file(upload_ref_audio_path)
            session_resp = client.create_upload_session(
                ref_audio=ref_payload,
                base_instruct=upload_base_instruct.strip(),
                bridge_language=bridge_language,
                bridge_sample_text=bridge_sample_text,
            )

        else:
            return (
                None,
                {},
                f"**Error:** Unknown source mode: {source_mode!r}",
            )

        session = session_resp["session"]
        session_id = session["session_id"]

        # ------- Step 2: fetch the audio the user actually wants -----
        if output_mode == OUTPUT_QWEN_ONLY:
            audio_resp = client.get_session_ref_audio(session_id)
            stage = "Qwen3-TTS reference audio"
            final_language = bridge_language
        elif output_mode == OUTPUT_FULL_PIPELINE:
            if not target_text.strip():
                return (
                    None,
                    session,
                    "**Error:** Full pipeline mode needs a target text"
                    " to synthesize.",
                )
            if target_language_label == OMNI_OTHER_LABEL:
                target_lang = target_language_free.strip()
            else:
                target_lang = OMNI_LABEL_TO_CODE.get(target_language_label, "en")
            if not target_lang:
                return (
                    None,
                    session,
                    "**Error:** Target language is empty. Pick one from"
                    " the dropdown or type an ISO code in the override"
                    " field.",
                )
            audio_resp = client.synthesize(
                session_id,
                text=target_text.strip(),
                language=target_lang,
            )
            stage = f"OmniVoice multilingual output ({target_lang})"
            final_language = target_lang
        else:
            return (
                None,
                session,
                f"**Error:** Unknown output mode: {output_mode!r}",
            )

        audio_path = audio_payload_to_file(audio_resp["audio"])
        status = (
            f"### Success\n\n"
            f"- **Stage:** {stage}\n"
            f"- **Session:** `{session_id}`\n"
            f"- **Source:** `{session['source']}`\n"
            f"- **Bridge language:** `{session['bridge_language']}`\n"
            f"- **Final language:** `{final_language}`\n"
            f"- **Effective instruct:** "
            f"`{effective_instruct_preview(session)}`"
        )
        return audio_path, session, status

    except httpx.HTTPStatusError as exc:
        detail = extract_detail(exc.response)
        return (
            None,
            {},
            f"### HTTP {exc.response.status_code}\n```\n{detail}\n```",
        )
    except httpx.HTTPError as exc:
        return (
            None,
            {},
            f"### Network error\n```\n{exc}\n```\n\n"
            f"Is the orchestrator running at `{client.base_url}`?",
        )
    except Exception as exc:  # noqa: BLE001 — surface any crash to the UI
        logger.exception("generate() failed")
        return None, {}, f"### Unexpected error\n```\n{exc}\n```"
