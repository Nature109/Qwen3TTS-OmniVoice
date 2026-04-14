"""Shared Pydantic schemas used across services.

All three services (qwen_tts, omnivoice, orchestrator) import from this
module so the on-the-wire contracts stay consistent.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------


class AudioPayload(BaseModel):
    """Base64-encoded WAV audio with explicit sample rate."""

    wav_base64: str = Field(..., description="Base64-encoded WAV bytes")
    sample_rate: int = Field(24000, description="Sample rate in Hz")
    duration_sec: Optional[float] = None


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None


# ---------------------------------------------------------------------------
# Qwen3-TTS service contracts
# ---------------------------------------------------------------------------


# Qwen3-TTS only supports these 10 languages; passing anything else raises
# ValueError inside the model. The orchestrator must not let other languages
# through to this service.
QWEN_SUPPORTED_LANGUAGES = frozenset({
    "Chinese", "English", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
})


class QwenDesignRequest(BaseModel):
    """Free-form natural-language voice design request."""

    text: str = Field(..., description="Target text to synthesize")
    instruct: str = Field(
        ...,
        description="Free-form natural-language voice description "
                    "(e.g. 'Male, 17 years old, tenor range, gaining confidence')",
    )
    language: str = Field(
        ...,
        description="One of the 10 Qwen3-TTS supported languages",
    )
    seed: Optional[int] = Field(
        None, description="Optional generation seed for reproducibility"
    )


class QwenDesignResponse(BaseModel):
    audio: AudioPayload


# --- Qwen3-TTS clone_refine path (Upload sessions, Option E) ------------


class QwenExtractEmbeddingRequest(BaseModel):
    """Ask the Qwen3-TTS service to extract a speaker embedding from ref audio.

    Used when an Upload session is created: the orchestrator uploads the
    user's reference audio, and the service returns an ECAPA-TDNN speaker
    embedding extracted by the Base model's encoder. The embedding is
    then stored on the session and reused on every refine.
    """

    ref_audio: AudioPayload


class QwenExtractEmbeddingResponse(BaseModel):
    """Opaque speaker embedding the orchestrator can pass back into
    :class:`QwenCloneRefineRequest`. Encoded as raw float32 little-endian
    bytes in base64 so the tensor doesn't need to be reshaped on the wire.
    """

    speaker_embedding_b64: str = Field(
        ...,
        description="Base64-encoded raw float32 bytes of the 1-D speaker "
                    "embedding tensor extracted by the Qwen3-TTS Base model.",
    )
    dim: int = Field(..., description="Length of the embedding in floats")


class QwenDesignEmbeddingRequest(BaseModel):
    """Generate styled speech via VoiceDesign and extract its speaker embedding.

    Used by the orchestrator to obtain a "styled embedding" that can be
    blended with a user's real embedding for stronger style control in
    Upload sessions. Combines /design + /extract_speaker_embedding in a
    single round-trip.
    """

    text: str = Field(..., description="Sample text for VoiceDesign to speak")
    instruct: str = Field(..., description="Free-form style instruct")
    language: str = Field(..., description="One of the 10 Qwen3-TTS languages")


class QwenDesignEmbeddingResponse(BaseModel):
    speaker_embedding_b64: str
    dim: int


class QwenCloneRefineRequest(BaseModel):
    """Synthesize speech from a stored speaker embedding + free-form instruct.

    This is the core of Option E: the Qwen3-TTS service temporarily
    registers the embedding as a custom speaker in the CustomVoice
    model's ``codec_embedding`` table, calls ``generate_custom_voice``
    with a free-form ``instruct``, and releases the slot.
    """

    text: str = Field(..., description="Bridge sample text to synthesize")
    language: str = Field(
        ...,
        description="One of the 10 Qwen3-TTS supported languages",
    )
    instruct: Optional[str] = Field(
        None,
        description="Free-form natural-language style instruct. None or "
                    "empty string produces an unstyled clone.",
    )
    speaker_embedding_b64: str = Field(
        ...,
        description="Opaque embedding previously obtained from "
                    "/extract_speaker_embedding.",
    )
    seed: Optional[int] = Field(
        None,
        description="RNG seed for reproducible generation. When set, "
                    "torch.manual_seed(seed) is called before inference. "
                    "Same seed + same inputs → same output.",
    )
    do_sample: Optional[bool] = Field(
        None,
        description="Whether to use sampling. None uses upstream default (True).",
    )
    temperature: Optional[float] = Field(
        None,
        description="Sampling temperature. None uses upstream default (0.9). "
                    "Lower values reduce entropy and may stabilize instruct following.",
    )
    top_k: Optional[int] = Field(
        None,
        description="Top-k sampling. None uses upstream default (50).",
    )
    top_p: Optional[float] = Field(
        None,
        description="Top-p (nucleus) sampling. None uses upstream default (1.0).",
    )


class QwenCloneRefineResponse(BaseModel):
    audio: AudioPayload


# ---------------------------------------------------------------------------
# OmniVoice service contracts
# ---------------------------------------------------------------------------


class OmniCloneRequest(BaseModel):
    """Clone a voice from a reference audio and synthesize in any language."""

    text: str
    language: Optional[str] = Field(
        None,
        description="Language name or ISO id. None => language-agnostic mode. "
                    "Any of OmniVoice's 646 languages.",
    )
    ref_audio: AudioPayload
    ref_text: Optional[str] = Field(
        None,
        description="Transcript of the reference audio. "
                    "If None, Whisper is used to auto-transcribe.",
    )
    speed: Optional[float] = None
    duration_sec: Optional[float] = None
    guidance_scale: Optional[float] = Field(
        None,
        description="Classifier-free guidance scale for OmniVoice clone. "
                    "Higher values increase fidelity to the reference voice. "
                    "Default (None) uses the model default of 2.0.",
    )
    position_temperature: Optional[float] = Field(
        None,
        description="Temperature for mask position selection in OmniVoice. "
                    "0 = deterministic (greedy), default 5.0. "
                    "Primary source of OmniVoice output non-determinism.",
    )
    class_temperature: Optional[float] = Field(
        None,
        description="Temperature for token class sampling in OmniVoice. "
                    "0 = deterministic (greedy), default 0.0 (already greedy).",
    )


class OmniDesignRequest(BaseModel):
    """OmniVoice's built-in (limited) voice design mode.

    Kept for completeness; the main integration path uses OmniCloneRequest
    with a reference audio generated by Qwen3-TTS.
    """

    text: str
    language: Optional[str] = None
    instruct: str = Field(
        ...,
        description="Attribute-based instruct string, e.g. "
                    "'female, young adult, high pitch, british accent'",
    )
    speed: Optional[float] = None


class OmniResponse(BaseModel):
    audio: AudioPayload


# ---------------------------------------------------------------------------
# Orchestrator / session contracts
# ---------------------------------------------------------------------------


class VoiceSessionCreateRequest(BaseModel):
    """Create a new Design-source voice session bridged across both models.

    The initial reference audio is generated from scratch by Qwen3-TTS
    ``VoiceDesign`` using ``instruct``. For Upload-source sessions that
    start from a user-provided reference audio, see
    :class:`VoiceSessionUploadRequest`.
    """

    instruct: str = Field(
        ...,
        description="Initial free-form voice description, passed to Qwen3-TTS",
    )
    bridge_language: str = Field(
        "English",
        description="Language used when Qwen3-TTS generates the reference "
                    "audio. Must be one of QWEN_SUPPORTED_LANGUAGES.",
    )
    bridge_sample_text: str = Field(
        "Hello, this is a sample of my voice for reference purposes.",
        description="Text used to generate the reference audio",
    )
    seed: Optional[int] = None


class VoiceSessionUploadRequest(BaseModel):
    """Create an Upload-source voice session from a user-provided ref audio.

    The orchestrator extracts a speaker embedding from ``ref_audio``,
    stores it on the session, and uses Qwen3-TTS CustomVoice with
    runtime-injected speaker embedding + free-form ``base_instruct`` to
    produce the initial cached reference audio. Subsequent refines
    reuse the same speaker embedding with an updated instruct.
    """

    ref_audio: AudioPayload = Field(
        ...,
        description="User-provided reference audio. Will be resampled to "
                    "24 kHz mono before feeding the Qwen3-TTS speaker encoder.",
    )
    base_instruct: str = Field(
        "",
        description="Optional initial free-form style instruct. Empty "
                    "string produces an unstyled clone as the baseline.",
    )
    bridge_language: str = Field(
        "English",
        description="Language used for the Qwen3-TTS clone_refine call. "
                    "Must be one of QWEN_SUPPORTED_LANGUAGES.",
    )
    bridge_sample_text: str = Field(
        "Hello, this is a sample of my voice for reference purposes.",
        description="Text synthesized by Qwen3-TTS CustomVoice to produce "
                    "the cached reference audio OmniVoice will clone from.",
    )
    seed: Optional[int] = Field(
        None,
        description="RNG seed for reproducible generation. If None, "
                    "a random seed is auto-generated and stored on the session.",
    )


class VoiceSessionRefineRequest(BaseModel):
    """Apply an additive modifier prompt to an existing session."""

    modifier: str = Field(
        ...,
        description="Natural-language modifier, e.g. 'make it more energetic'",
    )
    style_strength: Optional[float] = Field(
        None,
        description="How strongly to apply the style modifier for Upload sessions. "
                    "Maps to rewrite intensity: 0.0-0.4 = weak (subtle articulatory "
                    "hints), 0.4-0.7 = medium (clear articulatory description), "
                    "0.7-1.0 = strong (emphatic articulatory + prosodic description). "
                    "Default (None) uses 'medium'. "
                    "Only applies to Upload-source sessions; ignored for Design sessions.",
    )


class VoiceSessionSynthesizeRequest(BaseModel):
    """Synthesize text in a target language using the session's voice."""

    text: str
    language: str = Field(
        ...,
        description="Target language for synthesis. Any of OmniVoice's "
                    "646 languages.",
    )
    speed: Optional[float] = None
    duration_sec: Optional[float] = None
    guidance_scale: Optional[float] = Field(
        None,
        description="Clone fidelity: classifier-free guidance scale for "
                    "OmniVoice. Higher = more faithful to the reference voice. "
                    "Default (None) uses the model default of 2.0.",
    )


VoiceSessionSource = Literal["design", "upload"]


class RewriteStrength(str, Enum):
    """How aggressively the prompt compiler rewrites emotion labels."""

    weak = "weak"
    medium = "medium"
    strong = "strong"


class PromptCompilerState(BaseModel):
    """Derived cache: the compiled instruct for Upload sessions.

    This is NOT the source of truth — ``base_instruct`` and
    ``modifier_stack`` (raw) are. The compiler regenerates this from
    the raw history whenever a refine is applied. Persisted for
    efficiency so unchanged sessions don't need recompilation.
    """

    compiler_version: str = Field(
        ..., description="Semver of the compiler that produced this"
    )
    compiled_instruct: str = Field(
        ..., description="The rewritten articulatory-description instruct"
    )
    inferred_strength: RewriteStrength = RewriteStrength.medium
    based_on_modifier_count: int = Field(
        ..., description="len(modifier_stack) when this was compiled"
    )
    source_mode: Literal["rule", "llm", "passthrough"] = "rule"
    notes: list[str] = Field(default_factory=list)


class VoiceSession(BaseModel):
    """Persistent session state maintained by the orchestrator.

    Two sources are supported:

    - ``source="design"`` (default): the reference audio is regenerated
      from scratch by Qwen3-TTS VoiceDesign on every refine.
    - ``source="upload"``: the session owns a stored speaker embedding
      extracted once from the user's uploaded reference audio; refines
      re-run Qwen3-TTS CustomVoice with that embedding + accumulated
      instruct.
    """

    session_id: str
    base_instruct: str
    modifier_stack: list[str] = Field(default_factory=list)
    bridge_language: str
    bridge_sample_text: str
    seed: Optional[int] = None
    ref_audio_id: str = Field(
        ...,
        description="Opaque id for the currently stored reference audio",
    )
    source: VoiceSessionSource = Field(
        "design",
        description="Where the speaker identity came from. 'design' uses "
                    "Qwen3-TTS VoiceDesign on every refine; 'upload' uses "
                    "Qwen3-TTS CustomVoice with the stored speaker embedding.",
    )
    speaker_embedding_b64: Optional[str] = Field(
        None,
        description="Populated only when source='upload'. Opaque embedding "
                    "forwarded to Qwen3-TTS /clone_refine on every refine.",
    )
    baseline_ref_audio_id: Optional[str] = Field(
        None,
        description="Immutable anchor: the instruct=None neutral clone "
                    "created at Upload session init. Used as the identity "
                    "gate reference. Never overwritten by refines.",
    )
    prompt_compiler_state: Optional[PromptCompilerState] = Field(
        None,
        description="Derived cache: compiled instruct for Upload sessions. "
                    "Regenerated from raw history on every refine. None for "
                    "Design sessions (which use raw instruct directly).",
    )
    created_at: str
    updated_at: str

    @property
    def effective_instruct(self) -> str:
        """Concatenate base instruct with all accumulated modifiers."""
        parts = [self.base_instruct] + list(self.modifier_stack)
        return " ".join(p.strip() for p in parts if p and p.strip())


class CandidateInfo(BaseModel):
    """Metadata for a single candidate in a Best-of-N refine."""

    seed: int
    source_cos: Optional[float] = None
    baseline_cos: Optional[float] = None
    duration_sec: Optional[float] = None
    accepted: bool = False
    rejected: bool = False
    rejection_reason: Optional[str] = None


class VoiceSessionResponse(BaseModel):
    session: VoiceSession
    candidates: Optional[list[CandidateInfo]] = Field(
        None,
        description="Present only on Upload refine responses. Shows the "
                    "N candidates that were generated and their scores.",
    )


class SynthesizeResponse(BaseModel):
    session_id: str
    language: str
    audio: AudioPayload
