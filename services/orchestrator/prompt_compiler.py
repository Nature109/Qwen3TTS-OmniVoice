"""Prompt compiler: rewrites natural-language instructs into articulatory
descriptions that CustomVoice can actually respond to.

CustomVoice's instruct decoder ignores emotion labels ("angry") and
acoustic adjectives ("loud, sharp") but responds well to articulatory
and prosodic descriptions ("tense jaw, clipped consonants"). This
compiler bridges the gap by translating user-facing natural language
into CustomVoice-compatible descriptions.

Design sessions do NOT use this — VoiceDesign handles all instruct
types natively. Only Upload sessions route through the compiler.

Architecture (per Codex review 2026-04-12):
    - base_instruct + modifier_stack are the raw source of truth
    - The compiler produces a derived PromptCompilerState
    - On each refine, the raw history is re-evaluated to produce
      a fresh compiled_instruct
"""
from __future__ import annotations

import hashlib
import re
from typing import Optional

from shared.schemas import PromptCompilerState, RewriteStrength

COMPILER_VERSION = "0.1.0"

# ---------------------------------------------------------------------------
# Rule-based emotion → articulatory description dictionary
# ---------------------------------------------------------------------------
# Key: regex pattern (case-insensitive) matching emotion labels
# Value: dict of RewriteStrength → articulatory description
#
# Design principle (from Codex): describe HOW THE MOUTH MOVES and WHAT
# THE BODY DOES, not how the voice sounds or what emotion is expressed.
# CustomVoice responds to physical/articulatory descriptions.

_EMOTION_RULES: list[tuple[re.Pattern, dict[RewriteStrength, str]]] = [
    (
        re.compile(r"\b(angry|furious|enraged|anger)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly tenser jaw, a bit more clipped consonants",
            RewriteStrength.medium: "tense jaw, clipped consonants, forceful projection, high energy",
            RewriteStrength.strong: "very tense jaw, sharply clipped consonants, strong forceful projection, high physical energy, firm breath support",
        },
    ),
    (
        re.compile(r"\b(shouting|yelling|screaming|shout|yell|scream)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly more breath support, a bit more projected voice",
            RewriteStrength.medium: "strong breath support, high intensity, projected voice, firm consonant attacks",
            RewriteStrength.strong: "very strong breath support, maximum intensity, fully projected voice, sharp consonant attacks, open throat",
        },
    ),
    (
        re.compile(r"\b(aggressive|forceful|fierce)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly firmer articulation, a bit more forward placement",
            RewriteStrength.medium: "firm articulation, forward voice placement, strong consonant attacks, high energy",
            RewriteStrength.strong: "very firm articulation, aggressively forward placement, sharp consonant attacks, maximum physical energy",
        },
    ),
    (
        re.compile(r"\b(sarcastic|ironic|sardonic)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly slower emphasis on key words, subtle phrase-final lengthening",
            RewriteStrength.medium: "slower emphasis, sharper phrase endings, controlled breath, dry tone, deliberate pacing",
            RewriteStrength.strong: "exaggerated emphasis on key words, very sharp phrase endings, controlled nasal resonance, deliberate slow pacing",
        },
    ),
    (
        re.compile(r"\b(sad|sorrowful|melancholy|grief|mournful)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly lower energy, a bit more breathy onset",
            RewriteStrength.medium: "lower energy, breathy onset, slightly slower articulation, softer consonants, gentle phrase tapering",
            RewriteStrength.strong: "very low energy, notably breathy, slow heavy articulation, very soft consonants, long phrase-final fading",
        },
    ),
    (
        re.compile(r"\b(excited|thrilled|enthusiastic|pumped)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly more forward placement, a bit faster pacing",
            RewriteStrength.medium: "forward voice placement, faster articulation rate, crisp consonants, higher breath energy",
            RewriteStrength.strong: "very forward placement, fast articulation, very crisp consonants, high breath energy, wide pitch movement",
        },
    ),
    (
        re.compile(r"\b(scared|afraid|fearful|terrified|anxious)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly tighter throat, a bit more unsteady breath",
            RewriteStrength.medium: "tighter throat, unsteady breath support, slightly faster pace, tense articulation",
            RewriteStrength.strong: "very tight throat, noticeably unsteady breath, fast pace, tense jaw, shortened phrases",
        },
    ),
    (
        re.compile(r"\b(disgusted|repulsed|revolted)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly more nasal resonance, a bit more clipped delivery",
            RewriteStrength.medium: "increased nasal resonance, clipped delivery, tense upper lip, slight frown articulation",
            RewriteStrength.strong: "heavy nasal resonance, very clipped delivery, tense facial muscles, constricted throat, short breathy phrases",
        },
    ),
    (
        re.compile(r"\b(contempt|disdain|scorn|dismissive)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly more measured pacing, subtle raised chin articulation",
            RewriteStrength.medium: "measured deliberate pacing, raised chin articulation, elongated vowels, lower energy projection",
            RewriteStrength.strong: "very deliberate slow pacing, exaggerated raised chin, elongated vowels, minimal effort projection, dry delivery",
        },
    ),
    (
        re.compile(r"\b(loud)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly more breath support, a bit more projection",
            RewriteStrength.medium: "strong breath support, projected voice, open throat",
            RewriteStrength.strong: "very strong breath support, fully projected voice, open throat, high physical energy",
        },
    ),
    (
        re.compile(r"\b(quiet|soft|subdued)\b", re.IGNORECASE),
        {
            RewriteStrength.weak: "slightly less breath pressure, a bit softer consonants",
            RewriteStrength.medium: "reduced breath pressure, softer consonants, gentle onset, relaxed articulation",
            RewriteStrength.strong: "minimal breath pressure, very soft consonants, breathy gentle onset, very relaxed articulation",
        },
    ),
]


def _strength_from_float(value: Optional[float]) -> RewriteStrength:
    """Map a 0.0–1.0 float to a discrete strength level."""
    if value is None:
        return RewriteStrength.medium
    if value <= 0.4:
        return RewriteStrength.weak
    if value <= 0.7:
        return RewriteStrength.medium
    return RewriteStrength.strong


def _raw_history_hash(base_instruct: str, modifier_stack: list[str]) -> str:
    h = hashlib.md5()
    h.update(base_instruct.encode())
    for m in modifier_stack:
        h.update(m.encode())
    return h.hexdigest()[:12]


def _rewrite_segment(text: str, strength: RewriteStrength) -> tuple[str, bool]:
    """Attempt to rewrite a single text segment using the rule dictionary.

    Returns (rewritten_text, was_rewritten).
    """
    result = text
    any_match = False
    for pattern, replacements in _EMOTION_RULES:
        if pattern.search(result):
            # Replace the matched emotion label with the articulatory description.
            replacement = replacements[strength]
            result = pattern.sub(replacement, result)
            any_match = True
    return result, any_match


def compile_instruct(
    base_instruct: str,
    modifier_stack: list[str],
    style_strength: Optional[float] = None,
) -> PromptCompilerState:
    """Compile raw instruct history into a CustomVoice-compatible description.

    Evaluates the full raw history (base + all modifiers) and rewrites
    emotion labels into articulatory descriptions. Segments that don't
    match any rule are passed through unchanged — CustomVoice may or may
    not respond to them, but at least we don't break anything.
    """
    strength = _strength_from_float(style_strength)

    # Compile each segment individually, then join.
    all_segments = [base_instruct] + list(modifier_stack)
    compiled_parts = []
    notes = []
    any_rewrite = False

    for i, segment in enumerate(all_segments):
        segment = segment.strip()
        if not segment:
            continue
        rewritten, was_rewritten = _rewrite_segment(segment, strength)
        compiled_parts.append(rewritten)
        if was_rewritten:
            any_rewrite = True
            label = "base" if i == 0 else f"modifier[{i - 1}]"
            notes.append(f"{label}: '{segment}' -> '{rewritten}'")

    compiled = " ".join(compiled_parts)
    source_mode = "rule" if any_rewrite else "passthrough"

    return PromptCompilerState(
        compiler_version=COMPILER_VERSION,
        compiled_instruct=compiled,
        inferred_strength=strength,
        based_on_modifier_count=len(modifier_stack),
        source_mode=source_mode,
        notes=notes,
    )
