"""Tests for the prompt compiler (instruct auto-rewrite).

Validates:
    - Emotion labels are rewritten to articulatory descriptions
    - Strength levels produce different outputs
    - Non-emotion text passes through unchanged
    - Compound instructs are handled
    - Empty/edge cases
"""
from __future__ import annotations

import pytest

from services.orchestrator.prompt_compiler import (
    compile_instruct,
    _rewrite_segment,
    _strength_from_float,
)
from shared.schemas import RewriteStrength


# ---------------------------------------------------------------------------
# _strength_from_float
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    (None, RewriteStrength.medium),
    (0.0, RewriteStrength.weak),
    (0.2, RewriteStrength.weak),
    (0.4, RewriteStrength.weak),
    (0.5, RewriteStrength.medium),
    (0.7, RewriteStrength.medium),
    (0.8, RewriteStrength.strong),
    (1.0, RewriteStrength.strong),
])
def test_strength_from_float(value, expected):
    assert _strength_from_float(value) == expected


# ---------------------------------------------------------------------------
# _rewrite_segment — individual emotion rewrites
# ---------------------------------------------------------------------------

def test_rewrite_angry_medium():
    text, matched = _rewrite_segment("angry and forceful", RewriteStrength.medium)
    assert matched
    assert "tense jaw" in text
    assert "clipped consonants" in text
    # Original emotion label should be replaced.
    assert "angry" not in text.lower()


def test_rewrite_angry_weak():
    text, matched = _rewrite_segment("angry voice", RewriteStrength.weak)
    assert matched
    assert "slightly" in text


def test_rewrite_angry_strong():
    text, matched = _rewrite_segment("angry delivery", RewriteStrength.strong)
    assert matched
    assert "very tense jaw" in text


def test_rewrite_shouting():
    text, matched = _rewrite_segment("shouting loudly", RewriteStrength.medium)
    assert matched
    assert "breath support" in text
    assert "shouting" not in text.lower()


def test_rewrite_sarcastic():
    text, matched = _rewrite_segment("sarcastic tone", RewriteStrength.medium)
    assert matched
    assert "phrase endings" in text


def test_rewrite_sad():
    text, matched = _rewrite_segment("sad and mournful", RewriteStrength.medium)
    assert matched
    assert "breathy" in text


def test_rewrite_excited():
    text, matched = _rewrite_segment("excited speaker", RewriteStrength.medium)
    assert matched
    assert "crisp consonants" in text


def test_rewrite_scared():
    text, matched = _rewrite_segment("scared voice", RewriteStrength.medium)
    assert matched
    assert "tighter throat" in text


def test_non_emotion_passthrough():
    text, matched = _rewrite_segment("more husky, slightly lower pitch", RewriteStrength.medium)
    assert not matched
    assert text == "more husky, slightly lower pitch"


def test_compound_emotion():
    """Multiple emotion labels in one segment should all be rewritten."""
    text, matched = _rewrite_segment("angry and scared", RewriteStrength.medium)
    assert matched
    # Both should be rewritten.
    assert "angry" not in text.lower()
    assert "scared" not in text.lower()
    assert "tense jaw" in text  # from angry
    assert "tighter throat" in text  # from scared


# ---------------------------------------------------------------------------
# compile_instruct — full compilation
# ---------------------------------------------------------------------------

def test_compile_empty_instruct():
    state = compile_instruct("", [])
    assert state.compiled_instruct == ""
    assert state.source_mode == "passthrough"
    assert state.based_on_modifier_count == 0


def test_compile_emotion_base_instruct():
    state = compile_instruct("angry narrator", [])
    assert "tense jaw" in state.compiled_instruct
    assert "angry" not in state.compiled_instruct.lower()
    assert state.source_mode == "rule"


def test_compile_with_modifiers():
    state = compile_instruct("calm", ["make it angry", "but keep warmth"])
    assert "tense jaw" in state.compiled_instruct
    assert "calm" in state.compiled_instruct  # non-emotion passes through
    assert "warmth" in state.compiled_instruct  # non-emotion passes through
    assert state.based_on_modifier_count == 2


def test_compile_strength_affects_output():
    weak = compile_instruct("angry", [], style_strength=0.2)
    strong = compile_instruct("angry", [], style_strength=0.9)
    assert weak.inferred_strength == RewriteStrength.weak
    assert strong.inferred_strength == RewriteStrength.strong
    # Weak should have "slightly", strong should have "very".
    assert "slightly" in weak.compiled_instruct
    assert "very" in strong.compiled_instruct


def test_compile_notes_track_rewrites():
    state = compile_instruct("calm", ["angry delivery"])
    assert len(state.notes) == 1
    assert "modifier[0]" in state.notes[0]
    assert "angry" in state.notes[0]


def test_compile_non_emotion_is_passthrough():
    state = compile_instruct("gentle narrator", ["more husky", "slower pace"])
    assert state.source_mode == "passthrough"
    assert "gentle narrator" in state.compiled_instruct
    assert "more husky" in state.compiled_instruct
    assert "slower pace" in state.compiled_instruct


def test_compile_version():
    state = compile_instruct("test", [])
    assert state.compiler_version == "0.1.0"
