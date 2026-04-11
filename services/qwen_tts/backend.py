"""Pluggable backend for Qwen3-TTS inference.

The FastAPI layer in ``main.py`` talks to this Protocol so unit tests
can inject an in-process fake without importing torch or qwen_tts.
Production code uses ``RealQwen3TTSBackend``, which wraps
``qwen_tts.Qwen3TTSModel`` and defers all ML imports until construction.
"""
from __future__ import annotations

import logging
from typing import Optional, Protocol, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class Qwen3TTSBackend(Protocol):
    """Minimal interface the FastAPI layer needs from Qwen3-TTS."""

    def generate_voice_design(
        self,
        text: str,
        language: str,
        instruct: str,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """Synthesize speech from a free-form voice description.

        Returns:
            Tuple of ``(waveform, sample_rate)`` where ``waveform`` is a
            1-D ``np.ndarray`` of float samples.
        """
        ...


class RealQwen3TTSBackend:
    """Production backend wrapping ``qwen_tts.Qwen3TTSModel``.

    All torch / qwen_tts imports are deferred to ``__init__`` so the
    enclosing module is importable on a CPU-only host (skeleton mode).
    Construction actually loads the model, so it must run on a host
    with ``qwen-tts`` installed and a visible GPU.

    Args:
        model_path: HF repo id or local path to the VoiceDesign model.
        device: Torch device string passed via ``device_map``.
        dtype_str: ``"bfloat16"`` (default) or ``"float16"``.
        attn_implementation: Passed through to ``from_pretrained``.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype_str: str = "bfloat16",
        attn_implementation: str = "flash_attention_2",
    ):
        # Deferred imports: keep the module importable without torch.
        import torch
        from qwen_tts import Qwen3TTSModel

        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype_str]

        self._torch = torch
        logger.info(
            "Loading Qwen3-TTS VoiceDesign model from %s (device=%s, dtype=%s)",
            model_path, device, dtype_str,
        )
        self._model = Qwen3TTSModel.from_pretrained(
            model_path,
            device_map=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
        )
        logger.info("Qwen3-TTS model loaded")

    def generate_voice_design(
        self,
        text: str,
        language: str,
        instruct: str,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        torch = self._torch

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        with torch.no_grad():
            wavs, sr = self._model.generate_voice_design(
                text=text,
                language=language,
                instruct=instruct,
            )
        # Qwen3TTSModel.generate_voice_design returns (List[np.ndarray], int).
        # We only use the first (non-batched) entry here; batching can be
        # added later if the orchestrator wants it.
        return wavs[0], sr
