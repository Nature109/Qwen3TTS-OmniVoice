"""Pluggable backend for OmniVoice inference.

Mirrors the Qwen3-TTS side: the FastAPI layer in ``main.py`` depends
only on the ``OmniVoiceBackend`` Protocol, so unit tests can inject an
in-process fake without importing torch or omnivoice. Production code
uses ``RealOmniVoiceBackend``, which wraps ``omnivoice.OmniVoice`` and
defers all ML imports to construction time.
"""
from __future__ import annotations

import logging
from typing import Optional, Protocol, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class OmniVoiceBackend(Protocol):
    """Minimal interface the FastAPI layer needs from OmniVoice."""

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
        """Clone ``ref_audio`` and synthesize ``text`` in ``language``.

        Returns ``(waveform, sample_rate)`` where ``waveform`` is a 1-D
        ``np.ndarray`` at 24 kHz (OmniVoice's native rate).
        """
        ...

    def design(
        self,
        text: str,
        instruct: str,
        language: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        """Attribute-based voice design (OmniVoice's built-in mode).

        Kept for completeness / fallback; the main integration path is
        ``clone`` with a Qwen3-TTS-generated reference.
        """
        ...


class RealOmniVoiceBackend:
    """Production backend wrapping ``omnivoice.OmniVoice``.

    All torch / omnivoice imports are deferred to ``__init__`` so the
    enclosing module stays importable on CPU-only hosts. Construction
    actually loads the model and therefore requires a GPU host with
    ``omnivoice`` installed.

    Args:
        model_path: HF repo id or local path to the OmniVoice checkpoint.
        device: Torch device string passed via ``device_map``.
        dtype_str: ``"float16"`` (default) / ``"bfloat16"`` / ``"float32"``.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype_str: str = "float16",
    ):
        import torch
        from omnivoice import OmniVoice

        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype_str]

        self._torch = torch
        logger.info(
            "Loading OmniVoice model from %s (device=%s, dtype=%s)",
            model_path, device, dtype_str,
        )
        self._model = OmniVoice.from_pretrained(
            model_path,
            device_map=device,
            dtype=dtype,
        )
        # ``sampling_rate`` is populated by from_pretrained in inference
        # mode; fall back to 24 kHz if it's missing for any reason.
        self._sr = int(getattr(self._model, "sampling_rate", 24000) or 24000)
        logger.info("OmniVoice model loaded (sampling_rate=%d)", self._sr)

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
        torch = self._torch
        ref_np, ref_sr = ref_audio

        # OmniVoice expects a (channels, samples) float tensor. Normalize
        # to mono 1-D first to avoid confusion, then add the channel dim.
        arr = np.asarray(ref_np, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[0] < arr.shape[1]:
                arr = arr.mean(axis=0)  # (C, T) → (T,)
            else:
                arr = arr.mean(axis=1)  # (T, C) → (T,)
        ref_tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, T)

        gen_kwargs = {}
        if guidance_scale is not None:
            gen_kwargs["guidance_scale"] = guidance_scale
        if position_temperature is not None:
            gen_kwargs["position_temperature"] = position_temperature
        if class_temperature is not None:
            gen_kwargs["class_temperature"] = class_temperature

        with torch.no_grad():
            audios = self._model.generate(
                text=text,
                language=language,
                ref_audio=(ref_tensor, int(ref_sr)),
                ref_text=ref_text,
                speed=speed,
                duration=duration_sec,
                **gen_kwargs,
            )
        return self._first_audio(audios)

    def design(
        self,
        text: str,
        instruct: str,
        language: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> Tuple[np.ndarray, int]:
        torch = self._torch
        with torch.no_grad():
            audios = self._model.generate(
                text=text,
                language=language,
                instruct=instruct,
                speed=speed,
            )
        return self._first_audio(audios)

    def _first_audio(self, audios) -> Tuple[np.ndarray, int]:
        """Extract the first waveform from OmniVoice's list output.

        ``model.generate`` returns ``list[torch.Tensor]`` where each
        element has shape ``(1, T)`` at 24 kHz. We expose the scalar
        1-D numpy version so callers don't need torch knowledge.
        """
        out = audios[0]
        if out.dim() == 2 and out.shape[0] == 1:
            out = out[0]
        return out.detach().cpu().numpy().astype(np.float32), self._sr
