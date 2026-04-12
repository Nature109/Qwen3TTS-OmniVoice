"""Pluggable backend for Qwen3-TTS inference.

The FastAPI layer in ``main.py`` talks to this Protocol so unit tests
can inject an in-process fake without importing torch or qwen_tts.
Production code uses ``RealQwen3TTSBackend``, which wraps
``qwen_tts.Qwen3TTSModel`` and defers all ML imports until construction.

Two logical capabilities are exposed:

- **Voice design** (always available): free-form natural-language
  instruct → synthesized speech. Uses the Qwen3-TTS ``VoiceDesign``
  model. This is the Phase 2 path.

- **Clone-refine** (opt-in, Option E): extract a speaker embedding
  from a user-uploaded reference audio and apply free-form instruct
  to it via the CustomVoice model's speaker slot. Requires loading
  two additional model checkpoints (``Base`` for the speaker encoder
  and ``CustomVoice`` for synthesis). Enabled by the service's
  ``QWEN_TTS_CLONE_REFINE_ENABLED`` env var. See
  ``docs/ARCHITECTURE.md`` for the slot-injection mechanism.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any, Deque, Optional, Protocol, Tuple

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

    def extract_speaker_embedding(
        self, wav: np.ndarray, sr: int
    ) -> np.ndarray:
        """Extract a Qwen3-TTS ECAPA-TDNN speaker embedding from ``wav``.

        ``wav`` must be a 1-D ``np.ndarray`` of float samples at 24 kHz.
        Returns a 1-D ``np.ndarray[float32]`` whose length matches the
        talker model's hidden size — the exact tensor that can be
        written into ``codec_embedding.weight[slot]``.
        """
        ...

    def clone_refine(
        self,
        text: str,
        language: str,
        instruct: Optional[str],
        speaker_embedding: np.ndarray,
        seed: Optional[int] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int]:
        """Synthesize speech from a speaker embedding + free-form instruct.

        The embedding is temporarily registered into the CustomVoice
        model's speaker slot table; the call then runs
        ``generate_custom_voice`` with that slot + ``instruct``.
        Concurrent calls are serialized by a lock inside the backend.

        Optional kwargs forwarded to generate_custom_voice:
        ``do_sample``, ``temperature``, ``top_k``, ``top_p``.
        """
        ...


# ---------------------------------------------------------------------------
# Slot pool for runtime speaker-embedding injection
# ---------------------------------------------------------------------------


class _SlotPool:
    """Fixed-size deque of available speaker-slot ids with a lock.

    Slots are allocated from the front and returned to the back, so the
    pool rotates and any stale weight content is always overwritten on
    the next allocation. The lock serializes the write + generate step
    of ``clone_refine`` — throughput is GPU-bound anyway.
    """

    def __init__(self, start: int, size: int):
        if size <= 0:
            raise ValueError("slot pool size must be positive")
        self._free: Deque[int] = deque(range(start, start + size))
        self._lock = threading.Lock()

    def allocate(self) -> int:
        with self._lock:
            if not self._free:
                raise RuntimeError(
                    "_SlotPool exhausted: all speaker slots in use. "
                    "Raise QWEN_TTS_CLONE_REFINE_SLOT_POOL_SIZE."
                )
            return self._free.popleft()

    def release(self, slot: int) -> None:
        with self._lock:
            self._free.append(slot)


# ---------------------------------------------------------------------------
# RealQwen3TTSBackend — wraps qwen_tts.Qwen3TTSModel
# ---------------------------------------------------------------------------


class RealQwen3TTSBackend:
    """Production backend wrapping ``qwen_tts.Qwen3TTSModel``.

    All torch / qwen_tts imports are deferred to ``__init__`` so the
    enclosing module is importable on a CPU-only host (skeleton mode).
    Construction actually loads one or more model variants, so it must
    run on a host with ``qwen-tts`` installed and a visible GPU.

    Always loads the VoiceDesign model for the existing Phase 2 path.
    When ``clone_refine_enabled`` is True, also loads the Base model
    (for its speaker encoder) and the CustomVoice model (for
    instruct-conditioned synthesis from a runtime-injected speaker
    embedding). The extra two checkpoints add roughly 8 GB of VRAM.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype_str: str = "bfloat16",
        attn_implementation: str = "flash_attention_2",
        *,
        clone_refine_enabled: bool = False,
        base_model_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        custom_voice_model_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        slot_pool_start: int = 3000,
        slot_pool_size: int = 100,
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
        self._dtype_str = dtype_str
        self._attn_impl = attn_implementation
        self._device = device

        logger.info(
            "Loading Qwen3-TTS VoiceDesign model from %s (device=%s, dtype=%s)",
            model_path, device, dtype_str,
        )
        self._design_model = Qwen3TTSModel.from_pretrained(
            model_path,
            device_map=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
        )
        logger.info("Qwen3-TTS VoiceDesign model loaded")

        # Optional clone_refine (Option E) path.
        self._base_model = None
        self._cvoice_model = None
        self._slot_pool: Optional[_SlotPool] = None
        self._cvoice_lock = threading.Lock()

        if clone_refine_enabled:
            logger.info(
                "Loading Qwen3-TTS Base model from %s for speaker encoding",
                base_model_path,
            )
            self._base_model = Qwen3TTSModel.from_pretrained(
                base_model_path,
                device_map=device,
                dtype=dtype,
                attn_implementation=attn_implementation,
            )
            logger.info(
                "Loading Qwen3-TTS CustomVoice model from %s",
                custom_voice_model_path,
            )
            self._cvoice_model = Qwen3TTSModel.from_pretrained(
                custom_voice_model_path,
                device_map=device,
                dtype=dtype,
                attn_implementation=attn_implementation,
            )
            self._slot_pool = _SlotPool(
                start=slot_pool_start, size=slot_pool_size
            )
            logger.info(
                "clone_refine path enabled (slot pool %d..%d)",
                slot_pool_start, slot_pool_start + slot_pool_size - 1,
            )

    # ------------------------------------------------------------------
    # Capability flags (read by main.py /healthz)
    # ------------------------------------------------------------------

    @property
    def clone_refine_enabled(self) -> bool:
        return self._cvoice_model is not None

    # ------------------------------------------------------------------
    # Voice design (Phase 2, unchanged)
    # ------------------------------------------------------------------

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
            wavs, sr = self._design_model.generate_voice_design(
                text=text,
                language=language,
                instruct=instruct,
            )
        return wavs[0], sr

    # ------------------------------------------------------------------
    # Design + extract embedding (for style blending)
    # ------------------------------------------------------------------

    def design_and_extract_embedding(
        self,
        text: str,
        language: str,
        instruct: str,
    ) -> np.ndarray:
        """Generate styled speech via VoiceDesign and extract its embedding.

        Combines generate_voice_design + extract_speaker_embedding in one
        call. Used by the orchestrator to obtain a "styled embedding" for
        blending with a user's real embedding.
        """
        if self._base_model is None:
            raise RuntimeError(
                "design_and_extract_embedding requires the Base model. "
                "Set QWEN_TTS_CLONE_REFINE_ENABLED=1."
            )
        wav, sr = self.generate_voice_design(text, language, instruct)
        return self.extract_speaker_embedding(wav, sr)

    # ------------------------------------------------------------------
    # Speaker embedding extraction (Option E)
    # ------------------------------------------------------------------

    def extract_speaker_embedding(
        self, wav: np.ndarray, sr: int
    ) -> np.ndarray:
        if self._base_model is None:
            raise RuntimeError(
                "clone_refine path not enabled. Set "
                "QWEN_TTS_CLONE_REFINE_ENABLED=1 to load the Base model."
            )
        # Upstream assertion: extract_speaker_embedding requires 24 kHz.
        # Guard explicitly so the caller gets a clean error message.
        if sr != 24000:
            raise ValueError(
                f"extract_speaker_embedding requires 24 kHz audio, got {sr}"
            )

        torch = self._torch
        wav_tensor = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        with torch.no_grad():
            emb = self._base_model.model.extract_speaker_embedding(
                audio=wav_tensor.numpy(),
                sr=sr,
            )
        # emb is a torch.Tensor; drop to CPU float32 numpy for wire transport.
        if hasattr(emb, "detach"):
            emb = emb.detach().to("cpu").to(torch.float32).numpy()
        else:
            emb = np.asarray(emb, dtype=np.float32)
        return np.ascontiguousarray(emb).reshape(-1)

    # ------------------------------------------------------------------
    # Clone + free-form instruct via runtime slot injection (Option E)
    # ------------------------------------------------------------------

    def clone_refine(
        self,
        text: str,
        language: str,
        instruct: Optional[str],
        speaker_embedding: np.ndarray,
        seed: Optional[int] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int]:
        if self._cvoice_model is None or self._slot_pool is None:
            raise RuntimeError(
                "clone_refine path not enabled. Set "
                "QWEN_TTS_CLONE_REFINE_ENABLED=1 to load the CustomVoice model."
            )
        torch = self._torch

        # Prepare the embedding as a torch tensor matching the target
        # codec_embedding dtype/device. The assignment at the bottom of
        # this function is a direct tensor write, so shapes must match
        # exactly (1-D of the talker hidden size).
        spk_arr = np.ascontiguousarray(speaker_embedding, dtype=np.float32)
        cvoice = self._cvoice_model
        talker_model = cvoice.model.talker.model  # Qwen3TTSTalkerModel
        weight = talker_model.codec_embedding.weight  # (vocab, hidden)
        if spk_arr.ndim != 1 or spk_arr.shape[0] != weight.shape[1]:
            raise ValueError(
                f"speaker_embedding shape {spk_arr.shape} does not match "
                f"codec_embedding hidden dim {weight.shape[1]}"
            )
        spk_tensor = torch.from_numpy(spk_arr).to(
            device=weight.device, dtype=weight.dtype
        )

        slot = self._slot_pool.allocate()
        name = f"u_{slot}"
        try:
            # Critical section: write to the shared codec_embedding table
            # and call generate_custom_voice while holding the lock so
            # concurrent refines don't race on slot reuse or weight
            # contents.
            with self._cvoice_lock:
                with torch.no_grad():
                    weight[slot] = spk_tensor
                talker_config = cvoice.model.config.talker_config
                talker_config.spk_id[name.lower()] = slot
                # spk_is_dialect is unconditionally looked up during
                # inference when language is Chinese/auto (see
                # modeling_qwen3_tts.py:2120). Register False to avoid
                # KeyError even when the caller passes a non-Chinese
                # bridge language.
                talker_config.spk_is_dialect[name.lower()] = False

                # Sanity: confirm the mutation is visible through the
                # live dict_keys view stored on the model at init time.
                if name.lower() not in cvoice.model.supported_speakers:
                    raise RuntimeError(
                        f"supported_speakers did not pick up runtime slot "
                        f"registration for {name!r}"
                    )

                try:
                    if seed is not None:
                        torch.manual_seed(seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(seed)

                    with torch.no_grad():
                        gen_kwargs = {}
                        if kwargs.get("do_sample") is not None:
                            gen_kwargs["do_sample"] = kwargs["do_sample"]
                        if kwargs.get("temperature") is not None:
                            gen_kwargs["temperature"] = kwargs["temperature"]
                        if kwargs.get("top_k") is not None:
                            gen_kwargs["top_k"] = kwargs["top_k"]
                        if kwargs.get("top_p") is not None:
                            gen_kwargs["top_p"] = kwargs["top_p"]

                        wavs, sr = cvoice.generate_custom_voice(
                            text=text,
                            language=language,
                            speaker=name,
                            instruct=instruct if instruct else None,
                            **gen_kwargs,
                        )
                finally:
                    # Drop the speaker name mapping; the weight row at
                    # `slot` stays until reallocated.
                    talker_config.spk_id.pop(name.lower(), None)
                    talker_config.spk_is_dialect.pop(name.lower(), None)
        finally:
            self._slot_pool.release(slot)

        return wavs[0], sr

    # ------------------------------------------------------------------
    # Optional introspection (for healthz)
    # ------------------------------------------------------------------

    def capability_report(self) -> dict:
        return {
            "voice_design": True,
            "clone_refine": self.clone_refine_enabled,
            "device": self._device,
            "dtype": self._dtype_str,
        }
