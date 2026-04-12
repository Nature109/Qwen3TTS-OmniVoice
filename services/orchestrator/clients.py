"""HTTP clients for the Qwen3-TTS and OmniVoice backend services.

Kept as thin async wrappers around ``httpx`` so they can be swapped for
in-process test doubles without patching the orchestrator itself.
"""
from __future__ import annotations

from typing import Protocol

import httpx

from shared.schemas import (
    OmniCloneRequest,
    OmniResponse,
    QwenCloneRefineRequest,
    QwenCloneRefineResponse,
    QwenDesignEmbeddingRequest,
    QwenDesignEmbeddingResponse,
    QwenDesignRequest,
    QwenDesignResponse,
    QwenExtractEmbeddingRequest,
    QwenExtractEmbeddingResponse,
)


class QwenTTSClient(Protocol):
    async def design(self, req: QwenDesignRequest) -> QwenDesignResponse: ...

    async def extract_speaker_embedding(
        self, req: QwenExtractEmbeddingRequest
    ) -> QwenExtractEmbeddingResponse: ...

    async def clone_refine(
        self, req: QwenCloneRefineRequest
    ) -> QwenCloneRefineResponse: ...

    async def design_embedding(
        self, req: QwenDesignEmbeddingRequest
    ) -> QwenDesignEmbeddingResponse: ...


class OmniVoiceClient(Protocol):
    async def clone(self, req: OmniCloneRequest) -> OmniResponse: ...


class HttpQwenTTSClient:
    def __init__(self, base_url: str, timeout: float = 120.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def design(self, req: QwenDesignRequest) -> QwenDesignResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/design",
                json=req.model_dump(),
            )
            resp.raise_for_status()
            return QwenDesignResponse.model_validate(resp.json())

    async def extract_speaker_embedding(
        self, req: QwenExtractEmbeddingRequest
    ) -> QwenExtractEmbeddingResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/extract_speaker_embedding",
                json=req.model_dump(),
            )
            resp.raise_for_status()
            return QwenExtractEmbeddingResponse.model_validate(resp.json())

    async def clone_refine(
        self, req: QwenCloneRefineRequest
    ) -> QwenCloneRefineResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/clone_refine",
                json=req.model_dump(),
            )
            resp.raise_for_status()
            return QwenCloneRefineResponse.model_validate(resp.json())

    async def design_embedding(
        self, req: QwenDesignEmbeddingRequest
    ) -> QwenDesignEmbeddingResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/design_embedding",
                json=req.model_dump(),
            )
            resp.raise_for_status()
            return QwenDesignEmbeddingResponse.model_validate(resp.json())


class HttpOmniVoiceClient:
    def __init__(self, base_url: str, timeout: float = 120.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def clone(self, req: OmniCloneRequest) -> OmniResponse:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/clone",
                json=req.model_dump(),
            )
            resp.raise_for_status()
            return OmniResponse.model_validate(resp.json())
