"""
Aethroxis Brain - DeepSeek provider

Official DeepSeek-V3.2 target. When pointed at a vLLM/SGLang server that
serves the official DeepSeek-V3.2 weights, the official message encoding
(brain.core.model_loader.encode_deepseek_v32) is used.

When pointed at the hosted DeepSeek platform API, the OpenAI-compatible
chat API is used (the platform applies its own official encoding).
"""
from __future__ import annotations

import logging
from typing import AsyncGenerator

from models.inference.model_provider import (
    GenerationRequest,
    GenerationResponse,
    ProviderError,
)
from models.inference.openai_compatible_provider import OpenAICompatibleProvider
from brain.core.model_loader import encode_deepseek_v32

logger = logging.getLogger(__name__)


class DeepSeekProvider(OpenAICompatibleProvider):
    """Provider for DeepSeek-V3.2 (hosted API or self-hosted vLLM/SGLang)."""

    kind = "deepseek"

    def __init__(
        self,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        api_key: str = "",
        use_official_encoding: bool = False,
    ):
        super().__init__(base_url=base_url, model=model, api_key=api_key, name="deepseek")
        self.use_official_encoding = use_official_encoding

    def _prepare(self, request: GenerationRequest) -> GenerationRequest:
        """Optionally collapse messages into the official DeepSeek encoding.

        Only used for self-hosted completions endpoints that accept a single
        encoded prompt. Hosted chat API keeps the standard messages format.
        """
        if not self.use_official_encoding:
            return request
        encoded = encode_deepseek_v32(request.messages)
        return GenerationRequest(
            messages=[{"role": "user", "content": encoded}],
            config=request.config,
            stream=request.stream,
            conversation_id=request.conversation_id,
        )

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        return await super().chat(self._prepare(request))

    async def chat_stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        async for token in super().chat_stream(self._prepare(request)):
            yield token
