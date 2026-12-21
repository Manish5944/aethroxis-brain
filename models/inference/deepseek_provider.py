"""
Aethroxis Brain - DeepSeek provider

Official DeepSeek-V3.2 target. Two separate configurations:

* Hosted DeepSeek platform API (`DEEPSEEK_SELF_HOSTED=false`): standard
  `/chat/completions` messages; the platform applies its own official chat
  template. Provider name: ``deepseek``.
* Self-hosted vLLM / SGLang serving the official DeepSeek-V3.2 weights
  (`DEEPSEEK_SELF_HOSTED=true`): messages are encoded with the vendored
  official `encoding_dsv32.encode_messages` and sent as a raw prompt to the
  OpenAI-compatible `/completions` endpoint, so the server does NOT apply a
  second chat template on top of an already-encoded prompt. Provider name:
  ``deepseek-selfhosted``.

A hosted endpoint never receives the raw pre-encoded prompt unless explicitly
configured self-hosted, and a self-hosted endpoint is never silently labelled
as a local model.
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
from brain.core.model_loader import decode_deepseek_v32, encode_deepseek_v32

logger = logging.getLogger(__name__)

_EOS = "<｜end▁of▁sentence｜>"
_BOS = "<｜begin▁of▁sentence｜>"


class DeepSeekProvider(OpenAICompatibleProvider):
    """Provider for DeepSeek-V3.2 (hosted API or self-hosted vLLM/SGLang)."""

    kind = "deepseek"

    def __init__(
        self,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        api_key: str = "",
        use_official_encoding: bool = False,
        timeout: float = 120.0,
        max_retries: int = 0,
        health_timeout: float = 5.0,
    ):
        name = "deepseek-selfhosted" if use_official_encoding else "deepseek"
        super().__init__(
            base_url=base_url,
            model=model,
            api_key=api_key,
            name=name,
            timeout=timeout,
            max_retries=max_retries,
            health_timeout=health_timeout,
        )
        self.use_official_encoding = use_official_encoding

    def _prepare(self, request: GenerationRequest) -> GenerationRequest:
        """Collapse messages into a single officially-encoded prompt.

        Kept as the explicit encoding step; when ``use_official_encoding`` is
        enabled ``chat``/``chat_stream`` send this prompt to `/completions`.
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

    @staticmethod
    def _clean(raw: str) -> str:
        return raw.replace(_EOS, "").replace(_BOS, "")

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        if not self.use_official_encoding:
            return await super().chat(request)
        encoded = encode_deepseek_v32(request.messages)
        resp = await self.complete_prompt(encoded, request.config)
        parsed = decode_deepseek_v32(resp.text, thinking_mode="chat")
        content = self._clean(parsed.get("content", "") or resp.text)
        resp.text = content
        return resp

    async def chat_stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        if not self.use_official_encoding:
            async for token in super().chat_stream(request):
                yield token
            return
        encoded = encode_deepseek_v32(request.messages)
        async for token in self.complete_prompt_stream(encoded, request.config):
            cleaned = self._clean(token)
            if cleaned:
                yield cleaned
