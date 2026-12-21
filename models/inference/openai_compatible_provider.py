"""
Aethroxis Brain - OpenAI-compatible provider

Works with any server exposing the OpenAI chat API:
  - llama.cpp llama-server  (http://127.0.0.1:8080/v1)
  - vLLM                    (http://gpu-host:8000/v1)
  - SGLang                  (http://gpu-host:30000/v1)
  - DeepSeek platform       (https://api.deepseek.com/v1)
  - OpenAI                  (https://api.openai.com/v1)
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncGenerator

from openai import AsyncOpenAI

from models.inference.model_provider import (
    GenerationRequest,
    GenerationResponse,
    ModelProvider,
    ProviderError,
)

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider(ModelProvider):
    kind = "openai_compatible"

    def __init__(self, base_url: str, model: str, api_key: str = "", name: str = "openai-compatible"):
        super().__init__(base_url=base_url, model=model, api_key=api_key)
        self.name = name
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key or "local-no-key",
            timeout=120.0,
            max_retries=1,
        )

    def _kwargs(self, request: GenerationRequest) -> dict:
        cfg = request.config
        kwargs = dict(
            model=cfg.model or self.model,
            messages=request.messages,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
        )
        if cfg.stop:
            kwargs["stop"] = cfg.stop
        if cfg.seed is not None:
            kwargs["seed"] = cfg.seed
        if cfg.frequency_penalty is not None:
            kwargs["frequency_penalty"] = cfg.frequency_penalty
        if cfg.presence_penalty is not None:
            kwargs["presence_penalty"] = cfg.presence_penalty
        if cfg.repeat_penalty is not None:
            kwargs["extra_body"] = {"repeat_penalty": cfg.repeat_penalty}
        return kwargs

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        self.requests += 1
        t0 = time.time()
        try:
            resp = await self._client.chat.completions.create(**self._kwargs(request))
            self.latency_ms = (time.time() - t0) * 1000
            self.healthy = True
            choice = resp.choices[0]
            usage = None
            if getattr(resp, "usage", None):
                usage = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                }
            return GenerationResponse(
                text=choice.message.content or "",
                finish_reason=choice.finish_reason or "stop",
                usage=usage,
                model=resp.model or self.model,
            )
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.healthy = False
            raise ProviderError(f"{self.name} chat failed: {exc}") from exc

    async def chat_stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        self.requests += 1
        try:
            stream = await self._client.chat.completions.create(
                **self._kwargs(request), stream=True
            )
            self.healthy = True
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.healthy = False
            raise ProviderError(f"{self.name} stream failed: {exc}") from exc

    # Cheap probe: GET /models does not consume a generation slot on
    # llama.cpp / vLLM / SGLang, so frequent /health polling cannot pile up
    # behind real chat requests.
    async def health(self) -> bool:
        t0 = time.time()
        try:
            await asyncio.wait_for(self._client.models.list(), timeout=5.0)
            self.latency_ms = (time.time() - t0) * 1000
            self.healthy = True
        except Exception:  # noqa: BLE001
            self.healthy = False
        return self.healthy
