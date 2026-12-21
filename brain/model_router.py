"""
Aethroxis Brain - Model router

Routes generation to the first healthy backend.

Priority:
  1. Local llama.cpp server      (LLM_BASE_URL, default http://127.0.0.1:8080/v1)
  2. Remote DeepSeek / vLLM      (DEEPSEEK_API_BASE + DEEPSEEK_API_KEY)
  3. Any custom OpenAI-compatible endpoint

There is NO silent mock fallback in the runtime path: if no backend is
reachable the router raises ModelError so the API reports an honest error.
Tests inject a fake provider explicitly.
"""
from __future__ import annotations

import logging
from typing import AsyncGenerator, Dict, List, Optional

from models.inference.model_provider import (
    GenerationRequest,
    GenerationResponse,
    ModelProvider,
    ProviderError,
)
from models.inference.openai_compatible_provider import OpenAICompatibleProvider
from models.inference.deepseek_provider import DeepSeekProvider
from brain.core.exceptions import ModelError

logger = logging.getLogger(__name__)


class ModelRouter:
    def __init__(self, providers: List[ModelProvider], default_config=None):
        if not providers:
            raise ModelError("ModelRouter requires at least one provider")
        self.providers = providers
        self.default_config = default_config
        self._active: Optional[ModelProvider] = None

    # -- construction helpers -------------------------------------------------
    @classmethod
    def from_settings(cls, settings) -> "ModelRouter":
        providers: List[ModelProvider] = []
        if settings.llm_base_url:
            providers.append(
                OpenAICompatibleProvider(
                    base_url=settings.llm_base_url,
                    model=settings.llm_model,
                    api_key=settings.llm_api_key,
                    name="local-llama-cpp",
                )
            )
        if settings.deepseek_api_key:
            providers.append(
                DeepSeekProvider(
                    base_url=settings.deepseek_api_base,
                    model=settings.deepseek_model,
                    api_key=settings.deepseek_api_key,
                    use_official_encoding=settings.deepseek_self_hosted,
                )
            )
        if not providers:
            raise ModelError(
                "No inference backend configured. Start the local model "
                "(scripts\\start.ps1) or set DEEPSEEK_API_KEY."
            )
        return cls(providers)

    # -- routing --------------------------------------------------------------
    async def _pick(self) -> ModelProvider:
        # Keep using the last healthy provider, otherwise probe in order.
        if self._active and self._active.healthy:
            return self._active
        for provider in self.providers:
            if await provider.health():
                self._active = provider
                return provider
        raise ModelError(
            "No inference backend is healthy. Start llama-server "
            f"({self.providers[0].base_url}) or configure a remote backend."
        )

    @property
    def active_model(self) -> str:
        """Model name of the backend that last answered (empty when unknown)."""
        return self._active.model if self._active else ""

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        provider = await self._pick()
        try:
            return await provider.chat(request)
        except ProviderError as exc:
            self._active = None
            raise ModelError(str(exc)) from exc

    async def chat_stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        provider = await self._pick()
        try:
            async for token in provider.chat_stream(request):
                yield token
        except ProviderError as exc:
            self._active = None
            raise ModelError(str(exc)) from exc

    async def health(self) -> Dict[str, object]:
        results: Dict[str, object] = {}
        for provider in self.providers:
            results[provider.name] = {
                "healthy": await provider.health(),
                "base_url": provider.base_url,
                "model": provider.model,
                "requests": provider.requests,
                "errors": provider.errors,
            }
        return results

    def info(self) -> Dict[str, object]:
        return {
            "providers": [p.info().__dict__ for p in self.providers],
            "active": self._active.name if self._active else None,
        }
