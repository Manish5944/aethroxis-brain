"""
Aethroxis Brain - Model router

Routes generation across configured providers with:

* configurable provider priority (``PROVIDER_PRIORITY``);
* explicit per-request provider selection (no silent fallback away from an
  explicitly selected provider);
* controlled failover: a provider failure is retried on the next healthy
  provider ONLY when the failure happened before the request was accepted
  (connection error, timeout, 5xx, rate limit, invalid response start).
  A failure after tokens started streaming is never retried, to avoid
  duplicate generation;
* honest reporting of the provider and model that actually answered.

There is NO silent mock fallback in the runtime path: if no backend is
reachable the router raises ModelError so the API reports an honest error.
Tests inject a fake provider explicitly.
"""
from __future__ import annotations

import logging
import time
from typing import AsyncGenerator, Dict, List, Optional, Sequence

from models.inference.model_provider import (
    GenerationRequest,
    GenerationResponse,
    ModelProvider,
    ProviderError,
)
from models.inference.openai_compatible_provider import OpenAICompatibleProvider
from models.inference.deepseek_provider import DeepSeekProvider
from brain.core.exceptions import ModelError
from brain.orchestration.metrics import UsageTracker

logger = logging.getLogger(__name__)

DEFAULT_ORDER = ("local-llama-cpp", "remote-openai-compatible", "deepseek-selfhosted", "deepseek")


class ModelRouter:
    def __init__(self, providers: List[ModelProvider], default_config=None,
                 priority: Optional[Sequence[str]] = None,
                 usage_tracker: Optional[UsageTracker] = None):
        if not providers:
            raise ModelError("ModelRouter requires at least one provider")
        self.providers = list(providers)
        self.default_config = default_config
        self._active: Optional[ModelProvider] = None
        self.last_provider: Optional[ModelProvider] = None
        self.last_error: Optional[str] = None
        self.usage = usage_tracker or UsageTracker()
        self._priority = self._build_priority(priority)

    # -- construction helpers -------------------------------------------------
    def _build_priority(self, priority: Optional[Sequence[str]]) -> List[ModelProvider]:
        by_name = {p.name: p for p in self.providers}
        ordered: List[ModelProvider] = []
        seen = set()
        if priority:
            for name in priority:
                name = (name or "").strip()
                if name in by_name and name not in seen:
                    ordered.append(by_name[name])
                    seen.add(name)
        # Default preference for anything not named explicitly.
        defaults = list(DEFAULT_ORDER) + [p.name for p in self.providers]
        for name in defaults:
            if name in by_name and name not in seen:
                ordered.append(by_name[name])
                seen.add(name)
        return ordered

    @classmethod
    def from_settings(cls, settings, usage_tracker: Optional[UsageTracker] = None) -> "ModelRouter":
        providers: List[ModelProvider] = []
        timeout = float(getattr(settings, "provider_timeout", 120.0))
        max_retries = int(getattr(settings, "provider_max_retries", 0))
        health_timeout = float(getattr(settings, "provider_health_timeout", 5.0))

        if settings.llm_base_url:
            providers.append(
                OpenAICompatibleProvider(
                    base_url=settings.llm_base_url,
                    model=settings.llm_model,
                    api_key=settings.llm_api_key,
                    name="local-llama-cpp",
                    timeout=timeout,
                    max_retries=max_retries,
                    health_timeout=health_timeout,
                )
            )
        remote_base = getattr(settings, "remote_llm_base_url", "")
        if remote_base:
            providers.append(
                OpenAICompatibleProvider(
                    base_url=remote_base,
                    model=settings.remote_llm_model or "remote-model",
                    api_key=settings.remote_llm_api_key,
                    name="remote-openai-compatible",
                    timeout=timeout,
                    max_retries=max_retries,
                    health_timeout=health_timeout,
                )
            )
        if settings.deepseek_self_hosted and settings.deepseek_api_base:
            # Self-hosted vLLM/SGLang: API key is optional ("any token").
            providers.append(
                DeepSeekProvider(
                    base_url=settings.deepseek_api_base,
                    model=settings.deepseek_model,
                    api_key=settings.deepseek_api_key or "local-token",
                    use_official_encoding=True,
                    timeout=timeout,
                    max_retries=max_retries,
                    health_timeout=health_timeout,
                )
            )
        elif (not settings.deepseek_self_hosted) and settings.deepseek_api_key:
            providers.append(
                DeepSeekProvider(
                    base_url=settings.deepseek_api_base,
                    model=settings.deepseek_model,
                    api_key=settings.deepseek_api_key,
                    use_official_encoding=False,
                    timeout=timeout,
                    max_retries=max_retries,
                    health_timeout=health_timeout,
                )
            )
        if not providers:
            raise ModelError(
                "No inference backend configured. Start the local model "
                "(scripts\\start.ps1) or set DEEPSEEK_API_KEY / REMOTE_LLM_BASE_URL."
            )
        return cls(
            providers,
            priority=getattr(settings, "provider_priority", ()) or None,
            usage_tracker=usage_tracker,
        )

    # -- selection ------------------------------------------------------------
    def get_provider(self, name: str) -> ModelProvider:
        for p in self.providers:
            if p.name == name:
                return p
        raise ModelError(
            f"Unknown provider '{name}'. Configured providers: "
            f"{', '.join(p.name for p in self.providers)}"
        )

    def provider_names(self) -> List[str]:
        return [p.name for p in self.providers]

    def _ordered_candidates(self, explicit: Optional[str]) -> List[ModelProvider]:
        if explicit:
            # Explicit selection is strict: never silently route elsewhere.
            return [self.get_provider(explicit)]
        return list(self._priority)

    async def _pick(self, explicit: Optional[str] = None) -> ModelProvider:
        candidates = self._ordered_candidates(explicit)
        # Reuse the last healthy provider when it is still first in line.
        if self._active is not None and self._active in candidates and self._active.healthy:
            return self._active
        for provider in candidates:
            if await provider.health():
                self._active = provider
                return provider
        raise ModelError(
            "No inference backend is healthy. Start llama-server "
            f"({self.providers[0].base_url}) or configure a remote backend "
            f"(providers checked: {', '.join(p.name for p in candidates)})."
        )

    async def _first_healthy(self, candidates: List[ModelProvider]) -> Optional[ModelProvider]:
        for provider in candidates:
            if provider.healthy or await provider.health():
                return provider
        return None

    @property
    def active_model(self) -> str:
        """Model name of the backend that last answered (empty when unknown)."""
        return self._active.model if self._active else ""

    @property
    def active_provider(self) -> Optional[str]:
        return self._active.name if self._active else None

    # -- generation -----------------------------------------------------------
    async def chat(self, request: GenerationRequest, provider: Optional[str] = None,
                   allow_failover: bool = True) -> GenerationResponse:
        explicit = bool(provider)
        candidates = self._ordered_candidates(provider)
        last_exc: Optional[Exception] = None
        for candidate in candidates:
            if not (candidate.healthy or await candidate.health()):
                last_exc = ProviderError(f"{candidate.name} is not healthy")
                continue
            t0 = time.time()
            try:
                response = await candidate.chat(request)
                self._active = candidate
                self.last_provider = candidate
                self.last_error = None
                if not response.provider:
                    response.provider = candidate.name
                self.usage.record(
                    candidate.name, response.model or candidate.model,
                    (time.time() - t0) * 1000, response.usage,
                )
                return response
            except ProviderError as exc:
                self.last_error = str(exc)
                self.usage.record(candidate.name, candidate.model,
                                  (time.time() - t0) * 1000, None, error=True)
                if self._active is candidate:
                    self._active = None
                last_exc = exc
                if explicit or not allow_failover or not exc.retryable or exc.accepted:
                    raise ModelError(str(exc), retryable=exc.retryable,
                                     accepted=exc.accepted) from exc
                logger.warning("provider %s failed safely before acceptance; failing over: %s",
                               candidate.name, exc)
                continue
        detail = str(last_exc) if last_exc else "no provider was healthy"
        raise ModelError(f"No inference backend is healthy or all failed: {detail}")

    async def chat_stream(self, request: GenerationRequest, provider: Optional[str] = None,
                          allow_failover: bool = True) -> AsyncGenerator[str, None]:
        explicit = bool(provider)
        candidates = self._ordered_candidates(provider)
        last_exc: Optional[Exception] = None
        for candidate in candidates:
            if not (candidate.healthy or await candidate.health()):
                last_exc = ProviderError(f"{candidate.name} is not healthy")
                continue
            started = False
            t0 = time.time()
            try:
                async for token in candidate.chat_stream(request):
                    if not started:
                        started = True
                        self._active = candidate
                        self.last_provider = candidate
                        self.last_error = None
                    yield token
                if not started:
                    # Completed with no tokens: still a valid (empty) answer.
                    self._active = candidate
                    self.last_provider = candidate
                    self.last_error = None
                self.usage.record(candidate.name, candidate.model,
                                  (time.time() - t0) * 1000, usage_from_stream(candidate))
                return
            except ProviderError as exc:
                self.last_error = str(exc)
                self.usage.record(candidate.name, candidate.model,
                                  (time.time() - t0) * 1000, None, error=True)
                if self._active is candidate:
                    self._active = None
                last_exc = exc
                if started or explicit or not allow_failover or not exc.retryable or exc.accepted:
                    raise ModelError(str(exc), retryable=exc.retryable,
                                     accepted=exc.accepted) from exc
                logger.warning("provider %s stream failed before first token; failing over: %s",
                               candidate.name, exc)
                continue
        detail = str(last_exc) if last_exc else "no provider was healthy"
        raise ModelError(f"No inference backend is healthy or all failed: {detail}")

    # -- introspection --------------------------------------------------------
    async def health(self) -> Dict[str, object]:
        results: Dict[str, object] = {}
        for provider in self.providers:
            ok = await provider.health()
            results[provider.name] = {
                "healthy": ok,
                "kind": provider.kind,
                "base_url": provider.base_url,
                "model": provider.model,
                "latency_ms": round(provider.latency_ms, 1),
                "requests": provider.requests,
                "errors": provider.errors,
            }
        return results

    def info(self) -> Dict[str, object]:
        return {
            "providers": [p.info().__dict__ for p in self.providers],
            "priority": [p.name for p in self._priority],
            "active": self._active.name if self._active else None,
        }


def usage_from_stream(provider: ModelProvider) -> Optional[Dict[str, int]]:
    """Streaming responses currently do not report token usage."""
    return None
