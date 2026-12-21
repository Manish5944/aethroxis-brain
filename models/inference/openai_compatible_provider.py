"""
Aethroxis Brain - OpenAI-compatible provider

Works with any server exposing the OpenAI chat API:
  - llama.cpp llama-server  (http://127.0.0.1:8080/v1)
  - vLLM                    (http://gpu-host:8000/v1)
  - SGLang                  (http://gpu-host:30000/v1)
  - DeepSeek platform       (https://api.deepseek.com/v1)
  - OpenAI                  (https://api.openai.com/v1)

Errors are classified so the router can fail over safely: only failures
that happened before the backend accepted the request are retryable.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncGenerator, Dict, Optional

from openai import AsyncOpenAI

from models.inference.model_provider import (
    GenerationConfig,
    GenerationRequest,
    GenerationResponse,
    ModelProvider,
    ProviderError,
)

logger = logging.getLogger(__name__)


def _safe_message(exc: Exception, limit: int = 300) -> str:
    text = str(exc).replace("\n", " ").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


class OpenAICompatibleProvider(ModelProvider):
    kind = "openai_compatible"

    def __init__(self, base_url: str, model: str, api_key: str = "",
                 name: str = "openai-compatible", timeout: float = 120.0,
                 max_retries: int = 0, health_timeout: float = 5.0):
        super().__init__(base_url=base_url, model=model, api_key=api_key)
        self.name = name
        self.timeout = timeout
        self.health_timeout = health_timeout
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key or "local-no-key",
            timeout=timeout,
            max_retries=max_retries,
        )

    # ---------------- error classification ----------------
    @staticmethod
    def _classify(exc: Exception, accepted: bool = False) -> ProviderError:
        """Map an OpenAI SDK exception to a ProviderError.

        retryable=True only when the request was certainly not accepted.
        """
        status: Optional[int] = None
        name = type(exc).__name__
        status = getattr(exc, "status_code", None)
        try:
            from openai import (
                APIConnectionError,
                APIStatusError,
                APITimeoutError,
                AuthenticationError,
                BadRequestError,
                NotFoundError,
                PermissionDeniedError,
                RateLimitError,
            )
        except Exception:  # pragma: no cover - openai always installed in runtime
            APIConnectionError = APIStatusError = APITimeoutError = ()  # type: ignore
            AuthenticationError = BadRequestError = NotFoundError = ()  # type: ignore
            PermissionDeniedError = RateLimitError = ()  # type: ignore

        if accepted:
            return ProviderError(f"backend failed after generation started: {_safe_message(exc)}",
                                 retryable=False, accepted=True, status_code=status)
        if isinstance(exc, APITimeoutError):
            return ProviderError(f"backend timed out before answering: {_safe_message(exc)}",
                                 retryable=True, accepted=False)
        if isinstance(exc, APIConnectionError):
            return ProviderError(f"backend connection failed: {_safe_message(exc)}",
                                 retryable=True, accepted=False)
        if isinstance(exc, (AuthenticationError, PermissionDeniedError, NotFoundError, BadRequestError)):
            return ProviderError(f"backend rejected the request ({name}): {_safe_message(exc)}",
                                 retryable=False, accepted=False, status_code=status)
        if isinstance(exc, RateLimitError):
            return ProviderError(f"backend rate limited the request: {_safe_message(exc)}",
                                 retryable=True, accepted=False, status_code=status)
        if isinstance(exc, APIStatusError):
            retryable = bool(status and 500 <= int(status) < 600)
            return ProviderError(f"backend returned HTTP {status}: {_safe_message(exc)}",
                                 retryable=retryable, accepted=False, status_code=status)
        # Unknown client-side error: not safe to assume it wasn't accepted.
        return ProviderError(f"backend call failed: {_safe_message(exc)}",
                             retryable=False, accepted=False, status_code=status)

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

    @staticmethod
    def _usage(resp: Any) -> Optional[Dict[str, int]]:
        usage = getattr(resp, "usage", None)
        if not usage:
            return None
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        self.requests += 1
        t0 = time.time()
        try:
            resp = await self._client.chat.completions.create(**self._kwargs(request))
            self.latency_ms = (time.time() - t0) * 1000
            self.healthy = True
            choice = resp.choices[0]
            actual_model = getattr(resp, "model", None) or self.model
            self.last_model = actual_model
            return GenerationResponse(
                text=choice.message.content or "",
                finish_reason=choice.finish_reason or "stop",
                usage=self._usage(resp),
                model=actual_model,
                provider=self.name,
            )
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.healthy = False
            raise self._classify(exc) from exc

    async def chat_stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        self.requests += 1
        t0 = time.time()
        first_token = False
        try:
            stream = await self._client.chat.completions.create(
                **self._kwargs(request), stream=True
            )
            self.healthy = True
            async for chunk in stream:
                chunk_model = getattr(chunk, "model", None)
                if chunk_model:
                    self.last_model = chunk_model
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    if not first_token:
                        first_token = True
                        self.latency_ms = (time.time() - t0) * 1000
                    yield delta.content
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.healthy = False
            raise self._classify(exc, accepted=first_token) from exc

    # ---------------- raw prompt completion (self-hosted official encoding) ----------------
    def _completion_kwargs(self, prompt: str, cfg: GenerationConfig, stream: bool) -> dict:
        kwargs: Dict[str, Any] = dict(
            model=cfg.model or self.model,
            prompt=prompt,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            stream=stream,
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

    async def complete_prompt(self, prompt: str, config: GenerationConfig) -> GenerationResponse:
        """Send an already-encoded raw prompt to `/completions` (no chat template)."""
        self.requests += 1
        t0 = time.time()
        try:
            resp = await self._client.completions.create(
                **self._completion_kwargs(prompt, config, stream=False)
            )
            self.latency_ms = (time.time() - t0) * 1000
            self.healthy = True
            choice = resp.choices[0]
            actual_model = getattr(resp, "model", None) or self.model
            self.last_model = actual_model
            return GenerationResponse(
                text=getattr(choice, "text", "") or "",
                finish_reason=getattr(choice, "finish_reason", None) or "stop",
                usage=self._usage(resp),
                model=actual_model,
                provider=self.name,
            )
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.healthy = False
            raise self._classify(exc) from exc

    async def complete_prompt_stream(self, prompt: str, config: GenerationConfig) -> AsyncGenerator[str, None]:
        self.requests += 1
        first_token = False
        try:
            stream = await self._client.completions.create(
                **self._completion_kwargs(prompt, config, stream=True)
            )
            self.healthy = True
            async for chunk in stream:
                chunk_model = getattr(chunk, "model", None)
                if chunk_model:
                    self.last_model = chunk_model
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                text = getattr(choices[0], "text", None)
                if text:
                    if not first_token:
                        first_token = True
                        self.latency_ms = (time.time() - t0) * 1000
                    yield text
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            self.healthy = False
            raise self._classify(exc, accepted=first_token) from exc

    # Cheap probe: GET /models does not consume a generation slot on
    # llama.cpp / vLLM / SGLang, so frequent /health polling cannot pile up
    # behind real chat requests.
    async def health(self) -> bool:
        t0 = time.time()
        try:
            await asyncio.wait_for(self._client.models.list(), timeout=self.health_timeout)
            self.latency_ms = (time.time() - t0) * 1000
            self.healthy = True
        except Exception:  # noqa: BLE001
            self.healthy = False
        return self.healthy
