"""
Aethroxis Brain - Model Provider contracts

Dataclasses and the abstract provider interface shared by all backends.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional

logger = logging.getLogger(__name__)


class ProviderError(Exception):
    """Raised when an inference backend fails.

    Attributes
    ----------
    retryable:
        True when the failure happened *before* the backend accepted the
        generation request (connection refused, timeout, 5xx, rate limit).
        Only retryable failures may be failed over to another provider.
    accepted:
        True when the backend may already have started generating (for
        example a stream broke after some tokens were emitted). Such a
        request must never be retried elsewhere, to avoid duplicate output.
    status_code:
        HTTP status if the backend returned one.
    """

    def __init__(self, message: str, *, retryable: bool = True,
                 accepted: bool = False, status_code: Optional[int] = None):
        super().__init__(message)
        self.retryable = retryable and not accepted
        self.accepted = accepted
        self.status_code = status_code


@dataclass
class GenerationConfig:
    """Sampling configuration for one generation request."""
    max_tokens: int = 1024
    temperature: float = 0.3
    top_p: float = 0.95
    stop: Optional[List[str]] = None
    seed: Optional[int] = None
    model: Optional[str] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    repeat_penalty: Optional[float] = None  # llama.cpp extension (sent via extra_body)


@dataclass
class GenerationRequest:
    """A chat completion request (messages, not a raw string)."""
    messages: List[Dict[str, str]]
    config: GenerationConfig = field(default_factory=GenerationConfig)
    stream: bool = False
    conversation_id: Optional[str] = None


@dataclass
class GenerationResponse:
    """A chat completion response."""
    text: str
    finish_reason: str = "stop"
    usage: Optional[Dict[str, int]] = None
    model: str = ""
    provider: str = ""


@dataclass
class ProviderInfo:
    name: str
    kind: str
    base_url: str
    model: str
    healthy: bool = False
    latency_ms: float = 0.0
    requests: int = 0
    errors: int = 0
    last_model: str = ""


class ModelProvider:
    """Abstract inference backend."""

    name: str = "provider"
    kind: str = "abstract"

    def __init__(self, base_url: str = "", model: str = "", api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.healthy = False
        self.latency_ms = 0.0
        self.requests = 0
        self.errors = 0
        self.last_model = model

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        raise NotImplementedError

    async def chat_stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        raise NotImplementedError
        yield ""  # pragma: no cover

    async def health(self) -> bool:
        raise NotImplementedError

    def info(self) -> ProviderInfo:
        return ProviderInfo(
            name=self.name,
            kind=self.kind,
            base_url=self.base_url,
            model=self.model,
            healthy=self.healthy,
            latency_ms=self.latency_ms,
            requests=self.requests,
            errors=self.errors,
            last_model=getattr(self, "last_model", "") or self.model,
        )
