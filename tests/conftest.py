"""Shared fixtures.

IMPORTANT: `FakeProvider` is a deterministic stub used ONLY to verify that
the API/RAG/memory wiring works. Tests using it are marked `mock_model` and
prove nothing about real model quality. Real-model checks live in
tests/integration/test_real_model.py (marker: integration).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.core.config_manager import Settings
from brain.model_router import ModelRouter
from models.inference.model_provider import (
    GenerationRequest,
    GenerationResponse,
    ModelProvider,
)


class FakeProvider(ModelProvider):
    """Deterministic stub. NEVER a real model - for wiring tests only."""

    name = "fake-test-provider"
    kind = "fake"

    def __init__(self, reply: str = "FAKE-ANSWER"):
        super().__init__(base_url="http://fake.invalid", model="fake-model")
        self.reply = reply
        self.healthy = True
        self.calls: List[GenerationRequest] = []

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        self.calls.append(request)
        last = request.messages[-1]["content"]
        marker = " [ctx]" if "Retrieved sources" in last else " [no-ctx]"
        return GenerationResponse(text=self.reply + marker, model="fake-model",
                                  usage={"total_tokens": 3})

    async def chat_stream(self, request: GenerationRequest):
        self.calls.append(request)
        for token in ["FAKE ", "STREAM"]:
            yield token

    async def health(self) -> bool:
        self.healthy = True
        return True


class UnhealthyProvider(ModelProvider):
    """Provider that is always down - used to test honest failure paths."""

    name = "unhealthy-test-provider"
    kind = "fake-unhealthy"

    def __init__(self):
        super().__init__(base_url="http://127.0.0.1:9/v1", model="down-model")

    async def chat(self, request):  # pragma: no cover - never reached
        raise AssertionError("should not be called")

    async def chat_stream(self, request):  # pragma: no cover
        raise AssertionError("should not be called")
        yield ""

    async def health(self) -> bool:
        return False


class ScriptedProvider(ModelProvider):
    """Deterministic provider with scripted replies/errors for orchestration tests.

    NEVER a real model: proves routing/retry/fallback logic only.
    """

    kind = "fake-scripted"

    def __init__(self, name: str = "scripted-test-provider",
                 model: str = "scripted-model", replies=None,
                 stream_replies=None, healthy: bool = True):
        super().__init__(base_url="http://scripted.invalid", model=model)
        self.name = name
        self.healthy = healthy
        self.replies = list(replies or [])
        self.stream_replies = list(stream_replies or [])
        self.calls: List[GenerationRequest] = []
        self.stream_calls: List[GenerationRequest] = []
        self.health_calls = 0

    def _next(self, items):
        idx = len(items) - 1
        if idx >= len(self.replies if items is not None else []):
            pass
        return idx

    async def chat(self, request: GenerationRequest) -> GenerationResponse:
        idx = len(self.calls)
        self.calls.append(request)
        if idx >= len(self.replies):
            return GenerationResponse(text="SCRIPTED", model=self.model,
                                      provider=self.name)
        item = self.replies[idx]
        if callable(item):
            item = item(request)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, GenerationResponse):
            if not item.provider:
                item.provider = self.name
            if not item.model:
                item.model = self.model
            return item
        return GenerationResponse(text=str(item), model=self.model,
                                  provider=self.name,
                                  usage={"total_tokens": 4})

    async def chat_stream(self, request: GenerationRequest):
        idx = len(self.stream_calls)
        self.stream_calls.append(request)
        item = self.stream_replies[idx] if idx < len(self.stream_replies) else ["STREAM"]
        if callable(item):
            item = item(request)
        if isinstance(item, BaseException):
            raise item
        if hasattr(item, "__aiter__"):
            async for token in item:
                yield token
            return
        if isinstance(item, (list, tuple)):
            for token in item:
                yield token
            return
        yield str(item)

    async def health(self) -> bool:
        self.health_calls += 1
        return self.healthy


@pytest.fixture()
def make_settings(tmp_path):
    """Factory producing an isolated Settings pointing at tmp dirs."""
    counter = {"n": 0}

    def _make(**overrides) -> Settings:
        counter["n"] += 1
        base = tmp_path / f"run_{counter['n']}"
        s = Settings(
            llm_base_url="http://127.0.0.1:9/v1",
            llm_model="test-model",
            embed_base_url="http://127.0.0.1:9/v1",
            data_dir=str(base / "data"),
            vector_dir=str(base / "data" / "vector"),
            metadata_db=str(base / "data" / "metadata.db"),
            documents_root=str(base / "knowledge_domains"),
            max_upload_mb=1,
            rate_limit_per_minute=1000,
            api_key="",
            audit_log=str(base / "logs" / "audit.jsonl"),
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        Path(s.documents_root).mkdir(parents=True, exist_ok=True)
        return s

    return _make


@pytest.fixture()
def runtime(make_settings):
    """Runtime with HashingEmbedder forced (no network) and an optional fake model."""
    from apps.api import main as api_main

    def _build(provider: ModelProvider | None = None, **overrides):
        settings = make_settings(**overrides)
        rt = api_main.Runtime(settings)
        # Force the deterministic lexical embedder: no embedding server in unit tests.
        rt.embedder._active = rt.embedder._hashing
        if provider is not None:
            rt.router = ModelRouter([provider])
            rt.engine.router = rt.router
        return rt

    created = []

    def _factory(provider=None, **overrides):
        rt = _build(provider, **overrides)
        created.append(rt)
        return rt

    yield _factory
    for rt in created:
        rt.vectors.close()
        rt.metadata.close()


@pytest.fixture()
def fake_provider():
    return FakeProvider()


@pytest.fixture()
def client(runtime, fake_provider):
    """FastAPI TestClient wired to a Runtime with FakeProvider (mock model)."""
    from fastapi.testclient import TestClient

    from apps.api import main as api_main

    rt = runtime(fake_provider)
    previous = api_main.runtime
    api_main.runtime = rt
    test_client = TestClient(api_main.app)  # no lifespan => keeps our injected runtime
    yield test_client, rt, fake_provider
    api_main.runtime = previous
