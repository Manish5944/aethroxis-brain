"""
Provider + router tests. ALL tests here use fake providers (marker: mock_model).
They verify routing/failure logic only - NOT real model quality.
"""
from __future__ import annotations

import pytest

from brain.core.model_loader import encode_deepseek_v32
from brain.core.exceptions import ModelError
from brain.model_router import ModelRouter
from models.inference.deepseek_provider import DeepSeekProvider
from models.inference.model_provider import GenerationConfig, GenerationRequest

from tests.conftest import FakeProvider, UnhealthyProvider

pytestmark = pytest.mark.mock_model


def _req(text="hello"):
    return GenerationRequest(messages=[{"role": "user", "content": text}], config=GenerationConfig())


async def test_router_picks_healthy_provider_and_generates():
    fake = FakeProvider("OK")
    router = ModelRouter([UnhealthyProvider(), fake])
    resp = await router.chat(_req("ping"))
    assert resp.text.startswith("OK")
    assert resp.model == "fake-model"
    assert router.info()["active"] == "fake-test-provider"
    assert len(fake.calls) == 1


async def test_router_stream_yields_tokens():
    router = ModelRouter([FakeProvider()])
    tokens = [t async for t in router.chat_stream(_req())]
    assert "".join(tokens) == "FAKE STREAM"


async def test_router_raises_honest_error_when_all_down():
    router = ModelRouter([UnhealthyProvider()])
    with pytest.raises(ModelError):
        await router.chat(_req())


async def test_router_wraps_provider_errors_as_model_error():
    from models.inference.model_provider import ModelProvider, ProviderError

    class BrokenProvider(ModelProvider):
        name = "broken-provider"
        kind = "test"

        def __init__(self):
            super().__init__(base_url="http://broken.invalid", model="broken-model")

        async def chat(self, request):
            raise ProviderError("backend exploded")

        async def chat_stream(self, request):
            raise ProviderError("backend exploded")
            yield ""

        async def health(self):
            return True

    router = ModelRouter([BrokenProvider()])
    with pytest.raises(ModelError):
        await router.chat(_req())
    # after the failure the router re-probes and fails honestly again
    with pytest.raises(ModelError):
        await router.chat(_req())


async def test_router_health_map():
    router = ModelRouter([UnhealthyProvider(), FakeProvider()])
    health = await router.health()
    assert health["fake-test-provider"]["healthy"] is True
    assert health["unhealthy-test-provider"]["healthy"] is False


def test_deepseek_provider_uses_official_encoding_when_self_hosted():
    provider = DeepSeekProvider(
        base_url="http://gpu-box:8000/v1", model="deepseek-v3.2",
        api_key="x", use_official_encoding=True,
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    prepared = provider._prepare(GenerationRequest(messages=messages))
    assert len(prepared.messages) == 1
    assert prepared.messages[0]["content"] == encode_deepseek_v32(messages)


def test_deepseek_provider_keeps_messages_for_hosted_api():
    provider = DeepSeekProvider(api_key="x", use_official_encoding=False)
    messages = [{"role": "user", "content": "hi"}]
    prepared = provider._prepare(GenerationRequest(messages=messages))
    assert prepared.messages == messages
