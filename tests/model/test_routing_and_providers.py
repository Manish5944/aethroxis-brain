"""
Provider routing, failover, retry safety, profile registry, settings parsing
and DeepSeek hosted-vs-self-hosted encoding tests.

All providers here are fakes or HTTP-transport mocks (marker: mock_model /
unit). They prove routing and encoding wiring only - NOT real model quality.
"""
from __future__ import annotations

import json

import httpx
import pytest
from openai import AsyncOpenAI

from brain.core.config_manager import Settings
from brain.core.exceptions import ModelError
from brain.core.model_loader import encode_deepseek_v32
from brain.model_router import ModelRouter
from brain.orchestration.metrics import UsageTracker
from models.inference.deepseek_provider import DeepSeekProvider
from models.inference.model_provider import (
    GenerationConfig,
    GenerationRequest,
    GenerationResponse,
    ProviderError,
)
from models.inference.openai_compatible_provider import OpenAICompatibleProvider
from models.registry.profiles import PROFILES, get_profile, list_profiles
from tests.conftest import FakeProvider, ScriptedProvider, UnhealthyProvider

pytestmark = pytest.mark.mock_model


def _req(text: str = "hello") -> GenerationRequest:
    return GenerationRequest(messages=[{"role": "user", "content": text}],
                             config=GenerationConfig())


# ---------------------------------------------------------------- profiles
def test_profiles_registry_contains_required_profiles():
    assert set(PROFILES) == {
        "general", "reasoning", "coding", "code_editing", "cybersecurity",
        "local-lite",
    }
    data = {p["name"]: p for p in list_profiles()}
    assert data["coding"]["suggested_domain"] == "coding"
    assert data["code_editing"]["suggested_domain"] == "code_editing"
    assert data["cybersecurity"]["suggested_domain"] == "cybersecurity"
    assert data["reasoning"]["planning_hint"] == "always"
    assert data["local-lite"]["max_tokens"] < data["general"]["max_tokens"]
    with pytest.raises(ValueError):
        get_profile("does-not-exist")


def test_profile_generation_config_applies_limits():
    cfg = get_profile("local-lite").generation_config()
    assert cfg.max_tokens == 320
    assert cfg.temperature == get_profile("local-lite").temperature


# ---------------------------------------------------------------- settings parsing
def test_settings_from_env_parses_security_and_provider_config(monkeypatch):
    monkeypatch.setenv("TENANT_API_KEYS", "acme=key-a, beta=key-b,bad entry,=x")
    monkeypatch.setenv("CORS_ORIGINS", "https://ui.example, http://localhost:8000")
    monkeypatch.setenv("API_HOST", "0.0.0.0")
    monkeypatch.setenv("REQUIRE_AUTH_NON_LOCAL", "true")
    monkeypatch.setenv("DEEPSEEK_SELF_HOSTED", "true")
    monkeypatch.setenv("DEEPSEEK_API_BASE", "http://gpu.local:8000/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("REMOTE_LLM_BASE_URL", "http://remote.local:8001/v1")
    monkeypatch.setenv("REMOTE_LLM_MODEL", "remote-model-x")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")  # avoid loading anything else
    s = Settings.from_env()
    assert s.tenant_api_keys == ("acme=key-a", "beta=key-b")
    assert s.tenant_key_map() == {"key-a": "acme", "key-b": "beta"}
    assert s.auth_mode == "tenant-api-keys"
    assert s.cors_origins == ("https://ui.example", "http://localhost:8000")
    assert s.security_errors() == []  # auth is configured, non-local is allowed
    assert s.deepseek_self_hosted is True
    assert s.remote_llm_base_url == "http://remote.local:8001/v1"


def test_settings_security_errors_and_warnings():
    insecure = Settings(api_host="0.0.0.0", api_key="", tenant_api_keys=())
    assert insecure.security_errors()
    assert any("non-local" in e for e in insecure.security_errors())
    warnings = insecure.security_warnings()
    assert any("authentication is disabled" in w for w in warnings)
    assert any("CORS" in w for w in Settings(cors_origins=("*",)).security_warnings())

    local = Settings(api_host="127.0.0.1", api_key="", tenant_api_keys=())
    assert local.security_errors() == []
    assert local.is_loopback_host

    opted_out = Settings(api_host="0.0.0.0", api_key="", tenant_api_keys=(),
                         require_auth_non_local=False)
    assert opted_out.security_errors() == []

    secured = Settings(api_host="0.0.0.0", api_key="a-long-enough-secret-key")  # secret-scan: ignore
    assert secured.security_errors() == []
    assert secured.auth_mode == "single-api-key"

    weak = Settings(api_key="short", allow_tenant_header=True)
    w = weak.security_warnings()
    assert any("shorter than 16" in x for x in w)
    assert any("X-Tenant-Id" in x for x in w)


def test_default_cors_has_no_wildcard():
    s = Settings()
    assert "*" not in s.cors_origins_list
    assert s.cors_origins_list


# ---------------------------------------------------------------- router failover
async def test_router_fails_over_on_retryable_error_before_acceptance():
    first = ScriptedProvider("first", replies=[ProviderError("connection refused")])
    second = ScriptedProvider("second", replies=["second answered"])
    router = ModelRouter([first, second], priority=["first", "second"])
    resp = await router.chat(_req())
    assert resp.text == "second answered"
    assert resp.provider == "second"
    assert len(first.calls) == 1 and len(second.calls) == 1
    models = {m["provider"]: m for m in router.usage.snapshot()["models"]}
    assert models["first"]["errors"] == 1
    assert models["second"]["requests"] == 1
    assert models["second"]["total_tokens"] == 4


async def test_router_does_not_fail_over_on_non_retryable_error():
    first = ScriptedProvider("first", replies=[ProviderError("bad request", retryable=False)])
    second = ScriptedProvider("second", replies=["must not be used"])
    router = ModelRouter([first, second], priority=["first", "second"])
    with pytest.raises(ModelError):
        await router.chat(_req())
    assert len(second.calls) == 0


async def test_router_does_not_fail_over_after_acceptance():
    first = ScriptedProvider("first", replies=[
        ProviderError("dropped after acceptance", retryable=True, accepted=True)
    ])
    second = ScriptedProvider("second", replies=["must not be used"])
    router = ModelRouter([first, second], priority=["first", "second"])
    with pytest.raises(ModelError):
        await router.chat(_req())
    assert len(second.calls) == 0


async def test_explicit_provider_is_strict_and_does_not_fail_over():
    first = ScriptedProvider("first", replies=[ProviderError("down")])
    second = ScriptedProvider("second", replies=["second"])
    router = ModelRouter([first, second], priority=["first", "second"])
    with pytest.raises(ModelError):
        await router.chat(_req(), provider="first")
    assert len(second.calls) == 0

    ok = await router.chat(_req(), provider="second")
    assert ok.text == "second"


async def test_unknown_provider_raises_model_error():
    router = ModelRouter([FakeProvider()])
    with pytest.raises(ModelError) as exc:
        await router.chat(_req(), provider="nope")
    assert "Unknown provider" in str(exc.value)


async def test_router_requires_at_least_one_provider():
    with pytest.raises(ModelError):
        ModelRouter([])


async def test_router_skips_unhealthy_and_reports_error():
    router = ModelRouter([UnhealthyProvider()])
    with pytest.raises(ModelError):
        await router.chat(_req())


async def test_stream_fails_over_when_no_token_was_emitted():
    first = ScriptedProvider("first", stream_replies=[ProviderError("refused")])
    second = ScriptedProvider("second", stream_replies=[["ok ", "stream"]])
    router = ModelRouter([first, second], priority=["first", "second"])
    tokens = [t async for t in router.chat_stream(_req())]
    assert tokens == ["ok ", "stream"]
    assert len(first.stream_calls) == 1 and len(second.stream_calls) == 1


async def test_stream_never_fails_over_after_first_token():
    async def broken_stream(_request=None):
        yield "PART"
        raise ProviderError("connection dropped", retryable=True)

    first = ScriptedProvider("first", stream_replies=[broken_stream])
    second = ScriptedProvider("second", stream_replies=[["MUST-NOT-APPEAR"]])
    router = ModelRouter([first, second], priority=["first", "second"])
    received = []
    with pytest.raises(ModelError):
        async for token in router.chat_stream(_req()):
            received.append(token)
    assert received == ["PART"]
    assert len(second.stream_calls) == 0


async def test_explicit_stream_provider_never_fails_over():
    first = ScriptedProvider("first", stream_replies=[ProviderError("down")])
    second = ScriptedProvider("second", stream_replies=[["nope"]])
    router = ModelRouter([first, second], priority=["first", "second"])
    with pytest.raises(ModelError):
        async for _ in router.chat_stream(_req(), provider="first"):
            pass
    assert len(second.stream_calls) == 0


async def test_router_reports_actual_provider_and_model():
    class RenamedProvider(FakeProvider):
        name = "renamed-provider"

        async def chat(self, request):
            return GenerationResponse(text="hi", model="actual-server-model",
                                      provider="")

    router = ModelRouter([RenamedProvider("hi")])
    resp = await router.chat(_req())
    assert resp.provider == "renamed-provider"  # filled from the real backend
    assert router.info()["active"] == "renamed-provider"
    assert router.active_model == "renamed-provider".replace("renamed-provider", "fake-model")


def test_usage_tracker_records_requests_errors_and_tokens():
    tracker = UsageTracker()
    tracker.record("p", "m", 120.0, {"prompt_tokens": 3, "completion_tokens": 4,
                                    "total_tokens": 7})
    tracker.record("p", "m", 80.0, None, error=True)
    snap = tracker.snapshot()
    assert snap["models"][0]["requests"] == 2
    assert snap["models"][0]["errors"] == 1
    assert snap["models"][0]["total_tokens"] == 7
    assert snap["models"][0]["avg_latency_ms"] == 100.0


# ---------------------------------------------------------------- provider construction
def test_router_from_settings_separates_hosted_and_self_hosted_deepseek():
    hosted = Settings(
        llm_base_url="", remote_llm_base_url="",
        deepseek_self_hosted=False, deepseek_api_key="ds-key",
        deepseek_api_base="https://api.deepseek.com/v1",
        deepseek_model="deepseek-chat",
    )
    r1 = ModelRouter.from_settings(hosted)
    names1 = r1.provider_names()
    assert names1 == ["deepseek"]
    p1 = r1.providers[0]
    assert isinstance(p1, DeepSeekProvider)
    assert p1.use_official_encoding is False
    assert p1.base_url == "https://api.deepseek.com/v1"
    assert p1.model == "deepseek-chat"

    self_hosted = Settings(
        llm_base_url="", remote_llm_base_url="",
        deepseek_self_hosted=True, deepseek_api_key="",
        deepseek_api_base="http://gpu-box:8000/v1",
        deepseek_model="deepseek-v3.2",
    )
    r2 = ModelRouter.from_settings(self_hosted)
    assert r2.provider_names() == ["deepseek-selfhosted"]
    p2 = r2.providers[0]
    assert p2.use_official_encoding is True
    assert p2.base_url == "http://gpu-box:8000/v1"
    assert p2.model == "deepseek-v3.2"
    assert p2.api_key == "local-token"  # self-hosted server expects any token

    # When self-hosted is enabled only the self-hosted provider is configured,
    # even if a hosted platform key is also present.
    both = Settings(
        llm_base_url="", remote_llm_base_url="",
        deepseek_self_hosted=True, deepseek_api_key="ds-key",
        deepseek_api_base="http://gpu-box:8000/v1",
    )
    assert ModelRouter.from_settings(both).provider_names() == ["deepseek-selfhosted"]


def test_router_from_settings_includes_remote_and_local():
    s = Settings(
        llm_base_url="http://127.0.0.1:8080/v1", llm_model="local-model",
        remote_llm_base_url="http://gpu:8000/v1", remote_llm_model="remote-model",
        provider_priority=("remote-openai-compatible", "local-llama-cpp"),
    )
    router = ModelRouter.from_settings(s)
    assert router.provider_names() == ["local-llama-cpp", "remote-openai-compatible"]
    assert [p.name for p in router._priority] == [
        "remote-openai-compatible", "local-llama-cpp"
    ]


def test_router_from_settings_requires_a_backend():
    s = Settings(llm_base_url="", remote_llm_base_url="", deepseek_api_key="",
                 deepseek_self_hosted=False)
    with pytest.raises(ModelError):
        ModelRouter.from_settings(s)


def test_provider_error_acceptance_is_never_retryable():
    assert ProviderError("x", retryable=True, accepted=True).retryable is False
    assert ProviderError("x").retryable is True
    assert ProviderError("x", retryable=False).retryable is False


# ---------------------------------------------------------------- error classification
def _http_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "http://backend.invalid/v1/chat"))


@pytest.mark.parametrize("exc_factory,retryable,accepted", [
    (lambda: __import__("openai").APITimeoutError(
        request=httpx.Request("POST", "http://backend.invalid")), True, False),
    (lambda: __import__("openai").APIConnectionError(
        request=httpx.Request("POST", "http://backend.invalid")), True, False),
    (lambda: __import__("openai").RateLimitError(
        "rate", response=_http_response(429), body=None), True, False),
    (lambda: __import__("openai").InternalServerError(
        "boom", response=_http_response(500), body=None), True, False),
    (lambda: __import__("openai").BadRequestError(
        "bad", response=_http_response(400), body=None), False, False),
    (lambda: __import__("openai").AuthenticationError(
        "auth", response=_http_response(401), body=None), False, False),
    (lambda: RuntimeError("unknown"), False, False),
])
def test_classify_retryability(exc_factory, retryable, accepted):
    err = OpenAICompatibleProvider._classify(exc_factory())
    assert err.retryable is retryable
    assert err.accepted is accepted


def test_classify_after_acceptance_is_never_retryable():
    err = OpenAICompatibleProvider._classify(TimeoutError("mid stream"), accepted=True)
    assert err.accepted is True
    assert err.retryable is False


# ---------------------------------------------------------------- DeepSeek fake HTTP
def _mock_client(captured, base_url, api_key, kind):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "path": request.url.path,
                         "body": body})
        if kind == "completions":
            return httpx.Response(200, json={
                "id": "cmpl-1", "object": "text_completion", "created": 0,
                "model": "deepseek-v3.2",
                "choices": [{"index": 0, "text": "Self-hosted reply",
                             "finish_reason": "stop", "logprobs": None}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2,
                          "total_tokens": 6},
            })
        return httpx.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0,
            "model": "deepseek-chat",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "Hosted reply"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                      "total_tokens": 5},
        })

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return AsyncOpenAI(base_url=base_url, api_key=api_key, http_client=http_client)


async def test_deepseek_self_hosted_sends_official_encoded_prompt_to_completions():
    provider = DeepSeekProvider(
        base_url="http://gpu-box.local:8000/v1", model="deepseek-v3.2",
        api_key="local-token", use_official_encoding=True,  # secret-scan: ignore
    )
    captured = []
    provider._client = _mock_client(captured, provider.base_url, "local-token",
                                    "completions")
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Say hi"},
    ]
    resp = await provider.chat(GenerationRequest(messages=messages,
                                                 config=GenerationConfig()))
    assert len(captured) == 1
    assert captured[0]["path"].endswith("/completions")
    assert "prompt" in captured[0]["body"]
    assert "messages" not in captured[0]["body"]
    assert captured[0]["body"]["prompt"] == encode_deepseek_v32(messages)
    assert resp.text == "Self-hosted reply"
    assert resp.provider == "deepseek-selfhosted"
    assert resp.model == "deepseek-v3.2"


async def test_deepseek_hosted_uses_chat_completions_without_raw_encoding():
    provider = DeepSeekProvider(
        base_url="http://hosted.local/v1", model="deepseek-chat",
        api_key="hosted-key", use_official_encoding=False,  # secret-scan: ignore
    )
    captured = []
    provider._client = _mock_client(captured, provider.base_url, "hosted-key",
                                    "chat")
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"}]
    resp = await provider.chat(GenerationRequest(messages=messages,
                                                 config=GenerationConfig()))
    assert len(captured) == 1
    assert captured[0]["path"].endswith("/chat/completions")
    assert captured[0]["body"]["messages"] == messages
    assert "prompt" not in captured[0]["body"]
    assert resp.text == "Hosted reply"
    assert resp.provider == "deepseek"


async def test_deepseek_self_hosted_stream_strips_special_tokens(monkeypatch):
    from models.inference.deepseek_provider import _EOS

    provider = DeepSeekProvider(
        base_url="http://gpu-box.local:8000/v1", model="deepseek-v3.2",
        use_official_encoding=True,
    )
    captured = {}

    async def fake_stream(prompt, config):
        captured["prompt"] = prompt
        yield "Hello "
        yield f"world{_EOS}"

    monkeypatch.setattr(provider, "complete_prompt_stream", fake_stream)
    messages = [{"role": "user", "content": "hi"}]
    tokens = [t async for t in provider.chat_stream(GenerationRequest(messages=messages))]
    assert "".join(tokens) == "Hello world"
    assert captured["prompt"] == encode_deepseek_v32(messages)


async def test_openai_compatible_provider_sends_sampling_extensions():
    provider = OpenAICompatibleProvider(base_url="http://local.local:8080/v1",
                                        model="local-model")
    captured = []
    provider._client = _mock_client(captured, provider.base_url, "local-no-key", "chat")
    req = GenerationRequest(
        messages=[{"role": "user", "content": "hi"}],
        config=GenerationConfig(max_tokens=77, temperature=0.1, top_p=0.8,
                                repeat_penalty=1.05, frequency_penalty=0.2,
                                presence_penalty=0.3, seed=7),
    )
    await provider.chat(req)
    body = captured[0]["body"]
    assert body["max_tokens"] == 77
    assert body["temperature"] == 0.1
    assert body["seed"] == 7
    assert body["frequency_penalty"] == 0.2
    assert body["presence_penalty"] == 0.3
    assert body["repeat_penalty"] == 1.05
