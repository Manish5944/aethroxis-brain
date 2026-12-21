"""
API security tests: auth/tenant resolution, non-local safety guard, CORS,
request-size limits, sanitized errors, rate limiting, audit logging, input
validation and memory/knowledge/conversation error contracts.

Uses the deterministic FakeProvider only where a successful chat is needed to
reach the security-relevant code path. No real model, no network.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from apps.api import main as api_main
from brain.core.exceptions import ModelError

pytestmark = pytest.mark.unit

FAKE_SHA = "0" * 64


@contextmanager
def _api(rt):
    """Point the FastAPI app at ``rt`` and yield a TestClient (no lifespan)."""
    previous = api_main.runtime
    api_main.runtime = rt
    api_main._rate_buckets.clear()
    try:
        yield TestClient(api_main.app)
    finally:
        api_main.runtime = previous
        api_main._rate_buckets.clear()


def _sse_events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


# =====================================================================
# Auth modes & tenant resolution
# =====================================================================
def test_auth_disabled_local_allows_requests_and_honors_tenant_header(runtime, fake_provider):
    rt = runtime(fake_provider)  # default: loopback host, no api key
    with _api(rt) as tc:
        health = tc.get("/api/v1/health").json()
        assert health["security"]["auth_mode"] == "disabled"
        assert health["security"]["errors"] == []
        assert any("authentication is disabled" in w for w in health["security"]["warnings"])
        # tenant header isolation is advertised in health for disabled auth on loopback.
        assert health["security"]["tenant_isolation_header"] is True
        assert tc.get("/api/v1/knowledge/domains").status_code == 200

        # X-Tenant-Id selects the tenant when auth is disabled (local only).
        up = tc.post(
            "/api/v1/knowledge/upload",
            headers={"X-Tenant-Id": "acme"},
            data={"domain": "coding"},
            files={"file": ("acme.md", b"# ACME\n\nAcme-only content.\n", "text/markdown")},
        )
        assert up.status_code == 200 and up.json()["tenant"] == "acme"
        assert tc.get("/api/v1/knowledge/documents").json()["documents"] == []
        acme_docs = tc.get("/api/v1/knowledge/documents", headers={"X-Tenant-Id": "acme"}).json()
        assert [d["source"] for d in acme_docs["documents"]] == ["acme.md"]

        # Header cannot escape the tenant namespace or smuggle invalid characters.
        for bad in ("bad tenant!", "../etc", "x" * 41, "tenant/slash"):
            r = tc.get("/api/v1/knowledge/domains", headers={"X-Tenant-Id": bad})
            assert r.status_code == 401
            assert "X-Tenant-Id" in r.json()["detail"]
        assert tc.get("/api/v1/knowledge/domains", headers={"X-Tenant-Id": "a" * 40}).status_code == 200

        # Disabling the header forces the default tenant even if a header is sent.
        rt.settings.allow_tenant_header = False
        r = tc.post(
            "/api/v1/knowledge/upload",
            headers={"X-Tenant-Id": "acme"},
            data={"domain": "coding"},
            files={"file": ("default.md", b"# Default\n\nDefault-tenant content.\n", "text/markdown")},
        )
        assert r.status_code == 200 and r.json()["tenant"] == "default"
        assert {d["source"] for d in tc.get("/api/v1/knowledge/documents").json()["documents"]} == {"default.md"}


def test_tenant_api_keys_take_precedence_and_never_leak_across_tenants(runtime, fake_provider):
    rt = runtime(
        fake_provider,
        api_key="ignored-single-key-123456",  # secret-scan: ignore
        tenant_api_keys=("acme=key-acme-0123456789", "beta=key-beta-0123456789"),
        allow_tenant_header=True,
    )
    with _api(rt) as tc:
        health = tc.get("/api/v1/health").json()
        assert health["security"]["auth_mode"] == "tenant-api-keys"
        # With real per-tenant keys, header-based tenancy is off.
        assert health["security"]["tenant_isolation_header"] is False
        assert health["security"]["errors"] == []

        # The single API key is not accepted once tenant keys are configured.
        r = tc.get("/api/v1/knowledge/domains", headers={"X-API-Key": "ignored-single-key-123456"})
        assert r.status_code == 401
        # Headers cannot override the tenant derived from the key.
        acme = {"X-API-Key": "key-acme-0123456789", "X-Tenant-Id": "beta"}
        up = tc.post(
            "/api/v1/knowledge/upload", headers=acme, data={"domain": "coding"},
            files={"file": ("acme.md", b"# ACME\n\nSecret ACME notes.\n", "text/markdown")},
        )
        assert up.status_code == 200 and up.json()["tenant"] == "acme"
        assert tc.get("/api/v1/knowledge/documents", headers=acme).json()["documents"][0]["source"] == "acme.md"
        r = tc.get(
            "/api/v1/knowledge/documents",
            headers={"Authorization": "Bearer key-beta-0123456789"},
        )
        assert r.status_code == 200 and r.json()["documents"] == []
        # Bearer token works for a tenant key too.
        r = tc.get(
            "/api/v1/knowledge/documents",
            headers={"Authorization": "Bearer key-acme-0123456789"},
        )
        assert r.status_code == 200 and len(r.json()["documents"]) == 1
        # Empty key header does not bypass.
        assert tc.get("/api/v1/knowledge/domains", headers={"X-API-Key": ""}).status_code == 401
        assert tc.get("/api/v1/knowledge/domains", headers={"Authorization": "Bearer "}).status_code == 401
        assert tc.get("/api/v1/knowledge/domains", headers={"Authorization": "Basic abc"}).status_code == 401


def test_single_key_requires_valid_key_and_validates_tenant_header(runtime, fake_provider):
    key = "single-secret-key-0123456789"
    rt = runtime(fake_provider, api_key=key, allow_tenant_header=True)
    with _api(rt) as tc:
        assert tc.get("/api/v1/knowledge/domains").status_code == 401
        # An auth failure is logged without the supplied credential.
        wrong_key = "WRONG-KEY-DO-NOT-LOG-0123456789"
        assert tc.get("/api/v1/knowledge/domains", headers={"X-API-Key": wrong_key}).status_code == 401
        audit_text = Path(rt.settings.audit_log).read_text(encoding="utf-8")
        assert "auth_failed" in audit_text
        assert wrong_key not in audit_text and key not in audit_text
        events = [json.loads(line) for line in audit_text.splitlines()]
        failed = [e for e in events if e["event"] == "auth_failed"]
        assert failed and failed[0]["path"] == "/api/v1/knowledge/domains"
        assert "client" in failed[0]

        # Valid key + default tenant.
        assert tc.get("/api/v1/knowledge/domains", headers={"X-API-Key": key}).status_code == 200
        # Invalid X-Tenant-Id rejected even with a valid key.
        r = tc.get("/api/v1/knowledge/domains", headers={"X-API-Key": key, "X-Tenant-Id": "bad tenant!"})
        assert r.status_code == 401 and "X-Tenant-Id" in r.json()["detail"]
        assert tc.get("/api/v1/knowledge/domains", headers={"Authorization": f"Bearer {key}"}).status_code == 200
        health = tc.get("/api/v1/health").json()
        assert any("X-Tenant-Id" in w for w in health["security"]["warnings"])


# =====================================================================
# Non-local safety guard & startup refusal
# =====================================================================
def test_non_local_without_auth_is_guarded_and_reported(runtime, fake_provider):
    rt = runtime(
        fake_provider, api_host="0.0.0.0", api_key="", tenant_api_keys=(),
        require_auth_non_local=True,
    )
    assert rt.settings.security_errors()
    assert "non-local host '0.0.0.0'" in rt.settings.security_errors()[0]
    with _api(rt) as tc:
        for method, path, kwargs in [
            ("get", "/api/v1/knowledge/domains", {}),
            ("get", "/api/v1/models", {}),
            ("get", "/api/v1/conversations", {}),
            ("get", "/api/v1/memory/user", {}),
            ("post", "/api/v1/chat", {"json": {"message": "hi"}}),
            ("post", "/api/v1/chat/stream", {"json": {"message": "hi"}}),
            ("post", "/api/v1/knowledge/index", {"json": {"domain": "coding"}}),
        ]:
            r = getattr(tc, method)(path, **kwargs)
            assert r.status_code == 503, (method, path, r.status_code)
            assert "authentication configuration is unsafe" in r.json()["detail"]
        # Even supplying an arbitrary key must not make it usable.
        r = tc.get("/api/v1/knowledge/domains", headers={"X-API-Key": "anything"})
        assert r.status_code == 503
        # Liveness and health stay reachable and report the misconfiguration honestly.
        assert tc.get("/api/v1/live").status_code == 200
        health = tc.get("/api/v1/health").json()
        assert health["security"]["auth_mode"] == "disabled"
        assert any("0.0.0.0" in e for e in health["security"]["errors"])


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::"])
def test_lifespan_refuses_to_start_insecure_non_local_binding(make_settings, monkeypatch, host):
    settings = make_settings(api_host=host, api_key="", tenant_api_keys=(), require_auth_non_local=True)
    monkeypatch.setattr(api_main, "get_settings", lambda reload=False: settings)
    previous_runtime = api_main.runtime
    previous_error = getattr(api_main.app.state, "startup_error", None)
    try:
        with pytest.raises(RuntimeError, match="Refusing to serve on non-local host"):
            with TestClient(api_main.app):
                pass  # pragma: no cover - lifespan must refuse
        assert api_main.runtime is None
        assert "Refusing to serve on non-local host" in api_main.app.state.startup_error
    finally:
        api_main.runtime = previous_runtime
        api_main.app.state.startup_error = previous_error


def test_lifespan_keeps_api_up_when_no_model_backend_is_available(make_settings, monkeypatch):
    settings = make_settings()
    monkeypatch.setattr(api_main, "get_settings", lambda reload=False: settings)
    def no_backend(*args, **kwargs):
        raise ModelError("no inference backend configured or reachable")

    class _FakeRuntime:
        def __init__(self, s):
            raise ModelError("no inference backend configured or reachable")

    monkeypatch.setattr(api_main, "Runtime", _FakeRuntime)
    previous_runtime = api_main.runtime
    previous_error = getattr(api_main.app.state, "startup_error", None)
    try:
        with TestClient(api_main.app) as tc:
            assert api_main.runtime is None
            assert "no inference backend" in api_main.app.state.startup_error
            live = tc.get("/api/v1/live")
            assert live.status_code == 200
            health = tc.get("/api/v1/health")
            assert health.status_code == 200
            body = health.json()
            assert body["status"] == "unavailable"
            assert "no inference backend" in body["error"]
            r = tc.get("/api/v1/models")
            assert r.status_code == 503 and "no inference backend" in r.json()["detail"]
            r = tc.post("/api/v1/chat", json={"message": "hello"})
            assert r.status_code == 503 and "no inference backend" in r.json()["detail"]
            r = tc.post("/api/v1/chat/stream", json={"message": "hello"})
            assert r.status_code == 503
    finally:
        api_main.runtime = previous_runtime
        api_main.app.state.startup_error = previous_error


def test_runtime_missing_returns_honest_503():
    previous_runtime = api_main.runtime
    previous_error = getattr(api_main.app.state, "startup_error", None)
    api_main.runtime = None
    api_main.app.state.startup_error = "runtime not initialised (test)"
    try:
        tc = TestClient(api_main.app)
        assert tc.get("/api/v1/live").status_code == 200
        h = tc.get("/api/v1/health").json()
        assert h["status"] == "unavailable" and "test" in h["error"]
        r = tc.get("/api/v1/knowledge/domains")
        assert r.status_code == 503 and "test" in r.json()["detail"]
    finally:
        api_main.runtime = previous_runtime
        api_main.app.state.startup_error = previous_error


# =====================================================================
# CORS
# =====================================================================
def test_cors_allows_only_configured_origins_and_handles_preflight(runtime, fake_provider):
    rt = runtime(fake_provider, cors_origins=("http://localhost:8000",))
    with _api(rt) as tc:
        allowed = {"Origin": "http://localhost:8000"}
        r = tc.get("/api/v1/live", headers=allowed)
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == "http://localhost:8000"
        assert "Origin" in r.headers.get("vary", "")

        # Disallowed origin gets no CORS permission header.
        r = tc.get("/api/v1/live", headers={"Origin": "http://evil.example"})
        assert r.status_code == 200
        assert "access-control-allow-origin" not in r.headers
        # No Origin -> no CORS header.
        assert "access-control-allow-origin" not in tc.get("/api/v1/live").headers

        # Preflight from allowed origin is answered by the middleware.
        pre = tc.options(
            "/api/v1/chat",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-API-Key, Content-Type",
            },
        )
        assert pre.status_code == 204
        assert pre.headers["access-control-allow-origin"] == "http://localhost:8000"
        assert "POST" in pre.headers["access-control-allow-methods"]
        assert pre.headers["access-control-allow-headers"] == "X-API-Key, Content-Type"
        assert pre.headers["access-control-max-age"] == "600"
        # Default allow-headers when the browser does not request specific ones.
        pre2 = tc.options(
            "/api/v1/chat",
            headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "POST"},
        )
        assert pre2.status_code == 204
        assert "X-API-Key" in pre2.headers["access-control-allow-headers"]

        # Preflight from disallowed origin is not granted.
        bad = tc.options(
            "/api/v1/chat",
            headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert bad.status_code != 204
        assert "access-control-allow-origin" not in bad.headers

        # Explicit wildcard is opt-in, echoed as '*' and flagged in health warnings.
        rt.settings.cors_origins = ("*",)
        r = tc.get("/api/v1/live", headers={"Origin": "http://anything.example"})
        assert r.headers.get("access-control-allow-origin") == "*"
        assert any("CORS" in w for w in rt.settings.security_warnings())
        health = tc.get("/api/v1/health").json()
        assert any("CORS" in w for w in health["security"]["warnings"])


# =====================================================================
# Request body size limits
# =====================================================================
def test_request_size_limit_rejects_declared_and_streamed_oversized_bodies(runtime, fake_provider):
    rt = runtime(fake_provider, max_request_bytes=1024)
    with _api(rt) as tc:
        # Small request succeeds.
        ok = tc.post("/api/v1/chat", json={"message": "hello there"})
        assert ok.status_code == 200

        # Content-Length above the limit is rejected before parsing.
        big = tc.post("/api/v1/chat", json={"message": "x" * 2000})
        assert big.status_code == 413
        assert big.json() == {"detail": "request body too large"}

        # Chunked/streamed body without Content-Length is cut off while reading.
        chunks = iter([b'{"message": "', b"y" * 800, b"z" * 800, b'"}'])
        streamed = tc.post(
            "/api/v1/chat",
            content=chunks,
            headers={"Content-Type": "application/json"},
        )
        assert streamed.status_code == 413
        assert streamed.json() == {"detail": "request body too large"}

        # Validation still applies below the size limit.
        assert tc.post("/api/v1/chat", json={"message": ""}).status_code == 422
        assert tc.post("/api/v1/chat", json={"message": "x" * 500}).status_code == 200


def test_upload_size_limits_and_empty_file(client):
    c, rt, _ = client  # max_upload_mb = 1
    # Empty file -> 400 from the endpoint.
    r = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
               files={"file": ("empty.txt", b"", "text/plain")})
    assert r.status_code == 400 and "empty file" in r.json()["detail"]
    # Oversize file (> max_upload_mb) but under the transport allowance -> endpoint 413.
    r = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
               files={"file": ("big.txt", b"a" * (1024 * 1024 + 1), "text/plain")})
    assert r.status_code == 413 and "exceeds 1 MB" in r.json()["detail"]
    # Transport allowance is max_upload + 2 MB; larger multipart bodies are cut by middleware.
    r = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
               files={"file": ("huge.txt", b"a" * (3 * 1024 * 1024 + 10), "text/plain")})
    assert r.status_code == 413 and r.json() == {"detail": "request body too large"}
    # Missing file / domain -> 422 validation error.
    assert c.post("/api/v1/knowledge/upload", data={"domain": "coding"}).status_code == 422
    assert c.post("/api/v1/knowledge/upload",
                  files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 422
    assert rt.ingestion.list_documents() == []


# =====================================================================
# Sanitized errors, timeouts, streaming errors
# =====================================================================
def test_chat_errors_are_sanitized_and_mapped_to_honest_status_codes(runtime, fake_provider, monkeypatch):
    rt = runtime(fake_provider)
    with _api(rt) as tc:
        async def boom(*args, **kwargs):
            raise RuntimeError("secret internal path C:\\Users\\admin\\.env token=abc123")

        monkeypatch.setattr(rt.engine, "answer", boom)
        r = tc.post("/api/v1/chat", json={"message": "hello"})
        assert r.status_code == 500
        assert r.json() == {"detail": "internal error while answering the request"}
        assert "secret" not in r.text and ".env" not in r.text
        assert "internal error" in r.text
        monkeypatch.undo()

        async def bad_value(*args, **kwargs):
            raise ValueError("domain is not valid")

        monkeypatch.setattr(rt.engine, "answer", bad_value)
        r = tc.post("/api/v1/chat", json={"message": "hello"})
        assert r.status_code == 400 and r.json() == {"detail": "domain is not valid"}
        monkeypatch.undo()

        async def model_down(*args, **kwargs):
            raise ModelError("no healthy inference backend available")

        monkeypatch.setattr(rt.engine, "answer", model_down)
        r = tc.post("/api/v1/chat", json={"message": "hello"})
        assert r.status_code == 503 and "no healthy inference backend" in r.json()["detail"]
        monkeypatch.undo()
        audit_text = Path(rt.settings.audit_log).read_text(encoding="utf-8")
        events = [json.loads(line) for line in audit_text.splitlines()]
        assert any(e["event"] == "chat_unavailable" for e in events)
        assert any(e["event"] == "chat_error" for e in events)


def test_chat_timeout_returns_504(runtime, fake_provider, monkeypatch):
    rt = runtime(fake_provider, request_timeout_seconds=1.0)

    async def slow(*args, **kwargs):
        await api_main.asyncio.sleep(3.0)
        raise AssertionError("slow answer should have been cancelled")

    monkeypatch.setattr(rt.engine, "answer", slow)
    with _api(rt) as tc:
        r = tc.post("/api/v1/chat", json={"message": "hello"})
        assert r.status_code == 504
        assert "timed out" in r.json()["detail"]
    events = [json.loads(line) for line in Path(rt.settings.audit_log).read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "chat_timeout" for e in events)


def test_stream_errors_are_sanitized_events(runtime, fake_provider, monkeypatch):
    rt = runtime(fake_provider)

    async def broken_stream(*args, **kwargs):
        raise RuntimeError("internal stack trace secret")
        yield {}  # pragma: no cover

    monkeypatch.setattr(rt.engine, "answer_stream", broken_stream)
    with _api(rt) as tc:
        r = tc.post("/api/v1/chat/stream", json={"message": "hello"})
        assert r.status_code == 200
        events = _sse_events(r.text)
        assert events == [{"type": "error", "detail": "internal error while streaming the answer"}]
        assert "secret" not in r.text
    monkeypatch.undo()

    async def model_error_stream(*args, **kwargs):
        raise ModelError("no backend is healthy right now")
        yield {}  # pragma: no cover

    monkeypatch.setattr(rt.engine, "answer_stream", model_error_stream)
    with _api(rt) as tc:
        r = tc.post("/api/v1/chat/stream", json={"message": "hello"})
        events = _sse_events(r.text)
        assert len(events) == 1 and events[0]["type"] == "error"
        assert "no backend is healthy right now" in events[0]["detail"]


# =====================================================================
# Rate limiting
# =====================================================================
def test_rate_limit_http_429_and_audit(client, monkeypatch):
    c, rt, _ = client
    rt.settings.rate_limit_per_minute = 1
    api_main._rate_buckets.clear()
    try:
        assert c.get("/api/v1/knowledge/domains").status_code == 200
        r = c.get("/api/v1/knowledge/domains")
        assert r.status_code == 429
        assert "Rate limit exceeded (1 requests/minute)" in r.json()["detail"]
        events = [json.loads(line) for line in Path(rt.settings.audit_log).read_text(encoding="utf-8").splitlines()]
        assert any(e["event"] == "rate_limited" for e in events)
        # /live has no guard, so liveness probes are never rate limited.
        for _ in range(5):
            assert c.get("/api/v1/live").status_code == 200
    finally:
        api_main._rate_buckets.clear()
        rt.settings.rate_limit_per_minute = 1000


def test_rate_limit_bucket_window_expiry_and_pruning():
    import time

    api_main._rate_buckets.clear()
    try:
        api_main._check_rate_limit("client-a", 2)
        api_main._check_rate_limit("client-a", 2)
        with pytest.raises(HTTPException) as exc:
            api_main._check_rate_limit("client-a", 2)
        assert exc.value.status_code == 429
        # Other clients have independent buckets.
        api_main._check_rate_limit("client-b", 1)
        # Sliding 60-second window: age the stored stamps past 60s and client-a may proceed again.
        api_main._rate_buckets["client-a"] = [t - 61.0 for t in api_main._rate_buckets["client-a"]]
        api_main._check_rate_limit("client-a", 2)
        assert len(api_main._rate_buckets["client-a"]) == 1

        # Stale keys are pruned once the table grows beyond 5000 entries.
        api_main._rate_buckets.clear()
        now = time.time()
        for i in range(5001):
            api_main._rate_buckets[f"stale-{i}"] = [now - 120.0]
        api_main._rate_buckets["fresh-client"] = [now]
        api_main._check_rate_limit("new-client", 5)
        assert "new-client" in api_main._rate_buckets
        assert "fresh-client" in api_main._rate_buckets
        assert "stale-0" not in api_main._rate_buckets
        assert len(api_main._rate_buckets) == 2
    finally:
        api_main._rate_buckets.clear()


# =====================================================================
# Input validation & endpoint error contracts
# =====================================================================
def test_chat_validation_rejects_bad_profile_provider_and_project(client):
    c, rt, _ = client
    # Unknown provider -> 400 with the configured provider names.
    r = c.post("/api/v1/chat", json={"message": "hi", "provider": "does-not-exist"})
    assert r.status_code == 400
    assert "unknown provider" in r.json()["detail"]
    assert "fake-test-provider" in r.json()["detail"]
    # Invalid profile -> 422 before hitting the engine.
    r = c.post("/api/v1/chat", json={"message": "hi", "profile": "wizard"})
    assert r.status_code == 422
    # Invalid project id -> 422.
    for bad in ("bad id!", "../escape", "x" * 65, "a/b"):
        r = c.post("/api/v1/chat", json={"message": "hi", "project_id": bad})
        assert r.status_code == 422, bad
    # Domain validation is case sensitive (no implicit coercion).
    assert c.post("/api/v1/chat", json={"message": "hi", "domain": "CODING"}).status_code == 422
    # Valid explicit provider and profile still work.
    ok = c.post("/api/v1/chat", json={
        "message": "hello", "provider": "fake-test-provider", "profile": "coding",
    })
    assert ok.status_code == 200 and ok.json()["provider"] == "fake-test-provider"
    # A blank provider is normalized to "auto".
    ok2 = c.post("/api/v1/chat", json={"message": "hello", "provider": "   "})
    assert ok2.status_code == 200
    # Stream endpoint has the same unknown-provider check.
    assert c.post("/api/v1/chat/stream",
                  json={"message": "hi", "provider": "nope"}).status_code == 400


def test_memory_endpoints_validate_inputs_and_refuse_secrets(client):
    c, rt, _ = client
    # Preference keys are validated by pydantic.
    r = c.put("/api/v1/memory/user", json={"key": "bad key!", "value": "x"})
    assert r.status_code == 422
    assert c.put("/api/v1/memory/user", json={"key": "k" * 65, "value": "x"}).status_code == 422
    # Secrets (by key or by value shape) are refused with 400 and not stored.
    for key, value in [
        ("api_key", "abc"),
        ("password", "hunter2"),
        ("openai_token", "anything"),
        ("notes", "password=hunter2"),  # secret-scan: ignore (negative test data)
        ("notes", "sk-abcdefghijklmnop1234567890"),  # secret-scan: ignore (fake)
    ]:
        r = c.put("/api/v1/memory/user", json={"key": key, "value": value})
        assert r.status_code == 400, (key, value)
    assert c.get("/api/v1/memory/user").json()["preferences"] == {}
    # Safe value works; get/update/delete round trip.
    r = c.put("/api/v1/memory/user", json={"key": "language", "value": "hi"})
    assert r.status_code == 200 and r.json()["preferences"] == {"language": "hi"}
    assert c.delete("/api/v1/memory/user/language").status_code == 200
    assert c.delete("/api/v1/memory/user/language").status_code == 404
    assert c.put("/api/v1/memory/user", json={"key": "theme", "value": "dark"}).status_code == 200
    assert c.delete("/api/v1/memory/user").json() == {"deleted": "all"}
    assert c.get("/api/v1/memory/user").json()["preferences"] == {}

    # Project id validation on path params -> 400.
    for bad in ("bad%20id!", "bad$id", "-leading", "a" * 65):
        assert c.get(f"/api/v1/memory/projects/{bad}").status_code == 400
        assert c.put(f"/api/v1/memory/projects/{bad}/config",
                     json={"key": "language", "value": "en"}).status_code == 400
        assert c.post(f"/api/v1/memory/projects/{bad}/decisions",
                      json={"title": "d"}).status_code == 400
        assert c.delete(f"/api/v1/memory/projects/{bad}").status_code == 400
    # Unknown project returns an empty structure and delete -> 404.
    r = c.get("/api/v1/memory/projects/unknown-project")
    assert r.status_code == 200
    assert c.delete("/api/v1/memory/projects/unknown-project").status_code == 404
    # Secret-looking project config is refused too.
    r = c.put("/api/v1/memory/projects/proj-1/config", json={"key": "token", "value": "abc"})
    assert r.status_code == 400
    # Valid decision round trip.
    r = c.post("/api/v1/memory/projects/proj-1/decisions", json={
        "title": "Use SQLite", "description": "No server dependency", "tags": ["db"],
    })
    assert r.status_code == 200
    assert c.get("/api/v1/memory/projects/proj-1").json()["decisions"][0]["title"] == "Use SQLite"
    assert c.delete("/api/v1/memory/projects/proj-1").json() == {"deleted": "proj-1"}

    # Working context requires an existing conversation in the caller tenant.
    assert c.get("/api/v1/memory/working?conversation_id=conv_missing").status_code == 404
    assert c.delete("/api/v1/memory/working?conversation_id=conv_missing").status_code == 404
    assert c.get("/api/v1/memory/working").status_code == 422
    created = c.post("/api/v1/chat", json={"message": "hello"}).json()
    cid = created["conversation_id"]
    assert c.get(f"/api/v1/memory/working?conversation_id={cid}").status_code == 200
    assert c.delete(f"/api/v1/memory/working?conversation_id={cid}").status_code == 200


def test_knowledge_endpoints_error_contracts(client):
    c, rt, _ = client
    # Unknown documents / domains.
    assert c.delete("/api/v1/knowledge/documents/coding/missing.md").status_code == 404
    assert c.delete("/api/v1/knowledge/documents/not-a-domain/x.md").status_code == 400
    assert c.get("/api/v1/knowledge/documents?domain=not-a-domain").status_code == 400
    assert c.post("/api/v1/knowledge/index", json={"domain": "general"}).status_code == 400
    assert c.post("/api/v1/knowledge/cleanup", json={"domain": "general"}).status_code == 400
    # Cleanup with no body cleans all domains for this tenant.
    r = c.post("/api/v1/knowledge/cleanup")
    assert r.status_code == 200 and r.json()["status"] == "done"
    r = c.post("/api/v1/knowledge/cleanup", json={"domain": "coding"})
    assert r.status_code == 200 and r.json()["status"] == "done"

    # Uploaded document can be listed, then deleted via path with nested source name.
    up = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
                files={"file": ("doc.md", b"# Doc\n\nDeletable document body.\n", "text/markdown")})
    assert up.status_code == 200 and up.json()["status"] == "indexed"
    docs = c.get("/api/v1/knowledge/documents?domain=coding").json()["documents"]
    assert [d["source"] for d in docs] == ["doc.md"]
    d = c.delete("/api/v1/knowledge/documents/coding/doc.md")
    assert d.status_code == 200 and d.json()["status"] == "deleted"
    assert c.delete("/api/v1/knowledge/documents/coding/doc.md").status_code == 404
    # Duplicate upload is reported (200) with status "duplicate", not an error.
    data = b"# Dup\n\nDuplicate upload body.\n"
    assert c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
                  files={"file": ("dup.md", data, "text/markdown")}).json()["status"] == "indexed"
    dup = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
                 files={"file": ("dup-copy.md", data, "text/markdown")})
    assert dup.status_code == 200 and dup.json()["status"] == "duplicate"

    # Conversations error contract.
    assert c.get("/api/v1/conversations/conv_missing").status_code == 404
    assert c.delete("/api/v1/conversations/conv_missing").status_code == 404


def test_audit_log_truncates_long_values_and_ignores_unwritable_path(runtime, fake_provider, tmp_path):
    rt = runtime(fake_provider)
    with _api(rt) as tc:
        api_main.audit("custom_event", long_value="v" * 500, short="ok", number=7)
        r = tc.post("/api/v1/chat", json={"message": "hello"})
        assert r.status_code == 200
    log = Path(rt.settings.audit_log)
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    custom = next(e for e in events if e["event"] == "custom_event")
    assert custom["long_value"] == "v" * 200 + "..."
    assert custom["short"] == "ok" and custom["number"] == 7 and "ts" in custom
    chat = next(e for e in events if e["event"] == "chat")
    # Only metadata is logged for chats, never the user message or the answer.
    assert "message" not in chat and "answer" not in chat
    assert "hello" not in json.dumps(chat)
    # A broken audit path must never break the request.
    rt.settings.audit_log = str(tmp_path)  # a directory -> open() fails
    with _api(rt) as tc:
        assert tc.post("/api/v1/chat", json={"message": "hello"}).status_code == 200
        assert tc.get("/api/v1/knowledge/domains").status_code == 200


def test_upload_storage_failure_is_sanitized_and_leaves_no_partial_file(client, monkeypatch):
    c, rt, _ = client
    import knowledge.ingestion.pipeline as pipeline_mod

    secret_path = str(Path(rt.settings.documents_root) / "coding" / "documents" / "doc.md")

    def fail_replace(src, dst):
        raise OSError(28, "No space left on device", secret_path)

    with monkeypatch.context() as m:
        m.setattr(pipeline_mod.os, "replace", fail_replace)
        r = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
                   files={"file": ("doc.md", b"# Long\n\nLong filename body.\n", "text/markdown")})
    assert r.status_code == 400
    detail = r.json()["detail"]
    # Only a short, generic reason is returned - never the server-side storage path.
    assert detail == "could not store upload: OSError: No space left on device"
    assert secret_path not in detail and "documents" not in detail
    # The temp file from the failed write was cleaned up; nothing was indexed.
    domain_dir = rt.ingestion.domain_dir("coding")
    assert not domain_dir.exists() or list(domain_dir.iterdir()) == []
    assert rt.ingestion.list_documents() == []
    assert rt.vectors.count_ids("coding") == 0


def test_safe_filename_truncation_keeps_the_extension(runtime):
    rt = runtime()
    sf = rt.ingestion.safe_filename
    long_name = sf("x" * 400 + ".md")
    assert len(long_name) <= 180 and long_name.endswith(".md")
    long_pdf = sf("report " * 80 + ".pdf")
    assert len(long_pdf) <= 180 and long_pdf.endswith(".pdf")
    no_ext = sf("y" * 400)
    assert no_ext == "y" * 180
