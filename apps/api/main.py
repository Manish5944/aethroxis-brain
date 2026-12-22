"""
Aethroxis Brain - FastAPI application

Endpoints
---------
POST   /api/v1/chat                          ask a question (grounded, cited)
POST   /api/v1/chat/stream                   same, server-sent events
POST   /api/v1/knowledge/upload              upload a file into one domain (tenant-scoped)
POST   /api/v1/knowledge/index               (re)index one domain (tenant-scoped)
GET    /api/v1/knowledge/domains             per-domain document / chunk / vector counts
GET    /api/v1/knowledge/documents           list indexed documents (tenant-scoped)
DELETE /api/v1/knowledge/documents/{domain}/{source}
POST   /api/v1/knowledge/cleanup             remove orphan vectors / metadata rows
GET    /api/v1/models                        configured backends, profiles, usage
GET    /api/v1/health                        honest system health + components
GET    /api/v1/conversations                 list conversations (tenant-scoped)
GET    /api/v1/conversations/{id}            one conversation with messages
DELETE /api/v1/conversations/{id}            delete a conversation
GET    /api/v1/memory/user                   user-approved preferences
PUT    /api/v1/memory/user                   set a preference (refuses secrets)
DELETE /api/v1/memory/user                   delete all preferences
DELETE /api/v1/memory/user/{key}             delete one preference
GET    /api/v1/memory/projects/{project_id}  project memory (config + decisions)
PUT    /api/v1/memory/projects/{project_id}/config
POST   /api/v1/memory/projects/{project_id}/decisions
DELETE /api/v1/memory/projects/{project_id}
GET    /api/v1/memory/working?conversation_id=...
DELETE /api/v1/memory/working?conversation_id=...
GET    /api/v1/live                          liveness probe (no auth, no model)

Design notes
------------
* No mock model in the runtime path. If no inference backend answers, the API
  returns 503 with an actionable message instead of fake text.
* Three knowledge domains are physically separated per tenant: separate
  folders, separate Qdrant collections, tenant/domain columns on every row and
  mandatory domain + tenant filters on every query.
* Auth: API_SECRET_KEY (single key, optional X-Tenant-Id) or TENANT_API_KEYS
  ("tenant=key,..."). When auth is disabled the server only starts on a
  loopback host unless REQUIRE_AUTH_NON_LOCAL=false; /health reports warnings.
* CORS origins are explicitly configurable (default: localhost UI only).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.datastructures import Headers, MutableHeaders

from brain.conversation_engine import ConversationEngine
from brain.core.config_manager import Settings, get_settings
from brain.core.exceptions import ModelError, VectorStoreError
from brain.model_router import ModelRouter
from knowledge.embeddings import EmbeddingService
from knowledge.ingestion import IngestionPipeline, VALID_DOMAINS
from knowledge.metadata_store import MetadataStore
from knowledge.retrieval import Retriever
from knowledge.vector_store import VectorStore
from memory.manager import MemoryManager
from models.registry.profiles import PROFILES, list_profiles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("aethroxis.api")

_TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


# --------------------------------------------------------------------------
# Runtime container
# --------------------------------------------------------------------------
class Runtime:
    """Holds every long-lived service. Created once on startup."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.started_at = time.time()
        # Router first: if no backend can be configured, ModelError is raised
        # before any storage lock is taken.
        self.router = ModelRouter.from_settings(settings)
        self.metadata = MetadataStore(settings.metadata_db)
        self.vectors = VectorStore(settings.vector_dir, settings.embed_dim)
        self.embedder = EmbeddingService(settings)
        self.ingestion = IngestionPipeline(
            self.embedder,
            self.vectors,
            self.metadata,
            settings.documents_root,
            max_upload_mb=settings.max_upload_mb,
        )
        self.retriever = Retriever(
            self.embedder,
            self.vectors,
            self.metadata,
            top_k=settings.retrieval_top_k,
            candidates=settings.retrieval_candidates,
            min_vector_score=settings.min_vector_score,
            reranker_name=settings.reranker,
            rerank_alpha=settings.rerank_alpha,
        )
        self.memory = MemoryManager(settings)
        # Real Hugging Face integration, built inside the existing Runtime and
        # reusing the existing embedder + shared vector store. Construction is
        # offline/fast: MCP connects only on an explicit request.
        self.hf_manager = None
        self.hf_error: Optional[str] = None
        try:
            from hf_integration import create_hf_manager

            self.hf_manager = create_hf_manager(
                settings, embedder=self.embedder, vectors=self.vectors
            )
        except Exception as exc:  # noqa: BLE001
            self.hf_error = f"{type(exc).__name__}: {exc}"[:400]
            logger.warning("Hugging Face integration unavailable: %s", self.hf_error)
        self.engine = ConversationEngine(
            self.router, self.retriever, self.metadata, settings, memory=self.memory,
            hf_manager=self.hf_manager,
        )

    def hf_health_summary(self) -> Dict[str, Any]:
        if self.hf_manager is None:
            return {
                "enabled": False, "status": "unavailable",
                "error": getattr(self, "hf_error", "not constructed"),
            }
        try:
            status = self.hf_manager.get_status()
            mcp = status.get("mcp") or {}
            systems = {
                name: {
                    "initialized": bool(info.get("initialized")),
                    "last_error": info.get("last_error"),
                }
                for name, info in (status.get("systems") or {}).items()
                if isinstance(info, dict)
            }
            summary = status.get("summary") or {}
            return {
                "enabled": True,
                "status": status.get("status"),
                "mcp": {
                    "connected": bool(mcp.get("connected")),
                    "protocol_connected": bool(mcp.get("protocol_connected")),
                    "tools_discovered": bool(mcp.get("tools_discovered")),
                    "tool_count": int(mcp.get("tool_count") or 0),
                    "auth_mode": mcp.get("auth_mode"),
                    "endpoint": mcp.get("endpoint"),
                    "anonymous_fallback": bool(mcp.get("anonymous_fallback")),
                },
                "systems": systems,
                "last_sync_at": status.get("last_sync_at"),
                "last_error": status.get("last_error"),
                "ingestions": len(summary.get("ingestions") or []),
                "indexed_datasets": len(summary.get("indexed_datasets") or []),
                "training_jobs": len(summary.get("training_jobs") or []),
                "training_enabled": bool(summary.get("training_enabled")),
            }
        except Exception as exc:  # noqa: BLE001
            return {"enabled": True, "status": "error",
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    async def model_health(self) -> Dict[str, Any]:
        try:
            return await self.router.health()
        except Exception as exc:  # noqa: BLE001
            return {"error": {"healthy": False, "kind": "error", "base_url": "",
                              "model": "", "latency_ms": 0.0, "requests": 0,
                              "errors": 0, "error": type(exc).__name__}}

    def close(self) -> None:
        try:
            if getattr(self, "hf_manager", None) is not None:
                try:
                    self.hf_manager.shutdown()
                except Exception:  # noqa: BLE001
                    logger.warning("Hugging Face manager shutdown failed", exc_info=True)
        finally:
            try:
                self.vectors.close()
            finally:
                self.metadata.close()


runtime: Optional[Runtime] = None


def get_runtime() -> Runtime:
    if runtime is None:
        detail = getattr(app.state, "startup_error", None) or "Runtime is still starting up"
        raise HTTPException(status_code=503, detail=detail)
    return runtime


# --------------------------------------------------------------------------
# ASGI middlewares: explicit CORS, request body size limit
# --------------------------------------------------------------------------
def _active_settings() -> Settings:
    return runtime.settings if runtime is not None else get_settings()


def _origin_allowed(allowed: List[str], origin: str) -> bool:
    if "*" in allowed:
        return True
    return origin in allowed


class DynamicCORSMiddleware:
    """CORS driven by runtime settings (no hard-coded ``*`` in production)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings = _active_settings()
        allowed = settings.cors_origins_list
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        if not origin or not _origin_allowed(allowed, origin):
            await self.app(scope, receive, send)
            return
        allow_value = "*" if "*" in allowed else origin
        method = scope.get("method", "GET")
        if method == "OPTIONS" and headers.get("access-control-request-method"):
            req_headers = headers.get("access-control-request-headers") or (
                "Authorization, Content-Type, X-API-Key, X-Tenant-Id"
            )
            resp_headers = [
                ("access-control-allow-origin", allow_value),
                ("access-control-allow-methods", "GET, POST, PUT, DELETE, OPTIONS"),
                ("access-control-allow-headers", req_headers),
                ("access-control-max-age", "600"),
                ("vary", "Origin"),
                ("content-length", "0"),
            ]
            await send({
                "type": "http.response.start",
                "status": 204,
                "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in resp_headers],
            })
            await send({"type": "http.response.body", "body": b""})
            return

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                hdrs = MutableHeaders(scope=message)
                hdrs["access-control-allow-origin"] = allow_value
                hdrs["vary"] = "Origin"
                hdrs["access-control-expose-headers"] = "Content-Type"
            await send(message)

        await self.app(scope, receive, send_wrapper)


class _BodyTooLarge(Exception):
    pass


class RequestSizeLimitMiddleware:
    """Reject oversized request bodies (separate larger allowance for uploads)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings = _active_settings()
        path = (scope.get("path") or "").rstrip("/")
        is_upload = path == "/api/v1/knowledge/upload"
        if is_upload:
            limit = int(settings.max_upload_mb) * 1024 * 1024 + 2 * 1024 * 1024
        else:
            limit = max(1024, int(settings.max_request_bytes))
        headers = Headers(scope=scope)
        cl = headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > limit:
            await self._reject(send)
            return
        received = 0
        too_large = {"value": False}
        started = {"value": False}

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body") or b"")
                if received > limit:
                    too_large["value"] = True
                    raise _BodyTooLarge()
            return message

        async def tracking_send(message):
            if too_large["value"]:
                # The inner framework may convert our read error into its own
                # 400 "error parsing the body" response. Drop that response and
                # let the middleware emit a single 413 after the app returns.
                return
            if message.get("type") == "http.response.start":
                started["value"] = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            pass
        if too_large["value"]:
            if not started["value"]:
                await self._reject(send)
            else:  # pragma: no cover - response already committed
                logger.warning("request exceeded body limit after response start")

    @staticmethod
    async def _reject(send) -> None:
        body = json.dumps({"detail": "request body too large"}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


# --------------------------------------------------------------------------
# Lifespan
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime
    settings = get_settings(reload=True)
    app.state.startup_error = None
    for warning in settings.security_warnings():
        logger.warning("security: %s", warning)
    errors = settings.security_errors()
    if errors:
        message = "; ".join(errors)
        logger.error("refusing to start: %s", message)
        runtime = None
        app.state.startup_error = message
        raise RuntimeError(message)
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    try:
        runtime = Runtime(settings)
    except ModelError as exc:
        # Keep the API up so /health can explain the problem honestly.
        logger.error("no inference backend: %s", exc)
        runtime = None
        app.state.startup_error = str(exc)
    else:
        logger.info(
            "Aethroxis Brain ready (embedder=%s, auth=%s, profile=%s)",
            runtime.embedder.kind, settings.auth_mode, settings.default_profile,
        )
    try:
        yield
    finally:
        if runtime is not None:
            runtime.close()


app = FastAPI(
    title="Aethroxis Brain",
    description="Private-data reasoning engine (local or remote inference, isolated domains, tenant-scoped data).",
    version="1.1.0",
    docs_url="/api/docs",
    redoc_url=None,
    lifespan=lifespan,
)
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(DynamicCORSMiddleware)


# --------------------------------------------------------------------------
# Security: auth, tenant identity, rate limiting, audit log
# --------------------------------------------------------------------------
@dataclass
class Identity:
    tenant: str = "default"
    auth_mode: str = "disabled"
    client: str = "unknown"


_rate_buckets: Dict[str, List[float]] = {}
_rate_lock = threading.Lock()


def audit(event: str, **fields: Any) -> None:
    """Append a JSON line to the audit log (settings.audit_log).

    Never raises: a broken audit file must not take the API down. Values are
    truncated so full prompts / documents are not copied into the log.
    """
    try:
        rt = runtime
        if rt is None:
            return
        path = Path(rt.settings.audit_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": round(time.time(), 3), "event": event}
        for k, v in fields.items():
            if isinstance(v, str) and len(v) > 200:
                v = v[:200] + "..."
            record[k] = v
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        logger.warning("audit log write failed", exc_info=True)


def _check_rate_limit(client: str, limit: int) -> None:
    now = time.time()
    with _rate_lock:
        window = [t for t in _rate_buckets.get(client, []) if now - t < 60]
        if len(window) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests/minute)",
            )
        window.append(now)
        _rate_buckets[client] = window
        if len(_rate_buckets) > 5000:
            stale = [
                key for key, stamps in _rate_buckets.items()
                if not stamps or now - stamps[-1] >= 60
            ]
            for key in stale:
                _rate_buckets.pop(key, None)


def _extract_api_key(x_api_key: Optional[str], authorization: Optional[str]) -> Optional[str]:
    if x_api_key:
        return x_api_key
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _resolve_identity(settings: Settings, supplied: Optional[str],
                      x_tenant_id: Optional[str]) -> tuple[Optional[Identity], Optional[str]]:
    """Return (identity, error_message); error_message implies HTTP 401/503."""
    tenant_keys = settings.tenant_key_map()
    header_tenant = (x_tenant_id or "").strip()
    if tenant_keys:
        tenant = tenant_keys.get(supplied) if supplied else None
        if not tenant:
            return None, "Invalid or missing API key"
        return Identity(tenant=tenant, auth_mode="tenant-api-keys"), None
    if settings.api_key:
        if not supplied or not secrets.compare_digest(str(supplied), str(settings.api_key)):
            return None, "Invalid or missing API key"
        tenant = "default"
        if header_tenant and settings.allow_tenant_header:
            if not _TENANT_RE.match(header_tenant):
                return None, "Invalid X-Tenant-Id header"
            tenant = header_tenant
        return Identity(tenant=tenant, auth_mode="single-api-key"), None
    # Auth disabled: only allowed for local deployments (checked at startup too).
    if settings.security_errors():
        return None, "__misconfigured__"
    tenant = "default"
    if header_tenant and settings.allow_tenant_header:
        if not _TENANT_RE.match(header_tenant):
            return None, "Invalid X-Tenant-Id header"
        tenant = header_tenant
    return Identity(tenant=tenant, auth_mode="disabled"), None


async def guard(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
    x_tenant_id: Optional[str] = Header(default=None),
) -> Identity:
    """Auth + tenant resolution + rate limiting for protected endpoints."""
    rt = get_runtime()
    settings = rt.settings
    client = request.client.host if request.client else "unknown"
    supplied = _extract_api_key(x_api_key, authorization)
    identity, error = _resolve_identity(settings, supplied, x_tenant_id)
    if error == "__misconfigured__":
        raise HTTPException(
            status_code=503,
            detail="Server authentication configuration is unsafe for non-local access.",
        )
    if error or identity is None:
        audit("auth_failed", path=request.url.path, client=client)
        raise HTTPException(status_code=401, detail=error or "Unauthorized")
    identity.client = client
    try:
        _check_rate_limit(client, settings.rate_limit_per_minute)
    except HTTPException:
        audit("rate_limited", path=request.url.path, client=client)
        raise
    return identity


# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    domain: Optional[str] = None
    conversation_id: Optional[str] = None
    stream: bool = False
    profile: Optional[str] = None
    provider: Optional[str] = None
    project_id: Optional[str] = None

    @field_validator("message")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message cannot be empty")
        return v

    @field_validator("domain")
    @classmethod
    def _domain(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in VALID_DOMAINS:
            raise ValueError(f"domain must be one of {list(VALID_DOMAINS)}")
        return v

    @field_validator("profile")
    @classmethod
    def _profile(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            v = v.strip().lower()
            if v not in PROFILES:
                raise ValueError(f"profile must be one of {sorted(PROFILES)}")
        return v or None

    @field_validator("provider")
    @classmethod
    def _provider(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            v = v.strip()
            return v or None
        return v

    @field_validator("project_id")
    @classmethod
    def _project(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            v = v.strip()
            if not v:
                return None
            if not _PROJECT_RE.match(v):
                raise ValueError(
                    "project_id must be 1-64 chars: letters, digits, '_', '-', '.'"
                )
        return v


class IndexRequest(BaseModel):
    domain: str


class CleanupRequest(BaseModel):
    domain: Optional[str] = None


class PreferenceRequest(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    value: Any = None

    @field_validator("key")
    @classmethod
    def _key(cls, v: str) -> str:
        if not re.match(r"^[A-Za-z0-9_.-]{1,64}$", v):
            raise ValueError("key may contain only letters, digits, '_', '-', '.'")
        return v


class DecisionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    author: str = Field(default="user", max_length=60)
    tags: List[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Global sanitized error handler
# --------------------------------------------------------------------------
@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "internal server error"})


# --------------------------------------------------------------------------
# Health / models / live
# --------------------------------------------------------------------------
@app.get("/api/v1/live")
async def live() -> Dict[str, Any]:
    """Liveness probe: answers immediately without touching any model."""
    return {"status": "ok"}


@app.get("/api/v1/health")
async def health() -> Dict[str, Any]:
    if runtime is None:
        return {
            "status": "unavailable",
            "error": getattr(app.state, "startup_error", "runtime not initialised"),
        }
    backends = await runtime.model_health()
    any_backend = any(
        v.get("healthy") for v in backends.values() if isinstance(v, dict)
    )
    embedder = runtime.embedder.health()
    metadata_health = runtime.metadata.health()
    vector_health = runtime.vectors.health()
    embedder_ok = (
        embedder.get("active") not in (None, "", "unavailable")
        and bool(embedder.get("dimension_valid", True))
    )
    critical_ok = bool(metadata_health.get("ok")) and bool(vector_health.get("ok")) and embedder_ok
    if not critical_ok:
        status = "unhealthy"
    elif any_backend:
        status = "healthy"
    else:
        status = "degraded"
    try:
        stats = runtime.metadata.domain_stats(tenant="default")
    except Exception:  # noqa: BLE001
        stats = {}
    try:
        vector_counts = runtime.vectors.counts()
    except VectorStoreError:
        vector_counts = {}
    settings = runtime.settings
    return {
        "status": status,
        "uptime_seconds": round(time.time() - runtime.started_at, 1),
        "model": {
            "backends": backends,
            "any_healthy": any_backend,
            "note": None if any_backend else "start the local model: scripts\\start.ps1",
        },
        "embedder": embedder,
        "components": {
            "metadata": metadata_health,
            "vector_store": vector_health,
            "embedder_ok": embedder_ok,
        },
        "knowledge": {
            "domains": {
                d: {
                    "documents": stats.get(d, {}).get("documents", 0),
                    "chunks": stats.get(d, {}).get("chunks", 0),
                    "vectors": vector_counts.get(f"aethroxis_{d}", 0),
                }
                for d in VALID_DOMAINS
            }
        },
        "storage": {
            "metadata_db": settings.metadata_db,
            "vector_dir": settings.vector_dir,
        },
        "security": {
            "auth_mode": settings.auth_mode,
            "tenant_isolation_header": bool(
                settings.allow_tenant_header and settings.auth_mode != "tenant-api-keys"
            ),
            "warnings": settings.security_warnings(),
            "errors": settings.security_errors(),
        },
        "hf": runtime.hf_health_summary(),
    }


@app.get("/api/v1/models")
async def models(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    health_map = await rt.model_health()
    providers = []
    for p in rt.router.providers:
        info = p.info().__dict__.copy()
        info["healthy"] = bool(health_map.get(p.name, {}).get("healthy", False))
        providers.append(info)
    priority = rt.router.info().get("priority") or []
    active = rt.router.info().get("active")
    if not active:
        # Before the first generation, report the highest-priority healthy
        # provider as the active candidate (never a fictional/unhealthy one).
        for name in priority:
            if health_map.get(name, {}).get("healthy"):
                active = name
                break
    return {
        "providers": providers,
        "active": active,
        "priority": priority,
        "default_model": rt.settings.llm_model,
        "default_profile": rt.settings.default_profile,
        "profiles": list_profiles(),
        "reasoning_mode": rt.settings.reasoning_mode,
        "embedder": rt.embedder.kind,
        "usage": rt.router.usage.snapshot(),
    }


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------
def _validate_provider(rt: Runtime, provider: Optional[str]) -> None:
    if provider and provider not in rt.router.provider_names():
        raise HTTPException(
            status_code=400,
            detail=(
                f"unknown provider '{provider}'; configured providers: "
                f"{', '.join(rt.router.provider_names())}"
            ),
        )


@app.post("/api/v1/chat")
async def chat(body: ChatRequest, identity: Identity = Depends(guard)) -> JSONResponse:
    rt = get_runtime()
    _validate_provider(rt, body.provider)
    timeout = max(1.0, float(rt.settings.request_timeout_seconds))
    try:
        result = await asyncio.wait_for(
            rt.engine.answer(
                body.message,
                domain=body.domain,
                conversation_id=body.conversation_id,
                tenant=identity.tenant,
                project_id=body.project_id,
                profile=body.profile,
                provider=body.provider,
            ),
            timeout=timeout,
        )
    except asyncio.TimeoutError as exc:
        audit("chat_timeout", domain=body.domain, tenant=identity.tenant)
        raise HTTPException(
            status_code=504, detail=f"chat timed out after {int(timeout)}s"
        ) from exc
    except ModelError as exc:
        audit("chat_unavailable", domain=body.domain, tenant=identity.tenant)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("chat failed")
        audit("chat_error", domain=body.domain, error=type(exc).__name__,
              tenant=identity.tenant)
        raise HTTPException(
            status_code=500, detail="internal error while answering the request"
        ) from exc
    audit(
        "chat",
        domain=result.get("domain"),
        model=result.get("model"),
        provider=result.get("provider"),
        profile=result.get("profile"),
        citations=len(result.get("citations", [])),
        conversation_id=result.get("conversation_id"),
        tenant=identity.tenant,
    )
    return JSONResponse(result)


@app.post("/api/v1/chat/stream")
async def chat_stream(body: ChatRequest, identity: Identity = Depends(guard)) -> StreamingResponse:
    rt = get_runtime()
    _validate_provider(rt, body.provider)
    audit("chat_stream", domain=body.domain, tenant=identity.tenant)

    async def events():
        try:
            async for event in rt.engine.answer_stream(
                body.message,
                domain=body.domain,
                conversation_id=body.conversation_id,
                tenant=identity.tenant,
                project_id=body.project_id,
                profile=body.profile,
                provider=body.provider,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except ModelError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
        except Exception:  # noqa: BLE001
            logger.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'detail': 'internal error while streaming the answer'})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------
# Hugging Face integration (tenant-scoped where data is tenant-scoped)
# --------------------------------------------------------------------------
class HFExecuteRequest(BaseModel):
    system: str = Field(min_length=1, max_length=80)
    action: str = Field(min_length=1, max_length=80)
    params: Dict[str, Any] = Field(default_factory=dict)


class HFMCPCallRequest(BaseModel):
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    timeout: Optional[float] = Field(default=None, ge=0.1, le=300)


def _get_hf(rt: Runtime):
    manager = getattr(rt, "hf_manager", None)
    if manager is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Hugging Face integration is unavailable: "
                f"{getattr(rt, 'hf_error', 'not configured')}"
            ),
        )
    return manager


@app.get("/api/v1/hf/status")
async def hf_status(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return await asyncio.to_thread(manager.get_status, tenant=identity.tenant)


@app.get("/api/v1/hf/systems")
async def hf_systems(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return {
        "systems": manager.registry.describe(),
        "count": len(manager.registry),
        "required": list(manager.registry.names()),
    }


@app.get("/api/v1/hf/health")
async def hf_health(
    probe: bool = False, identity: Identity = Depends(guard)
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return await asyncio.to_thread(manager.health_check, probe)


@app.post("/api/v1/hf/mcp/connect")
async def hf_mcp_connect(
    force: bool = False, identity: Identity = Depends(guard)
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    result = await asyncio.to_thread(manager.connect_mcp, force)
    audit("hf_mcp_connect", ok=bool(result.get("ok")),
          connected=bool(result.get("connected")),
          tools_discovered=bool(result.get("tools_discovered")),
          tenant=identity.tenant)
    return result


@app.get("/api/v1/hf/mcp/status")
async def hf_mcp_status(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return manager.mcp_status()


@app.get("/api/v1/hf/mcp/tools")
async def hf_mcp_tools(
    include_schema: bool = True, identity: Identity = Depends(guard)
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return manager.mcp_tools(include_schema=include_schema)


@app.post("/api/v1/hf/mcp/call")
async def hf_mcp_call(
    body: HFMCPCallRequest, identity: Identity = Depends(guard)
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    result = await asyncio.to_thread(
        manager.call_mcp_tool, body.tool_name, body.arguments, timeout=body.timeout
    )
    audit("hf_mcp_call", tool=body.tool_name, ok=bool(result.get("ok")),
          tenant=identity.tenant)
    return result


@app.post("/api/v1/hf/execute")
async def hf_execute(
    body: HFExecuteRequest, identity: Identity = Depends(guard)
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    result = await asyncio.to_thread(
        manager.execute, body.system, body.action, body.params, tenant=identity.tenant
    )
    audit("hf_execute", system=body.system, action=body.action,
          ok=bool(result.get("ok")), status=result.get("status"),
          tenant=identity.tenant)
    return result


@app.get("/api/v1/hf/ingestions")
async def hf_ingestions(
    limit: int = Query(default=20, ge=1, le=100),
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return await asyncio.to_thread(
        manager.execute, "HF_DATASET_INGESTION", "list_ingestions", {"limit": limit}
    )


@app.get("/api/v1/hf/indexing")
async def hf_indexing(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return await asyncio.to_thread(
        manager.execute, "HF_KNOWLEDGE_RETRIEVAL", "get_indexed_datasets", {},
        tenant=identity.tenant,
    )


@app.get("/api/v1/hf/training")
async def hf_training(
    limit: int = Query(default=20, ge=1, le=100),
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return await asyncio.to_thread(
        manager.execute, "HF_TRAINING_PIPELINE", "list_training_jobs", {"limit": limit}
    )


@app.get("/api/v1/hf/logs")
async def hf_logs(
    limit: int = Query(default=100, ge=1, le=500),
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    logs = manager.recent_logs(limit)
    return {"ok": True, "logs": logs, "count": len(logs)}


@app.get("/api/v1/hf/tasks")
async def hf_list_tasks(
    limit: int = Query(default=50, ge=1, le=200),
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    return await asyncio.to_thread(manager.list_tasks, tenant=identity.tenant, limit=limit)


@app.post("/api/v1/hf/tasks")
async def hf_submit_task(
    body: HFExecuteRequest, identity: Identity = Depends(guard)
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    result = await asyncio.to_thread(
        manager.submit_task, body.system, body.action, body.params,
        tenant=identity.tenant,
    )
    audit("hf_task_submitted", system=body.system, action=body.action,
          ok=bool(result.get("ok")), task_id=result.get("task_id"),
          tenant=identity.tenant)
    return result


@app.get("/api/v1/hf/tasks/{task_id}")
async def hf_get_task(task_id: str, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    result = await asyncio.to_thread(manager.get_task, task_id, tenant=identity.tenant)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("error") or "task not found")
    return result


@app.post("/api/v1/hf/tasks/{task_id}/cancel")
async def hf_cancel_task(
    task_id: str, identity: Identity = Depends(guard)
) -> Dict[str, Any]:
    rt = get_runtime()
    manager = _get_hf(rt)
    result = await asyncio.to_thread(manager.cancel_task, task_id, tenant=identity.tenant)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("error") or "task not found")
    audit("hf_task_cancelled", task_id=task_id, status=result.get("status"),
          tenant=identity.tenant)
    return result


# --------------------------------------------------------------------------
# Knowledge
# --------------------------------------------------------------------------
@app.post("/api/v1/knowledge/upload")
async def knowledge_upload(
    domain: str = Form(...),
    file: UploadFile = File(...),
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    if domain not in VALID_DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {list(VALID_DOMAINS)}")
    limit = rt.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"file exceeds {rt.settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    result = rt.ingestion.ingest_upload(
        domain, file.filename or "upload.txt", data, tenant=identity.tenant
    )
    audit("upload", domain=domain, filename=file.filename, bytes=len(data),
          status=result.get("status"), tenant=identity.tenant)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("detail"))
    return result


@app.post("/api/v1/knowledge/index")
async def knowledge_index(body: IndexRequest, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    if body.domain not in VALID_DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {list(VALID_DOMAINS)}")
    result = rt.ingestion.reindex_domain(body.domain, tenant=identity.tenant)
    audit("reindex", domain=body.domain, indexed=result.get("indexed"),
          duplicates=result.get("duplicates"), tenant=identity.tenant)
    return result


@app.get("/api/v1/knowledge/domains")
async def knowledge_domains(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    stats = rt.metadata.domain_stats(tenant=identity.tenant)
    domains = []
    for d in VALID_DOMAINS:
        try:
            vectors = rt.vectors.count_ids(d, tenant=identity.tenant)
        except VectorStoreError:
            vectors = 0
        domains.append({
            "name": d,
            "documents": stats.get(d, {}).get("documents", 0),
            "chunks": stats.get(d, {}).get("chunks", 0),
            "vectors": vectors,
            "isolated": True,
        })
    return {"domains": domains}


@app.get("/api/v1/knowledge/documents")
async def knowledge_documents(
    domain: Optional[str] = None,
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    if domain is not None and domain not in VALID_DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {list(VALID_DOMAINS)}")
    documents = rt.ingestion.list_documents(domain, tenant=identity.tenant)
    return {"documents": documents}


@app.delete("/api/v1/knowledge/documents/{domain}/{source:path}")
async def knowledge_delete_document(
    domain: str,
    source: str,
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    if domain not in VALID_DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {list(VALID_DOMAINS)}")
    result = rt.ingestion.delete_document(domain, source, tenant=identity.tenant)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail="document not found")
    audit("document_deleted", domain=domain, source=source, tenant=identity.tenant)
    return result


@app.post("/api/v1/knowledge/cleanup")
async def knowledge_cleanup(
    body: Optional[CleanupRequest] = None,
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    domain = body.domain if body else None
    if domain is not None and domain not in VALID_DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {list(VALID_DOMAINS)}")
    result = rt.ingestion.orphan_cleanup(domain=domain, tenant=identity.tenant)
    audit("knowledge_cleanup", domain=domain, tenant=identity.tenant,
          removed=result.get("total_vectors_removed"))
    return result


# --------------------------------------------------------------------------
# Conversations (tenant-scoped)
# --------------------------------------------------------------------------
@app.get("/api/v1/conversations")
async def list_conversations(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    return {"conversations": rt.metadata.list_conversations(limit=100, tenant=identity.tenant)}


@app.get("/api/v1/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    if not rt.metadata.conversation_exists(conversation_id, tenant=identity.tenant):
        raise HTTPException(status_code=404, detail="conversation not found")
    conv = rt.metadata.get_conversation(conversation_id) or {}
    return {
        "id": conversation_id,
        "title": conv.get("title"),
        "project_id": conv.get("project_id"),
        "summary": conv.get("summary") or "",
        "created_at": conv.get("created_at"),
        "updated_at": conv.get("updated_at"),
        "messages": rt.metadata.get_messages(conversation_id, limit=200),
    }


@app.delete("/api/v1/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    deleted = rt.metadata.delete_conversation(conversation_id, tenant=identity.tenant)
    if not deleted:
        raise HTTPException(status_code=404, detail="conversation not found")
    try:
        rt.memory.working.delete(identity.tenant, conversation_id)
    except Exception:  # noqa: BLE001
        logger.warning("could not clear working context for deleted conversation")
    audit("conversation_deleted", conversation_id=conversation_id, tenant=identity.tenant)
    return {"deleted": conversation_id}


# --------------------------------------------------------------------------
# Memory (user-approved preferences, project memory, working context)
# --------------------------------------------------------------------------
def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/memory/user")
async def get_user_memory(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    return {"preferences": rt.memory.user.get_all(identity.tenant)}


@app.put("/api/v1/memory/user")
async def put_user_memory(body: PreferenceRequest, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    try:
        rt.memory.user.set_preference(identity.tenant, body.key, body.value)
    except ValueError as exc:
        raise _bad_request(exc) from exc
    audit("user_memory_updated", key=body.key, tenant=identity.tenant)
    return {"preferences": rt.memory.user.get_all(identity.tenant)}


@app.delete("/api/v1/memory/user")
async def delete_all_user_memory(identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    rt.memory.user.delete_all(identity.tenant)
    audit("user_memory_deleted", scope="all", tenant=identity.tenant)
    return {"deleted": "all"}


@app.delete("/api/v1/memory/user/{key}")
async def delete_user_memory(key: str, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    removed = rt.memory.user.delete_preference(identity.tenant, key)
    if not removed:
        raise HTTPException(status_code=404, detail="preference not found")
    audit("user_memory_deleted", key=key, tenant=identity.tenant)
    return {"deleted": key}


@app.get("/api/v1/memory/projects/{project_id}")
async def get_project_memory(project_id: str, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    try:
        return rt.memory.projects.get(identity.tenant, project_id)
    except ValueError as exc:
        raise _bad_request(exc) from exc


@app.put("/api/v1/memory/projects/{project_id}/config")
async def put_project_config(
    project_id: str,
    body: PreferenceRequest,
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    try:
        data = rt.memory.projects.set_config(identity.tenant, project_id, body.key, body.value)
    except ValueError as exc:
        raise _bad_request(exc) from exc
    audit("project_memory_updated", project_id=project_id, key=body.key,
          tenant=identity.tenant)
    return data


@app.post("/api/v1/memory/projects/{project_id}/decisions")
async def add_project_decision(
    project_id: str,
    body: DecisionRequest,
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    try:
        data = rt.memory.projects.add_decision(
            identity.tenant, project_id, body.title, body.description,
            author=body.author, tags=body.tags,
        )
    except ValueError as exc:
        raise _bad_request(exc) from exc
    audit("project_decision_added", project_id=project_id, tenant=identity.tenant)
    return data


@app.delete("/api/v1/memory/projects/{project_id}")
async def delete_project_memory(project_id: str, identity: Identity = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    try:
        deleted = rt.memory.projects.delete(identity.tenant, project_id)
    except ValueError as exc:
        raise _bad_request(exc) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="project memory not found")
    audit("project_memory_deleted", project_id=project_id, tenant=identity.tenant)
    return {"deleted": project_id}


@app.get("/api/v1/memory/working")
async def get_working_context(
    conversation_id: str = Query(min_length=1, max_length=128),
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    if not rt.metadata.conversation_exists(conversation_id, tenant=identity.tenant):
        raise HTTPException(status_code=404, detail="conversation not found")
    return {
        "conversation_id": conversation_id,
        "context": rt.memory.working.get(identity.tenant, conversation_id) or {},
    }


@app.delete("/api/v1/memory/working")
async def delete_working_context(
    conversation_id: str = Query(min_length=1, max_length=128),
    identity: Identity = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    if not rt.metadata.conversation_exists(conversation_id, tenant=identity.tenant):
        raise HTTPException(status_code=404, detail="conversation not found")
    rt.memory.working.delete(identity.tenant, conversation_id)
    return {"deleted": conversation_id}


# --------------------------------------------------------------------------
# Web UI
# --------------------------------------------------------------------------
WEB_DIR = PROJECT_ROOT / "apps" / "web"


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="UI not installed")
    return FileResponse(page)


@app.get("/app.js", include_in_schema=False)
async def app_js() -> FileResponse:
    return FileResponse(WEB_DIR / "app.js", media_type="application/javascript")


@app.get("/styles.css", include_in_schema=False)
async def styles_css() -> FileResponse:
    return FileResponse(WEB_DIR / "styles.css", media_type="text/css")
