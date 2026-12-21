"""
Aethroxis Brain - FastAPI application

Endpoints
---------
POST   /api/v1/chat                  ask a question (grounded, cited)
POST   /api/v1/chat/stream           same, server-sent events
POST   /api/v1/knowledge/upload      upload a file into one domain
POST   /api/v1/knowledge/index       (re)index one domain
GET    /api/v1/knowledge/domains     per-domain document / chunk counts
GET    /api/v1/models                configured backends + health
GET    /api/v1/health                honest system health
GET    /api/v1/conversations         list conversations
GET    /api/v1/conversations/{id}    one conversation with messages
DELETE /api/v1/conversations/{id}    delete a conversation

Design notes
------------
* No mock model in the runtime path. If no inference backend answers,
  the API returns 503 with an actionable message instead of fake text.
* Three knowledge domains are physically separated: separate folders,
  separate Qdrant collections, domain column on every metadata row and
  a mandatory domain filter on every query.
* /health reports exactly which embedder and which backend are live.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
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
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from brain.conversation_engine import ConversationEngine
from brain.core.config_manager import Settings, get_settings
from brain.core.exceptions import ModelError
from brain.model_router import ModelRouter
from knowledge.embeddings import EmbeddingService
from knowledge.ingestion import IngestionPipeline, VALID_DOMAINS
from knowledge.metadata_store import MetadataStore
from knowledge.retrieval import Retriever
from knowledge.vector_store import VectorStore
from models.inference.model_provider import GenerationRequest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("aethroxis.api")

app = FastAPI(
    title="Aethroxis Brain",
    description="Private-data reasoning engine (local inference, isolated domains).",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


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
        )
        self.engine = ConversationEngine(
            self.router, self.retriever, self.metadata, settings
        )

    async def model_health(self) -> Dict[str, Any]:
        try:
            return await self.router.health()
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}


runtime: Optional[Runtime] = None


def get_runtime() -> Runtime:
    if runtime is None:
        raise HTTPException(status_code=503, detail="Runtime is still starting up")
    return runtime


# --------------------------------------------------------------------------
# Security: optional API key, per-IP rate limiting, audit log
# --------------------------------------------------------------------------
_rate_buckets: Dict[str, List[float]] = {}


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
    window = [t for t in _rate_buckets.get(client, []) if now - t < 60]
    if len(window) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} requests/minute)",
        )
    window.append(now)
    _rate_buckets[client] = window


async def guard(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Auth (when API_SECRET_KEY is set) + rate limiting."""
    rt = get_runtime()
    client = request.client.host if request.client else "unknown"
    expected = rt.settings.api_key
    if expected:
        supplied = x_api_key
        if not supplied and authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:]
        if supplied != expected:
            audit("auth_failed", path=request.url.path, client=client)
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
    try:
        _check_rate_limit(client, rt.settings.rate_limit_per_minute)
    except HTTPException:
        audit("rate_limited", path=request.url.path, client=client)
        raise


# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    domain: Optional[str] = None
    conversation_id: Optional[str] = None
    stream: bool = False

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


class IndexRequest(BaseModel):
    domain: str


# --------------------------------------------------------------------------
# Lifespan
# --------------------------------------------------------------------------
@app.on_event("startup")
async def on_startup() -> None:
    global runtime
    settings = get_settings(reload=True)
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    try:
        runtime = Runtime(settings)
    except ModelError as exc:
        # Keep the API up so /health can explain the problem honestly.
        logger.error("no inference backend: %s", exc)
        runtime = None
        app.state.startup_error = str(exc)
    logger.info("Aethroxis Brain ready (embedder=%s)", runtime.embedder.kind if runtime else "n/a")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    if runtime is not None:
        runtime.vectors.close()
        runtime.metadata.close()


# --------------------------------------------------------------------------
# Health / models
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
    stats = runtime.metadata.domain_stats()
    vector_counts = runtime.vectors.counts()
    return {
        "status": "healthy" if any_backend else "degraded",
        "uptime_seconds": round(time.time() - runtime.started_at, 1),
        "model": {
            "backends": backends,
            "any_healthy": any_backend,
            "note": None if any_backend else "start the local model: scripts\\start.ps1",
        },
        "embedder": embedder,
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
            "metadata_db": runtime.settings.metadata_db,
            "vector_dir": runtime.settings.vector_dir,
        },
    }


@app.get("/api/v1/models")
async def models() -> Dict[str, Any]:
    rt = get_runtime()
    health_map = await rt.model_health()
    return {
        "providers": [
            {**p.info().__dict__, "healthy": health_map.get(p.name, {}).get("healthy", False)}
            for p in rt.router.providers
        ],
        "active": rt.router.info().get("active"),
        "default_model": rt.settings.llm_model,
        "embedder": rt.embedder.kind,
    }


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------
@app.post("/api/v1/chat")
async def chat(body: ChatRequest, _: None = Depends(guard)) -> JSONResponse:
    rt = get_runtime()
    try:
        result = await rt.engine.answer(
            body.message, domain=body.domain, conversation_id=body.conversation_id
        )
    except ModelError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("chat failed")
        audit("chat_error", domain=body.domain, error=str(exc))
        raise HTTPException(status_code=500, detail=f"chat failed: {exc}") from exc
    audit("chat", domain=result.get("domain"), model=result.get("model"),
          citations=len(result.get("citations", [])), conversation_id=result.get("conversation_id"))
    return JSONResponse(result)


@app.post("/api/v1/chat/stream")
async def chat_stream(body: ChatRequest, _: None = Depends(guard)) -> StreamingResponse:
    rt = get_runtime()

    async def events():
        try:
            async for event in rt.engine.answer_stream(
                body.message, domain=body.domain, conversation_id=body.conversation_id
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except ModelError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------
# Knowledge
# --------------------------------------------------------------------------
@app.post("/api/v1/knowledge/upload")
async def knowledge_upload(
    domain: str = Form(...),
    file: UploadFile = File(...),
    _: None = Depends(guard),
) -> Dict[str, Any]:
    rt = get_runtime()
    if domain not in VALID_DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {list(VALID_DOMAINS)}")
    data = await file.read()
    limit = rt.settings.max_upload_mb * 1024 * 1024
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"file exceeds {rt.settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    result = rt.ingestion.ingest_upload(domain, file.filename or "upload.txt", data)
    audit("upload", domain=domain, filename=file.filename, bytes=len(data),
          status=result.get("status"))
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("detail"))
    return result


@app.post("/api/v1/knowledge/index")
async def knowledge_index(body: IndexRequest, _: None = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    if body.domain not in VALID_DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {list(VALID_DOMAINS)}")
    result = rt.ingestion.reindex_domain(body.domain)
    audit("reindex", domain=body.domain, indexed=result.get("indexed"),
          duplicates=result.get("duplicates"))
    return result


@app.get("/api/v1/knowledge/domains")
async def knowledge_domains(_: None = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    stats = rt.metadata.domain_stats()
    counts = rt.vectors.counts()
    return {
        "domains": [
            {
                "name": d,
                "documents": stats.get(d, {}).get("documents", 0),
                "chunks": stats.get(d, {}).get("chunks", 0),
                "vectors": counts.get(f"aethroxis_{d}", 0),
                "isolated": True,
            }
            for d in VALID_DOMAINS
        ]
    }


# --------------------------------------------------------------------------
# Conversations
# --------------------------------------------------------------------------
@app.get("/api/v1/conversations")
async def list_conversations(_: None = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    return {"conversations": rt.metadata.list_conversations(limit=100)}


@app.get("/api/v1/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, _: None = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    if not rt.metadata.conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="conversation not found")
    return {
        "id": conversation_id,
        "messages": rt.metadata.get_messages(conversation_id, limit=200),
    }


@app.delete("/api/v1/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, _: None = Depends(guard)) -> Dict[str, Any]:
    rt = get_runtime()
    deleted = rt.metadata.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="conversation not found")
    audit("conversation_deleted", conversation_id=conversation_id)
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
