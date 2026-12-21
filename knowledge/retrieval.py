"""
Aethroxis Brain - hybrid retrieval (vector + keyword, RRF fusion, reranking)

Pipeline: question -> embed -> Qdrant vector search + SQLite FTS5 keyword
search (same domain only) -> Reciprocal Rank Fusion -> rerank -> top-k chunks
with verified source metadata -> context block with [S#] markers + citations.

Failure handling:
* a vector search failure and a keyword search failure are reported
  separately on the result (``degraded``, ``status``, ``warnings``);
* when only one side fails the other side still answers and the result is
  marked ``degraded``;
* when both fail the result has ``status == "error"`` (never silently returned
  as "no matches");
* if the indexed embedding signature differs from the active embedder the
  vector space is not mixed: vector hits are skipped and the mismatch is
  reported for reindexing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from knowledge.reranking import Reranker, get_reranker

logger = logging.getLogger(__name__)

RRF_K = 60


@dataclass
class Citation:
    source: str
    domain: str
    chunk_index: int
    score: float
    preview: str
    version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "domain": self.domain,
            "chunk_index": self.chunk_index,
            "score": round(self.score, 4),
            "preview": self.preview,
            "version": self.version,
        }


@dataclass
class RetrievalResult:
    query: str
    domain: str
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    context: str = ""
    used_retrieval: bool = False
    status: str = "no_results"       # ok | no_results | degraded | error
    degraded: bool = False
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    embedding_mismatch: bool = False

    @property
    def has_results(self) -> bool:
        return bool(self.chunks)

    def summary(self) -> Dict[str, Any]:
        return {
            "performed": self.used_retrieval or self.has_results,
            "status": self.status,
            "has_results": self.has_results,
            "degraded": self.degraded,
            "embedding_mismatch": self.embedding_mismatch,
            "warnings": list(self.warnings),
        }


class Retriever:
    def __init__(self, embedder, vector_store, metadata_store, top_k: int = 6,
                 candidates: int = 24, min_vector_score: float = 0.15,
                 reranker: Optional[Reranker] = None, rerank_alpha: float = 0.25,
                 reranker_name: str = "lexical"):
        self.embedder = embedder
        self.vectors = vector_store
        self.metadata = metadata_store
        self.top_k = top_k
        self.candidates = candidates
        self.min_vector_score = min_vector_score
        self.reranker = reranker if reranker is not None else get_reranker(reranker_name, rerank_alpha)

    def _indexed_signature(self, domain: str, tenant: str) -> Optional[str]:
        try:
            return self.metadata.get_embedding_signature(domain, tenant)
        except Exception:  # noqa: BLE001
            return None

    def retrieve(self, query: str, domain: str, tenant: str = "default") -> RetrievalResult:
        result = RetrievalResult(query=query, domain=domain)
        errors: List[str] = []

        indexed_sig = self._indexed_signature(domain, tenant)
        active_sig = getattr(self.embedder, "signature", None)
        if indexed_sig and active_sig and indexed_sig != active_sig:
            result.embedding_mismatch = True
            result.warnings.append(
                "embedding signature mismatch: the domain was indexed with a different "
                "embedder; reindex the domain to restore vector search"
            )

        # 1. vector search (domain collection only; weak hits are discarded so
        #    unrelated chunks are never presented as "sources")
        vector_hits: List[Dict[str, Any]] = []
        vector_failed = False
        if not result.embedding_mismatch:
            try:
                qvec = self.embedder.encode_one(query)
                used_sig = getattr(self.embedder, "signature", None)
                if indexed_sig and used_sig and indexed_sig != used_sig:
                    # Embedder changed mid-request (neural failure -> fallback).
                    result.embedding_mismatch = True
                    result.warnings.append(
                        "embedding fallback produced vectors incompatible with the indexed "
                        "domain; vector search skipped until the domain is reindexed"
                    )
                elif not any(qvec):
                    vector_hits = []
                else:
                    raw_hits = self.vectors.search(
                        domain, qvec, limit=self.candidates, tenant=tenant
                    )
                    vector_hits = [h for h in raw_hits if h["score"] >= self.min_vector_score]
            except Exception as exc:  # noqa: BLE001
                vector_failed = True
                errors.append(f"vector search: {type(exc).__name__}: {str(exc)[:200]}")
                logger.warning("vector retrieval failed on %s: %s", domain, exc)

        # 2. keyword search (same domain only)
        fts_hits: List[Dict[str, Any]] = []
        fts_failed = False
        try:
            fts_hits = self.metadata.fts_search(
                query, domain, limit=self.candidates, tenant=tenant
            )
        except Exception as exc:  # noqa: BLE001
            fts_failed = True
            errors.append(f"keyword search: {type(exc).__name__}: {str(exc)[:200]}")
            logger.warning("keyword retrieval failed on %s: %s", domain, exc)

        if vector_failed:
            result.warnings.append("vector search unavailable; keyword results only")
        if fts_failed:
            result.warnings.append("keyword search unavailable; vector results only")
        if result.embedding_mismatch:
            result.degraded = True

        # 3. reciprocal rank fusion (with per-source score details)
        fused: Dict[str, Dict[str, Any]] = {}
        for rank, hit in enumerate(vector_hits):
            key = hit["id"]
            payload = hit["payload"] or {}
            fused[key] = {
                "id": key,
                "content": payload.get("content", ""),
                "source": payload.get("source", "unknown"),
                "chunk_index": int(payload.get("chunk_index", 0)),
                "version": int(payload.get("version", 1) or 1),
                "score": 1.0 / (RRF_K + rank + 1),
                "vector_score": float(hit.get("score", 0.0)),
                "vector_rank": rank + 1,
                "keyword_rank": None,
            }
        for rank, hit in enumerate(fts_hits):
            key = hit["id"]
            contribution = 1.0 / (RRF_K + rank + 1)
            if key in fused:
                fused[key]["score"] += contribution
                fused[key]["keyword_rank"] = rank + 1
                # The metadata store is authoritative for the document version.
                fused[key]["version"] = int(hit.get("version") or fused[key]["version"])
            else:
                fused[key] = {
                    "id": key,
                    "content": hit["content"],
                    "source": hit["source"],
                    "chunk_index": int(hit.get("chunk_index", 0)),
                    "version": int(hit.get("version", 1) or 1),
                    "score": contribution,
                    "vector_score": None,
                    "vector_rank": None,
                    "keyword_rank": rank + 1,
                }

        if vector_failed and fts_failed:
            result.status = "error"
            result.degraded = True
            result.errors = errors
            return result

        if vector_failed or fts_failed:
            result.degraded = True

        if not fused:
            result.status = "degraded" if result.degraded else "no_results"
            result.errors = errors
            return result

        base_ranked = sorted(fused.values(), key=lambda c: c["score"], reverse=True)
        # 4. reranking layer
        try:
            ranked = self.reranker.rerank(query, base_ranked, self.top_k)
        except Exception as exc:  # noqa: BLE001
            logger.warning("reranker failed; using fusion order: %s", exc)
            result.warnings.append("reranker unavailable; fusion order used")
            result.degraded = True
            ranked = base_ranked[: self.top_k]

        if not ranked:
            result.status = "degraded" if result.degraded else "no_results"
            result.errors = errors
            return result

        # 5. citations only for chunks that carry a verified source
        citations: List[Citation] = []
        for chunk in ranked:
            source = chunk.get("source") or "unknown"
            citations.append(
                Citation(
                    source=source,
                    domain=domain,
                    chunk_index=int(chunk.get("chunk_index", 0)),
                    score=float(chunk["score"]),
                    preview=chunk["content"][:160].replace("\n", " "),
                    version=int(chunk.get("version", 1) or 1),
                )
            )

        # 6. context assembly with numbered markers
        blocks = []
        for i, chunk in enumerate(ranked, 1):
            blocks.append(f"[S{i}] ({chunk['source']})\n{chunk['content'].strip()}")
        result.chunks = ranked
        result.citations = citations
        result.context = "\n\n".join(blocks)
        result.used_retrieval = True
        result.status = "degraded" if result.degraded else "ok"
        result.errors = errors
        return result
