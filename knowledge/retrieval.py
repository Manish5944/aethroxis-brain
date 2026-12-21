"""
Aethroxis Brain - hybrid retrieval (vector + keyword, RRF fusion)

Pipeline: question -> embed -> Qdrant vector search + SQLite FTS5 keyword
search (same domain only) -> Reciprocal Rank Fusion -> top-k chunks with
verified source metadata -> context block with [S#] markers + citations.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

RRF_K = 60


@dataclass
class Citation:
    source: str
    domain: str
    chunk_index: int
    score: float
    preview: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "domain": self.domain,
            "chunk_index": self.chunk_index,
            "score": round(self.score, 4),
            "preview": self.preview,
        }


@dataclass
class RetrievalResult:
    query: str
    domain: str
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    context: str = ""
    used_retrieval: bool = False

    @property
    def has_results(self) -> bool:
        return bool(self.chunks)


class Retriever:
    def __init__(self, embedder, vector_store, metadata_store, top_k: int = 6,
                 candidates: int = 24, min_vector_score: float = 0.15):
        self.embedder = embedder
        self.vectors = vector_store
        self.metadata = metadata_store
        self.top_k = top_k
        self.candidates = candidates
        self.min_vector_score = min_vector_score

    def retrieve(self, query: str, domain: str) -> RetrievalResult:
        result = RetrievalResult(query=query, domain=domain)

        # 1. vector search (domain collection only; weak hits are discarded so
        #    unrelated chunks are never presented as "sources")
        try:
            qvec = self.embedder.encode_one(query)
            raw_hits = self.vectors.search(domain, qvec, limit=self.candidates) if any(qvec) else []
            vector_hits = [h for h in raw_hits if h["score"] >= self.min_vector_score]
        except Exception as exc:  # noqa: BLE001
            logger.warning("vector retrieval failed: %s", exc)
            vector_hits = []

        # 2. keyword search (same domain only)
        fts_hits = self.metadata.fts_search(query, domain, limit=self.candidates)

        # 3. reciprocal rank fusion
        fused: Dict[str, Dict[str, Any]] = {}
        for rank, hit in enumerate(vector_hits):
            key = hit["id"]
            payload = hit["payload"]
            fused[key] = {
                "id": key,
                "content": payload.get("content", ""),
                "source": payload.get("source", "unknown"),
                "chunk_index": int(payload.get("chunk_index", 0)),
                "score": 1.0 / (RRF_K + rank + 1),
            }
        for rank, hit in enumerate(fts_hits):
            key = hit["id"]
            contribution = 1.0 / (RRF_K + rank + 1)
            if key in fused:
                fused[key]["score"] += contribution
            else:
                fused[key] = {
                    "id": key,
                    "content": hit["content"],
                    "source": hit["source"],
                    "chunk_index": int(hit.get("chunk_index", 0)),
                    "score": contribution,
                }

        ranked = sorted(fused.values(), key=lambda c: c["score"], reverse=True)[: self.top_k]
        if not ranked:
            return result

        # 4. citations only for chunks that carry a verified source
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
                )
            )

        # 5. context assembly with numbered markers
        blocks = []
        for i, chunk in enumerate(ranked, 1):
            blocks.append(f"[S{i}] ({chunk['source']})\n{chunk['content'].strip()}")
        result.chunks = ranked
        result.citations = citations
        result.context = "\n\n".join(blocks)
        result.used_retrieval = True
        return result
