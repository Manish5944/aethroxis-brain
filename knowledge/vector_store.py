"""
Aethroxis Brain - vector store (Qdrant, embedded local mode)

One collection per knowledge domain: aethroxis_coding, aethroxis_code_editing,
aethroxis_cybersecurity. Collections are never merged.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, path: str, dim: int = 384):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=path)
        self.dim = dim

    @staticmethod
    def collection_for(domain: str) -> str:
        return f"aethroxis_{domain}"

    def ensure_collection(self, domain: str) -> None:
        name = self.collection_for(domain)
        existing = {c.name for c in self.client.get_collections().collections}
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
            logger.info("created qdrant collection %s", name)

    def upsert(self, domain: str, points: Sequence[Dict[str, Any]]) -> None:
        self.ensure_collection(domain)
        structs = [
            PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"])
            for p in points
        ]
        if structs:
            self.client.upsert(collection_name=self.collection_for(domain), points=structs)

    def search(self, domain: str, vector: List[float], limit: int = 24) -> List[Dict[str, Any]]:
        name = self.collection_for(domain)
        try:
            self.ensure_collection(domain)
            try:
                res = self.client.query_points(
                    collection_name=name, query=vector, limit=limit, with_payload=True
                )
                points = res.points
            except AttributeError:
                points = self.client.search(
                    collection_name=name, query_vector=vector, limit=limit
                )
            return [
                {"id": str(p.id), "score": float(p.score), "payload": p.payload or {}}
                for p in points
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("vector search failed on %s: %s", name, exc)
            return []

    def delete_by_source(self, domain: str, source: str) -> None:
        name = self.collection_for(domain)
        try:
            self.client.delete(
                collection_name=name,
                points_selector={"filter": {"must": [
                    {"key": "source", "match": {"value": source}}
                ]}},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("vector delete failed on %s: %s", name, exc)

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001
            pass

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for c in self.client.get_collections().collections:
            try:
                info = self.client.get_collection(c.name)
                out[c.name] = info.points_count or 0
            except Exception:  # noqa: BLE001
                out[c.name] = 0
        return out
