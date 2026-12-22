"""
Aethroxis Brain - vector store (Qdrant, embedded local mode)

Collections are physically separated per tenant + knowledge domain:
* default tenant:  aethroxis_<domain>            (backward compatible)
* other tenants:   aethroxis_<tenant>__<domain>

Collections are never merged. Every operation validates dimensions and raises
VectorStoreError on backend failure so the retrieval layer can distinguish
"backend failure" from "no matches". Every search applies mandatory domain
AND tenant payload filters.
"""
from __future__ import annotations

import gc
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from brain.core.exceptions import VectorStoreError
from knowledge.metadata_store import validate_tenant

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, path: str, dim: int = 384):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.client = QdrantClient(path=path)
        self.dim = int(dim)
        self._lock = threading.RLock()

    @staticmethod
    def collection_for(domain: str, tenant: str = "default") -> str:
        tenant_id = validate_tenant(tenant)
        if tenant_id == "default":
            return f"aethroxis_{domain}"
        return f"aethroxis_{tenant_id}__{domain}"

    @staticmethod
    def parse_collection(name: str) -> Tuple[str, str]:
        """Return ``(tenant, domain)`` for a collection name."""
        rest = name[len("aethroxis_"):] if name.startswith("aethroxis_") else name
        if "__" in rest:
            tenant, _, domain = rest.partition("__")
            return tenant, domain
        return "default", rest

    # ---------------- internals ----------------
    def _collection_names(self) -> Set[str]:
        try:
            return {c.name for c in self.client.get_collections().collections}
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"vector store unavailable: {exc}") from exc

    def collection_dim(self, domain: str, tenant: str = "default") -> Optional[int]:
        name = self.collection_for(domain, tenant)
        info = self.client.get_collection(name)
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        if size is None and isinstance(vectors, dict):
            # Named vectors are not used, but stay defensive.
            first = next(iter(vectors.values()), None)
            size = getattr(first, "size", None) if first is not None else None
        return int(size) if size is not None else None

    def ensure_collection(self, domain: str, tenant: str = "default") -> None:
        name = self.collection_for(domain, tenant)
        with self._lock:
            existing = self._collection_names()
            if name not in existing:
                try:
                    self.client.create_collection(
                        collection_name=name,
                        vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                    )
                except Exception as exc:  # noqa: BLE001
                    raise VectorStoreError(f"could not create collection {name}: {exc}") from exc
                logger.info("created qdrant collection %s (dim=%s)", name, self.dim)
                return
            try:
                size = self.collection_dim(domain, tenant)
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"could not inspect collection {name}: {exc}") from exc
            if size is not None and int(size) != self.dim:
                raise VectorStoreError(
                    f"collection {name} has dimension {size} but the active embedder "
                    f"produces {self.dim}; reindex the domain to rebuild it"
                )

    def reset_domain(self, domain: str, tenant: str = "default") -> None:
        """Delete one tenant/domain collection so it can be rebuilt."""
        name = self.collection_for(domain, tenant)
        with self._lock:
            try:
                if name not in self._collection_names():
                    return
                self.client.delete_collection(name)
                # qdrant-client local mode (Windows): storage.sqlite / mmap
                # handles can outlive delete_collection until cyclic garbage
                # is collected, so its internal rmtree can fail silently and
                # leave a stale collection directory behind. A later
                # create_collection would then load old-shaped storage into a
                # new collection (dimension corruption). Force GC and remove
                # any leftover directory explicitly.
                local = getattr(self.client, "_client", None)
                base = getattr(local, "collection_path", None)
                leftover = Path(base) / name if base else Path(self.path) / "collection" / name
                for _ in range(3):
                    gc.collect()
                    if not leftover.exists():
                        break
                    try:
                        shutil.rmtree(leftover)
                    except OSError:
                        time.sleep(0.05)
                if leftover.exists():
                    raise VectorStoreError(
                        f"could not remove collection storage for {name}; "
                        "is the vector store in use?"
                    )
                logger.info("reset qdrant collection %s", name)
            except VectorStoreError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"could not reset collection {name}: {exc}") from exc

    # ---------------- writes ----------------
    def upsert(self, domain: str, points: Sequence[Dict[str, Any]],
               tenant: str = "default") -> None:
        tenant_id = validate_tenant(tenant)
        structs = []
        for p in points:
            vec = p.get("vector")
            if not isinstance(vec, (list, tuple)) or len(vec) != self.dim:
                raise VectorStoreError(
                    f"vector dimension mismatch: expected {self.dim}, got "
                    f"{len(vec) if isinstance(vec, (list, tuple)) else 'invalid'}"
                )
            payload = dict(p.get("payload") or {})
            payload["domain"] = domain
            payload["tenant_id"] = tenant_id
            structs.append(PointStruct(id=p["id"], vector=list(vec), payload=payload))
        if not structs:
            return
        with self._lock:
            self.ensure_collection(domain, tenant_id)
            try:
                self.client.upsert(
                    collection_name=self.collection_for(domain, tenant_id), points=structs
                )
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"vector upsert failed: {exc}") from exc

    # ---------------- reads ----------------
    def search(self, domain: str, vector: List[float], limit: int = 24,
               tenant: str = "default",
               payload_filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        tenant_id = validate_tenant(tenant)
        if payload_filters is not None and not isinstance(payload_filters, dict):
            raise VectorStoreError("payload_filters must be a dict when provided")
        if not isinstance(vector, (list, tuple)) or len(vector) != self.dim:
            raise VectorStoreError(
                f"query vector dimension mismatch: expected {self.dim}, got "
                f"{len(vector) if isinstance(vector, (list, tuple)) else 'invalid'}"
            )
        name = self.collection_for(domain, tenant_id)
        with self._lock:
            try:
                if name not in self._collection_names():
                    return []
                # Refuse to compare vectors from different embedding spaces
                # (for example after the embedder dimension changed).
                try:
                    size = self.collection_dim(domain, tenant_id)
                except Exception as exc:  # noqa: BLE001
                    raise VectorStoreError(f"could not inspect collection {name}: {exc}") from exc
                if size is not None and int(size) != len(vector):
                    raise VectorStoreError(
                        f"collection {name} has dimension {size} but the query vector has "
                        f"dimension {len(vector)}; reindex the domain to rebuild it"
                    )
                must_conditions = [
                    FieldCondition(key="domain", match=MatchValue(value=domain)),
                    FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
                ]
                # Optional caller-supplied payload filters (e.g. HF dataset/split)
                # are added as mandatory AND conditions; domain/tenant isolation
                # can never be overridden by them.
                for key, value in sorted((payload_filters or {}).items()):
                    if value is None:
                        continue
                    key_s = str(key)
                    if not key_s or len(key_s) > 80:
                        raise VectorStoreError("invalid payload filter key")
                    if isinstance(value, (list, tuple, set)):
                        vals = [v for v in value if v is not None]
                        if not vals:
                            continue
                        must_conditions.append(
                            FieldCondition(key=key_s, match=MatchAny(any=list(vals)))
                        )
                    else:
                        must_conditions.append(
                            FieldCondition(key=key_s, match=MatchValue(value=value))
                        )
                domain_filter = Filter(must=must_conditions)
                try:
                    res = self.client.query_points(
                        collection_name=name,
                        query=list(vector),
                        query_filter=domain_filter,
                        limit=limit,
                        with_payload=True,
                    )
                    points = res.points
                except AttributeError:  # older qdrant-client
                    points = self.client.search(
                        collection_name=name,
                        query_vector=list(vector),
                        query_filter=domain_filter,
                        limit=limit,
                        with_payload=True,
                    )
                return [
                    {"id": str(p.id), "score": float(p.score), "payload": p.payload or {}}
                    for p in points
                ]
            except VectorStoreError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"vector search failed on {name}: {exc}") from exc

    def list_ids(self, domain: str, tenant: str = "default") -> Set[str]:
        name = self.collection_for(domain, tenant)
        with self._lock:
            try:
                if name not in self._collection_names():
                    return set()
                ids: Set[str] = set()
                offset = None
                while True:
                    points, offset = self.client.scroll(
                        collection_name=name,
                        limit=256,
                        offset=offset,
                        with_payload=False,
                        with_vectors=False,
                    )
                    for p in points:
                        ids.add(str(p.id))
                    if offset is None:
                        break
                return ids
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"could not list vectors in {name}: {exc}") from exc

    def count_ids(self, domain: str, tenant: str = "default") -> int:
        name = self.collection_for(domain, tenant)
        with self._lock:
            try:
                if name not in self._collection_names():
                    return 0
                info = self.client.get_collection(name)
                return int(info.points_count or 0)
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"could not count vectors in {name}: {exc}") from exc

    # ---------------- deletes ----------------
    def delete_points(self, domain: str, ids: Sequence[str],
                      tenant: str = "default") -> None:
        ids = [str(i) for i in ids if i]
        if not ids:
            return
        name = self.collection_for(domain, tenant)
        with self._lock:
            try:
                if name not in self._collection_names():
                    return
                self.client.delete(
                    collection_name=name,
                    points_selector=PointIdsList(points=ids),
                )
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"vector delete failed on {name}: {exc}") from exc

    def delete_by_source(self, domain: str, source: str,
                         tenant: str = "default") -> None:
        tenant_id = validate_tenant(tenant)
        name = self.collection_for(domain, tenant_id)
        with self._lock:
            try:
                if name not in self._collection_names():
                    return
                self.client.delete(
                    collection_name=name,
                    points_selector=FilterSelector(
                        filter=Filter(must=[
                            FieldCondition(key="domain", match=MatchValue(value=domain)),
                            FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
                            FieldCondition(key="source", match=MatchValue(value=source)),
                        ])
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(f"vector delete failed on {name}: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            try:
                self.client.close()
            except Exception:  # noqa: BLE001
                pass

    # ---------------- introspection ----------------
    def counts(self) -> Dict[str, int]:
        with self._lock:
            names = self._collection_names()
            out: Dict[str, int] = {}
            for name in names:
                try:
                    info = self.client.get_collection(name)
                    out[name] = int(info.points_count or 0)
                except Exception:  # noqa: BLE001
                    out[name] = 0
            return out

    def collections_detail(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for name in sorted(self._collection_names()):
                tenant, domain = self.parse_collection(name)
                out.append({"name": name, "tenant": tenant, "domain": domain})
            return out

    def health(self) -> Dict[str, Any]:
        try:
            with self._lock:
                names = sorted(self._collection_names())
                dims: Dict[str, Any] = {}
                for name in names:
                    tenant, domain = self.parse_collection(name)
                    try:
                        dims[name] = self.collection_dim(domain, tenant)
                    except Exception:  # noqa: BLE001
                        dims[name] = None
            mismatch = [n for n, d in dims.items() if d is not None and int(d) != self.dim]
            return {
                "ok": not mismatch,
                "error": (
                    f"dimension mismatch in collections: {', '.join(mismatch)}" if mismatch else None
                ),
                "path": self.path,
                "dim": self.dim,
                "collections": names,
                "collection_dims": dims,
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:150]}",
                    "path": self.path, "dim": self.dim, "collections": [], "collection_dims": {}}
