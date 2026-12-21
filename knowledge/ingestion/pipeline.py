"""
Aethroxis Brain - ingestion pipeline (tenant + domain isolated)

parse -> chunk -> embed -> upsert vectors -> store metadata/FTS.

Reliability guarantees:
* parsing/validation happens before any file or database write;
* a failed upload does not leave a new file behind;
* vectors are upserted before the metadata transaction, and new vectors are
  deleted if the metadata transaction fails (no orphan vectors from the call);
* replacing a changed document bumps its version and removes old chunks/FTS
  rows in the same transaction; old vectors are deleted afterwards and any
  leftover is removed by ``orphan_cleanup``;
* reindexing detects a changed embedder signature and rebuilds that tenant's
  domain collection and vectors with the active embedder;
* reindexing prunes documents whose source file no longer exists.

Layout:
* default tenant:  <documents_root>/<domain>/documents/...   (legacy path)
* other tenants:   <documents_root>/<domain>/tenants/<tenant>/documents/...
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from knowledge.chunking import CodeChunker, RecursiveChunker
from knowledge.document_parser import DocumentParser, is_code, is_supported
from knowledge.metadata_store import validate_tenant

logger = logging.getLogger(__name__)

VALID_DOMAINS = ("coding", "code_editing", "cybersecurity")


def _short_error(exc: Exception, limit: int = 200) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


class IngestionPipeline:
    def __init__(self, embedder, vector_store, metadata_store, documents_root: str,
                 max_upload_mb: int = 20):
        self.embedder = embedder
        self.vectors = vector_store
        self.metadata = metadata_store
        self.documents_root = Path(documents_root)
        self.max_bytes = max_upload_mb * 1024 * 1024
        self.doc_chunker = RecursiveChunker(chunk_size=1200, chunk_overlap=200)
        self.code_chunker = CodeChunker(chunk_size=1200, chunk_overlap=100)

    # ---------------- validation ----------------
    def domain_dir(self, domain: str, tenant: str = "default") -> Path:
        if domain not in VALID_DOMAINS:
            raise ValueError(f"invalid domain: {domain}")
        tenant_id = validate_tenant(tenant)
        base = self.documents_root / domain
        if tenant_id == "default":
            return base / "documents"
        return base / "tenants" / tenant_id / "documents"

    @staticmethod
    def safe_filename(name: str) -> str:
        """Strip directories and traversal attempts from an uploaded name."""
        name = Path(name).name
        cleaned = "".join(c for c in name if c.isalnum() or c in "._- ()")
        if not cleaned or cleaned.startswith("."):
            raise ValueError("invalid filename")
        if len(cleaned) > 180:
            # Truncate the stem only: cutting the extension off would turn a
            # supported upload into "unsupported file type: (none)".
            path = Path(cleaned)
            suffix = path.suffix[:40]
            stem = path.stem if path.suffix else cleaned
            cleaned = stem[: max(1, 180 - len(suffix))] + suffix
        return cleaned

    @property
    def embed_signature(self) -> Optional[str]:
        return getattr(self.embedder, "signature", None)

    # ---------------- prepare (no side effects) ----------------
    def _prepare(self, filename: str, data: bytes) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        records, error = DocumentParser().parse_bytes_detailed(filename, data)
        if error or not records:
            return None, error or "could not parse file"
        content = "\n\n".join(
            str(r.get("content", "")) for r in records if str(r.get("content", "")).strip()
        )
        if not content.strip():
            return None, "file has no extractable text"
        chunker = self.code_chunker if is_code(filename) else self.doc_chunker
        chunked = chunker.chunk(content, {"source": filename})
        chunks = [c for c in chunked.chunks if c and c.strip()]
        if not chunks:
            return None, "no chunks produced"
        title = None
        for rec in records:
            meta = rec.get("metadata") or {}
            if meta.get("title"):
                title = meta["title"]
                break
        meta: Dict[str, Any] = {
            "format": Path(filename).suffix.lstrip("."),
            "chars": len(content),
            "chunks": len(chunks),
            "chunker": type(chunker).__name__,
            "title": title,
        }
        return {"content": content, "chunks": chunks, "meta": meta}, None

    # ---------------- persist (atomic with cleanup) ----------------
    def _persist(self, domain: str, source: str, sha: str, prepared: Dict[str, Any],
                 *, replace_record: Optional[Dict[str, Any]] = None,
                 tenant: str = "default") -> Dict[str, Any]:
        tenant_id = validate_tenant(tenant)
        chunks: List[str] = prepared["chunks"]
        meta: Dict[str, Any] = {**prepared["meta"], "sha256": sha}
        version = self.metadata.latest_version(domain, source, tenant_id) + 1

        try:
            vectors = self.embedder.encode(chunks)
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "detail": f"embedding failed: {_short_error(exc)}"}
        # Read the signature AFTER encoding: a neural embedder that failed
        # mid-call may have fallen back to the lexical embedder, so the
        # recorded signature must match the vectors that were actually made.
        signature = self.embed_signature
        if len(vectors) != len(chunks):
            return {
                "status": "error",
                "detail": f"embedding count mismatch: got {len(vectors)} vectors for {len(chunks)} chunks",
            }

        points: List[Dict[str, Any]] = []
        vector_ids: List[str] = []
        for i, (text, vec) in enumerate(zip(chunks, vectors)):
            vid = str(uuid.uuid4())
            vector_ids.append(vid)
            points.append({
                "id": vid,
                "vector": vec,
                "payload": {
                    "content": text,
                    "source": source,
                    "chunk_index": i,
                    "domain": domain,
                    "tenant_id": tenant_id,
                    "version": version,
                    "sha256": sha[:16],
                },
            })

        try:
            self.vectors.upsert(domain, points, tenant=tenant_id)
        except Exception as exc:  # noqa: BLE001
            try:
                self.vectors.delete_points(domain, vector_ids, tenant=tenant_id)
            except Exception:  # noqa: BLE001
                logger.warning("could not roll back vectors after upsert failure", exc_info=True)
            return {"status": "error", "detail": f"vector store failed: {_short_error(exc)}"}

        try:
            tx = self.metadata.add_document_with_chunks(
                domain,
                source,
                sha,
                meta,
                chunks,
                vector_ids,
                version=version,
                embedder_signature=signature,
                replace_source=replace_record["source"] if replace_record else None,
                tenant=tenant_id,
            )
        except Exception as exc:  # noqa: BLE001
            try:
                self.vectors.delete_points(domain, vector_ids, tenant=tenant_id)
            except Exception:  # noqa: BLE001
                logger.warning("could not roll back vectors after metadata failure", exc_info=True)
            return {"status": "error", "detail": f"metadata store failed: {_short_error(exc)}"}

        warnings: List[str] = []
        removed_ids = tx.get("removed_vector_ids") or []
        if removed_ids:
            try:
                self.vectors.delete_points(domain, removed_ids, tenant=tenant_id)
            except Exception as exc:  # noqa: BLE001
                warnings.append("old vectors could not be deleted; run knowledge cleanup")
                logger.warning("old vector cleanup failed for %s/%s: %s", domain, source, exc)

        result: Dict[str, Any] = {
            "status": "indexed",
            "domain": domain,
            "source": source,
            "chunks": len(chunks),
            "chars": prepared["meta"]["chars"],
            "version": tx["version"],
            "sha256": sha,
            "embedder": signature,
            "replaced": bool(replace_record),
            "tenant": tenant_id,
        }
        if warnings:
            result["warnings"] = warnings
        return result

    # ---------------- ingestion entry points ----------------
    def _duplicate(self, domain: str, record: Dict[str, Any], detail: str) -> Dict[str, Any]:
        return {
            "status": "duplicate",
            "domain": domain,
            "source": record["source"],
            "version": record.get("version", 1),
            "sha256": record.get("sha256"),
            "detail": detail,
        }

    def ingest_upload(self, domain: str, filename: str, data: bytes,
                      tenant: str = "default") -> Dict[str, Any]:
        target_dir = self.domain_dir(domain, tenant)  # validates domain + tenant
        tenant_id = validate_tenant(tenant)
        if not is_supported(filename):
            return {"status": "error", "detail": f"unsupported file type: {Path(filename).suffix}"}
        if len(data) == 0:
            return {"status": "error", "detail": "file is empty"}
        if len(data) > self.max_bytes:
            return {"status": "error", "detail": "file exceeds size limit"}
        try:
            safe = self.safe_filename(filename)
        except ValueError as exc:
            return {"status": "error", "detail": str(exc)}
        sha = hashlib.sha256(data).hexdigest()

        existing_by_sha = self.metadata.find_document_record(domain, sha, tenant=tenant_id)
        if existing_by_sha:
            return self._duplicate(
                domain, existing_by_sha, "identical content already indexed in this domain"
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / safe
        if target.exists() or self.metadata.find_by_source(domain, target.name, tenant=tenant_id):
            same_file = False
            if target.exists():
                try:
                    same_file = hashlib.sha256(target.read_bytes()).hexdigest() == sha
                except OSError:
                    same_file = False
            rec = self.metadata.find_by_source(domain, target.name, tenant=tenant_id)
            conflict = (target.exists() and not same_file) or (
                rec is not None and rec.get("sha256") != sha
            )
            if conflict:
                stem, suffix = target.stem, target.suffix
                stamp = int(time.time())
                counter = 0
                while True:
                    counter += 1
                    name = (
                        f"{stem}_{stamp}{suffix}" if counter == 1
                        else f"{stem}_{stamp}_{counter}{suffix}"
                    )
                    target = target_dir / name
                    rec2 = self.metadata.find_by_source(domain, target.name, tenant=tenant_id)
                    if not target.exists() and rec2 is None:
                        break
                    if counter > 1000:
                        return {"status": "error", "detail": "could not choose a unique filename"}

        prepared, error = self._prepare(target.name, data)
        if error or prepared is None:
            return {"status": "error", "detail": error or "could not parse file"}

        created = False
        tmp = None
        try:
            if not target.exists():
                tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, target)
                tmp = None
                created = True
            result = self._persist(
                domain, target.name, sha, prepared, replace_record=None, tenant=tenant_id
            )
        except OSError as exc:
            for leftover in (tmp, target if created else None):
                if leftover is not None:
                    try:
                        leftover.unlink()
                    except OSError:
                        pass
            # Never echo the server-side storage path in an API response.
            reason = exc.strerror or "write failed"
            return {"status": "error", "detail": f"could not store upload: {type(exc).__name__}: {reason}"}

        if result.get("status") == "error" and created:
            try:
                target.unlink()
            except OSError:
                logger.warning("could not remove failed upload %s", target)
        return result

    def ingest_file(self, domain: str, path: Path, source: Optional[str] = None,
                    force: bool = False, tenant: str = "default") -> Dict[str, Any]:
        self.domain_dir(domain, tenant)  # validates domain + tenant
        tenant_id = validate_tenant(tenant)
        if not path.is_file():
            return {"status": "error", "detail": f"file not found: {path.name}"}
        if not is_supported(path.name):
            return {"status": "error", "detail": f"unsupported file type: {path.suffix}"}
        try:
            size = path.stat().st_size
        except OSError as exc:
            return {"status": "error", "detail": f"cannot stat file: {_short_error(exc)}"}
        src = source or path.name
        if size == 0:
            return {"status": "error", "source": src, "detail": "file is empty"}
        if size > self.max_bytes:
            return {"status": "error", "source": src, "detail": "file exceeds size limit"}
        try:
            data = path.read_bytes()
        except OSError as exc:
            return {"status": "error", "source": src, "detail": f"cannot read file: {_short_error(exc)}"}
        sha = hashlib.sha256(data).hexdigest()
        existing_source = self.metadata.find_by_source(domain, src, tenant=tenant_id)
        existing_sha = self.metadata.find_document_record(domain, sha, tenant=tenant_id)

        if not force and existing_source and existing_source.get("sha256") == sha:
            return self._duplicate(domain, existing_source, "unchanged: identical content already indexed")
        if existing_sha and (existing_source is None or existing_sha["source"] != src):
            return self._duplicate(domain, existing_sha, "identical content already indexed in this domain")

        replace_record = existing_source if (
            (existing_source and existing_source.get("sha256") != sha)
            or (force and existing_source)
        ) else None
        prepared, error = self._prepare(src, data)
        if error or prepared is None:
            return {"status": "error", "source": src, "detail": error or "could not parse file"}
        return self._persist(
            domain, src, sha, prepared, replace_record=replace_record, tenant=tenant_id
        )

    def reindex_domain(self, domain: str, tenant: str = "default") -> Dict[str, Any]:
        directory = self.domain_dir(domain, tenant)  # validates domain + tenant
        tenant_id = validate_tenant(tenant)
        current_sig = self.embed_signature
        stored_sig = self.metadata.get_embedding_signature(domain, tenant_id)
        existing_before = self.metadata.list_documents(domain, tenant=tenant_id)
        force = bool(stored_sig and current_sig and stored_sig != current_sig)

        if not directory.exists():
            return {
                "status": "empty", "domain": domain, "indexed": 0, "duplicates": 0,
                "errors": [], "scanned": 0, "removed": 0, "reindexed_embedding": False,
            }

        if force:
            try:
                self.vectors.reset_domain(domain, tenant=tenant_id)
            except Exception as exc:  # noqa: BLE001
                return {
                    "status": "error", "domain": domain, "indexed": 0, "duplicates": 0,
                    "errors": [{"status": "error", "detail": f"could not reset vectors: {_short_error(exc)}"}],
                    "scanned": 0, "removed": 0, "reindexed_embedding": False,
                }

        results: List[Dict[str, Any]] = []
        found_sources = set()
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(directory).parts
            if "__pycache__" in rel_parts or any(part.startswith(".") for part in rel_parts):
                continue
            if path.name == "__init__.py":
                continue
            rel = path.relative_to(directory).as_posix()
            found_sources.add(rel)
            results.append(
                self.ingest_file(domain, path, source=rel, force=force, tenant=tenant_id)
            )

        # prune documents whose source file no longer exists in the folder
        removed = 0
        prune_errors: List[Dict[str, Any]] = []
        docs_now = self.metadata.list_documents(domain, tenant=tenant_id)
        for doc in docs_now:
            if doc["source"] in found_sources:
                continue
            try:
                detail = self.metadata.delete_document_detailed(
                    domain, doc["source"], tenant=tenant_id
                )
                if detail.get("vector_ids"):
                    try:
                        self.vectors.delete_points(
                            domain, detail["vector_ids"], tenant=tenant_id
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("pruned document vectors could not be deleted: %s", exc)
                removed += 1
            except Exception as exc:  # noqa: BLE001
                prune_errors.append({"source": doc["source"], "detail": _short_error(exc)})

        indexed = sum(1 for r in results if r.get("status") == "indexed")
        duplicates = sum(1 for r in results if r.get("status") == "duplicate")
        errors = [r for r in results if r.get("status") == "error"] + prune_errors

        docs_after = self.metadata.list_documents(domain, tenant=tenant_id)
        try:
            if not docs_after:
                if stored_sig is not None:
                    self.metadata.set_embedding_signature(domain, None, tenant=tenant_id)
            elif current_sig and (
                (force and indexed > 0) or stored_sig is None or (not force and docs_after != existing_before)
            ):
                if stored_sig != current_sig and (not force or indexed > 0):
                    self.metadata.set_embedding_signature(domain, current_sig, tenant=tenant_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not update embedder signature for %s: %s", domain, exc)

        return {
            "status": "done",
            "domain": domain,
            "indexed": indexed,
            "duplicates": duplicates,
            "errors": errors[:10],
            "scanned": len(results),
            "removed": removed,
            "reindexed_embedding": force,
            "embedder_signature": current_sig,
        }

    # ---------------- deletion / cleanup ----------------
    def delete_document(self, domain: str, source: str, remove_file: bool = True,
                        tenant: str = "default") -> Dict[str, Any]:
        domain_path = self.domain_dir(domain, tenant)  # validates domain + tenant
        tenant_id = validate_tenant(tenant)
        detail = self.metadata.delete_document_detailed(domain, source, tenant=tenant_id)
        if not detail.get("deleted"):
            return {"status": "not_found", "domain": domain, "source": source,
                    "detail": "document not found"}
        warnings: List[str] = []
        vectors_removed = 0
        vector_ids = detail.get("vector_ids") or []
        if vector_ids:
            try:
                self.vectors.delete_points(domain, vector_ids, tenant=tenant_id)
                vectors_removed = len(vector_ids)
            except Exception as exc:  # noqa: BLE001
                warnings.append("vector deletion failed; run knowledge cleanup to remove orphans")
                logger.warning("vector deletion failed for %s/%s: %s", domain, source, exc)
        file_removed = False
        if remove_file:
            try:
                base = domain_path.resolve()
                target = (domain_path / source).resolve()
                if target.is_relative_to(base) and target.is_file():
                    target.unlink()
                    file_removed = True
            except OSError as exc:
                warnings.append(f"could not remove stored file: {type(exc).__name__}")
                logger.warning("could not remove stored file %s: %s", source, exc)
        result: Dict[str, Any] = {
            "status": "deleted",
            "domain": domain,
            "source": source,
            "chunks_removed": detail.get("chunks", 0),
            "vectors_removed": vectors_removed,
            "file_removed": file_removed,
        }
        if warnings:
            result["warnings"] = warnings
        return result

    def orphan_cleanup(self, domain: Optional[str] = None,
                       tenant: Optional[str] = None) -> Dict[str, Any]:
        domains = [domain] if domain else list(VALID_DOMAINS)
        for d in domains:
            self.domain_dir(d)  # validate
        if tenant is not None:
            tenants = [validate_tenant(tenant)]
            scoped = True
        else:
            found = set(self.metadata.list_tenants_with_documents())
            found.update(c["tenant"] for c in self.vectors.collections_detail())
            found.add("default")
            tenants = sorted(found)
            scoped = len(tenants) == 1
        try:
            meta_report = self.metadata.orphan_cleanup_metadata()
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "detail": _short_error(exc)}
        report: Dict[str, Any] = {}
        total_removed = 0
        for t in tenants:
            for d in domains:
                key = d if scoped else f"{t}/{d}"
                entry: Dict[str, Any] = {
                    "tenant": t, "domain": d, "vectors_removed": 0,
                    "vectors_total": 0, "error": None,
                }
                try:
                    db_ids = set(self.metadata.get_vector_ids(d, tenant=t))
                    store_ids = self.vectors.list_ids(d, tenant=t)
                    orphan_ids = sorted(store_ids - db_ids)
                    if orphan_ids:
                        self.vectors.delete_points(d, orphan_ids, tenant=t)
                    entry["vectors_removed"] = len(orphan_ids)
                    entry["vectors_total"] = len(store_ids)
                    total_removed += len(orphan_ids)
                except Exception as exc:  # noqa: BLE001
                    entry["error"] = _short_error(exc)
                report[key] = entry
        return {
            "status": "done",
            "metadata": meta_report,
            "domains": report,
            "total_vectors_removed": total_removed,
        }

    def list_documents(self, domain: Optional[str] = None,
                       tenant: Optional[str] = None) -> List[Dict[str, Any]]:
        if domain is not None:
            self.domain_dir(domain)  # validate
        return self.metadata.list_documents(domain, tenant=tenant)
