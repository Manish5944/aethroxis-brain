"""
Aethroxis Brain - ingestion pipeline (per-domain, strictly isolated)

parse -> chunk -> embed -> upsert vectors -> store metadata/FTS.
Each domain writes only to its own collection and metadata rows.
"""
from __future__ import annotations

import hashlib
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from knowledge.chunking import CodeChunker, RecursiveChunker
from knowledge.document_parser import DocumentParser, is_code, is_supported

logger = logging.getLogger(__name__)

VALID_DOMAINS = ("coding", "code_editing", "cybersecurity")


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
    def domain_dir(self, domain: str) -> Path:
        if domain not in VALID_DOMAINS:
            raise ValueError(f"invalid domain: {domain}")
        return self.documents_root / domain / "documents"

    @staticmethod
    def safe_filename(name: str) -> str:
        """Strip directories and traversal attempts from an uploaded name."""
        name = Path(name).name
        cleaned = "".join(c for c in name if c.isalnum() or c in "._- ()")
        if not cleaned or cleaned.startswith("."):
            raise ValueError("invalid filename")
        return cleaned[:180]

    # ---------------- ingestion ----------------
    def ingest_file(self, domain: str, path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {"status": "error", "detail": f"file not found: {path}"}
        if not is_supported(path.name):
            return {"status": "error", "detail": f"unsupported file type: {path.suffix}"}
        if path.stat().st_size > self.max_bytes:
            return {"status": "error", "detail": "file exceeds size limit"}
        data = path.read_bytes()
        return self._ingest(domain, path.name, data, stored_path=path)

    def ingest_upload(self, domain: str, filename: str, data: bytes) -> Dict[str, Any]:
        if not is_supported(filename):
            return {"status": "error", "detail": f"unsupported file type: {Path(filename).suffix}"}
        if len(data) > self.max_bytes:
            return {"status": "error", "detail": "file exceeds size limit"}
        safe = self.safe_filename(filename)
        target_dir = self.domain_dir(domain)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / safe
        # avoid overwriting a different existing file: add suffix
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != hashlib.sha256(data).hexdigest():
            stem, suffix = target.stem, target.suffix
            target = target_dir / f"{stem}_{int(time.time())}{suffix}"
        target.write_bytes(data)
        return self._ingest(domain, target.name, data, stored_path=target)

    def _ingest(self, domain: str, filename: str, data: bytes,
                stored_path: Path) -> Dict[str, Any]:
        sha = hashlib.sha256(data).hexdigest()
        if self.metadata.find_document(domain, sha):
            return {"status": "duplicate", "domain": domain, "source": str(stored_path),
                    "detail": "identical content already indexed in this domain"}

        parsed = DocumentParser().parse_bytes(filename, data)
        if not parsed:
            return {"status": "error", "detail": "could not parse file"}

        content = "\n\n".join(p["content"] for p in parsed if p["content"].strip())
        if not content.strip():
            return {"status": "error", "detail": "file has no extractable text"}

        chunker = self.code_chunker if is_code(filename) else self.doc_chunker
        chunked = chunker.chunk(content, {"source": filename})
        if not chunked.chunks:
            return {"status": "error", "detail": "no chunks produced"}

        doc_id = self.metadata.add_document(
            domain, filename, sha, {"format": Path(filename).suffix.lstrip(".")}
        )
        vectors = self.embedder.encode(chunked.chunks)
        points = []
        vector_ids = []
        for i, (text, vec) in enumerate(zip(chunked.chunks, vectors)):
            vid = str(uuid.uuid4())
            vector_ids.append(vid)
            points.append({
                "id": vid,
                "vector": vec,
                "payload": {
                    "content": text,
                    "source": filename,
                    "chunk_index": i,
                    "domain": domain,
                    "doc_id": doc_id,
                },
            })
        self.vectors.upsert(domain, points)
        self.metadata.add_chunks(doc_id, domain, filename, chunked.chunks, vector_ids)

        return {
            "status": "indexed",
            "domain": domain,
            "source": filename,
            "chunks": len(chunked.chunks),
            "chars": len(content),
        }

    def reindex_domain(self, domain: str) -> Dict[str, Any]:
        directory = self.domain_dir(domain)
        if not directory.exists():
            return {"status": "empty", "domain": domain, "indexed": 0}
        results = []
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.stat().st_size == 0:
                continue
            if "__pycache__" in path.parts or path.name.startswith(".") or path.name == "__init__.py":
                continue
            results.append(self.ingest_file(domain, path))
        indexed = sum(1 for r in results if r["status"] == "indexed")
        duplicates = sum(1 for r in results if r["status"] == "duplicate")
        errors = [r for r in results if r["status"] == "error"]
        return {
            "status": "done",
            "domain": domain,
            "indexed": indexed,
            "duplicates": duplicates,
            "errors": errors[:10],
            "scanned": len(results),
        }
