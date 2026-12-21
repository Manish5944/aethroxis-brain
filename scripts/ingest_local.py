"""
Local knowledge ingestion (no API server needed).

Usage:
    python scripts/ingest_local.py index <domain>              # reindex domain documents folder
    python scripts/ingest_local.py upload <domain> <file>...   # ingest files into a domain
    python scripts/ingest_local.py stats                       # show per-domain counts
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.core.config_manager import get_settings
from knowledge.embeddings import EmbeddingService
from knowledge.ingestion import IngestionPipeline, VALID_DOMAINS
from knowledge.metadata_store import MetadataStore
from knowledge.vector_store import VectorStore


def build(settings):
    metadata = MetadataStore(settings.metadata_db)
    vectors = VectorStore(settings.vector_dir, settings.embed_dim)
    embedder = EmbeddingService(settings)
    pipeline = IngestionPipeline(embedder, vectors, metadata, settings.documents_root,
                                 max_upload_mb=settings.max_upload_mb)
    return metadata, vectors, embedder, pipeline


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    settings = get_settings(reload=True)
    metadata, vectors, embedder, pipeline = build(settings)
    try:
        if cmd == "index":
            domain = argv[2]
            if domain not in VALID_DOMAINS:
                print(f"invalid domain: {domain}")
                return 2
            print(json.dumps(pipeline.reindex_domain(domain), ensure_ascii=False, indent=2))
        elif cmd == "upload":
            domain = argv[2]
            if domain not in VALID_DOMAINS:
                print(f"invalid domain: {domain}")
                return 2
            for raw in argv[3:]:
                p = Path(raw)
                if p.is_dir():
                    for f in sorted(p.rglob("*")):
                        if f.is_file():
                            print(json.dumps(pipeline.ingest_file(domain, f), ensure_ascii=False))
                elif p.is_file():
                    print(json.dumps(pipeline.ingest_file(domain, p), ensure_ascii=False))
                else:
                    print(json.dumps({"status": "error", "detail": f"not found: {raw}"}))
        elif cmd == "stats":
            stats = metadata.domain_stats()
            counts = vectors.counts()
            out = {}
            for d in VALID_DOMAINS:
                out[d] = {
                    "documents": stats.get(d, {}).get("documents", 0),
                    "chunks": stats.get(d, {}).get("chunks", 0),
                    "vectors": counts.get(f"aethroxis_{d}", 0),
                }
            print(json.dumps({"embedder": embedder.kind, "domains": out}, ensure_ascii=False, indent=2))
        else:
            print(__doc__)
            return 2
    finally:
        vectors.close()
        metadata.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
