"""
Aethroxis Brain - document parser

Parses PDF, TXT, Markdown, JSON, JSONL, CSV and source code.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)

CODE_EXTS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c", ".h", ".hpp",
    ".rs", ".go", ".rb", ".php", ".cs", ".kt", ".swift", ".sh", ".ps1", ".sql",
    ".html", ".css", ".yml", ".yaml", ".toml", ".ini", ".bat",
}
DOC_EXTS = {".txt", ".md", ".pdf", ".json", ".jsonl", ".csv"}
SUPPORTED_EXTS = CODE_EXTS | DOC_EXTS


def is_supported(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTS


def is_code(filename: str) -> bool:
    return Path(filename).suffix.lower() in CODE_EXTS


class DocumentParser:
    """Returns a list of parsed records: [{content, metadata}, ...]."""

    def parse_file(self, file_path: str) -> Optional[List[Dict[str, Any]]]:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            return None
        try:
            data = path.read_bytes()
        except OSError as exc:
            logger.warning("cannot read %s: %s", file_path, exc)
            return None
        return self.parse_bytes(path.name, data)

    def parse_bytes(self, filename: str, data: bytes) -> Optional[List[Dict[str, Any]]]:
        ext = Path(filename).suffix.lower()
        base_meta = {"source": filename, "format": ext.lstrip("."), "bytes": len(data)}
        try:
            if ext == ".pdf":
                return self._pdf(data, base_meta)
            if ext in (".json", ".jsonl"):
                return self._json(data, ext, base_meta)
            if ext == ".csv":
                return self._csv(data, base_meta)
            # txt, md, code and everything else textual
            text = data.decode("utf-8", errors="replace")
            return [{"content": text, "metadata": {**base_meta, "chars": len(text)}}]
        except Exception as exc:  # noqa: BLE001
            logger.warning("parse failed for %s: %s", filename, exc)
            return None

    # ---------------- format handlers ----------------
    @staticmethod
    def _pdf(data: bytes, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            from pypdf import PdfReader
        except ImportError:  # pragma: no cover
            logger.warning("pypdf not installed; PDF skipped")
            return []
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
        text = "\n".join(pages).strip()
        return [{"content": text, "metadata": {**meta, "pages": len(pages)}}]

    @staticmethod
    def _json(data: bytes, ext: str, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = data.decode("utf-8", errors="replace")
        if ext == ".jsonl":
            records = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            return [{"content": json.dumps(r, ensure_ascii=False, indent=2),
                     "metadata": {**meta, "records": len(records)}}]
        obj = json.loads(text)
        return [{"content": json.dumps(obj, ensure_ascii=False, indent=2),
                 "metadata": meta}]

    @staticmethod
    def _csv(data: bytes, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = data.decode("utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        rendered = "\n".join(", ".join(r) for r in rows)
        return [{"content": rendered, "metadata": {**meta, "rows": len(rows)}}]
