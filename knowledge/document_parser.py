"""
Aethroxis Brain - document parser

Parses PDF, TXT, Markdown, JSON, JSONL, CSV and source code. Every format is
validated: empty, corrupt, encrypted or binary files produce an explicit
error instead of silently indexing nothing.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

CODE_EXTS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c", ".h", ".hpp",
    ".rs", ".go", ".rb", ".php", ".cs", ".kt", ".swift", ".sh", ".ps1", ".sql",
    ".html", ".css", ".yml", ".yaml", ".toml", ".ini", ".bat",
}
DOC_EXTS = {".txt", ".md", ".pdf", ".json", ".jsonl", ".csv"}
SUPPORTED_EXTS = CODE_EXTS | DOC_EXTS

_TITLE_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)


def is_supported(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTS


def is_code(filename: str) -> bool:
    return Path(filename).suffix.lower() in CODE_EXTS


def _safe_error(exc: Exception, limit: int = 160) -> str:
    text = str(exc).replace("\n", " ").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


class DocumentParser:
    """Returns parsed records: [{content, metadata}, ...]."""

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
        records, error = self.parse_bytes_detailed(filename, data)
        return None if error else records

    def parse_bytes_detailed(self, filename: str, data: bytes) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Parse bytes and return ``(records, error_message)``.

        On success ``error_message`` is None and ``records`` is a non-empty list
        whose joined text is not blank. On failure ``records`` is empty.
        """
        ext = Path(filename).suffix.lower()
        base_meta: Dict[str, Any] = {
            "source": filename,
            "format": ext.lstrip("."),
            "bytes": len(data),
        }
        if ext not in SUPPORTED_EXTS:
            return [], f"unsupported file type: {ext or '(none)'}"
        if not data:
            return [], "file is empty"
        try:
            if ext == ".pdf":
                records = self._pdf(data, base_meta)
            elif ext in (".json", ".jsonl"):
                records = self._json(data, ext, base_meta)
            elif ext == ".csv":
                records = self._csv(data, base_meta)
            else:
                records = self._text(data, ext, base_meta)
        except ValueError as exc:
            return [], str(exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("parse failed for %s: %s", filename, exc)
            return [], f"could not parse file: {type(exc).__name__}: {_safe_error(exc)}"
        records = [r for r in records if str(r.get("content", "")).strip()]
        if not records:
            return [], "file has no extractable text"
        return records, None

    # ---------------- format handlers ----------------
    @staticmethod
    def _pdf(data: bytes, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        if b"%PDF-" not in data[:1024]:
            raise ValueError("not a valid PDF (missing %PDF header)")
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover
            raise ValueError("PDF support requires the pypdf package") from exc
        try:
            reader = PdfReader(io.BytesIO(data))
            if getattr(reader, "is_encrypted", False):
                try:
                    decrypted = reader.decrypt("")
                except Exception as exc:  # noqa: BLE001
                    raise ValueError("PDF is encrypted and cannot be read") from exc
                if not decrypted:
                    raise ValueError("PDF is encrypted and cannot be read")
            pages = [(page.extract_text() or "") for page in reader.pages]
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"corrupt or unreadable PDF: {_safe_error(exc)}") from exc
        text = "\n".join(pages).strip()
        if not text:
            raise ValueError("PDF has no extractable text (it may be scanned images)")
        return [{"content": text, "metadata": {**meta, "pages": len(pages), "title": None}}]

    @staticmethod
    def _json(data: bytes, ext: str, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("JSON file is not valid UTF-8") from exc
        if ext == ".jsonl":
            records = []
            invalid = 0
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    invalid += 1
            if not records:
                raise ValueError("JSONL file has no valid JSON records")
            rendered = "\n".join(json.dumps(r, ensure_ascii=False, indent=2) for r in records)
            return [{"content": rendered,
                     "metadata": {**meta, "records": len(records), "invalid_lines": invalid}}]
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc.msg} (line {exc.lineno} column {exc.colno})") from exc
        rendered = json.dumps(obj, ensure_ascii=False, indent=2)
        if not rendered.strip():
            raise ValueError("JSON file is empty")
        return [{"content": rendered, "metadata": {**meta, "records": 1}}]

    @staticmethod
    def _csv(data: bytes, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        rows = [r for r in rows if any(cell.strip() for cell in r)]
        if not rows:
            raise ValueError("CSV file has no rows")
        rendered = "\n".join(", ".join(r) for r in rows)
        return [{"content": rendered, "metadata": {**meta, "rows": len(rows)}}]

    @staticmethod
    def _text(data: bytes, ext: str, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        if b"\x00" in data[:4096]:
            raise ValueError("file looks binary (contains NUL bytes), not text")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="replace")
        sample = text[:4096]
        if sample:
            control = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\n\r\t\f\b")
            if control / len(sample) > 0.1:
                raise ValueError("file looks binary or unreadable, not text")
        if not text.strip():
            raise ValueError("file has no extractable text")
        title = None
        if ext == ".md":
            match = _TITLE_RE.search(text)
            if match:
                title = match.group(1).strip()[:160]
        return [{"content": text, "metadata": {**meta, "chars": len(text), "title": title}}]
