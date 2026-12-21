"""
Aethroxis Brain - Chunking

Chunking strategies for documents and code.
Supports recursive, fixed-size, and language-aware chunking for source code.
"""

import logging
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ChunkResult:
    """Result of chunking a document."""
    chunks: List[str]
    metadata: List[Dict[str, Any]]
    chunk_ids: List[str]


class Chunker:
    """Base class for document chunkers."""

    def chunk(self, content: str, metadata: Dict[str, Any]) -> ChunkResult:
        """Split content into chunks. Must be implemented by subclasses."""
        raise NotImplementedError

    def get_chunk_info(self) -> Dict[str, Any]:
        """Get information about chunking strategy."""
        return {"strategy": self.__class__.__name__}


class RecursiveChunker(Chunker):
    """Markdown-aware chunking.

    Text is first split at markdown headings (headings inside fenced code
    blocks are ignored) so each chunk covers one coherent section. Sections
    longer than ``chunk_size`` are split at paragraph boundaries and packed
    up to ``chunk_size``; an over-long paragraph is sliced with ``chunk_overlap``.
    """

    _HEADING = re.compile(r"^(#{1,6})\s+")
    _FENCE = re.compile(r"^\s*```")

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _sections(self, content: str) -> List[str]:
        sections: List[str] = []
        current: List[str] = []
        in_fence = False
        for line in content.splitlines():
            if self._FENCE.match(line):
                in_fence = not in_fence
            is_heading = (not in_fence) and bool(self._HEADING.match(line))
            if is_heading and any(ln.strip() for ln in current):
                sections.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if any(ln.strip() for ln in current):
            sections.append("\n".join(current).strip())
        return [s for s in sections if s]

    def _split_long(self, text: str) -> List[str]:
        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text] if text else []
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        parts: List[str] = []
        buf = ""
        for para in paragraphs:
            if len(para) > self.chunk_size:
                if buf:
                    parts.append(buf)
                    buf = ""
                step = max(1, self.chunk_size - self.chunk_overlap)
                for start in range(0, len(para), step):
                    piece = para[start:start + self.chunk_size].strip()
                    if piece:
                        parts.append(piece)
                continue
            if not buf:
                buf = para
            elif len(buf) + 2 + len(para) <= self.chunk_size:
                buf = f"{buf}\n\n{para}"
            else:
                parts.append(buf)
                buf = para
        if buf:
            parts.append(buf)
        return parts

    def chunk(self, content: str, metadata: Dict[str, Any]) -> ChunkResult:
        """Split content into section-aware chunks."""
        chunks: List[str] = []
        for section in self._sections(content):
            chunks.extend(self._split_long(section))
        if not chunks and content.strip():
            chunks = [content.strip()]

        # Build metadata for each chunk
        chunk_metadata = []
        for i in range(len(chunks)):
            chunk_metadata.append({
                **metadata,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            })

        chunk_ids = [f"chunk_{i}" for i in range(len(chunks))]

        return ChunkResult(
            chunks=chunks,
            metadata=chunk_metadata,
            chunk_ids=chunk_ids,
        )


class CodeChunker(Chunker):
    """Language-aware chunker for source code.

    Unlike a raw sliding window this chunker prefers to break at blank lines or
    at new lines that start a new top-level/indented definition (``def``,
    ``class``, ``function``, ``import``, ...), so functions are rarely split
    mid-line. Consecutive chunks overlap by up to ``chunk_overlap`` characters
    (aligned to a newline when possible) to keep context across boundaries.
    """

    _BOUNDARY = re.compile(
        r"^\s*(?:async\s+def|def|class|function|export\s+|import\s+|from\s+|"
        r"public\s+|private\s+|protected\s+|func\s+|fn\s+|struct\s+|impl\s+|"
        r"interface\s+|type\s+|const\s+|let\s+|var\s+|@\w+|#\s|//\s|/\*)"
    )
    _DEF = re.compile(
        r"^(?:async\s+def|def|class|function|export\s+|public\s+|private\s+|"
        r"protected\s+|func\s+|struct\s+|impl\s+|interface\s+)"
    )

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        self.chunk_size = max(100, int(chunk_size))
        self.chunk_overlap = max(0, min(int(chunk_overlap), self.chunk_size // 2))

    def _find_break(self, content: str, start: int, target_end: int) -> int:
        """Pick a line boundary near ``target_end`` (searching a small window)."""
        n = len(content)
        if target_end >= n:
            return n
        window_lo = max(start + 1, target_end - min(400, self.chunk_size // 3))
        window_hi = min(n, target_end + 100)
        best_def = -1
        best_blank = -1
        best_line = -1
        pos = content.rfind("\n", window_lo, window_hi)
        while pos != -1:
            line_start = pos + 1
            line_end = content.find("\n", line_start)
            if line_end == -1:
                line_end = n
            line = content[line_start:line_end]
            if not line.strip():  # blank line
                if pos > best_blank:
                    best_blank = pos
            else:
                if self._DEF.match(line) and pos > best_def:
                    best_def = pos
                if pos > best_line:
                    best_line = pos
            prev = content.rfind("\n", window_lo, pos)
            if prev == pos:
                break
            pos = prev
        # Prefer a definition boundary, then a blank line, then any line end.
        for candidate in (best_def, best_blank, best_line):
            if candidate > start:
                return candidate
        return target_end

    def _line_of(self, content: str, offset: int) -> int:
        return content.count("\n", 0, max(0, offset)) + 1

    def chunk(self, content: str, metadata: Dict[str, Any]) -> ChunkResult:
        """Split code content respecting line and definition boundaries."""
        chunks: List[str] = []
        spans: List[tuple] = []
        start = 0
        n = len(content)
        while start < n:
            remaining = n - start
            if remaining <= self.chunk_size:
                end = n
            else:
                target_end = start + self.chunk_size
                end = self._find_break(content, start, target_end)
                if end <= start:
                    end = min(n, target_end)
            piece = content[start:end]
            stripped = piece.strip()
            if stripped:
                lead = len(piece) - len(piece.lstrip())
                trail = len(piece) - len(piece.rstrip())
                chunks.append(stripped)
                spans.append((start + lead, end - trail))
            if end >= n:
                break
            next_start = end - self.chunk_overlap
            if next_start <= start:
                next_start = end
            if self.chunk_overlap > 0:
                nl = content.find("\n", next_start, end)
                if nl != -1 and nl + 1 < end:
                    next_start = nl + 1
            start = max(start + 1, next_start)

        chunk_metadata = []
        for i, (s, e) in enumerate(spans):
            chunk_metadata.append({
                **metadata,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "is_code": True,
                "line_start": self._line_of(content, s),
                "line_end": self._line_of(content, e),
            })

        chunk_ids = [f"code_chunk_{i}" for i in range(len(chunks))]
        return ChunkResult(
            chunks=chunks,
            metadata=chunk_metadata,
            chunk_ids=chunk_ids,
        )

    def get_chunk_info(self) -> Dict[str, Any]:
        return {
            "strategy": "code-aware",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }