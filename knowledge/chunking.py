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
    """Language-aware chunker for source code."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, content: str, metadata: Dict[str, Any]) -> ChunkResult:
        """Split code content while respecting language syntax."""
        # For now, use recursive chunking but preserve function boundaries
        # when possible
        chunks = []
        start = 0

        while start < len(content):
            end = start + self.chunk_size

            # Try to find a reasonable breaking point
            if end < len(content):
                # Look for function boundaries, import blocks, etc.
                search_start = max(start, end - 100)
                search_end = min(end + 100, len(content))
                segment = content[search_start:search_end]

                # Look for common code patterns to break at
                break_points = [
                    "\n\n",  # double newlines
                    "\n# ",  # Python comments
                    "\nimport ",  # Python imports
                    "\nfrom ",  # Python from imports
                    "}\n",  # Block ending
                ]

                best_break = -1
                for pattern in break_points:
                    pos = segment.rfind(pattern, 0, self.chunk_size - search_start)
                    if pos > best_break:
                        best_break = pos

                if best_break > 0:
                    actual_end = search_start + best_break + len(pattern.split("\n")[0])
                    end = min(actual_end, len(content))

            chunk = content[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end

        # Build metadata for each chunk
        chunk_metadata = []
        for i in range(len(chunks)):
            chunk_metadata.append({
                **metadata,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "is_code": True,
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