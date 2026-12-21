"""
Aethroxis Brain - Embeddings

Two interchangeable embedders, both using the configured dimension
(default 384):

1. NeuralEmbedder  - calls a llama.cpp embedding server (multilingual-e5-small
                     GGUF) over the OpenAI /embeddings API. Real neural
                     multilingual embeddings when the server is running.
                     Responses are dimension-validated.
2. HashingEmbedder - deterministic feature hashing of word uni/bi-grams.
                     Unicode-safe (works for Hindi), no model download.
                     Used as a transparent fallback; /health reports which
                     embedder is active so nothing is hidden.

The active embedder's signature (kind + dimension) is recorded per domain at
ingestion time. If the active embedder changes later, retrieval refuses to mix
incomparable vector spaces and reports an embedding mismatch; reindexing the
domain rebuilds its vectors with the new embedder.
"""
from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from typing import List, Optional, Sequence, Union

import requests

from brain.core.exceptions import EmbeddingError
from knowledge.text_utils import content_terms

logger = logging.getLogger(__name__)

DIM = 384


class HashingEmbedder:
    """Deterministic signed feature hashing over content words + bigrams.

    Stopwords are removed and English words are lightly stemmed before
    hashing, and term frequency is sublinear, so two texts only score high
    when they share actual content words (e.g. "sql", "injection", "prevent").
    """

    kind = "hashing-384 (lexical fallback)"

    def __init__(self, dim: int = DIM):
        self.dim = int(dim)
        self.kind = f"hashing-{self.dim} (lexical fallback)"

    def _embed_one(self, text: str) -> List[float]:
        words = content_terms(text)
        counts: dict = {}
        for w in words:
            counts[w] = counts.get(w, 0.0) + 1.0
        for a, b in zip(words, words[1:]):
            key = f"{a}_{b}"
            counts[key] = counts.get(key, 0.0) + 1.0

        vec = [0.0] * self.dim
        for tok, tf in counts.items():
            weight = 1.0 + math.log(tf)
            if "_" in tok:  # bigrams are supporting signal, not primary
                weight *= 0.6
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            idx = h % self.dim
            sign = 1.0 if (h >> 32) & 1 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def encode(self, texts: Union[str, Sequence[str]]) -> List[List[float]]:
        if isinstance(texts, str):
            texts = [texts]
        return [self._embed_one(t) for t in texts]

    def encode_one(self, text: str) -> List[float]:
        return self._embed_one(text)

    def healthy(self) -> bool:
        return True


class NeuralEmbedder:
    kind = "neural (llama.cpp embeddings)"

    def __init__(self, base_url: str, model: str, timeout: float = 30.0, dim: int = DIM):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self.dim = int(dim)

    def _validate(self, rows: Sequence[Sequence[float]], expected_count: int) -> List[List[float]]:
        if len(rows) != expected_count:
            raise EmbeddingError(
                f"embedding backend returned {len(rows)} vectors for {expected_count} inputs"
            )
        out: List[List[float]] = []
        for i, row in enumerate(rows):
            if not isinstance(row, (list, tuple)):
                raise EmbeddingError(f"embedding {i} is not a vector")
            if len(row) != self.dim:
                raise EmbeddingError(
                    f"embedding dimension mismatch: expected {self.dim}, got {len(row)}"
                )
            out.append([float(v) for v in row])
        return out

    def _post(self, inputs: List[str]) -> List[List[float]]:
        try:
            resp = requests.post(
                f"{self.base_url}/embeddings",
                json={"input": inputs, "model": self.model},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            data = payload["data"]
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"neural embedding request failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(data, list):
            raise EmbeddingError("embedding backend returned malformed data")
        rows = sorted(data, key=lambda r: r.get("index", 0) if isinstance(r, dict) else 0)
        embeddings = [r.get("embedding") for r in rows if isinstance(r, dict)]
        return self._validate(embeddings, len(inputs))

    def encode(self, texts: Union[str, Sequence[str]]) -> List[List[float]]:
        """Embed passages (documents). E5 models expect the `passage: ` prefix."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []
        payload = [t if t.startswith(("passage: ", "query: ")) else "passage: " + t for t in texts]
        return self._post(payload)

    def encode_one(self, text: str) -> List[float]:
        """Embed a search query. E5 models expect the `query: ` prefix."""
        q = text if text.startswith("query: ") else "query: " + text
        return self._post([q])[0]

    def healthy(self, timeout: Optional[float] = None) -> bool:
        try:
            resp = requests.post(
                f"{self.base_url}/embeddings",
                json={"input": ["passage: health probe"], "model": self.model},
                timeout=min(self.timeout, timeout if timeout is not None else 0.75),
            )
            resp.raise_for_status()
            rows = sorted(resp.json()["data"], key=lambda r: r.get("index", 0))
            if len(rows) != 1:
                return False
            emb = rows[0]["embedding"]
            return isinstance(emb, list) and len(emb) == self.dim
        except Exception as exc:  # noqa: BLE001
            logger.debug("neural embedder unavailable: %s", exc)
            return False


class EmbeddingService:
    """Chooses the best available embedder and exposes a stable API.

    * If the neural server is reachable its vectors are used.
    * On a neural failure the service transparently falls back to hashing for
      that call (never returns an error to ingestion/retrieval unless hashing
      itself fails).
    * While on the fallback it re-probes the neural server at most once every
      ``embed_retry_seconds`` so a server that starts later is picked up.
    """

    def __init__(self, settings):
        self.dim = int(getattr(settings, "embed_dim", DIM) or DIM)
        self._neural = NeuralEmbedder(
            settings.embed_base_url, settings.embed_model,
            timeout=float(getattr(settings, "embed_timeout", 30.0) or 30.0),
            dim=self.dim,
        )
        self._hashing = HashingEmbedder(self.dim)
        self._active = None
        self._retry_seconds = max(0.0, float(getattr(settings, "embed_retry_seconds", 30.0) or 0.0))
        self._next_probe = 0.0
        self._last_error: Optional[str] = None
        self._lock = threading.RLock()

    def _pick(self):
        with self._lock:
            now = time.time()
            if self._active is None:
                if self._neural.healthy():
                    self._active = self._neural
                else:
                    self._active = self._hashing
                    self._next_probe = now + self._retry_seconds
                logger.info("embedder active: %s", self._active.kind)
            elif self._active is self._hashing and now >= self._next_probe:
                if self._neural.healthy():
                    self._active = self._neural
                    self._last_error = None
                    logger.info("neural embedder recovered; switching to %s", self._neural.kind)
                else:
                    self._next_probe = now + self._retry_seconds
            return self._active

    @property
    def kind(self) -> str:
        return self._pick().kind

    @property
    def neural_configured(self) -> bool:
        return bool(self._neural.base_url)

    @property
    def signature(self) -> str:
        """Stable id of the active embedding space (kind + dimension)."""
        return f"{self.kind}|dim={self.dim}"

    def encode(self, texts: Union[str, Sequence[str]]) -> List[List[float]]:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return []
        with self._lock:
            active = self._pick()
            try:
                vectors = active.encode(items)
                self._validate(vectors, len(items))
                return vectors
            except EmbeddingError as exc:
                if active is self._hashing:
                    raise
                self._last_error = f"{type(exc).__name__}: {exc}"[:200]
                logger.warning("neural embedder failed (%s); falling back to lexical embedder", exc)
                self._active = self._hashing
                self._next_probe = time.time() + self._retry_seconds
                vectors = self._hashing.encode(items)
                self._validate(vectors, len(items))
                return vectors

    def _validate(self, vectors: Sequence[Sequence[float]], expected: int) -> None:
        if len(vectors) != expected:
            raise EmbeddingError(f"embedder returned {len(vectors)} vectors for {expected} inputs")
        for vec in vectors:
            if len(vec) != self.dim:
                raise EmbeddingError(
                    f"embedder returned dimension {len(vec)}, expected {self.dim}"
                )

    def encode_one(self, text: str) -> List[float]:
        return self.encode([text])[0]

    def health(self) -> dict:
        try:
            active = self._pick()
            if active is self._neural:
                neural_ok = True
            else:
                neural_ok = self._neural.healthy(timeout=0.25)
                if neural_ok:
                    self._next_probe = 0.0
            return {
                "active": active.kind,
                "neural_available": bool(neural_ok),
                "dim": self.dim,
                "dimension_valid": True,
                "fallback": active is self._hashing,
                "last_error": self._last_error,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "active": "unavailable",
                "neural_available": False,
                "dim": self.dim,
                "dimension_valid": False,
                "fallback": False,
                "last_error": f"{type(exc).__name__}: {str(exc)[:150]}",
            }
