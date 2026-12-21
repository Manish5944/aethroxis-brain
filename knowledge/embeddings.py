"""
Aethroxis Brain - Embeddings

Two interchangeable embedders, both 384-dimensional:

1. NeuralEmbedder  - calls a llama.cpp embedding server (multilingual-e5-small
                     GGUF) over the OpenAI /embeddings API. Real neural
                     multilingual embeddings when the server is running.
2. HashingEmbedder - deterministic feature hashing of word uni/bi-grams.
                     Unicode-safe (works for Hindi), no model download.
                     Used as a transparent fallback; /health reports which
                     embedder is active so nothing is hidden.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import List, Sequence, Union

import requests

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
        self.dim = dim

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

    def __init__(self, base_url: str, model: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def encode(self, texts: Union[str, Sequence[str]]) -> List[List[float]]:
        """Embed passages (documents). E5 models expect the `passage: ` prefix."""
        if isinstance(texts, str):
            texts = [texts]
        payload = [t if t.startswith(("passage: ", "query: ")) else "passage: " + t for t in texts]
        resp = requests.post(
            f"{self.base_url}/embeddings",
            json={"input": payload, "model": self.model},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        rows = sorted(data, key=lambda r: r.get("index", 0))
        return [row["embedding"] for row in rows]

    def encode_one(self, text: str) -> List[float]:
        """Embed a search query. E5 models expect the `query: ` prefix."""
        q = text if text.startswith("query: ") else "query: " + text
        resp = requests.post(
            f"{self.base_url}/embeddings",
            json={"input": [q], "model": self.model},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda r: r.get("index", 0))
        return data[0]["embedding"]

    def healthy(self) -> bool:
        try:
            resp = requests.post(
                f"{self.base_url}/embeddings",
                json={"input": ["passage: health probe"], "model": self.model},
                timeout=min(self.timeout, 0.75),
            )
            resp.raise_for_status()
            rows = sorted(resp.json()["data"], key=lambda r: r.get("index", 0))
            return len(rows) == 1 and len(rows[0]["embedding"]) == DIM
        except Exception as exc:  # noqa: BLE001
            logger.debug("neural embedder unavailable: %s", exc)
            return False


class EmbeddingService:
    """Chooses the best available embedder and exposes a stable API."""

    def __init__(self, settings):
        self._neural = NeuralEmbedder(settings.embed_base_url, settings.embed_model)
        self._hashing = HashingEmbedder(settings.embed_dim)
        self._active = None

    def _pick(self):
        if self._active is None:
            self._active = self._neural if self._neural.healthy() else self._hashing
            logger.info("embedder active: %s", self._active.kind)
        return self._active

    @property
    def kind(self) -> str:
        return self._pick().kind

    def encode(self, texts: Union[str, Sequence[str]]) -> List[List[float]]:
        return self._pick().encode(texts)

    def encode_one(self, text: str) -> List[float]:
        return self.encode([text])[0]

    def health(self) -> dict:
        active = self.kind
        # If the neural embedder is already active there is nothing to probe;
        # otherwise probe it once (short timeout) so the report stays honest.
        neural_ok = True if active is self._neural else self._neural.healthy()
        return {
            "active": active,
            "neural_available": neural_ok,
            "dim": DIM,
        }
