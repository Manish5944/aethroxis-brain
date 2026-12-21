"""Lexical reranking layer for hybrid retrieval candidates."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from knowledge.text_utils import content_terms


class Reranker:
    name = "none"

    def rerank(self, query: str, candidates: Sequence[Dict[str, Any]],
               top_k: int) -> List[Dict[str, Any]]:
        return list(candidates)[:top_k]


class LexicalReranker(Reranker):
    """Deterministic reranker combining the fusion score with query coverage.

    ``final = (1 - alpha) * normalized_base + alpha * (0.7 * term_coverage + 0.3 * phrase)``

    It uses no model and no external service, so it works offline and with
    both the hashing and neural embedders. Its purpose is to promote chunks
    that contain more of the question's content terms when RRF alone leaves
    near-ties.
    """

    name = "lexical"

    def __init__(self, alpha: float = 0.25):
        self.alpha = min(1.0, max(0.0, float(alpha)))

    def rerank(self, query: str, candidates: Sequence[Dict[str, Any]],
               top_k: int) -> List[Dict[str, Any]]:
        if not candidates:
            return []
        q_terms = list(dict.fromkeys(content_terms(query)))
        q_set = set(q_terms)
        norm_query = re.sub(r"\s+", " ", (query or "").strip().lower())
        max_base = max(float(c.get("score", 0.0)) for c in candidates) or 1.0
        scored: List[Dict[str, Any]] = []
        for cand in candidates:
            content = cand.get("content", "") or ""
            d_terms = set(content_terms(content))
            coverage = (len(q_set & d_terms) / len(q_set)) if q_set else 0.0
            phrase = 1.0 if (len(norm_query) >= 8 and norm_query in content.lower()) else 0.0
            base = float(cand.get("score", 0.0)) / max_base
            final = (1.0 - self.alpha) * base + self.alpha * (0.7 * coverage + 0.3 * phrase)
            item = dict(cand)
            item["base_score"] = float(cand.get("score", 0.0))
            item["lexical_coverage"] = round(coverage, 4)
            item["rerank_score"] = round(final, 6)
            item["score"] = final
            scored.append(item)
        scored.sort(key=lambda c: (c["rerank_score"], c["base_score"]), reverse=True)
        return scored[:top_k]


def get_reranker(name: str, alpha: float = 0.25) -> Reranker:
    key = (name or "lexical").strip().lower()
    if key in ("none", "off", "disabled"):
        return Reranker()
    return LexicalReranker(alpha=alpha)
