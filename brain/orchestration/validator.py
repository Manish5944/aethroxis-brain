"""Deterministic validation helpers for orchestrated reasoning.

These checks operate on model outputs and retrieved evidence only. They do
not expose or construct chain-of-thought.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from brain.response_generator import clean_repetition, sanitize_citation_markers

_CITATION_RE = re.compile(r"\[S(\d+)\]")


@dataclass
class AnswerValidation:
    ok: bool
    cleaned_text: str
    issues: List[str] = field(default_factory=list)
    fabricated_citations: int = 0
    loop_trimmed: bool = False


def validate_answer(text: str, n_sources: int) -> AnswerValidation:
    raw = (text or "").strip()
    issues: List[str] = []
    if not raw:
        return AnswerValidation(ok=False, cleaned_text="", issues=["empty_answer"])
    fabricated = 0
    for match in _CITATION_RE.finditer(raw):
        idx = int(match.group(1))
        if idx < 1 or idx > n_sources:
            fabricated += 1
    cleaned = clean_repetition(raw)
    loop_trimmed = cleaned != raw
    if loop_trimmed:
        issues.append("repetition_loop_trimmed")
    cleaned = sanitize_citation_markers(cleaned, n_sources)
    if fabricated:
        issues.append("fabricated_citations_removed")
    if not cleaned.strip():
        return AnswerValidation(
            ok=False, cleaned_text="", issues=issues + ["empty_after_cleaning"],
            fabricated_citations=fabricated, loop_trimmed=loop_trimmed,
        )
    return AnswerValidation(
        ok=True, cleaned_text=cleaned, issues=issues,
        fabricated_citations=fabricated, loop_trimmed=loop_trimmed,
    )


_CLAIM_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9 _-]{2,40}?)\s+(?:is|are|was|were|equals?|must be|should be|set to)\s+"
    r"(?:about\s+|approximately\s+|at least\s+|at most\s+)?"
    r"(\d+(?:\.\d+)?)\s*([A-Za-z%]{0,12})",
    re.IGNORECASE,
)

_STOP_SUBJECTS = {
    "it", "this", "that", "there", "they", "these", "those", "the answer",
    "the result", "the value", "the plan", "one", "which", "what",
}


def detect_contradictions(outputs: Sequence[str]) -> List[str]:
    """Conservative numeric-claim conflict detector across subtask outputs.

    Finds statements of the shape ``<subject> is/equals <number> <unit>`` and
    reports when two subtask outputs assign different numbers to the same
    normalized subject + unit. Returns short descriptions only.
    """
    claims: Dict[tuple, Dict[str, Any]] = {}
    contradictions: List[str] = []
    seen_pairs = set()
    for step_idx, text in enumerate(outputs):
        for match in _CLAIM_RE.finditer(text or ""):
            subject = re.sub(r"\s+", " ", match.group(1).strip().lower())
            unit = (match.group(3) or "").strip().lower()
            number = match.group(2)
            if subject in _STOP_SUBJECTS or subject.startswith(("if ", "when ", "which ")):
                continue
            key = (subject, unit)
            record = claims.get(key)
            if record is None:
                claims[key] = {"value": number, "step": step_idx}
                continue
            if record["value"] != number and record["step"] != step_idx:
                pair = tuple(sorted((record["step"], step_idx))) + (key,)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                label = f"{subject} ({unit})" if unit else subject
                contradictions.append(
                    f"{label}: {record['value']} vs {number}"
                )
    return contradictions[:5]


def detect_missing_information(
    question: str,
    plan_needs_retrieval: bool,
    retrieval_records: Sequence[Dict[str, Any]],
    has_any_sources: bool,
) -> List[str]:
    """Identify retrieval gaps without pretending to know unknown facts."""
    missing: List[str] = []
    attempted = [
        r for r in retrieval_records
        if r.get("attempted", r.get("performed", False))
    ]
    failed = [r for r in attempted if r.get("status") == "error"]
    empty = [
        r for r in attempted
        if r.get("status") != "error" and not r.get("has_results")
    ]
    if failed:
        missing.append("retrieval failed for one or more knowledge domains")
    if plan_needs_retrieval and not has_any_sources:
        if empty and not failed:
            missing.append("no matching documents were found in the selected domain")
        elif failed:
            missing.append("dataset evidence could not be retrieved")
    return missing
