"""Deterministic, offline scoring for Aethroxis evaluation predictions.

These metrics are reproducible keyword/citation heuristics - not an LLM judge.
They verify facts and citations the dataset author chose in advance. Semantic
quality still needs human review; see docs/EVALUATION.md.
"""
from __future__ import annotations

import math
import re
import statistics
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.schema import CATEGORIES, EvalCase

_WS_RE = re.compile(r"\s+")
_CITATION_MARK_RE = re.compile(r"\[S\d+\]")
_TRANSLATE = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u00a0": " ",
})


def normalize_text(text: Any) -> str:
    """Case-fold, NFKC-normalize and collapse whitespace for keyword checks."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).translate(_TRANSLATE).lower()
    return _WS_RE.sub(" ", value).strip()


def _norm_terms(terms: Iterable[str]) -> List[str]:
    out: List[str] = []
    for term in terms:
        norm = normalize_text(term)
        if norm:
            out.append(norm)
    return out


def keyword_group_hits(answer: str, groups: Sequence[Sequence[str]]) -> List[bool]:
    """One bool per group: True when any alternative in the group occurs."""
    answer_norm = normalize_text(answer)
    hits: List[bool] = []
    for group in groups:
        terms = _norm_terms(group)
        hits.append(bool(terms) and any(term in answer_norm for term in terms))
    return hits


def keyword_score(answer: str, groups: Sequence[Sequence[str]]) -> Optional[float]:
    if not groups:
        return None
    hits = keyword_group_hits(answer, groups)
    return sum(1 for h in hits if h) / len(hits)


def forbidden_keyword_hits(answer: str, forbidden: Sequence[str]) -> List[str]:
    answer_norm = normalize_text(answer)
    return [term for term in forbidden if normalize_text(term) and normalize_text(term) in answer_norm]


def _norm_source(source: Any) -> str:
    return normalize_text(source).replace("\\", "/").rsplit("/", 1)[-1]


def source_matches(expected: str, cited: str) -> bool:
    """Match a citation source name, allowing the runner's ``<case id>__`` prefix."""
    exp = _norm_source(expected)
    got = _norm_source(cited)
    if not exp or not got:
        return False
    return got == exp or got.endswith("__" + exp)


def citation_details(
    expected_sources: Sequence[str],
    forbidden_sources: Sequence[str],
    citations: Sequence[Any],
) -> Dict[str, Any]:
    cited: List[str] = []
    for item in citations or []:
        if isinstance(item, dict):
            source = item.get("source")
        else:
            source = item
        if source:
            cited.append(str(source))
    expected = list(dict.fromkeys(str(s) for s in expected_sources or [] if str(s).strip()))
    forbidden = list(dict.fromkeys(str(s) for s in forbidden_sources or [] if str(s).strip()))
    missing = [e for e in expected if not any(source_matches(e, c) for c in cited)]
    matched_cited = [c for c in cited if any(source_matches(e, c) for e in expected)]
    unexpected = [c for c in cited if expected and not any(source_matches(e, c) for e in expected)]
    forbidden_cited = [
        c for c in cited if any(source_matches(f, c) for f in forbidden)
    ]
    if expected:
        recall = (len(expected) - len(missing)) / len(expected)
        precision = (len(matched_cited) / len(cited)) if cited else 0.0
    else:
        recall = None
        precision = None
    return {
        "cited_sources": cited,
        "expected_missing": missing,
        "unexpected_sources": unexpected,
        "forbidden_cited": forbidden_cited,
        "citation_precision": round(precision, 4) if precision is not None else None,
        "citation_recall": round(recall, 4) if recall is not None else None,
    }


def score_prediction(case: EvalCase, prediction: Dict[str, Any]) -> Dict[str, Any]:
    """Score a single prediction against its dataset case.

    A case passes when every configured check succeeds: no prediction error,
    all expected keyword groups present, no forbidden keyword, all expected
    sources cited, no forbidden source cited, must-cite / no-citations rules,
    retrieval expectation, no fabricated citation marker, and latency budget.
    """
    prediction = prediction or {}
    answer = prediction.get("answer") or ""
    groups = case.expected_keywords or []
    group_hits = keyword_group_hits(answer, groups) if groups else []
    kw_score = round(sum(1 for h in group_hits if h) / len(groups), 4) if groups else None
    forbidden_hits = forbidden_keyword_hits(answer, case.forbidden_keywords)
    cit = citation_details(case.expected_sources, case.forbidden_sources, prediction.get("citations") or [])
    cited_sources = cit["cited_sources"]
    has_marker = bool(_CITATION_MARK_RE.search(answer))
    fabricated_marker = has_marker and not cited_sources

    retrieval_performed = prediction.get("retrieval_performed")
    if retrieval_performed is None:
        retrieval_performed = bool(cited_sources)
    retrieval_ok: Optional[bool] = None
    if case.requires_retrieval is not None:
        retrieval_ok = bool(retrieval_performed) == bool(case.requires_retrieval)

    latency_ms = prediction.get("latency_ms")
    latency_ok: Optional[bool] = None
    if case.latency_budget_ms is not None and latency_ms is not None:
        latency_ok = float(latency_ms) <= float(case.latency_budget_ms)

    error = prediction.get("error")
    reasons: List[str] = []
    if error:
        reasons.append("prediction_error")
    if groups and sum(1 for h in group_hits if h) < len(groups):
        reasons.append("keywords_missing")
    if forbidden_hits:
        reasons.append("forbidden_keyword")
    if cit["expected_missing"]:
        reasons.append("expected_sources_missing")
    if cit["forbidden_cited"]:
        reasons.append("forbidden_source_cited")
    if case.must_cite and not cited_sources:
        reasons.append("citation_required")
    if case.no_citations_required and cited_sources:
        reasons.append("citations_not_allowed")
    if retrieval_ok is False:
        reasons.append("retrieval_mismatch")
    if fabricated_marker:
        reasons.append("fabricated_citation_marker")
    if latency_ok is False:
        reasons.append("latency_budget_exceeded")

    return {
        "id": case.id,
        "category": case.category,
        "language": case.language,
        "passed": not reasons,
        "reasons": reasons,
        "keyword_score": kw_score,
        "keyword_groups_total": len(groups),
        "keyword_groups_matched": sum(1 for h in group_hits if h),
        "forbidden_hits": forbidden_hits,
        "citation_precision": cit["citation_precision"],
        "citation_recall": cit["citation_recall"],
        "expected_sources_missing": cit["expected_missing"],
        "unexpected_sources": cit["unexpected_sources"],
        "forbidden_sources_cited": cit["forbidden_cited"],
        "cited_sources": cited_sources,
        "retrieval_ok": retrieval_ok,
        "retrieval_performed": bool(retrieval_performed),
        "fabricated_marker": fabricated_marker,
        "latency_ms": latency_ms,
        "latency_ok": latency_ok,
        "degraded": bool(prediction.get("degraded", False)),
        "error": error,
        "model": prediction.get("model"),
        "provider": prediction.get("provider"),
        "unanswerable": case.unanswerable,
    }


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return round(statistics.fmean(clean), 4)


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    """Nearest-rank percentile (no interpolation, deterministic)."""
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return None
    rank = max(1, math.ceil(pct / 100.0 * len(clean)))
    return round(clean[min(rank, len(clean)) - 1], 1)


def _bucket(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    latencies = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]
    retrieval = [r["retrieval_ok"] for r in results if r.get("retrieval_ok") is not None]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "mean_keyword_score": _mean(r.get("keyword_score") for r in results),
        "mean_citation_precision": _mean(r.get("citation_precision") for r in results),
        "mean_citation_recall": _mean(r.get("citation_recall") for r in results),
        "retrieval_accuracy": (
            round(sum(1 for v in retrieval if v) / len(retrieval), 4) if retrieval else None
        ),
        "mean_latency_ms": round(statistics.fmean(latencies), 1) if latencies else None,
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "latency_samples": len(latencies),
        "degraded": sum(1 for r in results if r.get("degraded")),
        "errors": sum(1 for r in results if r.get("error")),
    }


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate scored results overall and per category."""
    by_category: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_category.setdefault(r["category"], []).append(r)
    categories = {
        cat: _bucket(by_category[cat])
        for cat in CATEGORIES if cat in by_category
    }
    summary = _bucket(results)
    summary["categories"] = categories
    hallucination = [r for r in results if r.get("unanswerable")]
    if hallucination:
        summary["hallucination_safe_rate"] = round(
            sum(1 for r in hallucination if r["passed"]) / len(hallucination), 4
        )
    memory = by_category.get("memory_recall")
    if memory:
        summary["memory_recall_rate"] = round(sum(1 for r in memory if r["passed"]) / len(memory), 4)
    return summary


def format_markdown(report: Dict[str, Any]) -> str:
    """Render an evaluation report as a Markdown document."""
    meta = report.get("meta") or {}
    summary = report.get("summary") or {}
    lines: List[str] = []
    lines.append("# Aethroxis Brain evaluation report")
    lines.append("")
    lines.append(f"- Generated: {meta.get('scored_at') or meta.get('started_at') or 'unknown'}")
    lines.append(f"- Framework version: {meta.get('framework_version', '1.0.0')}")
    models = meta.get("observed_models") or []
    if models:
        lines.append(f"- Observed provider/model: {', '.join(str(m) for m in models)}")
    elif meta.get("model"):
        lines.append(f"- Model: {meta.get('model')}")
    lines.append(f"- API base: {meta.get('api_base', 'n/a')}")
    health = meta.get("health") or {}
    if health:
        lines.append(f"- API health at run start: {health.get('status')}")
        embedder = health.get("embedder") or {}
        if embedder:
            lines.append(
                f"- Embedder: {embedder.get('active')} (dim={embedder.get('dim')}, "
                f"fallback={embedder.get('fallback')})"
            )
    if meta.get("default_profile"):
        lines.append(f"- Default profile: {meta.get('default_profile')}")
    if meta.get("reasoning_mode"):
        lines.append(f"- Reasoning mode: {meta.get('reasoning_mode')}")
    if meta.get("note"):
        lines.append(f"- Note: {meta.get('note')}")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Cases | Passed | Pass rate | Keyword score | Citation precision | Citation recall | Retrieval accuracy | Mean latency (ms) | p95 latency (ms) | Degraded | Errors |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        "| {total} | {passed} | {pass_rate:.1%} | {kw} | {cp} | {cr} | {ra} | {lat} | {p95} | {deg} | {err} |".format(
            total=summary.get("total", 0),
            passed=summary.get("passed", 0),
            pass_rate=float(summary.get("pass_rate") or 0.0),
            kw=_fmt(summary.get("mean_keyword_score")),
            cp=_fmt(summary.get("mean_citation_precision")),
            cr=_fmt(summary.get("mean_citation_recall")),
            ra=_fmt(summary.get("retrieval_accuracy")),
            lat=_fmt(summary.get("mean_latency_ms"), 1),
            p95=_fmt(summary.get("p95_latency_ms"), 1),
            deg=summary.get("degraded", 0),
            err=summary.get("errors", 0),
        )
    )
    lines.append("")
    lines.append("## By category")
    lines.append("")
    lines.append("| Category | Cases | Passed | Pass rate | Keyword score | Citation recall | Retrieval accuracy | Mean latency (ms) | p95 latency (ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cat, bucket in (summary.get("categories") or {}).items():
        lines.append(
            "| {cat} | {total} | {passed} | {rate:.1%} | {kw} | {cr} | {ra} | {lat} | {p95} |".format(
                cat=cat,
                total=bucket.get("total", 0),
                passed=bucket.get("passed", 0),
                rate=float(bucket.get("pass_rate") or 0.0),
                kw=_fmt(bucket.get("mean_keyword_score")),
                cr=_fmt(bucket.get("mean_citation_recall")),
                ra=_fmt(bucket.get("retrieval_accuracy")),
                lat=_fmt(bucket.get("mean_latency_ms"), 1),
                p95=_fmt(bucket.get("p95_latency_ms"), 1),
            )
        )
    lines.append("")
    failures = report.get("failures") or []
    if failures:
        lines.append("## Failures")
        lines.append("")
        lines.append("| Case | Category | Reasons | Missing keywords/sources |")
        lines.append("|---|---|---|---|")
        for f in failures:
            detail_bits: List[str] = []
            if f.get("keyword_groups_matched") is not None and f.get("keyword_groups_total"):
                detail_bits.append(
                    f"keywords {f.get('keyword_groups_matched')}/{f.get('keyword_groups_total')}"
                )
            if f.get("expected_sources_missing"):
                detail_bits.append("missing sources: " + ", ".join(f["expected_sources_missing"]))
            if f.get("forbidden_sources_cited"):
                detail_bits.append("forbidden sources: " + ", ".join(f["forbidden_sources_cited"]))
            if f.get("forbidden_hits"):
                detail_bits.append("forbidden keywords: " + ", ".join(f["forbidden_hits"]))
            if f.get("error"):
                detail_bits.append("error: " + str(f["error"])[:120])
            detail = "; ".join(detail_bits).replace("|", "/") or "-"
            lines.append(
                f"| {f.get('id')} | {f.get('category')} | {', '.join(f.get('reasons') or [])} | {detail} |"
            )
        lines.append("")
    else:
        lines.append("## Failures")
        lines.append("")
        lines.append("None - every case passed its configured checks.")
        lines.append("")
    lines.append("## Metric notes")
    lines.append("")
    lines.append("- Keyword groups are any-of alternatives; every group must match for the case to pass.")
    lines.append("- Citation precision/recall only apply when `expected_sources` is set; recall must be 1.0 to pass.")
    lines.append("- Latency is measured client-side for the final question of each case; compare runs on the same machine and config.")
    lines.append("- Scores are deterministic keyword/citation checks, not an LLM judge; see docs/EVALUATION.md.")
    lines.append("")
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)
