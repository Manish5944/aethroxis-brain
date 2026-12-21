"""Dataset schema and JSONL loader for the evaluation framework."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

CATEGORIES = (
    "qa_en",
    "qa_hi",
    "coding",
    "code_editing",
    "cybersecurity",
    "retrieval",
    "citations",
    "multi_step",
    "hallucination",
    "memory_recall",
    "latency",
)
VALID_DOMAINS = ("coding", "code_editing", "cybersecurity")


@dataclass
class EvalCase:
    """One reproducible evaluation item.

    Every field except ``id``, ``category`` and ``question`` is optional.
    ``corpus`` documents are synthetic and uploaded to an isolated filename
    namespace (``<case id>__<source>``) by the live runner, then deleted again.
    """

    id: str
    category: str
    question: str
    domain: Optional[str] = None
    language: str = "en"
    profile: Optional[str] = None
    provider: Optional[str] = None
    turns: List[str] = field(default_factory=list)
    corpus: List[Dict[str, str]] = field(default_factory=list)
    expected_keywords: List[List[str]] = field(default_factory=list)
    forbidden_keywords: List[str] = field(default_factory=list)
    expected_sources: List[str] = field(default_factory=list)
    forbidden_sources: List[str] = field(default_factory=list)
    must_cite: bool = False
    no_citations_required: bool = False
    requires_retrieval: Optional[bool] = None
    unanswerable: bool = False
    latency_budget_ms: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalCase":
        if not isinstance(data, dict):
            raise ValueError("case must be a JSON object")
        case_id = data.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case is missing a string 'id'")
        category = data.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"case '{case_id}': unknown category '{category}'")
        question = data.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"case '{case_id}': missing 'question'")
        domain = data.get("domain")
        if domain is not None and domain not in VALID_DOMAINS:
            raise ValueError(f"case '{case_id}': invalid domain '{domain}'")
        corpus = data.get("corpus") or []
        if not isinstance(corpus, list):
            raise ValueError(f"case '{case_id}': 'corpus' must be a list")
        clean_corpus: List[Dict[str, str]] = []
        for doc in corpus:
            if (not isinstance(doc, dict) or not isinstance(doc.get("source"), str)
                    or not doc["source"].strip() or not isinstance(doc.get("content"), str)
                    or not doc["content"].strip()):
                raise ValueError(f"case '{case_id}': corpus entries need non-empty source and content")
            clean_corpus.append({"source": doc["source"], "content": doc["content"]})
        expected = data.get("expected_keywords") or []
        if (not isinstance(expected, list)
                or any(not isinstance(g, list) or not g
                       or any(not isinstance(a, str) or not a.strip() for a in g)
                       for g in expected)):
            raise ValueError(f"case '{case_id}': expected_keywords must be a list of non-empty string lists")
        turns = data.get("turns") or []
        if not isinstance(turns, list) or any(not isinstance(t, str) or not t.strip() for t in turns):
            raise ValueError(f"case '{case_id}': 'turns' must be a list of non-empty strings")
        requires_retrieval = data.get("requires_retrieval")
        if requires_retrieval is not None and not isinstance(requires_retrieval, bool):
            raise ValueError(f"case '{case_id}': 'requires_retrieval' must be true/false/null")
        budget = data.get("latency_budget_ms")
        if budget is not None:
            try:
                budget = float(budget)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"case '{case_id}': latency_budget_ms must be numeric") from exc
            if budget <= 0:
                raise ValueError(f"case '{case_id}': latency_budget_ms must be positive")
        return cls(
            id=case_id.strip(),
            category=category,
            question=question.strip(),
            domain=domain,
            language=str(data.get("language") or "en"),
            profile=data.get("profile"),
            provider=data.get("provider"),
            turns=[t.strip() for t in turns],
            corpus=clean_corpus,
            expected_keywords=[[a.strip() for a in g if a.strip()] for g in expected],
            forbidden_keywords=[str(k) for k in (data.get("forbidden_keywords") or []) if str(k).strip()],
            expected_sources=[str(s) for s in (data.get("expected_sources") or []) if str(s).strip()],
            forbidden_sources=[str(s) for s in (data.get("forbidden_sources") or []) if str(s).strip()],
            must_cite=bool(data.get("must_cite", False)),
            no_citations_required=bool(data.get("no_citations_required", False)),
            requires_retrieval=requires_retrieval,
            unanswerable=bool(data.get("unanswerable", False)),
            latency_budget_ms=budget,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_cases(directory: str | Path, categories: Optional[Iterable[str]] = None) -> List[EvalCase]:
    """Load every ``*.jsonl`` file in *directory* (sorted by filename)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"dataset directory not found: {directory}")
    wanted = set(categories) if categories else None
    if wanted is not None:
        unknown = wanted - set(CATEGORIES)
        if unknown:
            raise ValueError(f"unknown categories: {sorted(unknown)}")
    cases: List[EvalCase] = []
    seen: Dict[str, str] = {}
    for path in sorted(directory.glob("*.jsonl")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                raw = json.loads(line)
                case = EvalCase.from_dict(raw)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"{path.name}:{lineno}: {exc}") from exc
            if case.id in seen:
                raise ValueError(f"duplicate case id '{case.id}' in {path.name} and {seen[case.id]}")
            seen[case.id] = f"{path.name}:{lineno}"
            if wanted is None or case.category in wanted:
                cases.append(case)
    return cases


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
