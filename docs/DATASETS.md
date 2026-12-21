# Evaluation Datasets

All datasets are stored as UTF-8 JSON Lines under `evaluation/datasets/`.
They are synthetic and contain no personal data, no real credentials and no
third-party copyrighted text. Corpus documents are invented for the benchmark
and uploaded/deleted by the runner in an isolated filename namespace
(`<case id>__<source>`).

`python -m pytest tests/evaluation -q` validates every bundled case: schema,
unique IDs, safe filename characters, corpus/expected-source consistency,
valid profiles/domains and category coverage.

## Files and coverage

| File | Category | Cases | Focus |
|---|---|---|---|
| `qa_en.jsonl` | `qa_en` | 4 | English general QA (no retrieval, no fabricated citations) and one grounded handbook question |
| `qa_hi.jsonl` | `qa_hi` | 3 | Hindi general QA and Hindi grounded office-rules questions |
| `coding.jsonl` | `coding` | 4 | Coding profile: write a function, list vs tuple, SQL `HAVING`, grounded style guide |
| `code_editing.jsonl` | `code_editing` | 4 | Refactor docstring, bug fix, rename + type hint (with forbidden old variable), grounded review rules |
| `cybersecurity.jsonl` | `cybersecurity` | 4 | SQL injection mitigation, least privilege, grounded incident playbook (speed and do-not-delete rules) |
| `retrieval.jsonl` | `retrieval` | 3 | Single-doc retrieval, two-doc distractor precision (`alpha.md` vs `beta.md`), code-file retrieval (`.py`) |
| `citations.jsonl` | `citations` | 3 | Two-source synthesis with citation recall, API limit citation, three-doc on-call distractor with forbidden sources/keywords |
| `multi_step.jsonl` | `multi_step` | 3 | Reasoning profile: 2-document pricing calculation (20% discount, 4 seats), arithmetic word problem, multi-fact policy summary |
| `hallucination.jsonl` | `hallucination` | 3 | Unanswerable questions with insufficient corpus (Wi-Fi password, travel insurance limit) and a false-premise correction (monthly vs quarterly access review) |
| `memory_recall.jsonl` | `memory_recall` | 3 | Multi-turn conversation recall: codename, favorite DBMS, staging hostname among distractors |
| `latency.jsonl` | `latency` | 2 | Simple no-retrieval question (120 s budget) and a grounded retrieval question (150 s budget) |

Total: **36 cases** across **11 categories**.

## Case schema (`evaluation.schema.EvalCase`)

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique, filename-safe (`[A-Za-z0-9._-]+`); used as corpus filename prefix |
| `category` | yes | One of the 11 `CATEGORIES` |
| `question` | yes | Final question sent to `/api/v1/chat` |
| `domain` | no | `coding`, `code_editing` or `cybersecurity`; omit for automatic/domainless questions |
| `language` | no | `"en"` (default) or `"hi"`; descriptive metadata |
| `profile` | no | Model profile name (`general`, `reasoning`, `coding`, `code_editing`, `cybersecurity`, `local-lite`) |
| `provider` | no | Explicit provider name to request (strict; no silent fallback) |
| `turns` | no | Earlier user turns sent in the same conversation before `question` |
| `corpus` | no | `[{"source": "<safe filename>", "content": "..."}]` uploaded before chatting and deleted afterwards |
| `expected_keywords` | no | List of any-of groups; every group must appear in the answer |
| `forbidden_keywords` | no | Substrings that must not appear in the answer |
| `expected_sources` | no | Citation source basenames that must all be cited (recall 1.0) |
| `forbidden_sources` | no | Citation sources that must not be cited |
| `must_cite` | no | At least one citation is required |
| `no_citations_required` | no | Citations are disallowed (general-knowledge cases) |
| `requires_retrieval` | no | `true`/`false` expectation for `retrieval_performed`; `null` skips the check |
| `unanswerable` | no | Marks hallucination-resistance cases; counted in `hallucination_safe_rate` |
| `latency_budget_ms` | no | Positive client-side latency budget for the final turn |

## Design principles

- **Ground truth lives in synthetic corpus documents**, never in persona or
  hidden prompts. Questions require the model to use retrieved sources and cite
  them.
- **Distractors** (`ret-002`, `cite-003`, pricing `starter` vs `team`) check that
  retrieval/reranking selects the right document and that citations stay precise.
- **Honesty cases** accept a range of natural refusal phrases (e.g. "does not
  establish", "not mentioned", "not grounded in your dataset") rather than one
  exact sentence.
- **Deterministic checks** are reproducible keyword/citation checks. They are
  documented as heuristics in `docs/EVALUATION.md`.
- **Latency budgets** are deliberately generous for a 4-core CPU-only machine
  running Qwen2.5-0.5B. Re-baseline them when moving to a different model or
  hardware, and record the change.
- **Hindi cases** use Devanagari keywords and test the Hindi answer path and
  Hindi ingestion. Small local models may score lower; results are reported as
  measured, not adjusted.

## Current recorded results

Results depend on the model and hardware. Actual predictions, dates and per-case
outcomes from the latest real local run are saved in
`docs/UPGRADE_FINAL_REPORT.md` (summary) and `evaluation/results/` on the host
that ran them (git-ignored). Do not copy numbers from a different model or
configuration into a report; always re-run.

## Adding a new dataset category

1. Add the category name to `CATEGORIES` in `evaluation/schema.py`.
2. Add `evaluation/datasets/<category>.jsonl` with unique case IDs.
3. Update `tests/evaluation/test_evaluation.py` counts/coverage assertions.
4. Update this file and `docs/EVALUATION.md` if new fields or metrics are added.
