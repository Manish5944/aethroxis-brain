# Evaluation Framework

`evaluation/` is a reproducible, dependency-light harness for measuring the
quality, grounding, citation behaviour and latency of Aethroxis Brain. It makes
no claims without running: live mode always records the real provider, model,
configuration and date reported by the API, and if the backend is unhealthy the
run refuses to start instead of fabricating answers.

## Components

| File | Purpose |
|---|---|
| `evaluation/schema.py` | `EvalCase` dataclass, JSONL dataset loader/validator, `CATEGORIES` |
| `evaluation/scoring.py` | Deterministic keyword/citation/retrieval/latency scoring, aggregation, Markdown report |
| `evaluation/runner.py` | Live runner (`--api`) and offline scorer (`--predictions`), CLI |
| `evaluation/datasets/*.jsonl` | Reproducible datasets (see `docs/DATASETS.md`) |
| `evaluation/results/` | Written reports (git-ignored) |

## Running a live evaluation

1. Start the services and verify health:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start.ps1
   powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
   ```

2. Run all or selected categories:

   ```powershell
   $env:PYTHONUTF8 = "1"
   python -m evaluation.runner --api http://127.0.0.1:8000
   python -m evaluation.runner --api http://127.0.0.1:8000 --categories retrieval,citations,hallucination
   python -m evaluation.runner --api http://127.0.0.1:8000 --api-key <key> --timeout 240
   python -m evaluation.runner --api http://127.0.0.1:8000 --min-pass-rate 0.7   # CI gate style exit code
   ```

The runner first calls `/api/v1/health` and `/api/v1/models` and refuses to
continue (`exit 2`) if health is not `healthy`/`degraded` or no model backend is
healthy. For each case with a `corpus`, synthetic documents are uploaded to
`domain` under the filename prefix `<case id>__<source>`, used for the question,
and deleted afterwards (partial uploads are cleaned up even when a later upload
fails). Multi-turn cases (`turns` + `question`) reuse the same conversation ID.

Outputs under `evaluation/results/` (override with `--out`):

- `eval_<UTC stamp>_predictions.jsonl` — raw predictions (live mode only):
  answer, citations, retrieval flag, reasoning summary, provider, model, profile,
  usage, degraded, warnings, latency, conversation ID, error, date.
- `eval_<UTC stamp>_report.json` — metadata, summary (overall + per category),
  per-case results, failures.
- `eval_<UTC stamp>_report.md` — human-readable report.
- `--no-write` prints only the terminal summary.

## Offline scoring

Score previously captured predictions without network, model or API:

```powershell
python -m evaluation.runner --predictions evaluation/results/eval_..._predictions.jsonl
python -m evaluation.runner --predictions preds.json --meta run_meta.json --out reports
```

Accepted prediction formats: JSONL (one object per line), a JSON array of
objects, a JSON object `{"meta": {...}, "predictions": [...]}`, or a single
prediction object with `id`. Predictions are matched to cases by `id`; missing,
unknown and duplicate predictions are recorded in the report metadata. Missing
predictions fail their case (`prediction_error`).

Exit codes: `0` success, `1` `--min-pass-rate` gate failed, `2` usage/input
error or live startup failure (backend unhealthy, API unreachable, invalid
dataset/predictions).

## Scoring rules (deterministic, no LLM judge)

Every configured check must pass for a case to pass. Text is NFKC-normalised,
case-folded, punctuation-normalised and whitespace-collapsed before keyword
checks.

- **`expected_keywords`** — list of groups; each group is a list of alternatives
  (any substring counts). Every group must match. Word stemming is not applied,
  so list plausible forms (e.g. `["parameterized", "prepared statement"]`).
- **`forbidden_keywords`** — any normalized occurrence fails the case.
- **Citations** — `citations` entries are matched by source basename, allowing
  the runner's `<case id>__` prefix and path separators. With
  `expected_sources`, recall must be 1.0 (all expected cited) and precision is
  reported. `forbidden_sources` must not be cited.
- **`must_cite`** / **`no_citations_required`** — require / forbid citations.
- **`fabricated_marker`** — answer contains `[S#]` markers while the API returned
  no citations.
- **`requires_retrieval`** — compares the API's `retrieval_performed` flag (or
  presence of citations when the flag is absent) with the expectation.
- **`latency_budget_ms`** — fails if the recorded final-turn latency exceeds the
  budget. Latency is measured client-side and only compared on the same machine
  and configuration.
- **`unanswerable`** — marks hallucination-resistance cases; the summary reports
  `hallucination_safe_rate` over these cases.
- **Memory recall** — `memory_recall` category pass rate is reported as
  `memory_recall_rate`; multi-turn cases test whether the model uses earlier
  conversation turns.

Summary metrics: pass rate, keyword score, citation precision/recall, retrieval
accuracy, mean/p50/p95 latency (nearest-rank percentile), degraded count, error
count, per-category buckets, `hallucination_safe_rate`, `memory_recall_rate`.

### Limits

Keyword and citation heuristics are intentionally simple and reproducible; they
verify facts/citations the dataset author selected. They are not a semantic
judge. A fluent wrong answer can pass the keyword checks if it happens to
contain them; a correct paraphrase using different words can fail. Use the
report plus human review of predictions for qualitative claims, and state the
model/config/date whenever reporting numbers.

## Adding cases

Add a JSON object line to an existing file under `evaluation/datasets/` or a new
`*.jsonl` file (filenames sorted by loader). Required: unique `id` (safe
filename characters `[A-Za-z0-9._-]+`), `category` from `CATEGORIES`, non-empty
`question`. See `docs/DATASETS.md` for every field.

Tests for the framework live in `tests/evaluation/test_evaluation.py` and run
with the normal unit suite; they validate the bundled datasets and scoring
logic using simulated HTTP only.
