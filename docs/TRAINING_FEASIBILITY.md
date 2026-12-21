# Dataset and Training Feasibility Report

**Scope:** This is a feasibility analysis only. The repository contains **no
automatic training pipeline and does not fine-tune or pretrain any model**. No
model weights are trained, downloaded (beyond the small local GGUF), or
committed by the upgrade.

## 1. Decision summary

| Approach | Verdict for this project | Rationale |
|---|---|---|
| Retrieval-Augmented Generation (RAG) | **Adopt now (implemented)** | Private documents change often; tenant + domain isolation; citations required; CPU-only hardware; no training cost; auditable evidence. |
| Fine-tuning a small local model (e.g. Qwen2.5-0.5B/1.5B LoRA) | **Conditionally feasible later** | Useful for answer style, Hindi fluency, tool/JSON-plan reliability and citation formatting. Cannot add reliable factual knowledge for frequently changing private data and risks degrading grounding. Needs curated data, GPU hours and a separate evaluation gate. |
| Full fine-tune / pretraining DeepSeek-V3.2-scale models | **Not feasible here** | 685B parameters (~1.3 TB accelerator memory in BF16); requires cluster-scale hardware and data/compliance programs. Out of scope for a single laptop. |
| Training an embedding model | **Not recommended now** | Optional `multilingual-e5-small` already covers semantic retrieval for EN/HI; tune thresholds/chunking and evaluate first. |

## 2. Current system vs. training needs

Implemented in this repository:

- Hybrid retrieval (Qdrant + SQLite FTS5), reranking, citation validation,
  embedder signature/dimension checks, atomic ingestion, versioning.
- Model-driven orchestration (planner JSON, subtasks, synthesis, validator) and
  profiles, with the real provider/model reported.
- Evaluation framework with reproducible EN/HI, coding, editing, security,
  retrieval, citation, multi-step, hallucination, memory-recall and latency
  datasets (`evaluation/`).
- Lightweight local CPU model (Qwen2.5-0.5B-Instruct, clearly labelled as a
  development model, never as DeepSeek) and remote DeepSeek/OpenAI-compatible
  providers.

What RAG does not solve: the 0.5B model's limited reasoning and language
quality, weak adherence to complex instructions, occasional verbosity and
inconsistent JSON planning. If answer quality with a larger remote model
(DeepSeek-V3.2 hosted or self-hosted) is acceptable, fine-tuning is unnecessary.

## 3. Data requirements for a future fine-tune (documented, not executed)

Training data must be kept **completely separate from RAG datasets** and must
never include private user documents or credentials without explicit consent.
Recommended splits, formats and provenance:

| Purpose | Format | Size (indicative) | Source |
|---|---|---|---|
| Grounded QA with citations | JSONL `{"messages":[...], "metadata":{...}}` | 2k–10k examples | Synthetic documents + teacher-model answers reviewed for correctness and citation accuracy |
| Unanswerable / refusal | JSONL | 500–2k | Questions whose answer is absent; target says the dataset does not establish it |
| Coding / code editing | JSONL with before/after code | 1k–5k | Permissively licensed code, synthetic edits, unit-test-verified targets |
| Cybersecurity defensive guidance | JSONL | 500–2k | Public standards (OWASP, CWE, NIST) with attribution |
| Hindi/English parallel | JSONL | 1k–5k | Human-reviewed translations of the above |
| Planner JSON | JSONL | 500–2k | Validated plans for multi-part questions |
| Evaluation holdout | JSONL (same schema as `evaluation/`) | 30%+ of each bucket | Never used in training |

Pipeline stages (to be implemented only if approved):

1. **Collect & license-check** sources; record provenance in a dataset card.
2. **Sanitize** — strip secrets/PII, apply `scripts/secret_scan.py`, review
   manually; store data outside the repo or in a private, git-ignored directory.
3. **Generate candidate targets** with a stronger model or human annotators;
   verify facts against the source documents and validate citations.
4. **Split** train/validation/test by document and topic (not random chunks) to
   avoid leakage; keep the existing benchmark categories represented.
5. **Train** LoRA/QLoRA adapter on GPU (the current laptop has no GPU). Prefer a
   larger local base (1.5B+) or a cloud GPU if approved.
6. **Evaluate** on the held-out `evaluation/` suite plus human review; compare
   against the base model and against RAG-only; check hallucination, citation
   precision/recall and Hindi quality.
7. **Gate** — promote only if the adapter improves target metrics without
   regressing honesty/refusal and code-domain isolation tests.
8. **Serve** — ship the adapter as an explicitly labelled provider/profile; never
   rename it to DeepSeek or hide that it is a fine-tuned small model.

## 4. Fine-tuning feasibility for the 0.5B/1.5B local models

- **Hardware:** LoRA/QLoRA on 0.5B–1.5B models needs roughly 8–24 GB GPU VRAM
  depending on sequence length and quantization. The current machine (no GPU)
  cannot train; a single mid-range GPU or rented GPU hours would be required.
- **Cost/time:** modest for adapters (hours to days), but data creation and
  human review dominate the effort.
- **Risks:** factual drift, reduced refusal behaviour, overfitting to synthetic
  phrasing, catastrophic forgetting of English/Hindi balance. Mitigate with
  LoRA (small adapter), mixed general data, held-out evaluation and A/B checks.
- **Expected benefit:** better instruction following and output formatting for
  the local model; factual private knowledge should still come from RAG.

## 5. Embedder/reranker training

Semantic retrieval can often be improved more cheaply by:

1. installing the optional multilingual-e5 embedder and reindexing,
2. tuning chunk sizes, `RETRIEVAL_CANDIDATES`, `RETRIEVAL_TOP_K`, `MIN_VECTOR_SCORE`
   and `RERANK_ALPHA` on the retrieval/citation datasets,
3. adding a cross-encoder reranker if latency allows.

Training a custom embedder is lower priority and requires labelled query–passage
pairs, which the evaluation framework could collect once real usage exists.

## 6. Recommendation

Stay with **RAG + the strongest available model** (hosted DeepSeek or a
self-hosted DeepSeek-V3.2 endpoint when infrastructure is available, or larger
local models for offline use). Treat fine-tuning as a later, separately approved
experiment driven by measured weaknesses in `evaluation/` results. Do not begin
training until a reproducible baseline exists on the target hardware and a
reviewed, licensed dataset is available.
