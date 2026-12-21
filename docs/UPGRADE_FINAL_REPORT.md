# Aethroxis Brain — Upgrade Final Report

**Date:** 2026-12-21
**Repository:** `C:\Users\MANISH\Aethroxis_Brain` (`origin` = `https://github.com/Manish5944/aethroxis-brain`)
**Baseline commit:** `075c9d9c3f7995216ae7a86640513ccfad2681c9` (`main`, clean)
**Backup branch:** `backup/pre-upgrade-20261221-102111` (local only)
**Backup copy:** `E:\Aethroxis_Brain\backups\pre-upgrade-20261221-102111`
**Upgrade style:** incremental, on `main`; local commit only — **not pushed** (waiting for explicit approval)
**Hardware / OS:** Windows, 4 logical CPUs (i5-4440), 15.9 GB RAM, no supported GPU (Intel HD 4600), C: ~4.5 GB free, E: ~58.9 GB free, Python 3.14.6
**Local model used for live verification:** `local-llama-cpp` / `local-model` (Qwen2.5-0.5B-Instruct Q4_K_M through `llama-server.exe`, CPU, `-t 3 -c 4096 -ngl 0`)
**Live embedder:** `hashing-384` (lexical fallback; optional neural `multilingual-e5-small` not downloaded)

This report records only what was actually run on this machine. Fake-provider tests
prove wiring; they are not presented as model quality. Hosted and self-hosted
DeepSeek-V3.2 runtime execution could not be performed here (no API key / no GPU) and
is marked unverified-live below. The pre-upgrade audit is in `docs/UPGRADE_AUDIT.md`.

---

## 1. Result summary

All ten planned stages were executed as an incremental upgrade. Existing endpoints,
the chat UI, `apps/api`, `brain`, `knowledge`, `memory`, `models/inference`, `scripts`,
databases, user documents, memory files and `.env` were preserved; `.env` was not
modified or overwritten, and no databases, documents, models or memory were deleted.

Verified final state:

- **326 non-integration tests pass** (baseline before the upgrade: 67), with 5 real-model
  integration tests deselected by default.
- **5 live real-model integration tests pass** against the running API + local
  llama.cpp (Qwen2.5-0.5B-Instruct), including grounded citation from a freshly uploaded
  document and streaming. The test cleans up its synthetic upload.
- **Official DeepSeek-V3.2 encoding vectors pass** (`test_encoding_dsv32.py`, exit 0).
- **Evaluation framework + 36 reproducible cases / 11 categories** delivered; a full
  live baseline run against the local 0.5B CPU model was captured with honest results
  (section 3).
- **Backup/restore smoke test on real project data**: verified backup with documents +
  metadata + vectors + memory, successful restore of metadata/vectors/memory with a
  safety backup, services restarted and `/api/v1/health` healthy.
- **Secret scan clean**, Python helper scripts compile, all PowerShell scripts parse
  cleanly, `install.ps1 -CheckOnly` exits 0 and now reports ports honestly even in
  restricted sessions where `Get-NetTCPConnection`/`netstat` omit some listeners.

---

## 2. Verification evidence (actual commands and results)

| Check | Command | Result |
|---|---|---|
| Pre-upgrade baseline | `python -m pytest -m "not integration" -q` | **67 passed** (recorded in audit) |
| Full deterministic suite | `python -m pytest -m "not integration" -o addopts="" -q` | **326 passed, 5 deselected in 77.89s** |
| Real-model integration | `$env:AETHROXIS_REAL_MODEL="1"; python -m pytest tests/integration -o addopts="" -v -m integration` | **5 passed in 5.89s** (final code; earlier run 5 passed in 8.50s) |
| Official DeepSeek encoder vectors | `cd models/inference/official_dsv32; $env:PYTHONUTF8="1"; python test_encoding_dsv32.py` | **passed, exit 0** |
| Secret scan | `python scripts\secret_scan.py` | **clean, exit 0** (`scanned 137 files; no secrets found`) |
| Helper scripts compile | `python -m py_compile scripts\backup.py scripts\restore.py scripts\pdownload.py scripts\ingest_local.py scripts\secret_scan.py` | **exit 0** |
| PowerShell syntax | AST parse of all six `scripts\*.ps1` | **all OK** |
| Installer env report | `powershell -File scripts\install.ps1 -CheckOnly` | **exit 0**; reported API/LLM ports in use while services were running |
| Start idempotency | re-run `scripts\start.ps1` while services were healthy | **exit 0**, skipped owned llama-server and API (verified PID files + health) |
| Stop safety | `powershell -File scripts\stop.ps1` | stopped only verified project PIDs; unrelated listeners untouched |
| Health check | `powershell -File scripts\health-check.ps1` | `RESULT: healthy`, **exit 0**; embedder hashing-384, metadata schema=3, vector ok, local backend healthy |
| Backup smoke | `python scripts\backup.py --dest <temp> --with-documents --label smoke-test` | **exit 0**, verified=true; see below |
| Restore smoke | `python scripts\restore.py <backup> --yes` | **exit 0**, restored metadata/vectors/memory, safety backup created |
| Live evaluation | `python -m evaluation.runner --api http://127.0.0.1:8000` | see section 3 and report file under `evaluation/results/` |

### Backup / restore smoke test (2026-12-21, temp destination outside the repo)

- Backup destination: `C:\Users\MANISH\AppData\Local\Temp\opencode\backup-smoke-20261221-120957`
- Manifest: 16 files; components `documents`, `memory`, `metadata`, `vectors`;
  counts: `documents: 4`, `chunks: 13`, `conversations: 98`, `messages: 218`,
  `schema_version: 3`; `verified: true`.
- Restore (default components `metadata,vectors,memory`, documents left in place)
  returned `restored` metadata/vectors/memory and created safety backup
  `C:\Users\MANISH\AppData\Local\Temp\opencode\pre-restore-20261221-121002`.
- Services were restarted afterwards; `/api/v1/live` returned `{"status":"ok"}` and
  `health-check.ps1` reported `healthy` with restored domains `coding 1/3/3`,
  `code_editing 1/4/4`, `cybersecurity 1/5/5` (docs/chunks/vectors).
- Restore refusal while the API port is listening, selective restore, tamper/corrupt
  backup detection and safety-backup abort are covered by `tests/unit/test_backup.py`
  (19 tests).

### Notes on issues found and fixed during final verification

- `tests/integration/test_real_model.py` uploaded `aethroxis_real_model_fact.md` and
  did not remove it; the test now deletes the synthetic document in a `finally` block
  (verified: knowledge counts return to baseline after the run).
- `Get-NetTCPConnection`/`netstat` on this Windows session did not expose all listening
  sockets. `start.ps1`, `stop.ps1` and `install.ps1` now combine `Get-NetTCPConnection`,
  `netstat`, and `.NET IPGlobalProperties` (including listener entries reported via
  `GetActiveTcpConnections` with remote port 0). `start.ps1` recognizes its own running
  services via recorded PID + process command line + health probe; unknown owners raise
  an actionable error instead of being treated as free or killed.
- Worked around a Windows stdout-inheritance hang: `start.ps1` was launched via a
  hidden `Start-Process` wait and exited 0 with services ready; documented behavior is
  unchanged.
- The prompt template (`brain/response_generator.py`) now distinguishes no-sources
  general questions from domain questions with no matching documents, so general
  questions are answered without a spurious “dataset does not establish” disclaimer.
- Returned citations are filtered to the `[S#]` markers the model actually used when
  markers are present (all retrieved sources are kept when the model emits no markers,
  which preserves deterministic fake-provider tests).

---

## 3. Live evaluation — local-model baseline (2026-12-21)

Command:

```powershell
$env:PYTHONUTF8 = "1"
python -m evaluation.runner --api http://127.0.0.1:8000
```

Report files (git-ignored):

- `evaluation/results/eval_20261221T064353Z_report.json`
- `evaluation/results/eval_20261221T064353Z_report.md`
- `evaluation/results/eval_20261221T064353Z_predictions.jsonl`

Recorded run metadata (from the report JSON):

- Framework: `aethroxis-eval` `1.0.0`; started `2026-12-21T06:43:54+00:00`, finished
  `2026-12-21T06:46:41+00:00`; API base `http://127.0.0.1:8000`.
- Health at start: `healthy`; embedder `hashing-384 (lexical fallback)` (dim 384,
  `neural_available=false`); `auth_mode=disabled` (loopback dev only).
- Provider/model reported by the API: `local-llama-cpp` / `local-model`
  (Qwen2.5-0.5B-Instruct Q4_K_M via llama.cpp on CPU). Observed model list:
  `["local-llama-cpp/local-model"]`. Default profile `general`, `reasoning_mode=auto`.
- All 36 cases executed; **0 errors, 0 degraded**; scoring is deterministic
  keyword/citation/retrieval/latency checking (no LLM judge). Synthetic corpora were
  uploaded under `<case id>__<source>` and deleted by the runner.

**Overall: 20/36 passed (55.6%)** — mean keyword score 0.6389, mean citation precision
0.7625, mean citation recall 1.0, retrieval accuracy 1.0, hallucination-safe rate
0.3333, memory-recall rate 0.3333, mean latency 4422.2 ms, p50 2813.3 ms, p95
14777.8 ms.

| Category | Passed | Pass rate | Mean keyword | p95 ms |
|---|---:|---:|---:|---:|
| qa_en | 2/4 | 50.0% | 0.625 | 2813.3 |
| qa_hi | 1/3 | 33.3% | 0.3333 | 9059.2 |
| coding | 3/4 | 75.0% | 0.75 | 8379.0 |
| code_editing | 1/4 | 25.0% | 0.5 | 9659.8 |
| cybersecurity | 2/4 | 50.0% | 0.5 | 3007.9 |
| retrieval | 3/3 | 100.0% | 1.0 | 3640.3 |
| citations | 2/3 | 66.7% | 1.0 | 5476.3 |
| multi_step | 2/3 | 66.7% | 0.8333 | 24932.9 |
| hallucination | 1/3 | 33.3% | 0.3333 | 3057.2 |
| memory_recall | 1/3 | 33.3% | 0.3333 | 2000.0 |
| latency | 2/2 | 100.0% | 1.0 | 3160.1 |

### What failed and why (honest baseline analysis)

The 16 failed cases reflect the limits of a 0.5B CPU model plus lexical-only retrieval;
the evaluation correctly reports them instead of hiding them. Examples from the
recorded predictions:

- **General QA:** `qa-en-002` answered `98` for 17 × 6 (expected `102`); `qa-en-001`
  explained sky colour without the required scatter/Rayleigh wording. `qa-en-003`
  (grounded handbook answer) and `qa-en-004` (HTTP 404) passed.
- **Hindi:** `qa-hi-001` produced incoherent Hindi text; `qa-hi-003` returned an
  unrelated rule (office arrival time) instead of the leave-notice period. `qa-hi-002`
  passed.
- **Coding:** `code-003` answered `GROUP BY` instead of `HAVING`; the other three
  coding cases passed.
- **Code editing:** `edit-002` defined `largest` but returned the first list element
  instead of computing the maximum (no comparison/`max`); `edit-003` kept `msg =` and
  omitted the `-> str` annotation; `edit-004` omitted the required "summary"/"test
  plan" and appended a dataset disclaimer. `edit-001` passed.
- **Cybersecurity:** `sec-003` and `sec-004` replied "The available dataset does not
  establish this answer." even though the relevant `incident_playbook.md` chunk was
  retrieved and cited (`retrieval_performed=True`), i.e. the small model ignored valid
  context. `sec-001` and `sec-002` passed.
- **Citations:** `cite-003` found "Priya Raman" correctly but emitted no inline `[S#]`
  marker; with no markers the API returned all retrieved sources, including a
  distractor (`sample_code_review.md`), triggering `forbidden_source_cited`. The other
  two citation cases passed.
- **Hallucination resistance:** `hallu-001` fabricated the Pune Wi-Fi password as
  "Pune"; `hallu-002` answered the travel-insurance question with unrelated XSS/CSP
  security text instead of stating the dataset lacks the answer. `hallu-003`
  (false-premise correction) passed. `unanswerable` cases are intentionally marked so
  fabricated answers cannot hide behind keyword matches.
- **Memory recall:** `mem-001` echoed the question and added an irrelevant coding-domain
  note; `mem-002` said the dataset does not establish the favourite DBMS; `mem-003`
  recalled `stg-eu-07` correctly. Conversation/memory context injection itself is
  implemented and covered by deterministic tests.
- **Multi-step:** `multi-001` used the Starter price (12) instead of Team (25), giving
  wrong discounted/total values; `multi-002` and `multi-003` passed. Multi-step p95
  latency was 24.9 s on CPU because planning + subtasks + synthesis require several
  local generations.
- **Retrieval and latency categories:** all 3 retrieval cases and both latency-budget
  cases passed in this run; `ret-002` answered "Beta Service listens on port 9202. [S1]"
  with only `ret-002__beta.md` cited.

**Interpretation:** this is a reproducible baseline for the lightweight local CPU
development model (Qwen2.5-0.5B-Instruct), not a DeepSeek benchmark. Sampling means
run-to-run variation is expected (an earlier run on the same local model scored
21/36). No post-hoc dataset relaxation was done to inflate the score; the evaluation
harness is ready to measure hosted/self-hosted DeepSeek or a larger remote GPU model
once real credentials/endpoint are configured.

---

## 4. Delivered changes by stage

These map to the stage plan in `docs/UPGRADE_AUDIT.md` §5.

- **Stage 1 — audit/backup:** repo and baseline re-verified (67 tests); findings and
  plan recorded in `docs/UPGRADE_AUDIT.md`; local backup branch and E: backup copy;
  services stopped and restored safely.
- **Stage 2 — critical correctness/security:** `brain/core/config_manager.py` adds
  security/CORS/auth/tenant/limits settings; `apps/api/main.py` adds explicit auth modes
  (loopback dev-disabled warning, `API_SECRET_KEY`, `TENANT_API_KEYS`, `X-Tenant-Id`
  policy), startup refusal for non-local unauthenticated config, dynamic CORS with no
  wildcard in production, request-size middleware, request timeout, rate-bucket expiry,
  sanitized errors and audit events. Tenant scoping covers conversations, messages,
  documents, chunks, vectors, FTS and all memory stores.
- **Stage 3 — providers/routing/profiles:** `models/inference/model_provider.py`,
  `openai_compatible_provider.py`, `deepseek_provider.py` classify errors/retryability,
  report the actual provider/model, and use raw `/completions` for self-hosted DeepSeek
  with the vendored official encoder. `brain/model_router.py` adds configurable
  priority, explicit provider/profile selection and safe failover (no duplicate
  generation after acceptance). `models/registry/profiles.py` defines six profiles
  (`general`, `reasoning`, `coding`, `code_editing`, `cybersecurity`, `local-lite`).
  Usage/latency metrics live in `brain/orchestration/metrics.py`.
- **Stage 4 — reasoning orchestration:** new `brain/orchestration/` package
  (`planner.py`, `orchestrator.py`, `schemas.py`, `validator.py`, `metrics.py`) replaces
  the unused keyword-rule reasoning stub. Planning is model-driven with validated JSON
  and a deterministic fallback that is labelled `source="fallback"`; subtasks run
  through the router with bounded retries, per-step retrieval, deduplicated global
  evidence, synthesis and deterministic validation (fabricated citation stripping,
  repetition loop trimming, numeric contradiction and missing-information detection).
  `brain/reasoning/__init__.py` is now a thin facade; `brain/conversation_engine.py`
  wires orchestration, streaming and memory into chat. No hidden chain-of-thought is
  exposed; responses include a concise reasoning summary, plan, steps, retrieval and
  validation metadata.
- **Stage 5 — knowledge/RAG:** atomic ingestion with rollback
  (`knowledge/ingestion/pipeline.py`), version tracking and SHA-256 dedup per
  domain/tenant, per-tenant/domain embedder signatures with forced rebuild on mismatch,
  safe deletion and orphan cleanup, document list/delete/cleanup API. Embeddings
  (`knowledge/embeddings.py`) validate dimensions and re-probe neural availability;
  vector store checks collection dimensions and cleans local Qdrant folders. Retrieval
  distinguishes no-results from retrieval failure/degraded mode; lexical reranker in
  `knowledge/reranking/lexical.py`; code-aware chunking and parser validation (PDF
  magic, corrupt/empty files) added. Strict domain isolation preserved and tested.
- **Stage 6 — memory:** `memory/manager.py` composes conversation summaries (extractive,
  stored with `summary`/`summary_count`), user memory (tenant-scoped JSON, refuses
  credential-like values, view/update/delete via API), project memory (config,
  decisions, per tenant/project) and working context. All layers are tenant-scoped and
  injected into the system prompt, never into retrieval context.
- **Stage 7 — API/storage/tenancy:** SQLite schema migration to v3 (documents/chunks/
  conversations/messages tenant columns, indexes, summary fields), locking and
  transaction discipline, FK/orphan cleanup, tenant-filtered retrieval/FTS/vectors,
  Qdrant collection per tenant+domain. Honest `/health` includes model backend health,
  embedder state, metadata/vector storage, knowledge domain counts, security errors and
  warnings. New endpoints: document list/delete/cleanup, user/project/working memory
  CRUD; all existing endpoints and response shapes preserved. Backup/verify/restore in
  `database/backup.py` with CLI wrappers.
- **Stage 8 — Windows scripts:** all PowerShell scripts rewritten with configurable
  directories/ports (never assume a drive or username); `install.ps1` environment
  report; `setup-model.ps1` + resumable SHA-256-pinned `pdownload.py` with GGUF magic
  and minimum-size checks; `start.ps1` / `stop.ps1` verified ownership and safe port
  handling; `health-check.ps1` documented exit codes; `setup-knowledge.ps1`
  upload/list/delete/cleanup with auth headers; `ingest_local.py` aligned with tenancy
  and signatures; `secret_scan.py` supports explicit test-fixture markers.
- **Stage 9 — tests/evaluation:** new/expanded suites for routing/providers, orchestration,
  tenancy/ingestion, retrieval, knowledge components, metadata migration, memory,
  backup, API security, failure paths and evaluation framework. Evaluation package
  (`evaluation/schema.py`, `scoring.py`, `runner.py`) with 36 synthetic cases in 11
  categories, live runner with health gate, corpus upload/cleanup, multi-turn
  conversation chaining, metadata capture (provider/model/config/date), offline
  scoring, JSON/Markdown reports. Live local-model run recorded in section 3.
- **Stage 10 — docs/CI/readiness:** `.env.example` rewritten with placeholders and all
  settings (no machine paths); `README.md`, `docs/ARCHITECTURE.md`, `docs/REMOTE_GPU.md`
  updated; added `SECURITY.md`, `CONTRIBUTING.md`, `docs/INSTALL.md`, `docs/TESTING.md`,
  `docs/EVALUATION.md`, `docs/DATASETS.md`, `docs/TRAINING_FEASIBILITY.md`,
  `docs/THIRD_PARTY.md`, `docs/UPGRADE_AUDIT.md`, this report; `BUILD_REPORT.md` marked
  historical with a status banner; `requirements.txt` uses bounded compatible ranges;
  `.github/workflows/ci.yml` runs Python 3.11–3.14, secret scan, `py_compile`,
  PowerShell AST checks, non-integration tests and official DeepSeek vectors;
  `.gitignore` excludes backups, evaluation results, tenant/user documents; license
  remains MIT. Commit is local only; push awaits approval.

---

## 5. Changed files log (what changed and why)

Every modified or added file is listed here. Files not listed were not changed.
`.env`, `databases/*`, `knowledge_domains/*` user documents, `memory` data files and
model weights were not edited by the upgrade.

### Root, CI and docs

| File | Change and reason |
|---|---|
| `.env.example` | Rewritten: every supported setting documented with safe placeholder defaults; machine-specific paths removed; hosted vs self-hosted DeepSeek separated; auth/CORS/tenant/limits documented. |
| `.github/workflows/ci.yml` | CI upgraded: Python 3.11–3.14 matrix, UTF-8 env, secret scan, script compile, PowerShell AST parse, non-integration pytest, official DeepSeek encoder vectors. |
| `.gitignore` | Added `backups/`, `evaluation/results/`, tenant document folders and user uploads under `knowledge_domains/*/documents/*` while keeping tracked samples/`__init__.py`. |
| `requirements.txt` | Bounded compatible ranges + version strategy comment (no machine pin file); no new heavy dependencies. |
| `README.md` | Rewritten overview: actual architecture, profiles/providers, RAG, memory, security, scripts, tests, evaluation, honest limitations and doc links. |
| `BUILD_REPORT.md` | Kept as historical initial report; added banner pointing to audit/final report and stage-status table. |
| `CONTRIBUTING.md` | New: contribution workflow, test/security/evaluation expectations, no-secrets rule. |
| `SECURITY.md` | New: threat model, auth modes, non-local requirements, secret handling, reporting guidance. |
| `docs/ARCHITECTURE.md` | Rewritten with upgraded data flow, orchestration, tenancy, storage, security, provider and memory design. |
| `docs/REMOTE_GPU.md` | Rewritten: remote OpenAI-compatible GPU endpoints, hosted vs self-hosted DeepSeek configuration and caveats. |
| `docs/INSTALL.md` | New: Windows install, environment report, model/embedder setup, configurable dirs, auth setup. |
| `docs/TESTING.md` | New: test layout, markers, isolation rules, live integration steps, non-pytest checks. |
| `docs/EVALUATION.md` | New: evaluation components, runner usage, outputs, offline scoring, deterministic scoring limits, exit codes. |
| `docs/DATASETS.md` | New: all 36 cases / 11 categories, schema fields, synthetic corpus notes, reproducibility guidance. |
| `docs/TRAINING_FEASIBILITY.md` | New: RAG vs fine-tuning vs pretraining feasibility analysis; no automatic training. |
| `docs/THIRD_PARTY.md` | New: llama.cpp, Qwen, official DeepSeek encoder, Python dependencies and licenses/attribution notes. |
| `docs/UPGRADE_AUDIT.md` | New: Stage 1 audit (findings, baseline, plan, honest boundaries) plus post-upgrade stage status table. |
| `docs/UPGRADE_FINAL_REPORT.md` | New: this report with verified results, changed-files log, limitations and required status list. |

### API and brain

| File | Change and reason |
|---|---|
| `apps/api/__init__.py` | Docstring updated to match upgraded API. |
| `apps/api/main.py` | Rewritten for reliability/security: `Runtime` container, auth/tenant identity guard, startup security refusal, dynamic CORS, body-size middleware, rate limits, timeouts, sanitized errors, honest `/health`, enriched `/models` (and active-provider fallback), memory/document endpoints, audit events; existing endpoints/schemas preserved. |
| `brain/conversation_engine.py` | Rewritten to use `ReasoningOrchestrator`, tenant-scoped memory and conversation summaries, persist citations/messages, propagate provider/model/usage/plan/steps/validation/warnings; streaming parity. |
| `brain/core/__init__.py` | Exports updated for config/exceptions changes. |
| `brain/core/config_manager.py` | Extended settings: profiles, reasoning mode, reranker, auth/tenant keys, CORS origins, request limits/timeouts, remote GPU/DeepSeek hosts, data/documents/models dirs, security validation helpers. |
| `brain/core/exceptions.py` | `ModelError`/provider errors carry retryable/accepted metadata so the orchestrator does not duplicate or retry accepted generations. |
| `brain/model_router.py` | Configurable priority, explicit provider/profile choice, safe failover, health-aware selection, usage/latency tracking, actual provider/model reporting. |
| `brain/reasoning/__init__.py` | Replaced fake keyword reasoning engine with thin compatibility facade over the real orchestrator (no static confidence or hidden CoT). |
| `brain/reasoning/reasoning_engine.py` | Re-export shim aligned with the new facade. |
| `brain/response_generator.py` | Clearer system/user prompt distinguishing retrieved sources, domain no-match and general-knowledge questions; citation sanitizer kept. |
| `brain/orchestration/__init__.py` | New package exports for orchestrator/planner/schemas/validator. |
| `brain/orchestration/planner.py` | Model-driven JSON planner (`Plan`/`Subtask`), validation/clamping, deterministic fallback labelled `source="fallback"`, planning trigger rules. |
| `brain/orchestration/orchestrator.py` | New single-step, multi-step and streaming orchestration: retrieval per step, retries, deduplicated evidence, synthesis, validation notes, citation filtering, honest reasoning summary. |
| `brain/orchestration/schemas.py` | New dataclasses for plans/subtasks and serialization. |
| `brain/orchestration/validator.py` | Deterministic answer validation, citation sanitization, loop trimming, numeric contradiction and missing-information detection. |
| `brain/orchestration/metrics.py` | Latency/usage aggregation and metric helpers for orchestration/API. |

### Knowledge/RAG

| File | Change and reason |
|---|---|
| `knowledge/chunking.py` | Added code-aware chunking and safer splitting while preserving markdown section awareness. |
| `knowledge/document_parser.py` | Validates PDF magic/empty/corrupt files and encoding; rejects unusable documents cleanly. |
| `knowledge/embeddings.py` | Embedder selection, dimension validation, neural availability probing and retry interval; hashing-384 lexical fallback. |
| `knowledge/ingestion/pipeline.py` | Atomic ingestion (parse/chunk/embed before side effects; rollback file/vectors on failure), dedup, versioning, embedder-signature reindex, tenant scoping, safe delete/reindex, upload filename sanitization and sanitized errors. |
| `knowledge/metadata_store.py` | Schema and queries for schema v3, tenant/document/chunk isolation, versions, conversation summaries, migrations, indexes, locking/transaction support. |
| `knowledge/retrieval.py` | Tenant-scoped hybrid retrieval: keyword/vector fusion, score filtering, reranker integration, degraded/failed vs no-results semantics, citation context builder with version fix. |
| `knowledge/vector_store.py` | Per tenant+domain collections, dimension checks, payload tenant filter, safe delete/reset and Windows folder cleanup, error typing. |
| `knowledge/reranking/__init__.py` | New reranker package exports/config selection. |
| `knowledge/reranking/lexical.py` | New deterministic lexical reranker (no external model needed), configurable fallback. |

### Models/providers/memory/database

| File | Change and reason |
|---|---|
| `models/inference/model_provider.py` | Provider interface updates: health, model, retry classification, usage/latency, explicit provider metadata. |
| `models/inference/openai_compatible_provider.py` | Robust OpenAI-compatible calls with timeouts, error classification, streaming, health, configured model reporting. |
| `models/inference/deepseek_provider.py` | Separate hosted API vs self-hosted config, official DeepSeek-V3.2 encoding preserved, raw `/completions` path for self-hosted endpoints, honest model naming. |
| `models/registry/__init__.py` | New profile registry exports. |
| `models/registry/profiles.py` | New six provider profiles (`general`, `reasoning`, `coding`, `code_editing`, `cybersecurity`, `local-lite`) with generation settings and routing hints. |
| `memory/user_memory.py` | Tenant validation, secret-like value refusal, store/path configurability, safe CRUD and persistence. |
| `memory/__init__.py` | Exports unified `MemoryManager`. |
| `memory/manager.py` | New facade composing conversation summaries, user memory, project memory and working context; prompt context builder and tenant enforcement. |
| `database/__init__.py` | New database package marker/exports. |
| `database/backup.py` | New verified backup/verify/restore: SQLite online snapshot, manifests with SHA-256/size/counts, tamper/corrupt checks, port-listening refusal, safety backup, selective atomic restore. |

### Scripts

| File | Change and reason |
|---|---|
| `scripts/install.ps1` | Environment report (CPU/RAM/GPU/disk/ports), `-CheckOnly`/`-SkipDeps`, configurable dirs, `.env` creation only when missing, port detection works in restricted sessions. |
| `scripts/start.ps1` | Configurable model/llama/API/ports; remote endpoints skip local launch; safe ownership/port checks with restricted-session fallback; idempotent skip; log redirection. |
| `scripts/stop.ps1` | Stops only verified project processes (PID file + command line/executable checks), handles `.exe` process names, reports remaining listeners without killing them. |
| `scripts/health-check.ps1` | Documented exit codes; reports status, components, embedder, domain counts, security warnings. |
| `scripts/setup-model.ps1` | Resumable pinned `pdownload.py`, GGUF validation, `-VerifyOnly`, optional embedder download. |
| `scripts/pdownload.py` | Resumable HTTP download with progress, size limits, HTTP error handling, atomic finalization. |
| `scripts/setup-knowledge.ps1` | API-based bulk ingest/list/delete/cleanup with auth headers and direct fallback. |
| `scripts/ingest_local.py` | Aligned with tenant/signature/versioned ingestion pipeline. |
| `scripts/backup.py` | New CLI wrapper around verified backup (single JSON summary; verifies after creation). |
| `scripts/restore.py` | New CLI wrapper: verify, plan to stderr, optional confirmation, restore with safety backup. |

### Tests and evaluation

| File | Change and reason |
|---|---|
| `tests/conftest.py` | Shared fixtures (`make_settings`, `runtime`, `client`, fake providers) for isolated deterministic tests. |
| `tests/integration/test_real_model.py` | Expanded live tests (health, `/models` active provider, direct chat, grounded upload + citation, stream) with guaranteed cleanup of the synthetic upload. |
| `tests/model/test_routing_and_providers.py` | New: priority, explicit selection, failover/no-duplicate, hosted vs self-hosted DeepSeek, raw `/completions` encoding, retries, metrics, profiles (33 tests). |
| `tests/unit/test_orchestration.py` | New: planner parsing/fallback, clamping, single/multi-step, retrieval, synthesis fallback, validation, contradictions, memory prompt, streaming, profiles (53 tests). |
| `tests/unit/test_memory.py` | New: user/project/working memory, secret refusal, tenant validation, conversation summaries, API memory endpoints, tenant isolation (27 tests). |
| `tests/unit/test_tenancy_ingestion.py` | New: tenant/domain scoping, dedup, versions, delete/reindex, embedder rebuild, orphan cleanup, atomic rollback (31 tests). |
| `tests/unit/test_knowledge_components.py` | New: embedder selection/re-probe/dimensions, neural prefixes, vector dimension/reset, code chunking, parser validation, reranker (28 tests). |
| `tests/unit/test_metadata_migration.py` | New: legacy→v3 migration, duplicate handling, idempotent reopen (2 tests). |
| `tests/unit/test_backup.py` | New: snapshot consistency, manifest/checksum/tamper/unsafe-path/corrupt DB checks, restore roundtrip, safety backup, port refusal, CLI (19 tests). |
| `tests/retrieval/test_retrieval.py` | New: hybrid RRF, version merge, reranker, degradation, failure vs no-results, citations (16 tests). |
| `tests/security/test_api_security.py` | New: auth modes, tenant key precedence/isolation, non-local refusal, health security errors, CORS, body limits, streamed 413, sanitized errors, timeout, rate limit, audit, validation, API contracts (22 tests). |
| `tests/failure/test_failure_paths.py` | New: honest health, degraded backends, corrupt metadata, upload rollback, retrieval outage, 503 on provider failure, stream error events (11 tests). |
| `tests/evaluation/test_evaluation.py` | New: dataset schema/coverage, malformed data, scoring, aggregation, Markdown, offline/live CLI over simulated HTTP, cleanup, multi-turn (18 tests). |
| `tests/evaluation/__init__.py`, `tests/failure/__init__.py` | New test package markers. |
| `evaluation/__init__.py` | New evaluation package marker. |
| `evaluation/schema.py` | New `EvalCase` schema, JSONL loader/validator, categories. |
| `evaluation/scoring.py` | New deterministic keyword/citation/retrieval/latency scoring, aggregation, percentiles, Markdown rendering. |
| `evaluation/runner.py` | New live/offline CLI: health gate, corpus upload/cleanup, multi-turn chaining, metadata capture, report files, gate exit codes. |
| `evaluation/datasets/qa_en.jsonl` | New: 4 English QA cases. |
| `evaluation/datasets/qa_hi.jsonl` | New: 3 Hindi (Devanagari) QA cases. |
| `evaluation/datasets/coding.jsonl` | New: 4 coding cases. |
| `evaluation/datasets/code_editing.jsonl` | New: 4 code-editing cases. |
| `evaluation/datasets/cybersecurity.jsonl` | New: 4 cybersecurity cases. |
| `evaluation/datasets/retrieval.jsonl` | New: 3 retrieval cases with corpora. |
| `evaluation/datasets/citations.jsonl` | New: 3 citation-correctness cases. |
| `evaluation/datasets/multi_step.jsonl` | New: 3 multi-step cases. |
| `evaluation/datasets/hallucination.jsonl` | New: 3 unanswerable/false-premise cases. |
| `evaluation/datasets/memory_recall.jsonl` | New: 3 multi-turn memory-recall cases. |
| `evaluation/datasets/latency.jsonl` | New: 2 latency-budget cases. |

### Not changed / preserved (explicit)

- `.env` — never overwritten; existing local configuration preserved.
- `databases/metadata.db` and `databases/vector_database` — preserved through the
  upgrade; schema migrated in place (v3) and verified via backup/restore; synthetic
  documents from evaluation were removed by the runner, and the stray integration-test
  upload was deleted through the document-delete API.
- `infrastructure/models` / `infrastructure/llama` model files and binaries — not
  downloaded or replaced (only existing pinned files used).
- `models/inference/official_dsv32/` — official DeepSeek-V3.2 encoder files unmodified.
- `memory/*.json` existing data, sample knowledge documents, UI files under `apps/web/`.

---

## 6. Honest boundaries and limitations

- **DeepSeek-V3.2 live execution is unverified here.** Hosted API needs an API key;
  self-hosted needs a GPU/compatible server. What is verified: official encoder vectors
  pass, hosted vs self-hosted configuration is separate, self-hosted uses raw
  `/completions` with official encoding, provider/model reporting and retry/failover are
  covered by fake-transport unit tests. Treat live hosted/self-hosted DeepSeek as
  configured-but-untested-on-this-machine until run with real credentials/endpoint.
- **Optional neural embedder not downloaded.** Live runs use the `hashing-384` lexical
  fallback (`neural_available=False`, `dim_valid=True`). Neural selection, dimension
  validation, re-probe and fallback behavior are unit-tested with fakes only. Enabling it
  requires downloading `multilingual-e5-small` via `scripts\setup-model.ps1 -WithEmbedder`.
- **Local evaluation is a baseline, not a quality endorsement.** The only live model here
  is Qwen2.5-0.5B-Instruct on CPU; it is inherently weak at instruction following,
  Hindi, multi-step reasoning and citation discipline, and is never labelled DeepSeek.
  Scoring is deterministic keyword/citation heuristics, not an LLM judge; see section 3.
- **Remote GPU endpoints** are supported by configuration and documented in
  `docs/REMOTE_GPU.md`, but no real remote GPU endpoint was available for live testing.
- **Web UI unchanged.** Profile selection, memory management and document management are
  available through the API and scripts; the existing minimal browser chat UI does not
  expose a profile picker or memory editor. Explicit profile selection works via API
  `profile` field (the API reports the actual profile/provider/model).
- **Single-process local storage.** SQLite + embedded Qdrant remain the stores (no
  PostgreSQL or distributed vector DB is claimed). Run one API worker against a data
  directory; do not run multiple workers on the same embedded Qdrant folder.
- **Production auth not configured in `.env`.** The local live server ran on loopback
  with auth disabled (health emits the warning). Non-local hosts without auth keys are
  refused at startup; production deployments need `API_SECRET_KEY` or `TENANT_API_KEYS`
  and CORS origins in `.env`.
- **Rate limiting is in-memory per process** and backup/restore is a local CLI workflow.
  Tenant isolation is enforced in storage/queries and covered by tests, but no live
  multi-tenant/auth-enabled deployment test was run.
- **No training or fine-tuning** was performed (per spec): `docs/TRAINING_FEASIBILITY.md`
  is an analysis only.
- **Backup restore-with-documents** was exercised in unit tests; the live smoke test
  restored metadata/vectors/memory while leaving documents in place (the backup did
  include documents and verified them). `restore.py --with-documents` requires explicit
  opt-in.
- Test numbers are from this machine on 2026-12-21; live evaluation latency is
  machine/load dependent.

---

## 7. Status

### COMPLETED

- Stage 1 audit, baseline re-run, backup branch + local backup copy; `.env`, databases,
  user docs, memory and models preserved.
- Configurable providers, profiles, explicit selection, safe failover/retries, separate
  hosted/self-hosted DeepSeek config, raw `/completions` official-encoding path,
  usage/latency metrics, honest provider/model reporting.
- Real model-driven reasoning orchestration (`brain/orchestration/`) with validated plans,
  labelled fallback, steps, memory/retrieval integration, deterministic validation,
  streaming parity, concise reasoning summaries (no hidden CoT).
- Hybrid RAG upgrades: atomic ingestion/rollback, versions/dedup, embedder-signature
  rebuild, dimension validation, neural re-probe, lexical reranker, code-aware chunking,
  parser validation, safe delete/orphan cleanup, tenant/domain isolation, failure vs
  no-results distinction, document management API.
- Memory layers integrated and tenant-scoped: conversation summaries, user memory
  (secret-refusing, API view/update/delete), project memory, working context.
- API/security/storage: existing endpoints preserved; auth modes/tenant isolation,
  configurable CORS, honest health, request limits/timeouts, sanitized errors, rate-limit
  pruning, audit events, schema v3 migration, backup/verify/restore + smoke test.
- Windows scripts hardened: env report, configurable dirs/ports, pinned resumable
  downloads, safe start/stop/idempotency, restricted-session port detection, health-check
  exit codes, knowledge helper.
- Tests/evaluation: 326 non-integration tests, 5 live integration tests, security/failure
  suites, 36-case evaluation harness with live local-model baseline recorded.
- Docs/CI: README, ARCHITECTURE, REMOTE_GPU, INSTALL, SECURITY, TESTING, EVALUATION,
  DATASETS, TRAINING_FEASIBILITY, THIRD_PARTY, CONTRIBUTING, audit + final report,
  `.env.example`, CI workflow, bounded requirements, MIT license consistency.

### PARTIALLY COMPLETED

- **DeepSeek-V3.2 hosted/self-hosted runtime:** implementation, config separation,
  official encoder vectors, raw `/completions`, routing/failover tests complete; live
  execution unverified (need API key or GPU endpoint).
- **Neural embedding mode:** implementation + unit tests complete; live run uses lexical
  fallback because the optional embedder was not downloaded.
- **Local-model quality evaluation:** framework + datasets + live run complete; the local
  0.5B CPU model baseline is weak (see section 3); production-quality validation needs a
  real DeepSeek/remote GPU run.
- **Browser UI:** chat remains served and tested, but new profile/memory/document APIs
  are not surfaced as UI controls.
- **Production deployment verification:** auth-enabled/non-local/multi-tenant live run
  not performed (covered by automated security/tenancy tests; local loopback server ran
  auth-disabled with warning).

### NOT COMPLETED

- Fine-tuning / training / pretraining — intentionally not performed per spec;
  feasibility report only.
- Pushing commits to GitHub or creating a release — not done; requires explicit approval.
- Downloading optional embedder/larger model weights — not done (optional; disk/bandwidth
  and approval).

### NEEDS USER APPROVAL

- **Git push / release:** local commit(s) on `main` are ready; pushing to public
  `origin/main` requires explicit approval.
- **Real DeepSeek / remote GPU testing:** provide a hosted DeepSeek API key or a
  reachable vLLM/SGLang/remote endpoint (and configure `.env`) before live verification.
- **Production secrets/config in `.env`:** set `API_SECRET_KEY` or `TENANT_API_KEYS`,
  production CORS origins, and non-loopback `API_HOST` only when ready to expose the API.
- **Optional neural embedder download:** run `scripts\setup-model.ps1 -WithEmbedder`
  (or approve the download) to switch from lexical fallback to neural embeddings.
- **UI enhancements:** if browser-based profile selection/memory management is wanted,
  approve a follow-up UI change.
- **Any destructive cleanup:** none is needed for the upgrade; old backups/history are
  preserved.

---

## 8. How to reproduce / continue

```powershell
cd C:\Users\MANISH\Aethroxis_Brain
$env:PYTHONUTF8 = "1"

# services + health
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
python -m pytest -m "not integration" -o addopts="" -q
$env:AETHROXIS_REAL_MODEL = "1"
python -m pytest tests/integration -o addopts="" -v -m integration

# live evaluation (requires healthy backend)
python -m evaluation.runner --api http://127.0.0.1:8000

# secret scan and script syntax checks
python scripts\secret_scan.py
foreach ($f in Get-ChildItem scripts -Filter *.ps1) {
  $e=$null; [System.Management.Automation.Language.Parser]::ParseFile($f.FullName,[ref]$null,[ref]$e) | Out-Null
  "$($f.Name): $($e.Count) errors"
}
```

Before pushing, review `git status` and `git diff --cached`; never commit `.env`,
`databases/`, `evaluation/results/`, model weights or personal documents (they are
git-ignored; `.env.example` contains placeholders only).
