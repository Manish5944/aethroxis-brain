# Aethroxis Brain — Upgrade Audit (Stage 1)

**Date:** 2026-12-21
**Auditor:** automated code audit + independent test re-run
**Repository:** `C:\Users\MANISH\Aethroxis_Brain` (remote `https://github.com/Manish5944/aethroxis-brain`)
**Audited commit:** `075c9d9` on `main`, clean working tree, matching `origin/main`
**Backup branch:** `backup/pre-upgrade-20261221-102111`
**Backup copy:** `E:\Aethroxis_Brain\backups\pre-upgrade-20261221-102111` (source, docs, `.env.bak`, databases, `.run`, logs)

All claims in the previous `BUILD_REPORT.md` were re-checked by reading the code and
running the tests. Where the report was inaccurate, it is listed below.

---

## 0. Upgrade execution status (post-upgrade)

All ten planned stages were executed as an incremental upgrade on `main`; the
original commit `075c9d9` is preserved on the local backup branch and in the
local backup copy. `.env`, databases, memory files, user documents and models
were not overwritten or deleted. Detailed verification evidence is in
`docs/UPGRADE_FINAL_REPORT.md`; summary:

| Stage | Scope | Status |
|---|---|---|
| 1 | Audit, baseline, backups | **COMPLETED** — baseline 67 tests, audit written, backup branch + local backup copy created |
| 2 | Critical correctness/security | **COMPLETED** — explicit auth modes, non-local startup refusal without auth, configurable CORS, tenant isolation, request-size/time limits, sanitized errors, rate-limit pruning, audit events |
| 3 | Providers/routing | **COMPLETED** — configurable priority, explicit provider/profile selection (6 profiles), safe failover, retry classification, raw `/completions` for self-hosted DeepSeek, provider+model reporting, usage/latency metrics |
| 4 | Reasoning orchestration | **COMPLETED** — `brain/orchestration/` planner/executor/synthesizer/validator wired into single-step, multi-step and streaming; validated JSON plans with honest fallback, retries, contradiction/missing-info checks, citation filtering, memory/working context integration; no fake keyword engine |
| 5 | Knowledge | **COMPLETED** — atomic ingestion + rollback, versions, dedup, safe deletion, orphan cleanup, embedder-signature rebuild, dimension validation + neural re-probe, error-vs-empty statuses, lexical reranker, code-aware chunking, parser validation, document listing/deletion API |
| 6 | Memory | **COMPLETED** — conversation summaries, project memory (+API), user memory (secret-refusing, API CRUD, view/update/delete, prompt integration), working context; all tenant-scoped |
| 7 | API/storage | **COMPLETED** — schema v3 migrations, locks/transactions/indexes, tenant-scoped conversations/documents/vectors, honest health, verified backup/restore scripts, new memory/document endpoints, API docs |
| 8 | Windows scripts | **COMPLETED** — env report, configurable dirs, SHA-pinned resumable downloads, verified PID/port ownership (incl. restricted port visibility), safe start/stop, list/delete/cleanup knowledge helper |
| 9 | Tests & evaluation | **COMPLETED** — 326 non-integration tests, 5 live real-model integration tests, failure + security suites, evaluation framework + 36-case dataset; live local-model evaluation recorded (see final report) |
| 10 | Docs/GitHub readiness | **COMPLETED** — README, ARCHITECTURE, REMOTE_GPU, INSTALL, SECURITY, TESTING, EVALUATION, DATASETS, TRAINING_FEASIBILITY, THIRD_PARTY, CONTRIBUTING, `.env.example`, CI, final report; committed locally, **not pushed** (awaiting user approval) |

**Honest boundaries that remain:** live hosted/self-hosted DeepSeek execution
was not possible on this CPU-only machine (fake-transport unit tests + official
encoder vectors only); the optional neural embedder was not downloaded (lexical
hashing fallback used in live runs); local model quality (Qwen2.5-0.5B-Instruct)
is measured honestly in the evaluation report and is not presented as DeepSeek.

---

## 1. Existing architecture (as found)

```
Browser UI / curl
      │
      ▼
FastAPI apps/api/main.py  ── guard(): optional API key, per-IP rate limit, JSONL audit
      │
      ▼
ConversationEngine (brain/conversation_engine.py)
  ├─ domain selection: keyword substring heuristics (coding / code_editing / cybersecurity)
  ├─ Retriever (knowledge/retrieval.py)
  │     embed → Qdrant per-domain collection + SQLite FTS5 (WHERE domain=?)
  │     → RRF fusion → min_vector_score filter → top_k → [S#] context
  ├─ build_messages (brain/response_generator.py) + SYSTEM_PROMPT
  ├─ ModelRouter (brain/model_router.py)
  │     OpenAICompatibleProvider (llama.cpp / vLLM / SGLang / any OpenAI-compatible)
  │     DeepSeekProvider (hosted API or self-hosted with vendored official encoder)
  └─ response guards: clean_repetition, sanitize_citation_markers, uncertainty_note
      │
      ▼
SQLite databases/metadata.db (documents, chunks, chunks_fts, conversations, messages)
Qdrant embedded databases/vector_database (aethroxis_<domain>)
```

Storage: documents under `knowledge_domains/<domain>/documents/`; ingestion pipeline
parses → chunks → embeds → Qdrant upsert → SQLite document + chunks + FTS.
Embeddings: optional neural `multilingual-e5-small` (llama-server on 8081) with a
deterministic 384-dim hashing fallback.

## 2. Independently re-run tests (before upgrade)

| Command | Result |
|---|---|
| `python -m pytest -m "not integration" -q` | **67 passed** |
| `python -m pytest -q` | **67 passed, 5 skipped** (integration gated by `AETHROXIS_REAL_MODEL=1`) |
| Local services | `llama-server` + FastAPI API were running; `/api/v1/live` 200, llama `/health` 200 |
| Environment | Python 3.14.6; C: 4.7 GB free, E: 58.9 GB free; local model/llama.cpp on E: via junction |

The previous `BUILD_REPORT.md` figures (67 unit/mock tests, 5 integration tests, real-model
manual checks) are reproducible at this commit. The test suite is real, but it only covers
the wiring of the old feature set — see gaps below.

## 3. What works (verified)

- FastAPI endpoints: chat, chat/stream, knowledge upload/index/domains, models, health,
  live, conversations list/get/delete; chat UI served.
- Real local inference via llama.cpp CPU + Qwen2.5-0.5B-Instruct Q4_K_M; no mock provider
  in the runtime path; all-backends-down → HTTP 503 / stream `error` event.
- Official DeepSeek-V3.2 encoder vendored unmodified; official test vectors pass.
- Strict per-domain raw folders, Qdrant collections, SQLite domain column and FTS filter;
  tests prove no cross-domain retrieval.
- Hybrid retrieval, section-aware markdown chunking, stopword-free FTS and stemmed hashing
  embedder, citation markers, repetition-loop guard, uncertainty note.
- Conversation persistence in SQLite and deletion; per-domain duplicate detection by SHA-256.
- Local security basics: API key (when configured), per-IP rate limit, upload extension/size
  validation, filename sanitization, parameterized SQL, audit log without prompts/answers.
- Windows scripts work on this machine (start / stop / health-check verified in prior run).

## 4. Findings — incomplete, dead, incorrect

### 4.1 Reasoning engine is fake and unused (critical)
- `brain/reasoning/__init__.py` contains `ReasoningEngine` with keyword rules, a static
  `confidence=0.85` ("would be model-calibrated") and hard-coded steps. It is **not imported
  or called anywhere** in the conversation pipeline.
- `brain/reasoning/reasoning_engine.py` is a 12-line re-export shim.
- There is no task decomposition, planning, step execution, validation, contradiction
  detection, retry/revise or synthesis.
- `brain/prompt_engine.py` (PromptEngine) is **unused dead code**; its default prompt asks
  for step-by-step reasoning; it also labels every prompt as `"model": "deepseek-v3.2"`
  regardless of the actual model. It duplicates `build_messages`.
- `brain/context_manager.py` is **unused dead code**.
- `brain/core/model_loader.py::ModelLoader` is unused runtime code (remote-only helper;
  documented as such, acceptable if kept clearly labelled).

### 4.2 Memory modules exist but are not integrated (critical)
- `memory/conversation_memory.py` — never instantiated; conversations are handled directly
  by `MetadataStore`; no history summarisation for long conversations (context simply
  truncated to last N messages).
- `memory/project_memory.py` — never used; writes `.aethroxis_config.json` into the current
  working directory; no isolation between projects, no API.
- `memory/user_memory.py` — never used by the runtime; no API to view/update/delete;
  defaults to `%APPDATA%\aethroxis_user.json`; secret refusal exists and is tested.
- No working-context/task-state memory at all; interrupted tasks are not tracked.

### 4.3 Model routing and provider integration problems
- `ModelRouter.chat()` performs **no failover**: on `ProviderError` it clears `_active` and
  raises `ModelError` immediately, although `docs/ARCHITECTURE.md` claims failover happens
  (it even names a non-existent `complete()` method).
- Provider priority is hard-coded (local first, DeepSeek second). No configurable priority;
  no explicit provider selection; no per-request model profiles.
- No distinction between a failure *before* a provider accepted a request (safe to retry
  the next provider) and a failure *after* acceptance/partial streaming (retry would
  duplicate generation).
- `DeepSeekProvider` with `DEEPSEEK_SELF_HOSTED=true` wraps the official encoded prompt into
  `messages=[{"role":"user","content": encoded}]` and sends it to the **chat completions**
  endpoint. A self-hosted vLLM/SGLang chat endpoint applies its own chat template on top,
  double-encoding the prompt. It should be sent as a raw prompt to `/completions`.
- `DeepSeekProvider` is only constructed when `DEEPSEEK_API_KEY` is non-empty; a
  self-hosted server with no key cannot be configured.
- Response reports `model` but **not the provider**; streaming `done` reports
  `router.active_model` (may be stale/empty) rather than the model that actually answered.
- `/api/v1/models` reports `default_model = LLM_MODEL` regardless of the active backend, and
  the local server alias `local-model` hides which model is actually loaded. Nothing
  identifies Qwen2.5-0.5B as the loaded local model or warns that it is not DeepSeek.
- No usage/latency tracking beyond per-provider counters; no retry policy; no request
  timeout at engine level.

### 4.4 API / security weaknesses
- **CORS is unrestricted**: `allow_origins=["*"]`.
- **Auth is disabled when `API_SECRET_KEY` is empty and nothing says so**; `Settings.api_host`
  defaults to `0.0.0.0`. Deploying with uvicorn defaults would expose the API unauthenticated.
- **No user/tenant isolation**: every conversation is global; any caller with the key can
  list/read/delete every conversation. `apps/api/__init__.py` docstring even claims tenant
  isolation already exists.
- **Error leakage**: HTTP 500 returns `detail=f"chat failed: {exc}"`; stream error events
  return raw `str(exc)` (may expose internal URLs, file paths, or provider details).
- **No request-size limit for JSON bodies** (only upload size); upload reads the entire
  file into memory before checking size (though Starlette spools uploads to disk).
- Rate limiter is in-memory, per-IP only, unbounded dict growth (no eviction of stale keys).
- No timeouts around engine calls.
- Audit log: no log rotation; events OK (no prompts/answers).
- "Health" checks only model backends; it does not check SQLite, Qdrant, or storage state.
  It reports `healthy` even if the vector store is unavailable.
- `GET /api/v1/models` and `/api/v1/health` are unauthenticated by design (acceptable for
  local, should be documented).
- `explain` of the health note leaks `providers[0].base_url` even when the local provider
  wasn't configured first.

### 4.5 Retrieval / ingestion / storage problems
- Ingestion is **not atomic**: `add_document` commits before embedding/upsert/chunks; an
  embedding or Qdrant failure leaves an orphan document row with no chunks; a SQLite chunk
  failure after vector upsert leaves orphan vectors. No cleanup routine.
- No document versions, no update/replacement path, no deletion API; `delete_document` in
  metadata exists but is unused and does not return vector ids; vector `delete_by_source`
  exists but is unused.
- `reindex_domain` skips by SHA-256 forever: after switching embedder (hashing ↔ neural)
  vectors are never rebuilt and are silently incompatible.
- `EmbeddingService` picks neural/hashing once at startup and never re-probes; a neural
  embedder that comes up later is never used.
- Neural embedder does not validate the returned dimension (only health does); no
  dimension check between query vector and store.
- Retrieval catches all vector/FTS errors and returns an empty result — **indistinguishable
  from a legitimate "no match"**.
- No reranking layer beyond RRF; weak result filtering uses a single vector threshold tuned
  only for hashing; FTS hits have no score threshold or term-coverage check.
- `VectorStore.search` swallows every exception and creates the collection on search.
- `CodeChunker` slices fixed character windows at arbitrary positions (may split functions
  mid-line) and ignores `chunk_overlap`; breaks are chosen from a tiny pattern list.
- `DocumentParser`: PDF magic is not validated; JSON parse errors become a generic error;
  encoding metadata is limited; no title extraction.
- No backup/restore tooling; no schema migrations (`CREATE TABLE IF NOT EXISTS` only);
  SQLite connection is shared across threads/async without a lock; no orphan scan.
- `domain_stats()` counts only docs that have chunks (documents with zero chunks are
  invisible); `list_conversations` returns the last message content for UI (fine) but is
  not tenant-scoped.
- Qdrant embedded mode holds an exclusive folder lock (single process); documented only
  implicitly.

### 4.6 Windows scripts
- `start.ps1`: if the LLM port is occupied by an **unrelated** process it prints `[skip]
  llama-server already listening` and continues against the wrong server. Same for the API
  port. Hard-coded default ports/host `127.0.0.1`; no port override except via parsing env
  URLs; `-t` uses all cores; no `API_HOST` usage.
- `stop.ps1`: fallback kills any process named `python` or `llama` listening on 8000/8080/8081,
  which can terminate unrelated user processes. Pid files are not verified against the
  project.
- `install.ps1`: no environment report (RAM/CPU/GPU/disk), no configurable data/model
  directories, no port checks; assumes `python` on PATH; no `-CheckOnly` mode.
- `setup-model.ps1`: no checksum verification (even though the 0.5B SHA-256 is known);
  hard-coded model directory under project; no GGUF header validation; 1.5B/embedder hashes
  not pinned.
- `pdownload.py`: resume logic does not truncate over-long parts, no checksum option, no
  final size verification against Content-Length (it checks `sum(done) < size`, fine), no
  handling of servers without ranges (status 200 with Range request writes whole file into
  a part!).
- `setup-knowledge.ps1`: hard-coded extension list differs from backend; no `-Delete`/update;
  uses `curl.exe` without `--fail`; output not validated.
- `health-check.ps1`: does not show storage/auth warnings or handle `failed` status.

### 4.7 Tests — missing coverage
Existing tests cover happy-path wiring, basic isolation and some security. Missing:
- Reasoning orchestration (none existed), profile selection, provider priority/configurable
  routing, failover safety (no duplicate generation), raw-prompt DeepSeek path, provider
  reported in responses, usage/latency tracking.
- Tenant isolation, CORS config, auth-disabled reporting, non-local auth requirement,
  request-size limits, error sanitisation, rate-limit bucket cleanup.
- Ingestion failure rollback, orphan cleanup, document versions, safe deletion, embedder
  switch/reindex, retrieval error vs no-results, reranking, corrupt PDF/JSON, empty files.
- Memory integration (project/user/working context/conversation summaries).
- Schema migration from the legacy database, storage health, backup/restore.
- Failure tests: invalid API key, timeouts, DB unavailable, Qdrant unavailable, embedder
  unavailable, corrupt document, interrupted ingestion.
- Real-model integration: out-of-scope question must not cite, provider field, profile.
- No evaluation/benchmark framework at all; no reproducible datasets.

### 4.8 Documentation inconsistencies
- `docs/ARCHITECTURE.md` describes `complete()` on the router and failover that do not exist.
- `apps/api/__init__.py` claims tenant isolation that does not exist.
- `BUILD_REPORT.md` and README list "9 required endpoints + extra" but do not mention that
  auth is optional/unreported, CORS is `*`, and memory/reasoning modules are not wired.
- `.env.example` comments contain machine-specific paths (`C:\Users\MANISH\...`).
- `.env.example` says `API_HOST` but `start.ps1` hard-codes `127.0.0.1`.
- `docs/REMOTE_GPU.md` says `DEEPSEEK_SELF_HOSTED=true` collapses messages through the
  official encoder "before sending it" — true, but through the wrong endpoint (chat).
- No SECURITY.md / TESTING.md / contribution guide / third-party license notes / dataset
  pipeline / training feasibility report.
- `requirements.txt` uses unbounded lower-bound ranges (no strategy note, no lock file).

### 4.9 Dead / unused code inventory
| File | Status |
|---|---|
| `brain/reasoning/__init__.py` (`ReasoningEngine`, `ReasoningResult`) | fake keyword engine, unused → replaced |
| `brain/reasoning/reasoning_engine.py` | re-export shim → replaced |
| `brain/prompt_engine.py` (`PromptEngine`) | unused, mislabels model → replaced/retired |
| `brain/context_manager.py` (`ConversationContext`, `ContextManager`) | unused → kept as thin legacy wrapper, superseded by `brain/context/` |
| `memory/conversation_memory.py` | unused → integrated via new manager |
| `memory/project_memory.py` | unused, cwd-based → rewritten and integrated |
| `memory/user_memory.py` | unused → integrated via API + prompt |
| `brain/core/model_loader.py::ModelLoader` | remote-only helper, unused in runtime (documented) |
| `models/inference/health_check.py::HealthChecker` | unused duplicate of router health → kept but router is the source of truth |
| `tests/e2e/__init__.py` | empty package, no tests |

## 5. Upgrade plan (mapped to stages)

1. **Stage 2 — Critical correctness/security**: configurable CORS, explicit auth state,
   non-local auth requirement, tenant isolation for conversations, error sanitisation,
   request size limits + timeouts, rate-bucket cleanup.
2. **Stage 3 — Providers/routing**: configurable priority, explicit provider selection,
   safe failover (no duplicate after acceptance), error classification, raw completions path
   for self-hosted DeepSeek official encoding, provider+model reporting, profiles registry,
   usage/latency metrics.
3. **Stage 4 — Reasoning orchestration**: new `brain/orchestration/` (planner, tools,
   executor, validator, synthesizer) model-driven with validated JSON plans, heuristic
   fallback, retries, contradiction/missing-info detection, evidence classification, working
   context persistence; integrated into `ConversationEngine` (non-stream and streaming).
4. **Stage 5 — Knowledge**: atomic ingestion with rollback, versions, safe deletion, orphan
   cleanup, embedder-switch detection + reindex, dimension validation, neural re-probe,
   retrieval error vs no-results, configurable reranker, code-aware chunking, parser
   validation, document listing API.
5. **Stage 6 — Memory**: conversation summaries, project memory store + API, user memory
   API + prompt integration, working context, restore procedures.
6. **Stage 7 — API/storage**: migrations, locks/transactions, health for storage/vector/
   embedder, backup/restore scripts, new memory/document endpoints, API tags/docs.
7. **Stage 8 — Windows scripts**: environment detection, safe port/process ownership checks,
   configurable directories, checksum + GGUF validation, resume fixes, actionable errors.
8. **Stage 9 — Tests & evaluation**: unit/integration/security/failure tests; evaluation
   framework with reproducible datasets and a real local-model run.
9. **Stage 10 — Docs/GitHub readiness**: README, BUILD_REPORT, ARCHITECTURE, REMOTE_GPU,
   SECURITY, TESTING, INSTALL, EVALUATION, DATASETS, TRAINING_FEASIBILITY, THIRD_PARTY,
   CI updates, final report; commit locally only (no push without approval).

## 6. Constraints and honest boundaries

- This machine has no GPU and no DeepSeek API key. DeepSeek hosted / self-hosted paths can
  be unit-tested with fake HTTP transports and the official encoder vectors, but **cannot be
  executed live here**. The final report will mark them unverified-live.
- The optional neural embedder is not downloaded; all real local runs use the hashing
  lexical fallback unless a test mocks the embedder.
- Local model remains Qwen2.5-0.5B-Instruct (CPU, 4 threads): weak reasoning; it is never
  presented as DeepSeek.
- Existing `.env`, databases, user documents, models and the published repo are preserved;
  no destructive operation without approval; no push without explicit approval.
