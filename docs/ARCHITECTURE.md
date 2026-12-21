# Architecture

This document describes the upgraded Aethroxis Brain architecture. For the
audit of the original code and the planned stages, see `docs/UPGRADE_AUDIT.md`;
for verified results see `docs/UPGRADE_FINAL_REPORT.md`.

## Request flow

```
Browser UI (apps/web)  /  curl / API clients
        │
        ▼
FastAPI  apps/api/main.py
  ├─ RequestSizeLimitMiddleware   (MAX_REQUEST_BYTES / MAX_UPLOAD_MB → HTTP 413)
  ├─ DynamicCORSMiddleware        (CORS_ORIGINS from live settings)
  ├─ guard() dependency:
  │     identity → tenant; auth mode; constant-time key check;
  │     non-local unsafe config → 503; rate limit per client; audit on failure
  ├─ Pydantic request validation (message 1–8000, domain/profile/provider/project ids)
  └─ ConversationEngine.answer() / answer_stream()
        │
        ├─ 1. Tenant + conversation resolution
        │      conversation scoped by tenant; project_id validated;
        │      conversation history + deterministic summary; working context
        │
        ├─ 2. ReasoningOrchestrator.run()  (brain/orchestration/)
        │      ├─ ModelPlanner: ask model for constrained JSON plan when
        │      │     REASONING_MODE=always, profile=reasoning, or complex cue;
        │      │     validate/clamp to MAX_SUBTASKS; on bad JSON use a deterministic
        │      │     fallback plan marked source="fallback" with the error in reasoning
        │      ├─ For each subtask (bounded retries, max_step_retries):
        │      │     domain hint (subtask/explicit/profile/heuristic) → retrieval
        │      │     (one domain only, tenant-scoped) → model step → text
        │      ├─ Synthesis over step findings + deduplicated global [S#] evidence
        │      ├─ validate_answer (strip fabricated markers, trim repetition loops)
        │      ├─ detect_contradictions / detect_missing_information → reasoning notices
        │      └─ grounded `reasoning` summary (what happened; no raw chain-of-thought)
        │
        ├─ 3. Retrieval (knowledge/retrieval.py) — skipped for domain-less single-step
        │      a. embed(query) via EmbeddingService (neural e5 | hashing fallback)
        │      b. Qdrant collection for (tenant, domain): dim-checked, top candidates
        │      c. SQLite FTS5 MATCH over stopword-free terms WHERE domain AND tenant
        │      d. preserve metadata/version on vector+keyword fusion
        │      e. Reciprocal Rank Fusion → min_vector_score filter → reranker → top_k
        │      f. status: success | no results | degraded (warning) | error
        │      g. build [S#] evidence + citations; only successful results can ground
        │
        ├─ 4. Generation (brain/model_router.py)
        │      ModelRouter → providers in priority order or explicit provider:
        │        local-llama-cpp (OpenAI-compatible / llama.cpp)
        │        remote-openai-compatible (REMOTE_LLM_*)
        │        deepseek-selfhosted (DEEPSEEK_SELF_HOSTED=true, raw /completions,
        │                            official encoding_dsv32.py)
        │        deepseek (hosted API, normal chat messages)
        │      Failover only when the failure happened before acceptance and is
        │      retryable; never after tokens streamed. No mock fallback.
        │      All unavailable → ModelError → HTTP 503 / stream error event.
        │
        ├─ 5. Memory + persistence
        │      messages and optional summary saved; working context updated;
        │      citations/usage/provider/model returned to the caller
        │
        └─ Streaming: deterministic prelude (retrieval + planning if applicable),
               provider token stream, guards (citation markers, repetition),
               final `done` event with real model/provider/citations/reasoning.
```

## Configuration (single source of truth)

`brain/core/config_manager.py` defines the `Settings` dataclass. `Settings.from_env()`
loads `.env` with `load_dotenv_file()` (existing process environment wins),
applies defaults and validates derived paths (`effective_projects_dir`,
`effective_user_memory_path`, `effective_working_context_path`,
`cors_origins_list`, `tenant_key_map`, `auth_mode`, `security_warnings`,
`security_errors`). All environment variables are documented in `.env.example`
and `docs/INSTALL.md`.

The API `Runtime` builds the `ModelRouter` first, then memory, metadata, vector
store, embeddings, retriever, ingestion pipeline and the conversation engine.
`app.state.startup_error` records a missing model backend so `/health` can report
it honestly; fatal security misconfiguration makes the lifespan refuse startup.

## Model routing and providers

### Provider classes

| Provider name | Class | Configured when | Notes |
|---|---|---|---|
| `local-llama-cpp` | `OpenAICompatibleProvider` | `LLM_BASE_URL` non-empty (default `http://127.0.0.1:8080/v1`) | llama.cpp / vLLM / SGLang / Ollama / any OpenAI-compatible server |
| `remote-openai-compatible` | `OpenAICompatibleProvider` | `REMOTE_LLM_BASE_URL` non-empty | generic remote endpoint, separate model/key |
| `deepseek-selfhosted` | `DeepSeekProvider(use_official_encoding=True)` | `DEEPSEEK_SELF_HOSTED=true` and `DEEPSEEK_API_BASE` | collapses messages with vendored official `encoding_dsv32.py` and sends a raw prompt to `/completions`; API key optional |
| `deepseek` | `DeepSeekProvider(use_official_encoding=False)` | `DEEPSEEK_SELF_HOSTED=false` and `DEEPSEEK_API_KEY` non-empty | hosted DeepSeek API, normal chat messages |

Hosted and self-hosted DeepSeek are separate configurations. No provider is
silently substituted for another; if the router has no configured provider or
none is healthy, `ModelRouter.from_settings` / `chat` raises `ModelError`.

### Priority, selection, failover, retries

- `PROVIDER_PRIORITY` is a comma-separated list of provider names; unlisted
  configured providers follow the default order
  (`local-llama-cpp`, `remote-openai-compatible`, `deepseek-selfhosted`, `deepseek`).
- `chat(..., provider=name)` / `chat_stream(..., provider=name)` select an
  explicit provider strictly: no failover away from it. Unknown names are
  rejected by the API (400) and the `/models` list is available to clients.
- Failover happens only on a `ProviderError` that is `retryable` **and** was not
  `accepted` (the server never started responding). Streaming failures after the
  first token are never retried, to avoid duplicate generation.
- `PROVIDER_MAX_RETRIES` controls provider-level retries; `PROVIDER_TIMEOUT` and
  `PROVIDER_HEALTH_TIMEOUT` bound calls and health probes. Orchestration step
  retries are separately bounded by `MAX_STEP_RETRIES`.
- Every response reports the actual `provider` and `model`; usage and latency
  are recorded in `UsageTracker` and exposed through `/api/v1/models` (`usage`).

### Profiles (`models/registry/profiles.py`)

`general` (default), `reasoning` (always plans, larger token budget), `coding`,
`code_editing`, `cybersecurity` (suggest their matching domain), `local-lite`
(fewer tokens for slow CPU models). Profiles adjust sampling limits, prompt
addendum and domain suggestion; they never claim a capability or model that is
not configured.

### Official DeepSeek-V3.2 encoding

`models/inference/official_dsv32/encoding_dsv32.py` and its test vectors are
vendored unmodified from the upstream DeepSeek-V3.2 repository. The self-hosted
provider encodes messages with `thinking_mode="chat"` and posts the encoded
prompt as a raw `/completions` request (not chat completions) to avoid applying
a chat template twice. `tests/model/test_deepseek_encoding.py` runs the official
vectors; `tests/model/test_routing_and_providers.py` verifies the HTTP shape with
fake transports. Live DeepSeek execution requires a hosted key or GPU server and
is documented as unverified on the audit machine.

## Reasoning orchestration (`brain/orchestration/`)

- `schemas.py` — `Plan`, `Subtask`, `StepResult`, `Plan.source` (`model` or
  `fallback`) and error metadata.
- `planner.py` — `should_plan(question, profile, mode)` and `ModelPlanner.plan(...)`.
  The planner prompt requests JSON only; parsing accepts fenced JSON, validates
  domains, clamps subtasks to `MAX_SUBTASKS`, limits instruction sizes and uses
  a deterministic single-subtask fallback when the model returns unusable output
  (recorded in the reasoning summary).
- `orchestrator.py` — `ReasoningOrchestrator.run(...)` executes the plan with
  the tenant ID, per-step retrieval in at most one domain, bounded retries for
  retryable provider errors only, local step evidence mapped to global `[S#]`
  citations, synthesis with findings and validator notices, fallback to joined
  step findings if synthesis is empty, and final answer finalisation with
  `uncertainty_note` / retrieval-failure notes.
- `validator.py` — `validate_answer`, `detect_contradictions` (conservative
  numeric claim conflicts across steps), `detect_missing_information`
  (distinguishes retrieval failure from empty results).
- `metrics.py` — `UsageTracker` aggregating requests, errors, latency and tokens
  per provider/model.
- `brain/reasoning/` is a thin facade (`ReasoningEngine`) over the orchestrator
  kept for compatibility; responses expose the grounded `reasoning` summary and
  optional `plan` / `steps` / `validation` / `retrieval` detail. There is no
  fake confidence value and no hidden chain-of-thought.

## Knowledge: ingestion, storage, retrieval

### Domains and tenants

Domains: `coding`, `code_editing`, `cybersecurity` (constant `VALID_DOMAINS`).
Raw file layout:

```
knowledge_domains/<domain>/documents/                          (default tenant, legacy-compatible)
knowledge_domains/<domain>/tenants/<tenant>/documents/         (other tenants)
```

Vector collections: `aethroxis_<domain>` for `default`,
`aethroxis_<tenant>__<domain>` for other tenants (`VectorStore.parse_collection`).
All documents, chunks, FTS rows and conversations carry `tenant_id`; retrieval
and FTS queries filter by both domain and tenant.

### Ingestion pipeline (`knowledge/ingestion/pipeline.py`)

1. Validate domain, tenant, extension, size, filename (`safe_filename` strips
   directories/unsafe characters and truncates long names while preserving the
   extension); reject empty files.
2. Parse and chunk in memory before any side effect (`DocumentParser` validates
   PDF magic/readability, JSON, text/code; `CodeChunker` respects lines/code
   boundaries with clamped overlap).
3. Encode chunks with `EmbeddingService`; read the embedder signature after
   encoding.
4. Persist atomically:
   - write the file via temp file + `os.replace` (only when new);
   - upsert vectors; on metadata failure delete the new vectors;
   - persist document, version snapshot, chunks and FTS rows in one SQLite
     transaction; on vector/metadata failure remove the uploaded file and
     clean vectors.
5. Dedup on `(domain, tenant_id, sha256)`: identical content is reported as
   duplicate; changing content bumps `version` and records `document_versions`.
6. Reindex (`reindex_domain`) scans the domain folder for the tenant, ingests
   new/changed files, removes DB records whose source file disappeared (and
   their vectors), compares stored embedder signature per `(tenant, domain)`:
   mismatch triggers `VectorStore.reset_domain` (which also removes leftover
   Qdrant local collection directories on Windows), force re-ingest and signature
   update.
7. Delete (`delete_document`) removes DB rows, FTS entries, vectors and the
   stored file. `cleanup_orphans` removes chunks/FTS/vectors without a parent
   document and documents whose vectors are missing per repair rules; ordering
   avoids deleting live data.

### SQLite metadata (`knowledge/metadata_store.py`)

Schema version 3 (`app_meta.schema_version`), connection guarded by a lock,
foreign keys enabled, WAL mode, migrations from legacy schema in a transaction
(duplicate legacy `(domain, sha256)` rows raise a `StorageError` rather than
silently dropping data). Tables: `app_meta`, `documents`, `document_versions`,
`chunks`, `chunks_fts` (FTS5), `conversations` (tenant, summary, summary_count,
project_id), `messages`, plus indexes for domain/tenant/source lookups.
Operations include tenant-scoped conversation CRUD, document/chunk CRUD,
FTS search, domain/tenant stats, embedder signature storage, conversation
summaries, health (`schema_version`, integrity) and orphan cleanup.

### Vectors and embeddings

- `EmbeddingService` probes the neural embedder (`multilingual-e5-small`,
  query/passage prefixes, dimension checked against `EMBED_DIM`) at startup and
  re-probes after `EMBED_RETRY_SECONDS` when unavailable; while unavailable it
  uses the deterministic `HashingEmbedder` (384-dim signed feature hashing of
  stopword-filtered, lightly stemmed words/bigrams, Devanagari-safe). The active
  embedder is reported in `/health`.
- `VectorStore` validates collection dimension against the store/query
  dimension and raises `VectorStoreError` on mismatch with instructions to
  reindex. Searches do not create collections as a side effect; collection
  update/delete/health are tenant/domain aware; `reset_domain` ensures no
  leftover collection directory remains.

### Retrieval and reranking

`Retriever.retrieve(query, domain, tenant=...)`:
- returns a structured result with `status` (`ok`, `empty`, `degraded`,
  `error`), `has_results`, `warnings`, `chunks`, `citations`, `performed`;
- vector search and FTS search run with independent error capture: one failing
  side degrades with a warning, both failing is an error — never silently
  reported as "no matching documents";
- keyword fusion carries metadata `version` correctly; scores combine via RRF;
  weak vector hits below `MIN_VECTOR_SCORE` drop; optional lexical reranker
  (`RERANKER=lexical`, `RERANK_ALPHA`) blends lexical overlap with fused score;
  reranker failures fall back to fused order with a warning; top `RETRIEVAL_TOP_K`
  chunks become `[S1..]` context and citation records.

## Memory (`memory/manager.py`)

| Layer | Storage | Behaviour |
|---|---|---|
| Conversation | SQLite conversations/messages | History limited by `MAX_CONVERSATION_HISTORY`; after `SUMMARIZE_AFTER_MESSAGES`, deterministic extractive summary (`summarize_messages`) stored on the conversation; injected as system context |
| User | `DATA_DIR/user_memory/<tenant>.json` (or `USER_MEMORY_PATH`) | User-approved preferences; `looks_like_secret` rejects credential assignments/keys in free text at store time; view/update/delete API |
| Project | `PROJECTS_DIR` default `DATA_DIR/projects/<tenant>/<project>.json` | Config entries + architecture decisions; deleted with project |
| Working context | `DATA_DIR/working_context.json` (or `WORKING_CONTEXT_PATH`) | Per-conversation task state (domain/profile/provider/model/retrieval status) for follow-ups |

All stores validate scope identifiers (`[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`, no `..`),
write atomically (temp + replace), and enforce tenant ownership. Memory context
is added to the system prompt, not to retrieved evidence, so it cannot be
mistaken for cited sources.

## API, security, health

- Middleware: request-size limiting (`413` on declared and streamed oversized
  bodies) and dynamic CORS from settings.
- `guard` dependency resolves `Identity(tenant, auth_mode, client)` and is
  required on every data route; `/api/v1/live`, `/api/v1/health` and static UI
  are public. Auth failure audits `auth_failed` without logging keys.
- Non-local hosts with auth disabled and `REQUIRE_AUTH_NON_LOCAL=true` fail
  startup (`security.errors`); if encountered at guard time returns 503.
- Rate limiting: sliding 60-second window per client, stale bucket pruning.
- Error mapping: `ModelError` → 503, `ValueError`/ingestion error → 400,
  validation → 422, timeout → 504, unexpected → generic 500; stream errors are
  sanitized SSE `error` events. Logs keep details server-side.
- `/api/v1/health`: probes metadata, vector store, embedder, model backends and
  domains; `status` is `unhealthy` if a critical component fails, `degraded` if
  storage is OK but no model backend is healthy, `healthy` otherwise. Includes
  `security` (auth mode, header note, warnings, errors) and embedder info.
- `/api/v1/models`: providers with live health, priority, active provider,
  profiles, default model/profile, reasoning mode, embedder kind, usage stats.
- Audit log: JSON lines with truncated values; chat/upload/reindex/delete/
  cleanup/memory/auth/rate-limit/timeout events; never prompts/answers/keys.

## Backup and restore (`database/backup.py`)

- `create_backup(settings, dest, with_documents=False, label="")`: destination
  must be new/empty; SQLite online backup snapshot converted to
  `journal_mode=DELETE` and sidecar files removed; copies vector dir, memory
  files (`user_memory.json`, `user_memory/`, `working_context.json`,
  `projects/`) and optionally `knowledge_domains`; writes `manifest.json`
  (`format=1`, timestamps, source paths, components, file list with SHA-256/size,
  counts).
- `verify_backup(dir)`: loads manifest, rejects unsafe paths, re-hashes every file,
  flags missing/unexpected files and verifies SQLite integrity using a read-only
  immutable URI so verification creates no sidecars.
- `restore_backup(dir, settings, components=...)`: verifies first; refuses while
  the API port is listening; creates a `pre-restore-<stamp>` safety backup;
  restores selected components (`metadata`, `vectors`, `memory`, `documents`)
  atomically, deletes stale `-wal`/`-shm` sidecars, rejects unknown components
  and refuses a missing `documents` component.

## Scripts architecture

- `install.ps1`: reports OS/Python/RAM/CPU/GPU/disk/ports (`-CheckOnly`,
  `-SkipDeps`), creates `.env` from `.env.example` only when missing.
- `pdownload.py`: resumable range downloads with part files, truncation of
  over-long parts, handling of servers ignoring ranges, final size and optional
  SHA-256 verification.
- `setup-model.ps1`: catalogs llama.cpp Windows CPU build and GGUF models
  (`0.5b` pinned SHA-256, `1.5b` optional, optional embedder); GGUF magic +
  minimum-size + hash verification; `-VerifyOnly`; configurable `MODELS_DIR`,
  `LLAMA_DIR`, `LLAMA_SERVER_EXE`.
- `start.ps1`: reads ports from `API_PORT` / `LLM_BASE_URL` / `EMBED_BASE_URL`,
  detects remote LLM/embed hosts, verifies any existing listener against the
  PID file and command line/root before reusing it, refuses unrelated listeners,
  launches llama-server and API, waits for `/api/v1/live` and `/health`.
- `stop.ps1`: stops only verified project PIDs from `.run/*.pid`, checking
  command line/root; never kills unrelated processes.
- `setup-knowledge.ps1`: uploads/reindexes through the API with optional auth
  headers/tenant, falls back to direct local ingestion; `-List`, `-Delete`,
  `-Cleanup`.
- `health-check.ps1`: maps health status to exit codes 0/2/3 and unreachable 1,
  prints security warnings and active components.

## Storage layout

```
databases/
  metadata.db              SQLite (WAL, schema v3)
  vector_database/         embedded Qdrant collections per tenant+domain
  projects/                project memory JSON (per tenant)
  user_memory/             user memory JSON (per tenant)
  working_context.json     working context JSON
knowledge_domains/
  <domain>/documents/                    default tenant raw files
  <domain>/tenants/<tenant>/documents/   other tenants raw files
logs/
  audit.jsonl              metadata-only audit trail
.run/                      PID files for start/stop scripts
infrastructure/            llama.cpp binaries + downloaded models (git-ignored)
backups/                   default local backup destination (git-ignored)
evaluation/results/        evaluation reports (git-ignored)
```

## Domain and tenant isolation guarantees

| Layer | Domain separation | Tenant separation |
|---|---|---|
| Raw files | per-domain folder | per-tenant subfolder |
| Documents/chunks | `documents.domain` / `chunks.domain` | `tenant_id` column, unique `(domain, tenant_id, sha256)` |
| FTS | `c.domain = ?` in every query | `c.tenant_id = ?` |
| Vectors | collection per domain | collection per tenant+domain |
| Retrieval | `Retriever.retrieve(..., domain)` requires one domain | `tenant` filter passed from authenticated identity |
| Conversations | n/a | `conversations.tenant_id`; ownership checked on read/delete |
| Memory | n/a | tenant-scoped paths and validation |

Tests proving this: `tests/retrieval/test_domain_isolation.py`,
`tests/unit/test_tenancy_ingestion.py`, `tests/unit/test_memory.py`,
`tests/security/test_api_security.py`.
