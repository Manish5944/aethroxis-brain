# Aethroxis Brain

A private-data reasoning engine: **your documents → hybrid retrieval with reranking → model-driven reasoning orchestration → a real language model → cited answers**, in Hindi and English, with strictly isolated knowledge domains and tenant-scoped data.

Runs on a normal Windows laptop (CPU only). The runtime has **no mock model** — if no inference backend answers, the API returns an honest 503 / stream `error` event instead of fabricated text.

> **Honesty note:** the local default model is **Qwen2.5-0.5B-Instruct (Q4_K_M)** — a real but small CPU development model. It is *not* DeepSeek-V3.2 and its reasoning quality is limited. DeepSeek-V3.2 is wired as a **remote** target (hosted DeepSeek API or self-hosted vLLM/SGLang) with official encoding support, and is never silently substituted or mislabelled. Every response reports the actual `provider` and `model` that answered.

---

## What is implemented

| Area | Status | Notes |
|---|---|---|
| FastAPI backend (`apps/api/main.py`) | real | Chat + streaming, knowledge, documents, conversations, memory, models, health, live, UI; stable existing endpoints preserved |
| Local inference | real, local CPU | llama.cpp + Qwen2.5-0.5B-Instruct Q4_K_M, clearly labelled; optional 1.5B |
| Remote inference | real, remote only | Hosted DeepSeek, self-hosted DeepSeek (official `encoding_dsv32.py` over raw `/completions`), generic `REMOTE_LLM_BASE_URL` |
| Provider routing | real | Configurable priority, explicit provider selection, safe failover (never retries after a request was accepted), retries/timeouts, usage + latency metrics |
| Model profiles | real | `general`, `reasoning`, `coding`, `code_editing`, `cybersecurity`, `local-lite`; per-request override or `DEFAULT_PROFILE` |
| Reasoning orchestration | real, model-driven | Validated JSON planning (with honest fallback), bounded subtasks, per-step retrieval, synthesis, answer validation, contradiction/missing-info checks, grounded summary — no hidden chain-of-thought |
| RAG | real | PDF/Markdown/text/code parsing, code-aware chunking, Qdrant embedded + SQLite FTS5 hybrid RRF, lexical reranker, citation validation, retrieval error vs. no-results distinction |
| Ingestion/storage | real | Atomic upload with rollback, versions, SHA-256 dedup, embedder-signature change detection + rebuild, orphan cleanup, safe delete, schema migrations (v3) |
| Embeddings | neural optional, lexical fallback | `multilingual-e5-small` when reachable; deterministic 384-dim lexical hashing fallback otherwise; dimension validation + re-probe |
| Memory | real, integrated | Conversation (with deterministic summaries), project (config + decisions), user (approved, secret-refusing, viewable/updatable/deletable), working context |
| Security | real | Per-tenant API keys, single key, explicit disabled-local mode, non-local startup refusal without auth, configurable CORS, body limits, timeouts, rate-limit pruning, sanitized errors, audit log |
| Tenancy | real | Conversations, documents, chunks, FTS, vectors, user/project memory, working context scoped by tenant identity |
| Backup/restore | real | SQLite online snapshot, SHA-256 manifest, verification, safety backup, port-listening refusal, selective restore |
| Scripts | real | Environment report, configurable directories, SHA-pinned resume downloads, verified PID/port ownership, never kills unrelated processes |
| Tests & evaluation | real | Unit, retrieval, security, failure, mock-wiring and live integration suites + reproducible evaluation framework with 36 cases |
| Chat UI | real | `http://127.0.0.1:8000/` (dependency-free HTML/JS) |

---

## Quick start (Windows)

```powershell
cd <repository folder>

powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -CheckOnly   # environment + port report
powershell -ExecutionPolicy Bypass -File scripts\install.ps1              # deps, folders, .env (never overwritten)
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1          # llama.cpp + 0.5B model (resumable, checksum-pinned)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1                # llama-server + API
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1         # honest status (exit codes 0/2/3/1)
```

Open <http://127.0.0.1:8000/>. API docs: <http://127.0.0.1:8000/api/docs>.

Everyday use:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
```

Load your own data:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -Path C:\my\python\docs
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain code_editing -Path C:\my\reviews
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain cybersecurity -Path C:\my\runbooks
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -List
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -Delete note.md
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Cleanup
```

Custom directories (no username/drive assumptions): set `MODELS_DIR`, `LLAMA_DIR`, `DATA_DIR`, `DOCUMENTS_ROOT`, `VECTOR_DIR`, `METADATA_DB`, `PYTHON_EXE`, `API_HOST`, `API_PORT` before running the scripts. Full options are in [`docs/INSTALL.md`](docs/INSTALL.md).

---

## Using the API

```powershell
curl.exe -s http://127.0.0.1:8000/api/v1/chat -H "Content-Type: application/json" -d "{\"message\":\"How do I prevent SQL injection?\",\"domain\":\"cybersecurity\",\"profile\":\"cybersecurity\"}"
```

Chat request fields: `message` (required), `domain` (`coding` | `code_editing` | `cybersecurity`), `conversation_id`, `profile`, `provider`, `project_id`. `profile` and `provider` are validated (unknown → 400/422); explicit provider selection is strict.

Chat response (non-streaming) includes: `answer`, `conversation_id`, `domain`, `citations`, `retrieval_performed`, `reasoning` (a factual summary of what the system did: retrieval, planner source, validation notices, provider/model — never hidden chain-of-thought), `model`, `provider`, `usage`, `language`, `profile`, `plan`, `steps`, `retrieval`, `validation`, `warnings`, `degraded`. Streaming (`/api/v1/chat/stream`) emits SSE events `meta`, `token`, `done`, `error`.

### Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/api/v1/live` | public | Instant liveness probe (no model/storage calls) |
| GET | `/api/v1/health` | public | Honest health: model backends, embedder, metadata, vector store, domains, security state |
| GET | `/api/v1/models` | required | Configured providers + live health, priority, profiles, usage, active provider |
| POST | `/api/v1/chat` | required | Grounded answer with citations, reasoning summary, real provider/model |
| POST | `/api/v1/chat/stream` | required | Same via server-sent events |
| POST | `/api/v1/knowledge/upload` | required | Multipart `domain` + `file`; atomic parse/chunk/embed/store |
| POST | `/api/v1/knowledge/index` | required | `{"domain": "..."}` re-scan and reconcile that domain |
| GET | `/api/v1/knowledge/domains` | required | Per-domain document/chunk/vector counts (tenant-scoped) |
| GET | `/api/v1/knowledge/documents` | required | List indexed documents (optional `?domain=`) |
| DELETE | `/api/v1/knowledge/documents/{domain}/{source}` | required | Safely delete a document, its file, chunks, FTS rows and vectors |
| POST | `/api/v1/knowledge/cleanup` | required | Remove orphan chunks/vectors (`{"domain": ...}` optional) |
| GET | `/api/v1/conversations` | required | List the tenant's conversations |
| GET | `/api/v1/conversations/{id}` | required | Messages of one conversation |
| DELETE | `/api/v1/conversations/{id}` | required | Delete a conversation and its messages |
| GET | `/api/v1/memory/user` | required | View user preferences |
| PUT | `/api/v1/memory/user` | required | Upsert `{"key", "value"}` (secret-looking values refused → 400) |
| DELETE | `/api/v1/memory/user` | required | Delete all user preferences |
| DELETE | `/api/v1/memory/user/{key}` | required | Delete one preference (404 if absent) |
| GET | `/api/v1/memory/projects/{project_id}` | required | Project config + decisions |
| PUT | `/api/v1/memory/projects/{project_id}/config` | required | Upsert project config entry `{"key", "value"}` |
| POST | `/api/v1/memory/projects/{project_id}/decisions` | required | Append an architecture decision |
| DELETE | `/api/v1/memory/projects/{project_id}` | required | Delete project memory |
| GET | `/api/v1/memory/working?conversation_id=...` | required | Working/task context for a conversation |
| DELETE | `/api/v1/memory/working?conversation_id=...` | required | Delete working context |

Authentication: send `X-API-Key: <key>` or `Authorization: Bearer <key>` when enabled. See [Security](#security).

`/api/v1/health` returns `status`: `healthy` only when metadata, vector store, embedder and at least one model backend are OK; `degraded` when storage is OK but no model backend answers; `unhealthy` when a critical component fails. It also reports `security.auth_mode`, `security.warnings`, `security.errors`, and the active embedder (`hashing` or `neural`).

---

## Architecture (overview)

```
Browser UI / API clients
        │
   FastAPI apps/api/main.py
        │  request-size limit → dynamic CORS → auth/tenant identity → rate limit → audit
        ▼
   ConversationEngine (brain/conversation_engine.py)
     ├─ domain routing hint (explicit or keyword heuristic)
     ├─ MemoryManager (conversation summary/history, user preferences, project config/decisions, working context)
     ├─ ReasoningOrchestrator (brain/orchestration/)
     │    ├─ ModelPlanner: constrained JSON plan (validated/clamped; deterministic fallback marked source="fallback")
     │    ├─ per-subtask retrieval (domain + tenant scoped) and model steps with bounded retries
     │    └─ synthesis + validate_answer + contradiction/missing-info checks
     ├─ Retriever (knowledge/retrieval.py)
     │    ├─ EmbeddingService: neural multilingual-e5 | lexical hashing fallback, dimension-checked
     │    ├─ Qdrant embedded: one collection per tenant+domain
     │    ├─ SQLite FTS5: keyword search filtered by domain AND tenant
     │    ├─ RRF fusion → score threshold → lexical reranker → top-k chunks → [S#] citations
     │    └─ statuses distinguish success / no results / degraded / error
     ├─ ModelRouter (brain/model_router.py)
     │    ├─ local-llama-cpp (OpenAI-compatible)  ── priority order ──┐
     │    ├─ remote-openai-compatible                                │ controlled failover
     │    ├─ deepseek-selfhosted (official encoding → /completions)  │ (pre-acceptance only)
     │    └─ deepseek (hosted chat API)                              ┘
     └─ response validation + persistence (SQLite)
```

- **Strict domain separation:** each query retrieves from exactly one domain. Raw files, metadata rows, FTS entries and vector collections are separated per domain; the same content uploaded to two domains is stored twice. Tests prove isolation.
- **Tenant separation:** each tenant has separate Qdrant collections (`aethroxis_<domain>` for `default`, `aethroxis_<tenant>__<domain>` for others), tenant-filtered SQL/FTS rows and separate memory files.
- **Profiles:** `general` (default), `reasoning` (always plans), `coding`, `code_editing`, `cybersecurity` (suggest matching domain), `local-lite` (short answers for slow CPUs). Profiles change sampling/prompt hints only; the response still names the actual model.
- **Reasoning modes:** `REASONING_MODE=auto` plans for complex/multi-part questions or the `reasoning` profile; `off` forces single-step; `always` always requests a plan. Planner output is parsed as JSON, validated, and clamped to `MAX_SUBTASKS`; a planner failure is reported in the summary (`Planner fallback: ...`) and falls back to a single-step plan.
- **Retrieval quality:** hybrid RRF with keyword-fusion version metadata, `MIN_VECTOR_SCORE` threshold, configurable lexical reranker (`RERANKER=lexical|none`, `RERANK_ALPHA`). Pre-built reranking interface (`knowledge/reranking/`).
- **Ingestion:** parse and validate before side effects; parse/chunk/embed first; vectors upserted then metadata persisted; any failure rolls back vectors and the uploaded file; versions bump on replacement; dedup by `(domain, tenant_id, sha256)`. Embedder signature per tenant/domain detects model/dimension switches: reindex resets the collection and rebuilds; documents whose source files disappeared are pruned; orphan cleanup available via API/script.
- **Storage:** SQLite `metadata.db` (schema version 3, WAL, migrations, indexes, foreign keys) holds documents, chunks, FTS5, versions, conversations (with summaries), messages; Qdrant local holds vectors. Backup/restore is verified via SHA-256 manifests.

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). DeepSeek/remote setup: [`docs/REMOTE_GPU.md`](docs/REMOTE_GPU.md). Feasibility report only: [`docs/TRAINING_FEASIBILITY.md`](docs/TRAINING_FEASIBILITY.md).

---

## DeepSeek-V3.2 (remote only)

DeepSeek-V3.2 (~685B parameters) cannot run on this laptop. Two **separate** configurations are supported and never mixed silently:

**A. Hosted DeepSeek API**

```dotenv
DEEPSEEK_API_BASE=https://api.deepseek.com/v1
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_SELF_HOSTED=false
```

**B. Self-hosted vLLM/SGLang on a GPU server**

```dotenv
DEEPSEEK_API_BASE=http://<gpu-host>:8000/v1
DEEPSEEK_API_KEY=local-token        # optional for self-hosted; defaults to a placeholder token
DEEPSEEK_MODEL=deepseek-v3.2
DEEPSEEK_SELF_HOSTED=true
```

With `DEEPSEEK_SELF_HOSTED=true`, messages are collapsed with the unmodified official `encoding_dsv32.py` and sent as a raw prompt to `/completions` (not `/chat/completions`, avoiding double chat templating). The official encoding wrappers preserve the upstream source and test vectors.

A generic `REMOTE_LLM_BASE_URL` / `REMOTE_LLM_MODEL` / `REMOTE_LLM_API_KEY` provider is also available for other OpenAI-compatible servers. `PROVIDER_PRIORITY` controls order; starting the API with `-NoModel` avoids running a local llama-server.

> **Verified-live boundary:** hosted and self-hosted DeepSeek paths are implemented and covered by fake-transport unit tests plus the official encoder vectors on this project's CPU-only machine. They were **not** exercised against a live DeepSeek endpoint or GPU server here (no GPU, no API key). Treat live DeepSeek behaviour as unverified until run against your endpoint.

---

## Memory

| Layer | Where | API |
|---|---|---|
| Conversation | SQLite `conversations` + `messages`; deterministic extractive summary of earlier turns after `SUMMARIZE_AFTER_MESSAGES` | `/api/v1/conversations` list/get/delete |
| User | Per-tenant JSON under `DATA_DIR/user_memory/<tenant>.json` (override with `USER_MEMORY_PATH`); secret-looking keys/values refused; injected into prompt context | `/api/v1/memory/user` GET/PUT/DELETE |
| Project | Per-tenant/project JSON under `PROJECTS_DIR` (default `DATA_DIR/projects`): config + decisions | `/api/v1/memory/projects/{project_id}` |
| Working context | Per-conversation task state (last domain, profile, provider/model, retrieval status) under `DATA_DIR/working_context.json` (override with `WORKING_CONTEXT_PATH`) | `/api/v1/memory/working` |

All stores validate tenant IDs, write atomically, and are scoped by authenticated tenant identity.

---

## Security

Full details and deployment checklist: [`SECURITY.md`](SECURITY.md).

- **Auth modes** (reported in `/health` → `security.auth_mode`):
  1. `TENANT_API_KEYS="tenant1=<key1>,tenant2=<key2>"` — per-tenant keys, authenticated tenant isolation, `X-Tenant-Id` ignored.
  2. `API_SECRET_KEY=<key>` — single key (constant-time check); optional `X-Tenant-Id` when `ALLOW_TENANT_HEADER=true` (warning shown).
  3. Neither — auth disabled, allowed on loopback only; warning in `/health` and logs.
- **Non-local refusal:** binding to non-loopback (`API_HOST=0.0.0.0`, LAN IP, `::`) with `REQUIRE_AUTH_NON_LOCAL=true` and no auth makes the server refuse to start (`security.errors` explains why).
- **CORS** defaults to localhost-only for the configured port; `*` is allowed only if explicitly configured and warns.
- **Limits:** JSON body `MAX_REQUEST_BYTES` (default 2 MiB), uploads `MAX_UPLOAD_MB` (default 20 MiB), per-request `REQUEST_TIMEOUT_SECONDS` (default 240 s), per-IP sliding-window `RATE_LIMIT_PER_MINUTE` with stale-bucket pruning.
- **Sanitized errors:** unexpected errors return generic 500/503/504 messages; stream failures emit sanitized `error` events; storage failures never echo server paths.
- **Secrets:** `.env` is git-ignored and never overwritten by scripts; `.env.example` has placeholders; `scripts/secret_scan.py` scans for accidental secrets; user memory refuses credential-like entries.
- **Audit log:** `logs/audit.jsonl` records metadata events (`chat`, `upload`, `reindex`, `document_deleted`, `cleanup`, `conversation_deleted`, `auth_failed`, `rate_limited`, `chat_error`, `chat_unavailable`, `chat_timeout`, memory events) with 200-char value truncation; prompts and answers are not copied.

---

## Backup and restore

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
python scripts\backup.py --dest E:\Aethroxis_Backups\run-2026-12-21 --with-documents
python scripts\restore.py E:\Aethroxis_Backups\run-2026-12-21 --with-documents
```

- Backup snapshots SQLite with the online backup API (WAL-free output), optionally copies `vector_database`, memory JSON and `knowledge_domains`, writes `manifest.json` with sizes/SHA-256/counts and verifies it.
- Restore re-verifies checksums + SQLite integrity, refuses while the API port is listening, creates a `pre-restore-<stamp>` safety backup first, and supports selective components (`--components metadata,vectors,memory`, `--with-documents`, `--yes`).
- Restored data is always re-checkable with `scripts\health-check.ps1` and `/api/v1/knowledge/domains`.

---

## Tests and evaluation

```powershell
$env:PYTHONUTF8 = "1"
python -m pytest -m "not integration" -q      # unit + retrieval + security + failure + evaluation + mock wiring
python -m pytest -m unit -q                   # pure unit tests
python -m pytest tests/security -q
python -m pytest tests/failure -q
python -m pytest tests/integration -v -m integration   # requires live API+model; set AETHROXIS_REAL_MODEL=1
```

See [`docs/TESTING.md`](docs/TESTING.md) for the suite layout, markers and isolation rules. `FakeProvider`/`ScriptedProvider` tests prove wiring only; real-model checks live in `tests/integration/` and are skipped unless `AETHROXIS_REAL_MODEL=1`.

Evaluation framework (reproducible datasets + scoring):

```powershell
python -m evaluation.runner --api http://127.0.0.1:8000                  # live run (requires healthy backend)
python -m evaluation.runner --predictions path\to\predictions.jsonl       # offline scoring
python -m evaluation.runner --api http://127.0.0.1:8000 --categories retrieval,citations,hallucination
```

36 cases across 11 categories (EN/HI QA, coding, code editing, cybersecurity, retrieval, citations, multi-step, hallucination, memory recall, latency). Reports record actual provider/model/config/date; datasets are synthetic; scoring is deterministic keyword/citation checking, documented as such. See [`docs/EVALUATION.md`](docs/EVALUATION.md) and [`docs/DATASETS.md`](docs/DATASETS.md).

**Latest verified results** (commands, counts, live evaluation, real-model integration) are in [`docs/UPGRADE_FINAL_REPORT.md`](docs/UPGRADE_FINAL_REPORT.md). The pre-upgrade baseline audit is in [`docs/UPGRADE_AUDIT.md`](docs/UPGRADE_AUDIT.md); `BUILD_REPORT.md` is kept as the historical initial build report.

---

## Scripts

| Script | Purpose |
|---|---|
| `scripts\install.ps1` | Environment report (Python/RAM/CPU/GPU/disk/ports), optional dependency install, creates `.env` only if missing. `-CheckOnly`, `-SkipDeps` |
| `scripts\setup-model.ps1` | Downloads llama.cpp + GGUF via resumable `pdownload.py` with SHA-256 pin and GGUF validation. `-Model 0.5b\|1.5b`, `-WithEmbedder`, `-VerifyOnly` |
| `scripts\start.ps1` | Starts llama-server (unless remote/disabled) + API; verifies port ownership; honors `API_HOST`/`API_PORT`/`MODELS_DIR`/`LLAMA_DIR`/`LLM_*`/`EMBED_*`. `-NoModel`, `-NoEmbedder`, `-ModelFile` |
| `scripts\stop.ps1` | Stops only PID-verified project processes; never kills unrelated processes |
| `scripts\health-check.ps1` | Exit 0 healthy, 2 degraded, 3 unhealthy, 1 unreachable; prints components, embedder, domains, security warnings |
| `scripts\setup-knowledge.ps1` | Bulk upload/reindex via API (or direct fallback), `-List`, `-Delete`, `-Cleanup`, auth headers `-ApiKey`/`-TenantId` |
| `scripts\backup.py` / `scripts\restore.py` | Verified backup/restore using `database/backup.py` |
| `scripts\secret_scan.py` | Scans tracked/non-ignored files (or `--staged`) for secrets |
| `scripts\pdownload.py`, `scripts\ingest_local.py` | Resumable downloader and direct local ingestion helper |

---

## Project layout

```
apps/api/                  FastAPI app, endpoints, auth, rate-limit, middleware, runtime container
apps/web/                  dependency-free chat UI
brain/conversation_engine.py  pipeline orchestration, streaming, memory wiring
brain/orchestration/       planner, orchestrator, schemas, validator, usage metrics
brain/model_router.py      priority, explicit selection, safe failover, usage tracking
brain/reasoning/           ReasoningEngine facade over the orchestrator
brain/core/                settings, exceptions, DeepSeek encoding wrapper, model loader
models/inference/          provider interface, OpenAI-compatible + DeepSeek providers, official_dsv32/
models/registry/           model profiles
knowledge/                 parser, chunking, embeddings, Qdrant store, metadata store, retriever
knowledge/ingestion/       atomic ingestion/reindex/delete/cleanup pipeline
knowledge/reranking/       lexical reranker interface/implementation
memory/                    integrated memory manager + legacy-compatible stores
database/                  backup/verify/restore package
evaluation/                schema, scoring, runner, datasets, results (git-ignored)
scripts/                   Windows operational scripts + Python helpers
tests/                     unit, model, retrieval, security, failure, evaluation, integration
docs/                      architecture, install, testing, evaluation, datasets, training feasibility, third-party, audit, final report
knowledge_domains/         isolated document stores (sample docs in repo; user docs are not committed)
databases/, logs/, .run/   runtime state (git-ignored)
infrastructure/            downloaded llama.cpp + models (git-ignored)
```

---

## Known limitations (honest list)

- **Local model quality:** Qwen2.5-0.5B-Instruct is a small CPU development model. It may ignore instructions, produce awkward phrasing, or fail planner JSON (the system then reports a planner fallback). Use a larger remote model or `-Model 1.5b` for better quality.
- **DeepSeek not live-verified here:** hosted and self-hosted DeepSeek configurations and the official encoding path are unit-tested with fake transports and official vectors, but were not run against a live endpoint or GPU (none available on the audit machine).
- **Embedder:** the optional neural embedder was not downloaded on the audit machine; live runs used the lexical hashing fallback (dimension 384). Neural mode is unit-tested with fake transports. After switching embedders, reindex and re-tune `MIN_VECTOR_SCORE`.
- **Datastores:** Qdrant runs embedded (single process, folder lock); SQLite (not PostgreSQL) backs metadata. Do not run multiple API workers against the same embedded Qdrant folder.
- **Rate limiting** is in-process per IP; put a reverse proxy/limiter in front for multi-worker or public deployments. The app serves plain HTTP; terminate TLS at a proxy.
- **Single API key + `X-Tenant-Id`** provides logical separation only, not authenticated isolation; use `TENANT_API_KEYS` for real multi-tenant security.
- **Evaluation scoring** is deterministic keyword/citation checking (not an LLM judge); see `docs/EVALUATION.md` for limits.
- **Training:** no training pipeline is included; `docs/TRAINING_FEASIBILITY.md` is an analysis only.

## License

MIT (see `LICENSE`). Third-party components and models are summarized in [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md).
