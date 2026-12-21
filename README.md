# Aethroxis Brain

A private-data reasoning engine: **your documents → hybrid retrieval → a real language model → cited answers**, in Hindi and English, with three strictly isolated knowledge domains.

Runs on a normal Windows 11 laptop (CPU only). The runtime has **no mock model** — if no inference backend answers, the API returns an honest 503 instead of fabricated text.

---

## What actually runs here

| Component | Status | Notes |
|---|---|---|
| FastAPI backend (`apps/api/main.py`) | real | 9 required endpoints + extra conversation/liveness endpoints + UI |
| Local inference: `llama.cpp` CPU server + **Qwen2.5-0.5B-Instruct (Q4_K_M)** | real, local | downloaded by `scripts/setup-model.ps1`; works offline on CPU |
| Official DeepSeek-V3.2 encoding (`encoding_dsv32.py`) | real, vendored official file | byte-identical to official test vectors (`tests/model/test_deepseek_encoding.py`) |
| DeepSeek-V3.2 model itself | **remote only** | 685B params — needs a multi-GPU server (vLLM / SGLang) or the hosted DeepSeek API |
| RAG: Qdrant (embedded local) + SQLite FTS5 + RRF hybrid | real | per-domain collections `aethroxis_coding`, `aethroxis_code_editing`, `aethroxis_cybersecurity` |
| Embeddings | neural if embedder server is up, else lexical hashing fallback | `/api/v1/health` shows the active one — nothing is hidden |
| Memory: conversation / project / user | real | conversations stored in SQLite, deletable via API |
| Chat UI | real | `http://127.0.0.1:8000/` |
| Tests | real | unit + mock-wiring + real-model integration, clearly separated |

> **Honesty note:** Qwen2.5-0.5B is a small local stand-in model so the full pipeline can run on CPU. It is *not* DeepSeek-V3.2 and its answer quality is limited. DeepSeek-V3.2 is wired as the remote target (hosted API or self-hosted vLLM/SGLang) and is never silently substituted.

---

## Quick start (Windows)

```powershell
cd C:\Users\MANISH\Aethroxis_Brain

powershell -ExecutionPolicy Bypass -File scripts\install.ps1        # deps, folders, .env
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1    # llama.cpp + model (one-time download)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1          # llama-server + API
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1   # verify
```

Open <http://127.0.0.1:8000/>.

Everyday use:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
```

Load your own data:

```powershell
# upload a folder into one domain (uses the API if running, else direct Python)
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding -Path C:\my\python\docs
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain cybersecurity -Path C:\my\pentest\notes

# or drop files into knowledge_domains\<domain>\documents\ and reindex
powershell -ExecutionPolicy Bypass -File scripts\setup-knowledge.ps1 -Domain coding
```

---

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/chat` | grounded answer with citations + reasoning summary |
| POST | `/api/v1/chat/stream` | same, server-sent events (`meta`, `token`, `done`, `error`) |
| POST | `/api/v1/knowledge/upload` | multipart `domain` + `file` → parse, chunk, embed, store |
| POST | `/api/v1/knowledge/index` | `{"domain": "..."}` re-scan that domain's documents folder |
| GET | `/api/v1/knowledge/domains` | per-domain document / chunk / vector counts |
| GET | `/api/v1/models` | configured backends + live health |
| GET | `/api/v1/health` | honest system health (model, embedder, domains) |
| GET | `/api/v1/live` | instant liveness probe (no model calls; used by `start.ps1`) |
| GET | `/api/v1/conversations` | list conversations |
| GET | `/api/v1/conversations/{id}` | messages of one conversation |
| DELETE | `/api/v1/conversations/{id}` | delete a conversation and its messages |

Interactive docs: `/api/docs`.

```powershell
curl.exe -s http://127.0.0.1:8000/api/v1/chat -H "Content-Type: application/json" -d "{\"message\":\"How do I prevent SQL injection?\",\"domain\":\"coding\"}"
```

---

## Architecture

```
User / UI / API clients
        |
   FastAPI  apps/api/main.py
        |
   ConversationEngine  (brain/conversation_engine.py)
     |-- domain selector (explicit or keyword-based auto)
     |-- Retriever (knowledge/retrieval.py)
     |     |-- EmbeddingService (neural e5 | hashing fallback)
     |     |-- Qdrant local, one collection per domain
     |     |-- SQLite FTS5 keyword index, domain-filtered
     |     +-- Reciprocal Rank Fusion -> top-k chunks -> [S1..] context + citations
     |-- Prompt builder: sources first, grounding + "say when the dataset doesn't answer"
     |-- ModelRouter -> llama.cpp OpenAI-compatible server (or DeepSeek API / vLLM / SGLang)
     |-- Response guards: strip invalid [S#] markers, cut repetition loops, add ungrounded note
     +-- MetadataStore (conversations, messages, documents, chunks)
```

### Three isolated domains

```
knowledge_domains/
  coding/documents/           -> Qdrant collection aethroxis_coding        + chunks(domain='coding')
  code_editing/documents/     -> Qdrant collection aethroxis_code_editing  + chunks(domain='code_editing')
  cybersecurity/documents/    -> Qdrant collection aethroxis_cybersecurity + chunks(domain='cybersecurity')
```

* Every query is scoped to exactly one domain; there is no cross-domain search path.
* Raw files, vectors and metadata rows are stored separately per domain.
* Same content uploaded to two domains is stored twice, independently.

### Reasoning

No fake chain-of-thought is produced or leaked. The `reasoning` field of a chat
response is a factual summary of what the system did: which domain was queried,
how many chunks were retrieved, how many citations grounded the answer, and
which model produced it.

---

## Using DeepSeek-V3.2 (the official target model)

DeepSeek-V3.2 has ~685B parameters (~700 GB in BF16). It **cannot** run on a
16 GB / no-GPU laptop. Two supported paths:

### A. Hosted DeepSeek API (simplest, cheap)

```dotenv
DEEPSEEK_API_BASE=https://api.deepseek.com/v1
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_MODEL=deepseek-chat
```

The router tries the local llama.cpp server first; stop it (or unset
`LLM_BASE_URL`) to use DeepSeek only.

### B. Self-hosted on a remote GPU server (vLLM or SGLang)

On the GPU server (e.g. 8x H100/H200):

```bash
vllm serve deepseek-ai/DeepSeek-V3.2 --tensor-parallel-size 8 --trust-remote-code
```

(see `docs/REMOTE_GPU.md` for SGLang examples). Then on this PC:

```dotenv
DEEPSEEK_API_BASE=http://<gpu-host>:8000/v1
DEEPSEEK_API_KEY=local-token
DEEPSEEK_MODEL=deepseek-v3.2
DEEPSEEK_SELF_HOSTED=true
```

With `DEEPSEEK_SELF_HOSTED=true` the provider collapses messages using the
official vendored `encoding_dsv32.py` (`models/inference/official_dsv32/`).
The official test vectors pass against our wrapper (`tests/model/test_deepseek_encoding.py`).

---

## Tests

```powershell
cd C:\Users\MANISH\Aethroxis_Brain
$env:PYTHONUTF8 = "1"
python -m pytest                       # unit + mock-wiring tests; integration auto-skipped
python -m pytest -m mock_model         # only tests using FakeProvider (NOT real model)
python -m pytest -m unit               # pure unit tests (encoding, retrieval, security)
```

Real-model integration tests (require `scripts\start.ps1` running):

```powershell
$env:AETHROXIS_REAL_MODEL = "1"
$env:AETHROXIS_API_URL = "http://127.0.0.1:8000"
python -m pytest tests/integration -v -m integration
```

The distinction is deliberate:

* `tests/model/test_api_pipeline.py` and `tests/model/test_providers_mock.py`
  use a deterministic `FakeProvider` (`tests/conftest.py`). They verify wiring
  only and **never** prove model quality.
* `tests/model/test_response_shaping.py` and the retrieval/security suites are pure
  unit tests (citation-marker sanitiser, repetition-loop cutoff, stopword-free
  retrieval, domain isolation, upload/security checks).
* `tests/integration/test_real_model.py` talks to the live API + live model;
  nothing is mocked.

**Verified on this machine (2026-12-21):** 67 non-integration tests passed
(5 integration tests skipped by default); the 5 real-model integration tests
passed against the live Qwen2.5-0.5B server. Full numbers, real answers and
latency are in [`BUILD_REPORT.md`](BUILD_REPORT.md) §7.

---

## Security

* Secrets only via environment / `.env` (git-ignored). `.env.example` holds no secrets.
* Optional API key (`API_SECRET_KEY`) enforced on all `/api/v1/*` data routes via
  `X-API-Key` or `Authorization: Bearer ...`.
* Per-IP rate limiting (`RATE_LIMIT_PER_MINUTE`).
* Upload validation: domain whitelist, extension whitelist, size limit, filename
  sanitisation against path traversal, files always written inside the domain folder.
* All SQL uses bound parameters; FTS queries are tokenised.
* Conversation deletion is user-controlled and removes messages from storage.
* User memory refuses to store secret-looking values (see `memory/user_memory.py`).
* Audit log: JSON lines in `logs/audit.jsonl` (`chat`, `upload`, `reindex`,
  `conversation_deleted`, `auth_failed`, `rate_limited`); prompts and answers
  are not copied into it. Path overridable with `AUDIT_LOG`.

---

## Project layout

```
apps/api/main.py          FastAPI app, endpoints, auth, rate-limit, runtime container
apps/web/                 dependency-free chat UI (index.html, app.js, styles.css)
brain/                    conversation engine, router, prompt/response builders, core config,
                          official DeepSeek-V3.2 encoding wrapper, reasoning engine
models/inference/         provider interface, OpenAI-compatible + DeepSeek providers,
                          official_dsv32/ (vendored official encoding + test vectors)
knowledge/                parser, chunking, embeddings, Qdrant store, FTS metadata store,
                          hybrid retriever, ingestion pipeline (knowledge/ingestion/)
memory/                   conversation, project, user memory
knowledge_domains/        three isolated document stores (sample docs included)
scripts/                  install / setup-model / start / stop / health-check / setup-knowledge
                          + Python helpers (pdownload.py, ingest_local.py)
tests/                    unit, retrieval, security, mock_model wiring, integration (real model)
databases/                runtime data (SQLite metadata + Qdrant local files) — git-ignored
infrastructure/           llama.cpp binaries + GGUF models (downloaded, git-ignored)
docs/                     remote GPU guide, architecture notes
```

---

## Known limitations (honest list)

* The local default model is **Qwen2.5-0.5B-Instruct** (a small real model), not
  DeepSeek-V3.2. On a 4-core CPU without GPU it is fast enough for short answers but
  has limited reasoning quality: it may add a sentence from an adjacent retrieved
  chunk that was not asked for, or phrase "dataset does not establish" disclaimers
  awkwardly. It is meant to prove the pipeline end-to-end.
* The offline fallback embedder is lexical (stopword-filtered, lightly stemmed
  hashed word/bigram features), not semantic. Install the optional multilingual-e5
  embedder (`scripts\setup-model.ps1 -WithEmbedder`) for semantic multilingual
  search; its cosine-score distribution differs, so re-index and re-tune the
  vector threshold (`min_vector_score`, default 0.15) when switching.
* Qdrant runs in embedded local mode (single process). For multi-user
  production, deploy Qdrant server + PostgreSQL (same schema).
* Single-machine setup; full multi-tenant auth is out of scope for this local build.

## License

MIT (see `LICENSE`).
