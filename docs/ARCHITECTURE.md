# Architecture

## Request flow

```
Browser UI (apps/web)  /  curl / any OpenAI-style client
        │
        ▼
FastAPI  apps/api/main.py
  ├─ guard(): optional API key (X-API-Key or Bearer), per-IP rate limit, audit log
  ├─ ChatRequest validation (pydantic: length, domain whitelist)
  └─ ConversationEngine.answer() / answer_stream()
        │
        ├─ 1. Domain selection
        │      explicit `domain` from request, otherwise keyword heuristics
        │      (coding / code_editing / cybersecurity)
        │
        ├─ 2. Retrieval  (knowledge/retrieval.py)
        │      documents are chunked per markdown section (code fences stay whole)
        │      a. embed(query)  → Qdrant collection `aethroxis_<domain>` (top 24)
        │      b. FTS5 MATCH over stopword-free query terms, WHERE domain = ? (top 24)
        │      c. Reciprocal Rank Fusion on vector_id, merge metadata
        │      d. drop weak vector hits (< min_vector_score, default 0.15); keep top_k (6)
        │      e. build `[S1] (source)` context block + Citation list
        │      (if nothing passes: no context, no citations, ungrounded note added)
        │
        ├─ 3. Prompt assembly (brain/response_generator.py)
        │      system rules: answer from provided sources, cite [S#],
        │      say clearly when the dataset does not contain the answer,
        │      no invented citations; sources are placed before the question
        │      with a Hindi/English answer hint; conversation history is included.
        │      The reasoning summary is produced by the system, never asked from the
        │      model (no raw chain-of-thought)
        │
        ├─ 4. Generation (brain/model_router.py → providers)
        │      local llama.cpp (OpenAI-compatible) → DeepSeek API / vLLM / SGLang
        │      failure of all backends raises ModelError → HTTP 503 (no fake text)
        │
        ├─ 4b. Response guards (deterministic, model-independent)
        │      strip [S#] markers that do not map to a real retrieved citation,
        │      cut degenerate repetition loops (also guarded during streaming),
        │      append an explicit "not grounded in your dataset" note when a
        │      domain was queried but no document matched
        │
        └─ 5. Persist exchange in SQLite (conversations, messages)
```

## Storage layout

```
databases/
  metadata.db                       SQLite (WAL): conversations, messages, documents, chunks,
                                    chunks_fts (FTS5), projects
  vector_database/                  embedded Qdrant storage
    collection: aethroxis_coding
    collection: aethroxis_code_editing
    collection: aethroxis_cybersecurity

knowledge_domains/
  coding/documents/                 raw files for domain "coding"
  code_editing/documents/           raw files for domain "code_editing"
  cybersecurity/documents/          raw files for domain "cybersecurity"

logs/audit.jsonl                    JSON-lines audit trail
```

### Domain isolation guarantees

| Layer | Separation |
|---|---|
| Raw files | one folder per domain; `safe_filename()` strips directories, result is always inside `knowledge_domains/<domain>/documents/` |
| Chunk metadata | `chunks.domain` column, `documents.domain` column; every FTS query has `WHERE domain = ?` |
| Vectors | one Qdrant collection per domain: `aethroxis_coding`, `aethroxis_code_editing`, `aethroxis_cybersecurity` |
| Retrieval | `Retriever.retrieve(query, domain)` takes a required domain and only touches that domain's collection + rows |
| Chat | the engine retrieves from exactly one domain per request |
| Duplicate detection | SHA-256 per domain — same file in two domains is stored twice, independently |
| Ingestion | domain validated against `VALID_DOMAINS`; invalid → `ValueError` / HTTP 400 |

Tests proving this: `tests/retrieval/test_domain_isolation.py`.

## Embeddings

`EmbeddingService` tries the **neural** embedder first (`NeuralEmbedder` → OpenAI-compatible
`POST /v1/embeddings` on `EMBED_BASE_URL`, model `multilingual-e5-small`, 384 dims, query/passage
prefixes `query: ` / `passage: ` as the model card requires). If the embedding server is not
reachable at startup, it selects the **hashing** fallback (`HashingEmbedder`: deterministic
384-dim signed feature hashing of stopword-filtered, lightly stemmed content words and bigrams
from `knowledge/text_utils.py`; Devanagari-safe). The active embedder is reported in
`/api/v1/health` (`embedder.active`); the health probe uses a 0.75 s timeout so a closed
embedder port cannot slow the endpoint down.

Note: the vector threshold (`min_vector_score = 0.15`) is calibrated for the hashing embedder.
If the embedder changes (hashing ↔ neural) the vectors have different meaning and score
distribution; re-index the domains (`scripts/setup-knowledge.ps1 -Domain <domain>`) and
re-calibrate the threshold after switching.

## Liveness vs health

- `GET /api/v1/live` returns `{"status": "ok"}` immediately; it touches no model or storage.
  `scripts/start.ps1` polls this endpoint to know the API process is up.
- `GET /api/v1/health` reports honest dependency state: each model backend is probed with the
  cheap `GET /v1/models` call (no generation slot is consumed), the embedder probe is
  time-bounded, and per-domain document/chunk/vector counts are returned. Status is
  `healthy` only if at least one model backend answers, otherwise `degraded`.

## Model providers

| Provider | Class | When configured |
|---|---|---|
| Local llama.cpp / vLLM / SGLang (OpenAI-compatible) | `OpenAICompatibleProvider` | `LLM_BASE_URL` (+ `LLM_MODEL`, `LLM_API_KEY`) |
| DeepSeek hosted API or self-hosted OpenAI-compatible | `DeepSeekProvider` | `DEEPSEEK_API_BASE` (+ `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, `DEEPSEEK_SELF_HOSTED`) |

`ModelRouter.from_settings(settings)` builds the provider list in order; `complete()` iterates
providers, skips unhealthy ones, and fails over on provider errors. If none is configured or all
fail, `ModelError` is raised — the API maps it to HTTP 503 (stream: `{"type":"error"}` event).

`DeepSeekProvider` with `DEEPSEEK_SELF_HOSTED=true` collapses the messages list through the
official vendored `encoding_dsv32.encode_messages` (thinking_mode="chat") and sends the single
encoded prompt string, preserving the official format. With `false` it sends normal chat messages
to the hosted API.

## Official DeepSeek-V3.2 encoding

- `models/inference/official_dsv32/encoding_dsv32.py` — copied unmodified from
  `deepseek-ai/DeepSeek-V3.2` (HF repo path `encoding/encoding_dsv32.py`), together with the
  official test vectors.
- `brain/core/model_loader.py` — thin wrapper: `encode_deepseek_v32(messages, thinking_mode="chat")`,
  `decode_deepseek_v32(...)`.
- `tests/model/test_deepseek_encoding.py` — runs the official vectors and round-trip checks.

## Memory

| Kind | Module | Storage |
|---|---|---|
| Conversation | `memory/conversation_memory.py` (+ `MetadataStore`) | SQLite `conversations`, `messages`; deletable via `DELETE /api/v1/conversations/{id}` |
| Project | `memory/project_memory.py` | JSON file per project |
| User | `memory/user_memory.py` | JSON in `%APPDATA%`; `set_preference` refuses secret-looking keys/values |

## Security

- Secrets only from environment / `.env` (never committed).
- Optional API key on `/api/v1/*` data routes (chat, knowledge, conversations);
  `/api/v1/health` and `/api/v1/models` stay open for monitoring.
- Per-IP sliding-window rate limit (`RATE_LIMIT_PER_MINUTE`, HTTP 429).
- Upload: domain whitelist, extension whitelist, size limit (HTTP 413), filename sanitisation.
- SQL: parameterised queries only; FTS query terms are tokenised and quoted.
- Audit log: `logs/audit.jsonl`.
