# Aethroxis Brain — Build Report (historical, initial build)

> **Historical document:** this is the report from the initial build (pre-upgrade
> commit `075c9d9`). Several statements in it were inaccurate or incomplete — see
> `docs/UPGRADE_AUDIT.md` for the audit. For the current architecture, verified
> results and remaining limitations use `docs/UPGRADE_FINAL_REPORT.md`,
> `README.md` and `docs/ARCHITECTURE.md`.

**Date:** 2026-12-21
**Project:** `C:\Users\MANISH\Aethroxis_Brain`
**Status:** working end-to-end on this Windows 11 machine with a real local model;
DeepSeek-V3.2 is wired as a remote target (cannot run on this hardware).

This report separates **what was actually run and verified** from **what is configured
but not executable on this machine**. No claim below is based on a mock.

---

## 1. What this system is

A private-data reasoning engine:

```
your documents → per-domain hybrid retrieval → real language model → answer with citations
```

- Three strictly isolated knowledge domains: `coding`, `code_editing`, `cybersecurity`.
- Hindi + English questions and documents.
- Honest behaviour: if no model backend answers → HTTP 503; if the dataset does not
  contain the answer → the answer says so; no invented citations (invalid `[S#]`
  markers are stripped deterministically before returning/storing an answer).
- Optional API key, rate limiting, upload validation, audit log, user-controlled
  conversation deletion.

## 2. Hardware reality (measured)

| Item | Value |
|---|---|
| CPU / RAM | Intel i5-4440 (4c/4t), 15.9 GB RAM, no CUDA GPU |
| C: free | ~2.4 GB (system drive) |
| D: | 142 GB free but **write access denied** to this account |
| Model storage | `E:\Aethroxis_Brain\models`, junctioned as `infrastructure\models` |
| Full report | `C:\Users\MANISH\hardware_report.md` |

DeepSeek-V3.2 (~685B params, ~700 GB BF16) cannot run here. Two supported remote paths:
hosted DeepSeek API and self-hosted vLLM/SGLang (`docs/REMOTE_GPU.md`). The official
DeepSeek-V3.2 message encoder is vendored and tested; the remote path itself was **not**
executed on this machine (no GPU / no API key).

## 3. Local inference actually used

- `llama.cpp` CPU server build **b13559** (`infrastructure/llama/llama-server.exe`).
- **Qwen2.5-0.5B-Instruct Q4_K_M** GGUF (~469 MB, Apache-2.0) from
  `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, downloaded with `scripts/pdownload.py`
  (SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`, matches the HF LFS oid).
- Served on `http://127.0.0.1:8080/v1` (OpenAI-compatible), started by `scripts/start.ps1`.
- This is a small real model, **not** DeepSeek-V3.2; every response reports the model
  that answered (`"model": "local-model"` — the alias llama-server is started with).

## 4. Verified by automated tests

Run with `python -m pytest -m "not integration"`:

| Area | File | What it proves |
|---|---|---|
| DeepSeek official encoding | `tests/model/test_deepseek_encoding.py` | official test vectors, round-trips, chat-mode markers |
| Provider/router logic | `tests/model/test_providers_mock.py` | failover, honest `ModelError`, official-encoding switch (fake providers) |
| API pipeline | `tests/model/test_api_pipeline.py` | upload → index → retrieve → prompt → answer → citations → history → stream → conversations (deterministic `FakeProvider`) |
| Response shaping | `tests/model/test_response_shaping.py` | citation-marker sanitizer, repetition-loop cutoff, uncertainty note, sources-first prompt |
| Domain isolation | `tests/retrieval/test_domain_isolation.py` | per-domain collections/FTS, no cross-domain hits, stopword-only and off-topic questions return nothing, Hindi retrieval, duplicate rules, section-aware chunking, citations |
| Security | `tests/security/test_security.py` | path traversal, invalid domain, size limit, payload validation, SQLi-shaped input, API key, rate limit, deletion, audit log, user-memory secret refusal |
| Official encoder itself | `models/inference/official_dsv32/test_encoding_dsv32.py` | upstream test vectors |

Mock-based tests are marked `mock_model` and prove wiring only. Real-model tests are
marked `integration` and are skipped unless `AETHROXIS_REAL_MODEL=1`.

**Result (this run):** 67 non-integration tests passed, 5 integration tests skipped by
default; the 5 real-model integration tests passed against the live local model — see §7.

## 5. Security measures in the code

- Secrets only from environment / `.env` (git-ignored); `.env.example` has placeholders only.
- Optional `API_SECRET_KEY` enforced on data routes via `X-API-Key` / Bearer.
- Per-IP rate limiting (HTTP 429).
- Upload: domain whitelist, extension whitelist, 20 MB limit, filename sanitisation,
  files written only inside `knowledge_domains/<domain>/documents/`.
- SQL: bound parameters everywhere; FTS terms tokenised and quoted.
- Audit log `logs/audit.jsonl` (no prompts/answers recorded).
- `UserMemory.set_preference` refuses secret-looking keys/values.
- Secret scan script: `scripts/secret_scan.py` (run before publishing; clean on this tree).

## 6. How to run it

```powershell
cd C:\Users\MANISH\Aethroxis_Brain
powershell -ExecutionPolicy Bypass -File scripts\install.ps1        # deps + folders + .env
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1    # llama.cpp + Qwen model
powershell -ExecutionPolicy Bypass -File scripts\start.ps1          # model server + API
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1   # verify
```

Open `http://127.0.0.1:8000/` for the chat UI. Load data with
`scripts\setup-knowledge.ps1 -Domain <domain> [-Path <folder>]`, or upload in the UI.

## 7. Real-model verification (actual runs, 2026-12-21)

**Environment:** llama.cpp b13559 serving Qwen2.5-0.5B-Instruct Q4_K_M on `127.0.0.1:8080`
(4 CPU threads, no GPU); FastAPI/uvicorn on `127.0.0.1:8000`; embedder
`hashing-384 (lexical fallback)`; knowledge domains seeded with the 3 sample documents
(section-aware chunks: coding 3, code_editing 4, cybersecurity 5).

### 7.1 Commands and exact results

| Command | Result |
|---|---|
| `python -m pytest -m "not integration"` | **67 passed** |
| `python -m pytest` (full, no env flags) | **67 passed, 5 skipped** (integration deselected by env gate) |
| `AETHROXIS_REAL_MODEL=1 AETHROXIS_API_URL=http://127.0.0.1:8000 python -m pytest tests/integration -v -m integration` | **5 passed in 3.90s** |
| `PYTHONUTF8=1 python test_encoding_dsv32.py` (in `models/inference/official_dsv32/`) | **passed** (official vectors) |
| `powershell -File scripts\health-check.ps1` | `RESULT: healthy`, backend `local-llama-cpp: healthy (local-model @ http://127.0.0.1:8080/v1)`, embedder `hashing-384 (lexical fallback)` |

The 5 real-model integration tests (`tests/integration/test_real_model.py`) talk to the
live API only — nothing mocked: health shows a healthy non-fake backend; `/api/v1/models`
lists it as active; a direct chat returns a real model answer; an uploaded fact
(`The Aethroxis relay codeword is ZEBRA-914.`) is retrieved with a verified citation;
streaming returns real tokens ending in `done`.

### 7.2 Manual real-API checks (HTTP 200, `model: "local-model"`)

| Case | Time | Domain | Retrieval / citations | What the real model answered |
|---|---|---|---|---|
| EN: "How do I prevent SQL injection?" (`domain=coding`) | 6.09 s | coding | 1 chunk / 1 citation (`sample_coding_guide.md` chunk 1) | Correct grounded answer: use parameterized queries with placeholders, plus the `cur.execute("SELECT * FROM users WHERE email = ?", (email,))` example from the document. |
| HI: "कोड समीक्षा के नियम क्या हैं?" (`domain=code_editing`) | 8.58 s | code_editing | 1 chunk / 1 citation (`sample_code_review.md` chunk 3, the Hindi section) | Correct Hindi answer: हर pull request में टेस्ट ज़रूरी; review के बाद ही merge; छोटे और स्पष्ट diff रखें. |
| EN: "What does the runbook say about XSS and MFA?" (`domain=cybersecurity`) | 4.71 s | cybersecurity | 3 chunks / 3 citations | Correct: XSS mitigated with contextual output encoding + strict CSP, never `innerHTML`; MFA on all admin accounts; rotate API keys every 90 days. |
| Out of scope: "What is the capital of France?" (`domain=coding`) | 0.95 s | coding | **no retrieval, 0 citations** | "The available dataset does not establish that the capital of France is Paris." + deterministic note: no matching documents in the coding domain, answer not grounded in the dataset. Reasoning: "Answered from the model's general knowledge… no dataset matches were used." |
| Auto-domain: "How do I stop cross-site scripting XSS?" (no domain) | 3.63 s | cybersecurity (auto) | 2 chunks / 2 citations | XSS mitigation correct (output encoding, CSP, never `innerHTML`); it also appended one CSRF mitigation line from the adjacent retrieved chunk (see limitations). |
| Streaming: "Explain parameterized queries in one sentence." (`domain=coding`) | 7.23 s | coding | SSE: 1 `meta`, 108 `token`, 1 `done`, 0 errors; 1 citation | Correct streamed explanation; `done` event reports `model: local-model` and the retrieval reasoning summary. |

### 7.3 Defects found by the first real run — fixed and re-verified

The first real-model run (before the fixes below) exposed four real defects. All were fixed
and the results in §7.1–7.2 are from the fixed code:

1. **`start.ps1` looped on `/api/v1/health`.** Health did an expensive model generation probe
   and the embedder probe waited ~2 s for a closed port, so `Wait-Http` (3 s timeout) kept
   retrying forever. Fixed by adding a lightweight `GET /api/v1/live` (used by `start.ps1`),
   switching provider health to the cheap `GET /v1/models`, and bounding the embedder probe.
2. **Out-of-scope questions were cited as "grounded".** The old hashing embedder scored the
   stopword-heavy question "What is the capital of France?" above the threshold while an
   on-topic SQL question scored below it, and FTS matched stopwords ("is", "the", "of").
   Fixed with a shared stopword/stemming tokenizer (`knowledge/text_utils.py`), stopword-free
   FTS queries, markdown section-aware chunking, and `min_vector_score = 0.15`; databases were
   recreated and re-indexed. The out-of-scope case now returns no retrieval and no citations.
3. **Prompt caused false "dataset does not establish" answers and invented citations.**
   The old system prompt (which also asked the model for a "Reasoning summary" line) made the
   model refuse an answer that was present in the sources and cite `[S1]`/`[S2]` when no
   source existed. Replaced with a sources-first prompt + language hint; the system now
   generates the reasoning summary itself and deterministically strips any `[S#]` marker that
   does not map to a retrieved citation.
4. **Hindi answer fell into a 900-token repetition loop (39 s).** Fixed with mild repetition
   penalties (`repeat_penalty=1.1`, `frequency_penalty=0.2`, `presence_penalty=0.2`),
   `max_tokens=512`, `temperature=0.2`, a focused Hindi section chunk, and a deterministic
   repetition-loop cutoff with an online guard for streaming. The same question now returns a
   clean 108-token Hindi answer in 8.58 s.

### 7.4 Not executed on this machine (honest)

- Hosted DeepSeek API and self-hosted DeepSeek-V3.2 (vLLM/SGLang): no API key / no GPU, so
  those paths are tested only with fake providers and the official encoding test vectors.
- Optional neural embedder (`multilingual-e5-small` GGUF): not downloaded; the system runs on
  the lexical hashing fallback. The retrieval threshold (0.15) was tuned for that embedder.

## 8. Known limitations (honest)

- Local model is Qwen2.5-0.5B-Instruct: fast enough on CPU, limited reasoning quality.
  It is not DeepSeek-V3.2 and is never presented as such. It can still (a) add a sentence
  drawn from an adjacent retrieved chunk that is not strictly asked for (seen in the XSS
  check: one extra CSRF line), and (b) phrase dataset disclaimers awkwardly.
- The remote DeepSeek-V3.2 / vLLM / SGLang path is implemented and the official encoder is
  tested, but it was not executed here (no GPU, no DeepSeek API key).
- The default offline embedder is lexical hashing (stopword-filtered content words + bigrams);
  it is keyword-oriented, not semantic. Semantic multilingual embeddings require the optional
  `multilingual-e5-small` embedder server, whose score distribution needs its own threshold
  calibration and a re-index.
- Qdrant runs in embedded local mode (single process), SQLite instead of PostgreSQL;
  the schema is portable but the production multi-user deployment is not part of this run.
- No multi-tenant authentication beyond the single API key.
- `scripts/start.ps1`/child processes do not survive a full machine/session restart; run
  `scripts\start.ps1` again after a reboot.

## 9. Repository

MIT licensed. `.env`, databases, model files and llama.cpp binaries are git-ignored.
CI workflow runs the non-integration test suite on Windows for Python 3.11–3.13.
Local git repository initialized with one commit on `main`; no remote is configured yet.
