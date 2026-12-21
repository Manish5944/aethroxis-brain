# Installation and operations

This guide covers a Windows installation with the lightweight CPU model, optional
neural embedder, custom directories, remote inference backends, knowledge
loading, health checks and backup/restore.

## Requirements

- Windows 10/11 with PowerShell 5.1+ (developed/tested on Windows 11).
- Python 3.11 or newer (3.11–3.14 supported; verified locally on 3.14.6).
- CPU-only is supported. The tested baseline is an Intel i5-4440 (4 cores),
  16 GB RAM, no GPU. Expect ~1–3 GB free disk for llama.cpp + the 0.5B model;
  more for the 1.5B variant and optional embedder.
- No GPU, no API key and no internet connection are required after the model and
  dependencies are downloaded.

> **Honest scope:** the local default is Qwen2.5-0.5B-Instruct (a real but small
> CPU development model). It is never reported as DeepSeek. DeepSeek-V3.2 is a
> remote-only target (hosted API or self-hosted GPU server); see
> `docs/REMOTE_GPU.md`.

## Quick start

```powershell
cd <repository folder>

powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -CheckOnly   # environment report only
powershell -ExecutionPolicy Bypass -File scripts\install.ps1              # deps, folders, .env (never overwritten)
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1          # llama.cpp + 0.5B model (resumable, checksum-pinned)
powershell -ExecutionPolicy Bypass -File scripts\start.ps1                # llama-server + API
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1         # honest status
```

Open <http://127.0.0.1:8000/> for the chat UI; API docs are at
<http://127.0.0.1:8000/api/docs>.

Everyday commands:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
```

## Installing pieces separately

### `scripts\install.ps1`

Reports Python version, RAM, CPU, GPU, free disk space and port usage (API,
LLM, embedder ports are read from `API_PORT` / `LLM_BASE_URL` / `EMBED_BASE_URL`).
Options:

- `-CheckOnly` — print the report and port state without installing anything.
  Exits 0 when Python ≥ 3.11 is available, 1 otherwise.
- `-SkipDeps` — skip `pip install -r requirements.txt`.
- Creates `.env` from `.env.example` only when `.env` does not already exist;
  existing configuration is preserved.

### `scripts\setup-model.ps1`

Downloads `llama-server.exe` (Windows CPU build) and a GGUF model into
`infrastructure\models` (or `MODELS_DIR`), using `scripts/pdownload.py` with
resume support, SHA-256 pinning where known, GGUF magic and minimum-size checks.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1                 # 0.5B model
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1 -Model 1.5b    # larger local model (no hash pinned; set VERIFY_MODEL_SHA256 to pin)
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1 -WithEmbedder   # also multilingual-e5-small embedder
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1 -VerifyOnly     # verify existing files
```

The 0.5B model SHA-256 is pinned in the script. Pass `VERIFY_MODEL_SHA256` to pin
another file. Large DeepSeek weights are never downloaded by these scripts.

### `scripts\start.ps1` / `scripts\stop.ps1`

`start.ps1` starts llama-server (unless `-NoModel` or `LLM_BASE_URL` points to a
remote host) and the FastAPI API, waits for `/api/v1/live`, and refuses to reuse
a port already held by an unrelated process. It verifies existing listeners
against the PID file, port and command line/project root so it never talks to
the wrong server.

- `-NoModel` — do not start a local model (remote inference only).
- `-NoEmbedder` — do not start a local embedding server.
- `-ModelFile <path>` — use a specific GGUF file.

`stop.ps1` only stops processes whose PID files belong to verified project
processes; it never kills unrelated `python`/`llama` processes.

### `scripts\health-check.ps1`

Exit codes: `0` healthy, `2` degraded (critical storage components OK but no
model backend reachable), `3` unhealthy/unavailable, `1` API unreachable.
Shows component status, embedder mode, per-domain counts and security warnings.

### `scripts\setup-knowledge.ps1`

Loads local documents into one domain using the running API (falls back to
direct local ingestion if the API is not running).

```powershell
scripts\setup-knowledge.ps1 -Domain coding -Path C:\my\docs
scripts\setup-knowledge.ps1 -Domain coding                 # reindex the domain folder
scripts\setup-knowledge.ps1 -Domain coding -List           # list indexed documents
scripts\setup-knowledge.ps1 -Domain coding -Delete note.md # delete a document safely
scripts\setup-knowledge.ps1 -Cleanup                       # remove orphan chunks/vectors
scripts\setup-knowledge.ps1 -Domain coding -ApiKey <key> -TenantId <tenant>
```

## Configuration

Copy `.env.example` to `.env` (never commit it) and edit. Existing environment
variables take precedence over `.env`. Key groups:

- **Inference:** `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`; optional
  `REMOTE_LLM_BASE_URL`/`MODEL`/`API_KEY`; DeepSeek hosted
  (`DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, `DEEPSEEK_API_BASE`) or self-hosted
  (`DEEPSEEK_SELF_HOSTED=true` + `DEEPSEEK_API_BASE`).
- **Routing/profiles:** `PROVIDER_PRIORITY`, `PROVIDER_TIMEOUT`,
  `PROVIDER_MAX_RETRIES`, `DEFAULT_PROFILE`.
- **Storage:** `DATA_DIR`, `VECTOR_DIR`, `METADATA_DB`, `DOCUMENTS_ROOT`,
  `MODELS_DIR`, `PROJECTS_DIR`, `USER_MEMORY_PATH`, `WORKING_CONTEXT_PATH`.
- **Server:** `API_HOST` (default `127.0.0.1`), `API_PORT`, `CORS_ORIGINS`.
- **Security:** `API_SECRET_KEY`, `TENANT_API_KEYS`, `ALLOW_TENANT_HEADER`,
  `REQUIRE_AUTH_NON_LOCAL`, `RATE_LIMIT_PER_MINUTE`, `MAX_UPLOAD_MB`,
  `MAX_REQUEST_BYTES`, `REQUEST_TIMEOUT_SECONDS`, `AUDIT_LOG`.
- **Retrieval/reasoning:** `RETRIEVAL_TOP_K`, `RETRIEVAL_CANDIDATES`,
  `MIN_VECTOR_SCORE`, `RERANKER`, `RERANK_ALPHA`, `REASONING_MODE`,
  `MAX_SUBTASKS`, `MAX_STEP_RETRIES`, `PLANNING_*`, `SUMMARIZE_AFTER_MESSAGES`.

## Custom directories and redirection

Scripts never assume a drive or username. Use environment variables before
calling them:

```powershell
$env:MODELS_DIR = "E:\Aethroxis_Brain\models"        # GGUF files
$env:LLAMA_DIR = "E:\Aethroxis_Brain\llama"          # llama-server.exe
$env:DATA_DIR = "E:\Aethroxis_Brain\databases"       # SQLite + vector + memory default root
$env:DOCUMENTS_ROOT = "E:\Aethroxis_Brain\knowledge_domains"
$env:VECTOR_DIR = "E:\Aethroxis_Brain\databases\vector_database"
$env:METADATA_DB = "E:\Aethroxis_Brain\databases\metadata.db"
$env:PYTHON_EXE = "C:\Python311\python.exe"
```

`start.ps1` tuning variables: `LLM_THREADS`, `LLM_CTX`, `LLM_GPU_LAYERS`,
`LLM_MODEL_PATH`, `LLAMA_SERVER_EXE`, `API_HOST`, `API_PORT`.
Directories may also be junctions/symlinks (the tested machine links
`infrastructure\models` to `E:`).

## Neural embedder (optional)

By default the API uses the deterministic 384-dim lexical **hashing** embedder.
To try semantic retrieval:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup-model.ps1 -WithEmbedder
```

`start.ps1` launches a second llama-server on the `EMBED_BASE_URL` port with
`--embeddings`. The embedder is selected automatically when reachable; the
service re-probes every `EMBED_RETRY_SECONDS`. Switching embedder changes vector
dimensions/score distributions: reindex affected domains
(`scripts\setup-knowledge.ps1 -Domain <domain>`), which detects the embedder
signature change, resets the collection and rebuilds it. Tune
`MIN_VECTOR_SCORE` for neural scores.

## Backup and restore

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
python scripts\backup.py --dest E:\Aethroxis_Backups\run-2026-12-21 --with-documents

python scripts\restore.py E:\Aethroxis_Backups\run-2026-12-21 --with-documents
# or selective: --components metadata,vectors,memory --yes
```

Backup uses the SQLite online backup API, writes a WAL-free snapshot, copies the
vector folder and memory JSON files (and optionally `knowledge_domains`), then
writes a `manifest.json` with SHA-256 checksums and counts and immediately
verifies it. Restore re-verifies every checksum and database integrity, refuses
to run while the API port is listening, creates a `pre-restore-<timestamp>`
safety backup, and replaces components atomically. Database files are never
deleted by the upgrade or by restore failures.

## Remote inference

See `docs/REMOTE_GPU.md` for hosted DeepSeek, self-hosted vLLM/SGLang DeepSeek
(raw `/completions` with official encoding) and the generic
`REMOTE_LLM_BASE_URL` provider. To run without a local model:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -NoModel
```

## Upgrading dependencies

`requirements.txt` uses compatible ranges with upper bounds. Upgrade one package
group at a time, run `python -m pytest -m "not integration" -q`, run the live
evaluation if a model is available, and record any threshold changes.

## Troubleshooting

- `refusing to start: ... without authentication` — set `API_SECRET_KEY` or
  `TENANT_API_KEYS`, or bind `API_HOST=127.0.0.1`.
- `/health` says `degraded` with `model.any_healthy=false` — check
  `logs\llama-server.log` and `logs\api.log`, or run `health-check.ps1`.
- `Port ... already in use by ...` — an unrelated process holds the port; change
  `API_PORT` / `LLM_BASE_URL` or stop that process yourself. The scripts refuse
  to kill it.
- `collection ... has dimension ...` — embedder changed; reindex the domain.
- Windows optional long-path issues with deep folders — keep `DOCUMENTS_ROOT`
  on a short path such as `E:\Aethroxis_Brain\knowledge_domains`.
