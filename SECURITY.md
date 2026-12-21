# Security Policy

Aethroxis Brain is a local-first private-data RAG and reasoning service. This
document describes the security model that is actually implemented, how to
report problems, and the deployment rules required before exposing the API
beyond loopback.

## Reporting a vulnerability

Please do **not** open a public issue for a suspected vulnerability. Use the
repository's private security advisory feature (GitHub → Security → Report a
vulnerability) or contact the maintainer listed on the repository profile.
Include:

- affected version/commit and configuration (`/api/v1/health` output without secrets),
- reproduction steps or a proof-of-concept that does not contain real user data or keys,
- impact assessment.

No bug bounty is offered. You will receive an acknowledgement as soon as practical.

## Supported versions

The `main` branch is the supported version. Security fixes are applied there and
documented in the final upgrade report / release notes.

## Security model

### Authentication and tenant identity

Authentication is always explicit in `GET /api/v1/health` (`security.auth_mode`,
`security.warnings`, `security.errors`):

| Mode | Configuration | Behaviour |
|---|---|---|
| `tenant-api-keys` | `TENANT_API_KEYS="tenant1=<key1>,tenant2=<key2>"` | Each key authenticates one tenant. The tenant is derived from the key; `X-Tenant-Id` is ignored. Tenant A cannot list, read or delete tenant B's conversations, documents, vectors, user/project memory or working context. |
| `single-api-key` | `API_SECRET_KEY=<key>` (and no tenant keys) | Constant-time key check. With `ALLOW_TENANT_HEADER=true` (default) an `X-Tenant-Id` header may select a logical tenant namespace; set it to `false` for strict single-tenant use. |
| `disabled` | Neither set | Allowed **only** on loopback (`API_HOST=127.0.0.1` / `localhost` / `::1`). `/health` reports a warning and startup logs it. |

Clients send the key as `X-API-Key: <key>` or `Authorization: Bearer <key>`.

When `API_HOST` is not a loopback address and `REQUIRE_AUTH_NON_LOCAL=true`
(default), the server **refuses to start** with authentication disabled.
Choosing `REQUIRE_AUTH_NON_LOCAL=false` is an explicit opt-out for isolated test
networks only; the warning remains visible in `/health`.

`GET /api/v1/health`, `GET /api/v1/live` and the static UI files are
unauthenticated by design (health/live for monitoring; the UI is static HTML/JS
with no embedded secrets). Every other `/api/v1/*` route requires the `guard`
dependency. Health responses never include API keys, environment values or
filesystem paths to secrets.

### Data isolation

- **Knowledge domains** — `coding`, `code_editing` and `cybersecurity` are
  strictly separated at the raw-file, metadata-table, full-text-index and
  vector-collection layers. Every retrieval and ingestion call takes exactly one
  domain; there is no cross-domain query path. Domain isolation is further
  combined with tenant isolation (separate Qdrant collections per tenant and
  domain, tenant-filtered SQL and FTS).
- **Conversations** — scoped by tenant; unknown conversation IDs return 404 even
  if they exist for another tenant.
- **Memory** — user preferences, project memory and working context are stored
  per tenant; user memory refuses values that look like secrets (credential
  assignments such as `password=...`, API-key-shaped tokens, private key blocks).

### Network and request hardening

- **CORS** — restricted to `CORS_ORIGINS`; the default is only
  `http://127.0.0.1:<port>` and `http://localhost:<port>`. Wildcard `*` is
  permitted only when explicitly configured and produces a warning in `/health`.
- **Body size limits** — JSON bodies are capped by `MAX_REQUEST_BYTES` (default
  2 MiB); uploads are capped by `MAX_UPLOAD_MB` (default 20 MiB) plus multipart
  overhead. Oversized requests are rejected with HTTP 413 before processing.
- **Timeouts** — `REQUEST_TIMEOUT_SECONDS` (default 240 s) bounds chat and stream
  requests; provider calls use `PROVIDER_TIMEOUT`, health probes
  `PROVIDER_HEALTH_TIMEOUT`, planning `PLANNING_TIMEOUT_SECONDS`.
- **Rate limiting** — sliding-window per-client limit (`RATE_LIMIT_PER_MINUTE`,
  default 60). Stale buckets are pruned. It is in-process and per-IP, so a
  multi-worker or reverse-proxied deployment needs an external limiter as well.
- **Input validation** — Pydantic models bound message length (1–8000 chars),
  profile/provider/domain whitelists, project IDs and memory keys; malformed
  input returns 400/422.
- **Upload handling** — extension whitelist, file-size validation, filename
  sanitisation that strips directories/traversal and keeps the extension when
  truncating, atomic write (`temp file + os.replace`), tenant/domain-scoped
  destination directories, and rollback of files and vectors if parsing,
  embedding, vector-store or metadata persistence fails.
- **SQL** — parameterised queries only; FTS query terms are tokenised and
  quoted. Schema migrations run in transactions.

### Error sanitisation and audit logging

Client responses never echo stack traces, server-side file paths, base URLs or
raw exception internals:

- unexpected chat failures → HTTP 500 `"internal error while answering the request"`,
- backend failure → HTTP 503 with a model-layer message (no provider secrets),
- storage failures during upload → short `type: strerror` summary without paths,
- stream errors are sanitised SSE `error` events,
- unhandled exceptions return a generic 500 JSON body; details go to server logs only.

Audit log (`logs/audit.jsonl`, override with `AUDIT_LOG`) records metadata events
such as `chat`, `chat_error`, `chat_unavailable`, `chat_timeout`, `upload`,
`reindex`, `document_deleted`, `cleanup`, `conversation_deleted`, `auth_failed`,
`rate_limited`, and memory mutations. Values are truncated to 200 characters.
Prompts, answers, document content and API keys are **not** written to the
audit log. A broken audit path is logged and never breaks requests.

### Secrets and repository hygiene

- Secrets live only in environment variables or `.env` (git-ignored).
  `.env.example` contains placeholders only. Never overwrite or commit `.env`.
- `scripts/secret_scan.py` scans tracked/non-ignored files (and `--staged`) for
  common key/token/private-key patterns; it exits non-zero on findings.
- `.gitignore` excludes runtime databases, logs, `.run`, downloaded GGUF models,
  llama.cpp binaries and virtualenvs. Model downloads use SHA-256 pinning for
  the default 0.5B model and verify GGUF magic + minimum size.
- Backups store only data components and a SHA-256 manifest; `restore.py`
  verifies every file, refuses to restore while the API port is listening, and
  creates a safety backup before replacing anything.

### Model output guards

Model output is treated as untrusted text: fabricated inline citation markers
are removed, degenerate repetition loops are trimmed, retrieved evidence is
escaped/structured in the prompt, and answers with no retrieved sources carry an
explicit "not grounded in your dataset" note. The small local model is not a
security boundary; do not use it to make authorization decisions.

## Deployment checklist (non-local use)

1. Put the API behind a TLS-terminating reverse proxy (the app serves plain HTTP).
2. Configure `TENANT_API_KEYS` (preferred) or a strong `API_SECRET_KEY` (≥16 chars).
3. Keep `REQUIRE_AUTH_NON_LOCAL=true`, `CORS_ORIGINS` restricted to your UI origin.
4. Keep `API_HOST=127.0.0.1` and let the proxy connect locally whenever possible.
5. Stop services before backups (`scripts/stop.ps1`); verify with
   `scripts/restore.py` on a copy before relying on a backup.
6. Protect the host: embedded Qdrant and SQLite are local files accessible to
   anyone with filesystem access to `DATA_DIR`.
7. Review `/api/v1/health` `security.warnings` after every configuration change.

## Security test coverage

`tests/security/` contains automated tests for authentication modes, tenant
isolation, non-local startup refusal, CORS, request-size and upload limits,
rate-limit behaviour, sanitized errors, stream error events and audit-log
handling; `tests/unit/test_memory.py` and `tests/unit/test_tenancy_ingestion.py`
cover tenant isolation of memory, ingestion and retrieval. Run:

```powershell
python -m pytest tests/security tests/unit/test_memory.py tests/unit/test_tenancy_ingestion.py -q
```
