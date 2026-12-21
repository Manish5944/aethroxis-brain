# Testing Guide

The test suite separates deterministic tests from live-model verification. A
passing mock or fake-provider test proves wiring only — never model quality.
Real-model behaviour is covered by `tests/integration/`, gated behind an
environment variable and run against a live API + live model.

## Quick reference

```powershell
cd <repo>
$env:PYTHONUTF8 = "1"

python -m pytest -m "not integration" -q        # everything that needs no live model
python -m pytest -m unit -q                     # pure unit tests only
python -m pytest -m mock_model -q               # tests that use deterministic fake providers
python -m pytest tests/security -q              # security suite
python -m pytest tests/failure -q               # failure-path suite
python -m pytest tests/evaluation -q            # evaluation framework + datasets
python -m pytest tests/integration -v -m integration   # requires live API + model, see below
```

Real-model integration:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
$env:PYTHONUTF8 = "1"
$env:AETHROXIS_REAL_MODEL = "1"
$env:AETHROXIS_API_URL = "http://127.0.0.1:8000"   # optional; this is the default
python -m pytest tests/integration -v -m integration
```

Without `AETHROXIS_REAL_MODEL=1` the integration tests are skipped cleanly.
`pytest.ini` registers markers `mock_model`, `integration`, `unit` and sets
`asyncio_mode = auto`.

## Test layout

| Location | Marker | What it covers |
|---|---|---|
| `tests/unit/test_orchestration.py` | `unit` / `mock_model` | Model-driven planner JSON parsing/fallback, plan clamping to `MAX_SUBTASKS`, per-step retrieval + retries, synthesis fallback, answer validation, fabricated citation stripping, repetition trimming, contradiction detection, missing-information detection, memory prompt injection, streaming parity, profile selection |
| `tests/unit/test_memory.py` | `unit` | User/project/working memory stores, secret refusal, tenant validation, conversation summaries, API memory endpoints, tenant API-key isolation and single-key `X-Tenant-Id` behaviour |
| `tests/unit/test_tenancy_ingestion.py` | `unit` | Tenant + domain scoping of documents/chunks/FTS/vectors, dedup, versioning, delete/reindex, embedder-signature change forcing rebuild, orphan cleanup, atomic rollback |
| `tests/unit/test_knowledge_components.py` | `unit` | Embedder selection/re-probe/dimension validation, neural prefixes, vector dimension checks and reset, code-aware chunking, parser validation (PDF magic, corrupt PDF/JSON, empty files), reranker |
| `tests/unit/test_metadata_migration.py` | `unit` | Migration from legacy schema to schema v3, duplicate legacy rows error, idempotent reopen |
| `tests/unit/test_backup.py` | `unit` | SQLite online snapshot, manifest checksums, tamper/missing/unexpected/unsafe-path detection, corrupt DB detection, restore roundtrip, selective restore, port-listening refusal, safety backup |
| `tests/retrieval/test_retrieval.py` | `unit` | Hybrid RRF fusion, keyword/vector version merge, reranker fallback, degradation statuses, retrieval failure vs no results |
| `tests/retrieval/test_domain_isolation.py` | `unit` | Strict separation of `coding` / `code_editing` / `cybersecurity` files, FTS rows and vector collections |
| `tests/model/test_routing_and_providers.py` | `unit` | Provider priority, explicit provider selection, pre-acceptance failover vs post-acceptance no-retry, hosted vs self-hosted DeepSeek configs, raw `/completions` with official encoding, retry policy, usage/latency metrics, real provider/model reporting |
| `tests/model/test_api_pipeline.py`, `test_providers_mock.py`, `test_response_shaping.py` | `mock_model` / `unit` | FastAPI pipeline wiring with deterministic providers, unit tests for shaping helpers |
| `tests/model/test_deepseek_encoding.py` | `unit` | Vendored official DeepSeek-V3.2 encoder against official test vectors and round-trips |
| `tests/security/test_api_security.py`, `test_security.py` | `unit` | Auth disabled local warning, `X-Tenant-Id` validation, tenant key precedence/Bearer/isolation, single key 401/audit without leaking keys, non-local startup refusal, health `security.errors`, startup survives `ModelError`, runtime-missing 503 contract, CORS allowed/disallowed/preflight/wildcard warning, request-size 413 (declared + streamed), upload limits, sanitized 500/400/503, 504 timeout, stream error events, 429 + bucket expiry/pruning, validation errors, memory/doc API contracts, audit truncation and broken audit path |
| `tests/failure/test_failure_paths.py` | `unit` | Honest health when metadata/vector/embedder fails, degraded when all backends down, corrupt metadata database not silently reset, atomic upload rollback on vector/metadata failure, retrieval outage distinct from no matches, 503 on provider failure without fabricated persistence, stream error events |
| `tests/evaluation/test_evaluation.py` | `unit` | Bundled dataset schema/coverage, malformed dataset rejection, keyword/citation scoring, precision/recall, fabricated markers, retrieval/latency checks, aggregation/percentiles, Markdown rendering, prediction file loading, offline/live CLI, runner client logic over simulated HTTP (multi-turn conversation chaining, corpus upload + guaranteed cleanup, failure handling, metadata capture) |
| `tests/integration/test_real_model.py` | `integration` | Live API + real model end-to-end (skipped by default) |

## Isolation rules for tests

- Tests never write to the real `databases/`, `knowledge_domains/`, memory
  files, `logs/` or `.env`. Use `tmp_path` and the `runtime` / `client` fixtures
  in `tests/conftest.py`.
- `FakeProvider`, `ScriptedProvider`, `UnhealthyProvider` and `FakeHTTP` are
  deterministic stubs. They are labelled and must not be cited as evidence of
  model quality.
- Security tests swap `apps.api.main.runtime` per test and clear the in-memory
  rate-limit table; they do not require or start a live server.

## Non-pytest checks

```powershell
# Official DeepSeek-V3.2 encoding vectors
cd models\inference\official_dsv32
$env:PYTHONUTF8 = "1"
python test_encoding_dsv32.py
cd ..\..\..

# Secret scan of tracked / non-ignored files
python scripts\secret_scan.py

# Environment check (does not install)
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -CheckOnly

# Live health (exit 0 healthy, 2 degraded, 3 unhealthy, 1 unreachable)
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
```

## Dependency versions verified

The upgrade was developed and verified on Python 3.14.6, Windows 11, with
(freeze excerpt): fastapi 0.162.5, uvicorn 0.54.0, pydantic 2.13.2, openai 3.74.1,
requests 2.33.1, qdrant-client 1.20.1, pypdf 7.4.2, python-multipart 0.0.37,
pytest 9.2.0, pytest-asyncio 1.5.0, httpx 0.29.0, starlette 1.10.0.
`requirements.txt` encodes compatible ranges with upper bounds around these.
CI runs on Python 3.11–3.14.

## Latest verified results

The exact commands, counts and outcomes of the final test run on the upgrade
machine are recorded in `docs/UPGRADE_FINAL_REPORT.md`. Historical baseline
results (67 tests before the upgrade) are in `docs/UPGRADE_AUDIT.md`.
