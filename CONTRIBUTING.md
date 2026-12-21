# Contributing to Aethroxis Brain

Thanks for considering a contribution. This project values honest reporting,
strict domain separation and tests that prove behaviour rather than claim it.

## Ground rules

- **Never commit** `.env`, API keys, databases, user documents, downloaded
  models, llama.cpp binaries or personal data. `.env.example` holds placeholders
  only. Check `git status` and run `python scripts/secret_scan.py` before pushing.
- **Do not claim untested behaviour.** If a feature requires a real model, a
  GPU or an API key you do not have, add fake-transport/unit tests and state
  clearly what was not verified live.
- **No silent mock fallback.** Runtime code must raise an honest error
  (`ModelError`, `StorageError`, `VectorStoreError`) when a dependency is down;
  deterministic stubs belong in tests only and are marked as such.
- **Keep the three knowledge domains isolated** (`coding`, `code_editing`,
  `cybersecurity`). Never add a cross-domain retrieval path.
- **Never present Qwen2.5-0.5B (or any local development model) as DeepSeek.**
  Responses must report the real provider and model that answered.
- **Backward compatibility:** existing API endpoints and response fields should
  stay stable; additions are fine. Update docs and tests with the change.
- **No hidden chain-of-thought.** Reasoning output is a factual summary of steps
  the system actually performed, with evidence references only.

## Development setup

```powershell
cd <repo>
powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -CheckOnly   # inspect environment
powershell -ExecutionPolicy Bypass -File scripts\install.ps1              # install deps, create .env if absent
$env:PYTHONUTF8 = "1"
python -m pytest -m "not integration" -q
```

Python 3.11+ is supported (tested locally on 3.14.6; CI covers 3.11–3.14).
Dependencies use compatible ranges with upper bounds; widen them only after the
full suite and evaluation pass. See `docs/TESTING.md` for test markers and
commands, and `docs/INSTALL.md` for script options.

## Test markers and where tests go

| Path | Marker | Purpose |
|---|---|---|
| `tests/unit/`, `tests/retrieval/`, `tests/security/`, `tests/failure/`, `tests/evaluation/` | `unit` / `mock_model` | Fast deterministic tests, no external services |
| `tests/model/` | `mock_model` or `unit` | Provider/router/pipeline wiring with deterministic stubs |
| `tests/integration/` | `integration` | Live API + real model; skipped unless `AETHROXIS_REAL_MODEL=1` |

Use `tmp_path` or the fixtures in `tests/conftest.py`; tests must never write to
real `databases/` or `knowledge_domains/`. Label any test that uses
`FakeProvider`/`ScriptedProvider` so its result is not mistaken for model quality.

## Making changes

1. Read `docs/ARCHITECTURE.md` and the relevant module docstrings.
2. Keep changes consistent with existing naming and patterns.
3. Add or update tests: unit tests for logic, failure tests for error paths,
   security tests for auth/tenant/validation, integration tests for live-model
   behaviour (skip cleanly when the gate env var is unset).
4. Update affected docs: `README.md`, `docs/ARCHITECTURE.md`, `SECURITY.md`,
   `docs/TESTING.md`, `docs/EVALUATION.md`, `docs/INSTALL.md`, `.env.example`.
5. Run the checks below.
6. Commit with a clear message and stage/scope. Do not push without maintainer
   approval when contributing through this workspace's assisted workflow.

## Checks before a pull request

```powershell
$env:PYTHONUTF8 = "1"
python -m pytest -m "not integration" -q          # includes evaluation-framework tests
python scripts/secret_scan.py
cd models\inference\official_dsv32
python test_encoding_dsv32.py
cd ..\..\..
# If a real local model is running:
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
$env:AETHROXIS_REAL_MODEL = "1"
python -m pytest tests/integration -v -m integration
```

## Adding features

- **Provider:** implement `ModelProvider` (`models/inference/model_provider.py`),
  wire it in `ModelRouter.from_settings`, classify failures before/after
  acceptance so failover never duplicates generation, report real provider/model
  and usage, and add tests with a fake HTTP transport plus a note if live
  verification was not possible.
- **Profile:** add a `ModelProfile` in `models/registry/profiles.py` and tests.
  Profiles change generation settings/prompts only; they never claim a different
  model.
- **Retrieval/reranker:** keep `Retriever` domain- and tenant-scoped; add a
  reranker behind the existing interface; preserve error vs. no-results status.
- **Schema:** add a versioned migration in `knowledge/metadata_store.py`, test
  migration from the previous schema, and keep backup/verify compatible.
- **Evaluation dataset:** extend JSONL files under `evaluation/datasets/` using
  `evaluation.schema.EvalCase`; keep case IDs unique and upload-safe
  (`[A-Za-z0-9._-]+`); document new categories in `docs/DATASETS.md`. Scoring is
  deterministic keyword/citation checks, not an LLM judge.
- **Scripts:** never kill processes you did not start; verify PID files against
  the project; prefer configurable directories over hard-coded paths.

## License

By contributing you agree your contributions are licensed under the MIT License
(see `LICENSE`).
