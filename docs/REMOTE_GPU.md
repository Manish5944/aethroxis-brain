# Running DeepSeek-V3.2 on a remote backend

DeepSeek-V3.2 is a ~685B-parameter Mixture-of-Experts model. In BF16 it needs
roughly **1.3 TB of accelerator memory across the deployment** (weights
≈ 685 GB plus KV cache/activations). It cannot be served from a 16 GB RAM,
no-GPU laptop. Aethroxis Brain therefore treats it as a **remote** target and
never silently replaces it or labels another model as DeepSeek.

Hosted DeepSeek and self-hosted DeepSeek are **separate configurations**:

| | Hosted DeepSeek API | Self-hosted (vLLM / SGLang) |
|---|---|---|
| Env switch | `DEEPSEEK_SELF_HOSTED=false` (default) | `DEEPSEEK_SELF_HOSTED=true` |
| Requires | `DEEPSEEK_API_KEY` | `DEEPSEEK_API_BASE` (API key optional) |
| Provider name | `deepseek` | `deepseek-selfhosted` |
| Request format | standard chat messages to the hosted API | messages collapsed with official `encoding_dsv32.py`, sent as a raw prompt to `/completions` |
| Default model | `deepseek-chat` | `deepseek-v3.2` (your served model name) |

If both branches are configured in one `.env`, the `if self_hosted / elif not
self_hosted` construction means only the branch selected by
`DEEPSEEK_SELF_HOSTED` is created. To switch, change the flag and restart.

## Option A — Hosted DeepSeek API

1. Create an API key at <https://platform.deepseek.com>.
2. In `.env` (never commit it):

   ```dotenv
   DEEPSEEK_API_BASE=https://api.deepseek.com/v1
   DEEPSEEK_API_KEY=sk-<your-key>
   DEEPSEEK_MODEL=deepseek-chat
   DEEPSEEK_SELF_HOSTED=false
   ```

3. Either keep the local model as a lower-priority fallback or start without it:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
   powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -NoModel
   ```

   `-NoModel` tells `start.ps1` not to launch llama-server. The API still
   starts, and its provider list contains `deepseek`.
   Alternatively set `PROVIDER_PRIORITY=deepseek` to prefer it when the local
   server is also running.

4. Check:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
   curl.exe -s http://127.0.0.1:8000/api/v1/models -H "X-API-Key: <key-if-configured>"
   ```

   `/api/v1/models` lists `deepseek` with its health; `active` shows which
   provider last answered.

> DeepSeek hosted API model names change over time. Use the model name your
> DeepSeek account supports. Do not put `deepseek-v3.2` here unless the hosted
> API exposes that exact model ID.

## Option B — Self-hosted vLLM (recommended for full V3.2 weights)

Hardware: a node with 8× H100/H200 (80 GB+) or equivalent, fast NVLink,
~1.5 TB+ storage, CUDA 12.8+, a recent vLLM build with DeepSeek-V3.2 support.

```bash
pip install -U vllm
huggingface-cli download deepseek-ai/DeepSeek-V3.2 --local-dir /models/DeepSeek-V3.2

vllm serve /models/DeepSeek-V3.2 \
  --served-model-name deepseek-v3.2 \
  --tensor-parallel-size 8 \
  --trust-remote-code \
  --max-model-len 32768
```

Then on this PC (`.env`):

```dotenv
DEEPSEEK_API_BASE=http://<gpu-host>:8000/v1
DEEPSEEK_API_KEY=local-token
DEEPSEEK_MODEL=deepseek-v3.2
DEEPSEEK_SELF_HOSTED=true
```

`start.ps1` detects that `LLM_BASE_URL` still points to the local loopback
(8080). Start with `-NoModel` to skip llama-server, or keep it as fallback by
setting `PROVIDER_PRIORITY=deepseek-selfhosted,local-llama-cpp`.

### Why raw `/completions` with official encoding

With `DEEPSEEK_SELF_HOSTED=true`, `DeepSeekProvider`:

1. collapses the message list into the official DeepSeek-V3.2 prompt using the
   vendored, unmodified `models/inference/official_dsv32/encoding_dsv32.py`
   (`encode_messages(..., thinking_mode="chat")`);
2. sends that single encoded prompt as a raw prompt to the OpenAI-compatible
   **completions** endpoint (`POST {base}/completions`), not
   `/chat/completions`.

Sending an already-encoded prompt to a chat endpoint would make vLLM/SGLang
apply its own chat template on top (double templating). The raw completions
path preserves the official encoding. Serving the endpoint must not re-apply a
chat template (vLLM's `/v1/completions` for a base/chat model with the correct
served model name; consult your server's flags if it applies a template by
default).

The official encoding file, its test inputs/outputs and the wrapper tests
(`tests/model/test_deepseek_encoding.py`, `tests/model/test_routing_and_providers.py`)
verify the encoding and request shape without needing a GPU.

## Option C — Self-hosted SGLang

```bash
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3.2 \
  --tp 8 --trust-remote-code \
  --host 0.0.0.0 --port 30000
```

Use `DEEPSEEK_API_BASE=http://<gpu-host>:30000/v1` and
`DEEPSEEK_MODEL=deepseek-v3.2` in `.env` with `DEEPSEEK_SELF_HOSTED=true`.
Check whether your SGLang version's `/v1/completions` applies a template; the
provider deliberately sends the official pre-encoded prompt there.

## Option D — Generic remote OpenAI-compatible provider

For any other remote server (Ollama, another vLLM model, a proxy):

```dotenv
REMOTE_LLM_BASE_URL=http://<host>:8001/v1
REMOTE_LLM_MODEL=<served-model>
REMOTE_LLM_API_KEY=<optional>
PROVIDER_PRIORITY=remote-openai-compatible,local-llama-cpp
```

The provider name is `remote-openai-compatible`; it uses normal chat messages
and never claims to be DeepSeek.

## Profiles and explicit provider selection

- `/api/v1/chat` accepts `provider` to force one configured provider for that
  request (strict: unknown → 400; failure on an explicit provider does not fall
  back silently). `model`/`provider` in the response report what actually
  answered.
- Profiles (`reasoning` for multi-step, `local-lite` for slow CPU, etc.) only
  change generation settings/prompts; they work with any provider.
- `local-lite` exists for the small local CPU model. On a remote DeepSeek
  endpoint prefer `general`, `reasoning`, `coding`, `code_editing` or
  `cybersecurity` (or set `DEFAULT_PROFILE`).

## Security notes for remote backends

- Put the GPU server behind a private network or VPN. The OpenAI-compatible
  endpoint often has no authentication unless you add an API key/reverse proxy.
- Use a non-empty `DEEPSEEK_API_KEY` on both sides where the server supports it;
  the client library sends it as a Bearer token.
- The API host machine still needs its own auth configuration before non-local
  exposure (`API_SECRET_KEY` or `TENANT_API_KEYS`); this is independent of the
  remote model credentials. See `SECURITY.md`.
- Never commit `.env`; `.gitignore` excludes it. Hosted keys are only read from
  environment/`.env`.
- Timeouts: `PROVIDER_TIMEOUT` (default 120 s) bounds model calls;
  `REQUEST_TIMEOUT_SECONDS` (default 240 s) bounds one chat request; planning
  uses `PLANNING_TIMEOUT_SECONDS`. `PROVIDER_HEALTH_TIMEOUT` bounds health
  probes.

## Verifying the switch

```powershell
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
# -> model.backends should include "deepseek" or "deepseek-selfhosted" as healthy
curl.exe -s http://127.0.0.1:8000/api/v1/models -H "X-API-Key: <key>"
$env:AETHROXIS_REAL_MODEL = "1"
python -m pytest tests/integration -v -m integration
python -m evaluation.runner --api http://127.0.0.1:8000
```

The `model` and `provider` fields of every `/api/v1/chat` response report which
backend actually answered. Evaluation reports record
`observed_models` as `<provider>/<model>` so results cannot be confused across
models.

## Honest verification boundary

On the CPU-only development machine used for this upgrade there is no GPU and no
DeepSeek API key. Therefore:

- Official encoding vectors pass against our wrapper (`tests/model/test_deepseek_encoding.py`).
- Hosted and self-hosted DeepSeek provider behaviour (hosted chat path,
  self-hosted raw `/completions` path, failover rules, health, usage) is covered
  by unit tests with simulated HTTP transports (`tests/model/test_routing_and_providers.py`).
- **No live request has been sent to DeepSeek or to a GPU server.** Treat live
  end-to-end behaviour as unverified until you run the checks above against
  your own endpoint.
