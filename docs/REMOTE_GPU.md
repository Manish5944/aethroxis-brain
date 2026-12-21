# Running DeepSeek-V3.2 on a remote GPU server

DeepSeek-V3.2 is a ~685B-parameter Mixture-of-Experts model. In BF16 it needs
roughly **1.3 TB of accelerator memory across the deployment** (weights ≈ 685 GB
plus KV cache / activations). It cannot be served from a 16 GB RAM, no-GPU
laptop. Aethroxis Brain therefore treats it as a **remote OpenAI-compatible
backend** and never silently replaces it.

## Option A — Hosted DeepSeek API (easiest)

1. Create an API key on <https://platform.deepseek.com>.
2. In `C:\Users\MANISH\Aethroxis_Brain\.env`:

```dotenv
DEEPSEEK_API_BASE=https://api.deepseek.com/v1
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_SELF_HOSTED=false
```

3. Stop the local llama-server (`scripts\stop.ps1`) or clear `LLM_BASE_URL` in
   `.env`, then `scripts\start.ps1` again.
4. `GET /api/v1/models` will list `deepseek` as healthy; `/api/v1/health`
   reports which backend produced answers.

## Option B — Self-hosted vLLM (recommended for full V3.2 weights)

Hardware: a node with 8× H100/H200 (80 GB+) or equivalent, fast NVLink,
~1.5 TB+ disk, CUDA 12.8+, recent vLLM build with DeepSeek-V3.2 support.

```bash
pip install -U vllm
huggingface-cli download deepseek-ai/DeepSeek-V3.2 --local-dir /models/DeepSeek-V3.2

vllm serve /models/DeepSeek-V3.2 \
  --served-model-name deepseek-v3.2 \
  --tensor-parallel-size 8 \
  --trust-remote-code \
  --max-model-len 32768
```

Then on the Windows machine:

```dotenv
DEEPSEEK_API_BASE=http://<gpu-host>:8000/v1
DEEPSEEK_API_KEY=local-token
DEEPSEEK_MODEL=deepseek-v3.2
DEEPSEEK_SELF_HOSTED=true
```

`DEEPSEEK_SELF_HOSTED=true` makes `DeepSeekProvider` collapse each request's
messages with the vendored official encoder
(`models/inference/official_dsv32/encoding_dsv32.py`, copied unmodified from
`deepseek-ai/DeepSeek-V3.2 → encoding/`) before sending it.

## Option C — Self-hosted SGLang

```bash
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3.2 \
  --tp 8 --trust-remote-code \
  --host 0.0.0.0 --port 30000
```

Use `DEEPSEEK_API_BASE=http://<gpu-host>:30000/v1` in `.env`.

## Security notes for remote backends

* Put the GPU server behind a private network or VPN; the OpenAI-compatible
  endpoint has no auth unless you add an API key / reverse proxy.
* Use `DEEPSEEK_API_KEY` with a non-empty value on both sides.
* Never commit `.env`; `.gitignore` already excludes it.

## Verifying the switch

```powershell
powershell -ExecutionPolicy Bypass -File scripts\health-check.ps1
# expect: deepseek: healthy (deepseek-v3.2 @ http://<gpu-host>:.../v1)
$env:AETHROXIS_REAL_MODEL = "1"
python -m pytest tests/integration -v -m integration
```

The `model` field of every `/api/v1/chat` response reports which backend
actually answered.
