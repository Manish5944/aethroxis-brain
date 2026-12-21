# Third-Party Notices and Licenses

Aethroxis Brain itself is licensed under the **MIT License** (`LICENSE`).
The following third-party components are used, downloaded or vendored by the
project. This file summarizes them; always consult the upstream projects and
model cards for authoritative license text and redistribution terms.

## Vendored source

| Component | Location | Upstream | Notes |
|---|---|---|---|
| DeepSeek-V3.2 encoding | `models/inference/official_dsv32/` (`encoding_dsv32.py`, official test inputs/outputs) | `deepseek-ai/DeepSeek-V3.2` repository, `encoding/` folder | Kept byte-identical to upstream; do not edit. Used only for the self-hosted DeepSeek provider (`DEEPSEEK_SELF_HOSTED=true`). See the upstream repository/model license for terms. |

## Runtime Python dependencies (`requirements.txt`)

| Package | Typical license | Use |
|---|---|---|
| FastAPI / Starlette | MIT / BSD-3-Clause | HTTP API framework |
| Uvicorn | BSD-3-Clause | ASGI server |
| Pydantic / pydantic-core | MIT | Request/response validation and settings |
| openai | Apache-2.0 | Client library used for OpenAI-compatible and hosted DeepSeek APIs |
| requests | Apache-2.0 | HTTP client (evaluation runner, pdfdownload helper) |
| qdrant-client | Apache-2.0 | Embedded vector database client and local storage engine |
| pypdf | BSD-3-Clause | PDF text extraction |
| python-multipart | Apache-2.0 | Multipart upload parsing |
| pytest / pytest-asyncio | MIT / Apache-2.0 | Test framework |
| httpx | BSD-3-Clause | HTTP test client |

Transitive dependencies (e.g., numpy, portalocker, anyio, httpcore) carry their
own licenses as declared in their distributions. Run `pip show <package>` or
inspect `dist-info/METADATA` for exact values at your installed versions.

## Models and inference binaries (downloaded at setup, not committed)

| Component | Source | License notes |
|---|---|---|
| Qwen2.5-0.5B-Instruct GGUF (Q4_K_M) | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` on Hugging Face | Qwen2.5 models are generally published under Apache-2.0; verify the upstream model card. Used as a lightweight CPU development model; never presented as DeepSeek. |
| Qwen2.5-1.5B-Instruct GGUF (optional, `-Model 1.5b`) | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | Verify upstream model card. |
| multilingual-e5-small GGUF (optional, `-WithEmbedder`) | `cstr/multilingual-e5-small-GGUF` on Hugging Face (converted from `intfloat/multilingual-e5-small`) | Verify upstream/conversion repository terms. |
| llama.cpp (`llama-server.exe`, Windows CPU build) | `ggml-org/llama.cpp` releases | MIT License (bundled runtime library notices such as `LICENSE-LLVM-OpenMP` are included in `infrastructure/llama/` when downloaded). |
| DeepSeek-V3.2 (remote only) | Hosted DeepSeek API or self-hosted `deepseek-ai/DeepSeek-V3.2` | Governed by the upstream model license and hosting/API terms. Never downloaded by project scripts and never presented as local. |

## Standards references in documentation/examples

Dataset questions reference public concepts (OWASP-style injection mitigation,
least privilege, HTTP status codes, SQL `HAVING`, etc.) without copying
copyrighted standards text. All benchmark corpus documents are synthetic.

## Reporting license issues

If you believe a file in this repository misattributes or misuses a
third-party component, please open an issue or contact the maintainer.
