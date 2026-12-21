"""
Aethroxis Brain - DeepSeek-V3.2 official message encoding

The official DeepSeek-V3.2 encoder/decoder is vendored unmodified at
`models/inference/official_dsv32/encoding_dsv32.py` (from
https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/main/encoding).

The helpers below are thin, behaviour-preserving wrappers around it, so any
message encoded with `encode_deepseek_v32` is byte-identical to the official
`encode_messages(...)` output (verified against the official test vectors in
tests/model/test_deepseek_encoding.py).
"""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_OFFICIAL_DIR = Path(__file__).resolve().parents[2] / "models" / "inference" / "official_dsv32"
_OFFICIAL_FILE = _OFFICIAL_DIR / "encoding_dsv32.py"

_official = None


def _load_official():
    global _official
    if _official is None:
        if not _OFFICIAL_FILE.exists():
            raise FileNotFoundError(
                f"official DeepSeek-V3.2 encoding not found at {_OFFICIAL_FILE}"
            )
        spec = importlib.util.spec_from_file_location("aethroxis_official_encoding_dsv32", _OFFICIAL_FILE)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        _official = module
    return _official


def encode_deepseek_v32(
    messages: List[Dict[str, Any]],
    thinking_mode: str = "chat",
    context: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
) -> str:
    """Encode chat messages exactly like official `encoding_dsv32.encode_messages`."""
    official = _load_official()
    return official.encode_messages(
        messages,
        thinking_mode=thinking_mode,
        context=context,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
    )


def decode_deepseek_v32(text: str, thinking_mode: str = "chat") -> Dict[str, Any]:
    """Decode a DeepSeek-V3.2 completion with the official parser.

    The official parser expects the completion to end with the EOS token.
    If the caller stripped it, it is appended before parsing.
    """
    official = _load_official()
    eos = official.eos_token
    candidate = text if text.endswith(eos) else text + eos
    try:
        return official.parse_message_from_completion_text(candidate, thinking_mode=thinking_mode)
    except AssertionError:
        # Model output was not strictly formatted; surface the raw text.
        return {
            "role": "assistant",
            "content": text.replace(eos, ""),
            "reasoning_content": "",
            "tool_calls": [],
        }


def official_encoding_module():
    """Escape hatch: the loaded official module (for tests)."""
    return _load_official()


class ModelLoader:
    """Loader for remote vLLM / SGLang deployments of DeepSeek-V3.2.

    Not used by the local single-machine runtime (which talks to an
    OpenAI-compatible server via `models.inference` providers). Kept for
    remote GPU deployments described in docs/REMOTE_GPU.md.
    """

    def __init__(
        self,
        model_name: str = "deepseek-ai/DeepSeek-V3.2",
        backend: str = "auto",
        model_path: Optional[str] = None,
    ):
        self.model_name = model_name
        self.backend = backend
        self.model_path = model_path
        self._model = None
        self._tokenizer = None

    def load(self):
        if self.backend in ("vllm", "auto"):
            try:
                from vllm import LLM  # type: ignore

                self._model = LLM(model=self.model_path or self.model_name, trust_remote_code=True)
                return self._model
            except ImportError:
                if self.backend == "vllm":
                    raise
        if self.backend in ("sglang", "auto"):
            try:
                import sglang as sgl  # type: ignore

                self._model = sgl.Engine(model_path=self.model_path or self.model_name)
                return self._model
            except ImportError:
                if self.backend == "sglang":
                    raise
        raise RuntimeError(
            "No GPU inference library available. DeepSeek-V3.2 needs a multi-GPU server "
            "(vLLM/SGLang). Point DEEPSEEK_API_BASE at a running OpenAI-compatible server instead."
        )
