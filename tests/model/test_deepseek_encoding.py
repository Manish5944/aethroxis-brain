"""
Official DeepSeek-V3.2 message encoding tests.

Vectors come from the official repository:
  deepseek-ai/DeepSeek-V3.2  ->  encoding/test_input*.json, encoding/test_output*.txt
and the vendored official module models/inference/official_dsv32/encoding_dsv32.py.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from brain.core.model_loader import (
    decode_deepseek_v32,
    encode_deepseek_v32,
    official_encoding_module,
)

VECTORS = Path(__file__).resolve().parents[2] / "models" / "inference" / "official_dsv32"

pytestmark = pytest.mark.unit

ENCODE_CFG = dict(thinking_mode="thinking", drop_thinking=True, add_default_bos_token=True)


def _load(name: str):
    return json.loads((VECTORS / name).read_text(encoding="utf-8"))


def _gold(name: str) -> str:
    return (VECTORS / name).read_text(encoding="utf-8").strip()


def test_official_gold_prompt_with_tools():
    data = _load("test_input.json")
    messages = data["messages"]
    messages[0]["tools"] = data["tools"]
    prompt = encode_deepseek_v32(messages, **ENCODE_CFG)
    assert prompt == _gold("test_output.txt")
    # also byte-identical to the official function directly
    assert prompt == official_encoding_module().encode_messages(messages, **ENCODE_CFG)


def test_official_tool_call_roundtrip():
    data = _load("test_input.json")
    messages = data["messages"]
    messages[0]["tools"] = data["tools"]
    tool_call_message = messages[4]
    tool_call_prompt = encode_deepseek_v32([tool_call_message], context=messages[:4], **ENCODE_CFG)
    parsed = decode_deepseek_v32(tool_call_prompt, thinking_mode="thinking")
    parsed.pop("content")
    expected = copy.deepcopy(tool_call_message)
    for tc in expected["tool_calls"]:
        tc.pop("id")
    assert parsed == expected


def test_official_thinking_roundtrip():
    data = _load("test_input.json")
    messages = data["messages"]
    thinking_message = messages[-6]
    prompt = encode_deepseek_v32([thinking_message], context=messages[:-6], **ENCODE_CFG)
    parsed = decode_deepseek_v32(prompt, thinking_mode="thinking")
    parsed.pop("tool_calls")
    assert parsed == thinking_message


def test_official_search_vectors():
    wo = _load("test_input_search_wo_date.json")["messages"]
    assert encode_deepseek_v32(wo, **ENCODE_CFG) == _gold("test_output_search_wo_date.txt")

    wd = _load("test_input_search_w_date.json")["messages"]
    assert encode_deepseek_v32(wd, **ENCODE_CFG) == _gold("test_output_search_w_date.txt")


def test_chat_mode_markers():
    prompt = encode_deepseek_v32(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
        ],
        thinking_mode="chat",
    )
    assert prompt.startswith("<｜begin▁of▁sentence｜>")
    assert prompt == (
        "<｜begin▁of▁sentence｜>You are helpful."
        "<｜User｜>hi<｜Assistant｜></think>"
    )


def test_chat_mode_multi_turn_uses_end_of_sentence():
    prompt = encode_deepseek_v32(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "how are you"},
        ],
        thinking_mode="chat",
    )
    assert prompt == (
        "<｜begin▁of▁sentence｜>"
        "<｜User｜>hi<｜Assistant｜></think>hello<｜end▁of▁sentence｜>"
        "<｜User｜>how are you<｜Assistant｜></think>"
    )


def test_decode_plain_completion_without_eos_is_tolerated():
    parsed = decode_deepseek_v32("The answer is 4.", thinking_mode="chat")
    assert parsed["role"] == "assistant"
    assert parsed["content"] == "The answer is 4."


def test_invalid_thinking_mode_rejected():
    with pytest.raises(AssertionError):
        encode_deepseek_v32([{"role": "user", "content": "hi"}], thinking_mode="bogus")
