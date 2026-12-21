"""
Aethroxis Brain - DeepSeek message encoding helpers (inference-side re-export).

The canonical implementation lives in brain.core.model_loader so that both
the API layer and the providers share exactly one encoding.
"""
from brain.core.model_loader import encode_deepseek_v32, decode_deepseek_v32

__all__ = ["encode_deepseek_v32", "decode_deepseek_v32"]
