"""Aethroxis Brain - configuration (environment driven)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def load_dotenv_file(path: Optional[Path] = None) -> int:
    """Load KEY=VALUE lines from `.env` into os.environ.

    Existing environment variables always win, so shell/CI overrides work.
    Returns the number of variables that were set. Never logs values.
    """
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return 0
    count = 0
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            count += 1
    return count


@dataclass
class Settings:
    # --- local inference (llama.cpp / Ollama / vLLM on this machine) ---
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_model: str = "local-model"
    llm_api_key: str = ""

    # --- embeddings (llama.cpp --embeddings server, optional) ---
    embed_base_url: str = "http://127.0.0.1:8081/v1"
    embed_model: str = "multilingual-e5-small"
    embed_dim: int = 384

    # --- DeepSeek-V3.2 target (hosted or self-hosted vLLM/SGLang) ---
    deepseek_api_base: str = "https://api.deepseek.com/v1"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"
    deepseek_self_hosted: bool = False

    # --- storage ---
    data_dir: str = str(PROJECT_ROOT / "databases")
    vector_dir: str = str(PROJECT_ROOT / "databases" / "vector_database")
    metadata_db: str = str(PROJECT_ROOT / "databases" / "metadata.db")
    documents_root: str = str(PROJECT_ROOT / "knowledge_domains")

    # --- server ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    # --- security ---
    api_key: str = ""                 # empty => local dev, auth disabled
    rate_limit_per_minute: int = 60
    max_upload_mb: int = 20
    audit_log: str = str(PROJECT_ROOT / "logs" / "audit.jsonl")

    # --- conversation ---
    max_history_messages: int = 16
    max_context_tokens: int = 3000

    # --- retrieval ---
    retrieval_top_k: int = 6
    retrieval_candidates: int = 24

    domains: tuple = ("coding", "code_editing", "cybersecurity")

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv_file()
        s = cls()
        s.llm_base_url = os.getenv("LLM_BASE_URL", s.llm_base_url)
        s.llm_model = os.getenv("LLM_MODEL", s.llm_model)
        s.llm_api_key = os.getenv("LLM_API_KEY", s.llm_api_key)
        s.embed_base_url = os.getenv("EMBED_BASE_URL", s.embed_base_url)
        s.embed_model = os.getenv("EMBED_MODEL", s.embed_model)
        s.embed_dim = _int("EMBED_DIM", s.embed_dim)
        s.deepseek_api_base = os.getenv("DEEPSEEK_API_BASE", s.deepseek_api_base)
        s.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", s.deepseek_api_key)
        s.deepseek_model = os.getenv("DEEPSEEK_MODEL", s.deepseek_model)
        s.deepseek_self_hosted = _bool("DEEPSEEK_SELF_HOSTED", s.deepseek_self_hosted)
        s.data_dir = os.getenv("DATA_DIR", s.data_dir)
        s.vector_dir = os.getenv("VECTOR_DIR", s.vector_dir)
        s.metadata_db = os.getenv("METADATA_DB", s.metadata_db)
        s.documents_root = os.getenv("DOCUMENTS_ROOT", s.documents_root)
        s.api_host = os.getenv("API_HOST", s.api_host)
        s.api_port = _int("API_PORT", s.api_port)
        s.debug = _bool("API_DEBUG", s.debug)
        s.api_key = os.getenv("API_SECRET_KEY", s.api_key)
        s.rate_limit_per_minute = _int("RATE_LIMIT_PER_MINUTE", s.rate_limit_per_minute)
        s.max_upload_mb = _int("MAX_UPLOAD_MB", s.max_upload_mb)
        s.audit_log = os.getenv("AUDIT_LOG", s.audit_log)
        s.max_history_messages = _int("MAX_CONVERSATION_HISTORY", s.max_history_messages)
        s.max_context_tokens = _int("MAX_CONTEXT_TOKENS", s.max_context_tokens)
        s.retrieval_top_k = _int("RETRIEVAL_TOP_K", s.retrieval_top_k)
        s.retrieval_candidates = _int("RETRIEVAL_CANDIDATES", s.retrieval_candidates)
        return s


_settings: Optional[Settings] = None


def get_settings(reload: bool = False) -> Settings:
    global _settings
    if _settings is None or reload:
        _settings = Settings.from_env()
    return _settings
