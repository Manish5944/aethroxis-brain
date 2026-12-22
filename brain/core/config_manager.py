"""Aethroxis Brain - configuration (environment driven).

All runtime configuration comes from environment variables, optionally loaded
from `.env` (existing process environment always wins). No secrets are ever
logged. Optional features degrade explicitly and are reported by `/health`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _csv(name: str, default: str = "") -> Tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(p.strip() for p in raw.split(",") if p.strip())


def _parse_tenant_keys(raw: str) -> Tuple[str, ...]:
    """Parse ``tenant=key,tenant2=key2`` into validated entries."""
    entries: List[str] = []
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        tenant, _, key = item.partition("=")
        tenant, key = tenant.strip(), key.strip()
        if tenant and key and all(c.isalnum() or c in "_-" for c in tenant) and len(tenant) <= 40:
            entries.append(f"{tenant}={key}")
    return tuple(entries)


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

    # --- optional generic remote OpenAI-compatible provider ---
    remote_llm_base_url: str = ""
    remote_llm_model: str = ""
    remote_llm_api_key: str = ""

    # --- embeddings (llama.cpp --embeddings server, optional) ---
    embed_base_url: str = "http://127.0.0.1:8081/v1"
    embed_model: str = "multilingual-e5-small"
    embed_dim: int = 384
    embed_timeout: float = 30.0
    embed_retry_seconds: float = 30.0

    # --- DeepSeek-V3.2 target (hosted or self-hosted vLLM/SGLang) ---
    deepseek_api_base: str = "https://api.deepseek.com/v1"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"
    deepseek_self_hosted: bool = False

    # --- provider routing ---
    provider_priority: Tuple[str, ...] = ()  # empty => default order
    provider_timeout: float = 120.0
    provider_health_timeout: float = 5.0
    provider_max_retries: int = 0

    # --- model profiles ---
    default_profile: str = "general"

    # --- storage ---
    data_dir: str = str(PROJECT_ROOT / "databases")
    vector_dir: str = str(PROJECT_ROOT / "databases" / "vector_database")
    metadata_db: str = str(PROJECT_ROOT / "databases" / "metadata.db")
    documents_root: str = str(PROJECT_ROOT / "knowledge_domains")
    models_dir: str = str(PROJECT_ROOT / "infrastructure" / "models")
    projects_dir: str = ""
    user_memory_path: str = ""
    working_context_path: str = ""

    # --- server ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    debug: bool = False
    cors_origins: Tuple[str, ...] = ("http://127.0.0.1:8000", "http://localhost:8000")

    # --- security ---
    api_key: str = ""                 # empty => local dev, auth disabled
    tenant_api_keys: Tuple[str, ...] = ()  # entries "tenant=key"
    allow_tenant_header: bool = True
    require_auth_non_local: bool = True
    rate_limit_per_minute: int = 60
    max_upload_mb: int = 20
    max_request_bytes: int = 2 * 1024 * 1024
    request_timeout_seconds: float = 240.0
    audit_log: str = str(PROJECT_ROOT / "logs" / "audit.jsonl")

    # --- conversation / context ---
    max_history_messages: int = 16
    max_context_tokens: int = 3000
    summarize_after_messages: int = 12
    summary_max_tokens: int = 160

    # --- retrieval ---
    retrieval_top_k: int = 6
    retrieval_candidates: int = 24
    min_vector_score: float = 0.15
    reranker: str = "lexical"          # "lexical" | "none"
    rerank_alpha: float = 0.25

    # --- reasoning orchestration ---
    reasoning_mode: str = "auto"       # "auto" | "off" | "always"
    max_subtasks: int = 3
    max_step_retries: int = 1
    planning_max_tokens: int = 280
    planning_timeout_seconds: float = 45.0

    # --- Hugging Face integration ---
    hf_token: str = ""                 # never logged or returned to clients
    hf_mcp_url: str = "https://huggingface.co/mcp?login"
    hf_mcp_anonymous_fallback: bool = True
    hf_mcp_timeout_seconds: float = 30.0
    hf_mcp_max_retries: int = 2
    hf_mcp_connect_timeout_seconds: float = 10.0
    hf_http_timeout_seconds: float = 30.0
    hf_dataset_cache_dir: str = str(PROJECT_ROOT / "databases" / "hf" / "cache" / "datasets")
    hf_model_cache_dir: str = str(PROJECT_ROOT / "databases" / "hf" / "cache" / "models")
    hf_embedding_storage_dir: str = str(PROJECT_ROOT / "databases" / "hf" / "knowledge")
    hf_ingestion_storage_dir: str = str(PROJECT_ROOT / "databases" / "hf" / "ingestion")
    hf_training_storage_dir: str = str(PROJECT_ROOT / "databases" / "hf" / "training")
    hf_logs_dir: str = str(PROJECT_ROOT / "databases" / "hf" / "logs")
    training_enabled: bool = False
    training_require_approval: bool = True
    ingestion_streaming: bool = True
    ingestion_max_records: int = 1000
    ingestion_batch_size: int = 100
    ingestion_max_field_chars: int = 20000
    ingestion_max_record_bytes: int = 256 * 1024
    ingestion_max_export_mb: int = 512
    ingestion_max_memory_mb: int = 1024
    hf_download_approval_mb: int = 500
    hf_retrieval_top_k: int = 5
    hf_min_vector_score: float = 0.05
    hf_brain_enabled: bool = True
    hf_brain_retrieval_auto: bool = True

    domains: tuple = ("coding", "code_editing", "cybersecurity")

    # ---------------- derived paths ----------------
    @property
    def effective_projects_dir(self) -> str:
        return self.projects_dir or str(Path(self.data_dir) / "projects")

    @property
    def effective_user_memory_path(self) -> str:
        return self.user_memory_path or str(Path(self.data_dir) / "user_memory.json")

    @property
    def effective_working_context_path(self) -> str:
        return self.working_context_path or str(Path(self.data_dir) / "working_context.json")

    @property
    def cors_origins_list(self) -> List[str]:
        return [o for o in self.cors_origins if o]

    # ---------------- security helpers ----------------
    @property
    def is_loopback_host(self) -> bool:
        host = (self.api_host or "").strip().lower()
        return host in ("127.0.0.1", "localhost", "::1", "") or host.startswith("127.")

    def tenant_key_map(self) -> Dict[str, str]:
        """Return ``{api_key: tenant}`` for configured per-tenant keys."""
        out: Dict[str, str] = {}
        for entry in self.tenant_api_keys:
            tenant, sep, key = entry.partition("=")
            if sep and tenant and key:
                out[key] = tenant
        return out

    @property
    def auth_mode(self) -> str:
        if self.tenant_key_map():
            return "tenant-api-keys"
        if self.api_key:
            return "single-api-key"
        return "disabled"

    def security_warnings(self) -> List[str]:
        """Non-fatal security notes shown in /health and logs."""
        warnings: List[str] = []
        if self.auth_mode == "disabled":
            warnings.append(
                "API authentication is disabled (no API_SECRET_KEY / TENANT_API_KEYS) - "
                "local development only; do not expose this server."
            )
        if "*" in self.cors_origins:
            warnings.append("CORS allows every origin (*) - restrict CORS_ORIGINS in production.")
        if self.auth_mode == "single-api-key" and self.allow_tenant_header:
            warnings.append(
                "Tenant isolation uses the client-supplied X-Tenant-Id header with a shared "
                "API key; configure TENANT_API_KEYS for authenticated per-tenant isolation."
            )
        if self.api_key and len(self.api_key) < 16:
            warnings.append("API_SECRET_KEY is shorter than 16 characters.")
        return warnings

    def security_errors(self) -> List[str]:
        """Fatal configuration errors that make remote exposure unsafe."""
        errors: List[str] = []
        if (not self.is_loopback_host) and self.require_auth_non_local and self.auth_mode == "disabled":
            errors.append(
                f"Refusing to serve on non-local host '{self.api_host}' without authentication: "
                "set API_SECRET_KEY or TENANT_API_KEYS, or bind API_HOST=127.0.0.1."
            )
        return errors

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv_file()
        s = cls()
        s.llm_base_url = os.getenv("LLM_BASE_URL", s.llm_base_url)
        s.llm_model = os.getenv("LLM_MODEL", s.llm_model)
        s.llm_api_key = os.getenv("LLM_API_KEY", s.llm_api_key)
        s.remote_llm_base_url = os.getenv("REMOTE_LLM_BASE_URL", s.remote_llm_base_url)
        s.remote_llm_model = os.getenv("REMOTE_LLM_MODEL", s.remote_llm_model)
        s.remote_llm_api_key = os.getenv("REMOTE_LLM_API_KEY", s.remote_llm_api_key)
        s.embed_base_url = os.getenv("EMBED_BASE_URL", s.embed_base_url)
        s.embed_model = os.getenv("EMBED_MODEL", s.embed_model)
        s.embed_dim = _int("EMBED_DIM", s.embed_dim)
        s.embed_timeout = _float("EMBED_TIMEOUT", s.embed_timeout)
        s.embed_retry_seconds = _float("EMBED_RETRY_SECONDS", s.embed_retry_seconds)
        s.deepseek_api_base = os.getenv("DEEPSEEK_API_BASE", s.deepseek_api_base)
        s.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", s.deepseek_api_key)
        s.deepseek_model = os.getenv("DEEPSEEK_MODEL", s.deepseek_model)
        s.deepseek_self_hosted = _bool("DEEPSEEK_SELF_HOSTED", s.deepseek_self_hosted)
        s.provider_priority = _csv("PROVIDER_PRIORITY")
        s.provider_timeout = _float("PROVIDER_TIMEOUT", s.provider_timeout)
        s.provider_health_timeout = _float("PROVIDER_HEALTH_TIMEOUT", s.provider_health_timeout)
        s.provider_max_retries = _int("PROVIDER_MAX_RETRIES", s.provider_max_retries)
        s.default_profile = os.getenv("DEFAULT_PROFILE", s.default_profile)
        s.data_dir = os.getenv("DATA_DIR", s.data_dir)
        s.vector_dir = os.getenv("VECTOR_DIR", s.vector_dir)
        s.metadata_db = os.getenv("METADATA_DB", s.metadata_db)
        s.documents_root = os.getenv("DOCUMENTS_ROOT", s.documents_root)
        s.models_dir = os.getenv("MODELS_DIR", s.models_dir)
        s.projects_dir = os.getenv("PROJECTS_DIR", s.projects_dir)
        s.user_memory_path = os.getenv("USER_MEMORY_PATH", s.user_memory_path)
        s.working_context_path = os.getenv("WORKING_CONTEXT_PATH", s.working_context_path)
        s.api_host = os.getenv("API_HOST", s.api_host)
        s.api_port = _int("API_PORT", s.api_port)
        s.debug = _bool("API_DEBUG", s.debug)
        cors = os.getenv("CORS_ORIGINS", "")
        if cors:
            s.cors_origins = _csv("CORS_ORIGINS")
        else:
            s.cors_origins = (
                f"http://127.0.0.1:{s.api_port}",
                f"http://localhost:{s.api_port}",
            )
        s.api_key = os.getenv("API_SECRET_KEY", s.api_key)
        s.tenant_api_keys = _parse_tenant_keys(os.getenv("TENANT_API_KEYS", ""))
        s.allow_tenant_header = _bool("ALLOW_TENANT_HEADER", s.allow_tenant_header)
        s.require_auth_non_local = _bool("REQUIRE_AUTH_NON_LOCAL", s.require_auth_non_local)
        s.rate_limit_per_minute = _int("RATE_LIMIT_PER_MINUTE", s.rate_limit_per_minute)
        s.max_upload_mb = _int("MAX_UPLOAD_MB", s.max_upload_mb)
        s.max_request_bytes = _int("MAX_REQUEST_BYTES", s.max_request_bytes)
        s.request_timeout_seconds = _float("REQUEST_TIMEOUT_SECONDS", s.request_timeout_seconds)
        s.audit_log = os.getenv("AUDIT_LOG", s.audit_log)
        s.max_history_messages = _int("MAX_CONVERSATION_HISTORY", s.max_history_messages)
        s.max_context_tokens = _int("MAX_CONTEXT_TOKENS", s.max_context_tokens)
        s.summarize_after_messages = _int("SUMMARIZE_AFTER_MESSAGES", s.summarize_after_messages)
        s.summary_max_tokens = _int("SUMMARY_MAX_TOKENS", s.summary_max_tokens)
        s.retrieval_top_k = _int("RETRIEVAL_TOP_K", s.retrieval_top_k)
        s.retrieval_candidates = _int("RETRIEVAL_CANDIDATES", s.retrieval_candidates)
        s.min_vector_score = _float("MIN_VECTOR_SCORE", s.min_vector_score)
        s.reranker = os.getenv("RERANKER", s.reranker).strip().lower()
        s.rerank_alpha = _float("RERANK_ALPHA", s.rerank_alpha)
        s.reasoning_mode = os.getenv("REASONING_MODE", s.reasoning_mode).strip().lower()
        s.max_subtasks = _int("MAX_SUBTASKS", s.max_subtasks)
        s.max_step_retries = _int("MAX_STEP_RETRIES", s.max_step_retries)
        s.planning_max_tokens = _int("PLANNING_MAX_TOKENS", s.planning_max_tokens)
        s.planning_timeout_seconds = _float("PLANNING_TIMEOUT_SECONDS", s.planning_timeout_seconds)
        # Hugging Face integration (secrets are read from env only, never logged).
        s.hf_token = (
            os.getenv("HF_TOKEN", "")
            or os.getenv("HUGGING_FACE_HUB_TOKEN", "")
            or s.hf_token
        ).strip()
        s.hf_mcp_url = os.getenv("HF_MCP_URL", s.hf_mcp_url)
        s.hf_mcp_anonymous_fallback = _bool("HF_MCP_ANONYMOUS_FALLBACK", s.hf_mcp_anonymous_fallback)
        s.hf_mcp_timeout_seconds = _float("HF_MCP_TIMEOUT_SECONDS", s.hf_mcp_timeout_seconds)
        s.hf_mcp_max_retries = _int("HF_MCP_MAX_RETRIES", s.hf_mcp_max_retries)
        s.hf_mcp_connect_timeout_seconds = _float(
            "HF_MCP_CONNECT_TIMEOUT_SECONDS", s.hf_mcp_connect_timeout_seconds
        )
        s.hf_http_timeout_seconds = _float("HF_HTTP_TIMEOUT_SECONDS", s.hf_http_timeout_seconds)
        s.hf_dataset_cache_dir = os.getenv("HF_DATASET_CACHE_DIR", s.hf_dataset_cache_dir)
        s.hf_model_cache_dir = os.getenv("HF_MODEL_CACHE_DIR", s.hf_model_cache_dir)
        s.hf_embedding_storage_dir = os.getenv(
            "HF_EMBEDDING_STORAGE_DIR", s.hf_embedding_storage_dir
        )
        s.hf_ingestion_storage_dir = os.getenv(
            "HF_INGESTION_STORAGE_DIR", s.hf_ingestion_storage_dir
        )
        s.hf_training_storage_dir = os.getenv(
            "HF_TRAINING_STORAGE_DIR", s.hf_training_storage_dir
        )
        s.hf_logs_dir = os.getenv("HF_LOGS_DIR", s.hf_logs_dir)
        s.training_enabled = _bool("TRAINING_ENABLED", s.training_enabled)
        s.training_require_approval = _bool(
            "TRAINING_REQUIRE_APPROVAL", s.training_require_approval
        )
        s.ingestion_streaming = _bool("INGESTION_STREAMING", s.ingestion_streaming)
        s.ingestion_max_records = _int("INGESTION_MAX_RECORDS", s.ingestion_max_records)
        s.ingestion_batch_size = _int("INGESTION_BATCH_SIZE", s.ingestion_batch_size)
        s.ingestion_max_field_chars = _int(
            "INGESTION_MAX_FIELD_CHARS", s.ingestion_max_field_chars
        )
        s.ingestion_max_record_bytes = _int(
            "INGESTION_MAX_RECORD_BYTES", s.ingestion_max_record_bytes
        )
        s.ingestion_max_export_mb = _int("INGESTION_MAX_EXPORT_MB", s.ingestion_max_export_mb)
        s.ingestion_max_memory_mb = _int("INGESTION_MAX_MEMORY_MB", s.ingestion_max_memory_mb)
        s.hf_download_approval_mb = _int("HF_DOWNLOAD_APPROVAL_MB", s.hf_download_approval_mb)
        s.hf_retrieval_top_k = _int("HF_RETRIEVAL_TOP_K", s.hf_retrieval_top_k)
        s.hf_min_vector_score = _float("HF_MIN_VECTOR_SCORE", s.hf_min_vector_score)
        s.hf_brain_enabled = _bool("HF_BRAIN_ENABLED", s.hf_brain_enabled)
        s.hf_brain_retrieval_auto = _bool("HF_BRAIN_RETRIEVAL_AUTO", s.hf_brain_retrieval_auto)
        return s


_settings: Optional[Settings] = None


def get_settings(reload: bool = False) -> Settings:
    global _settings
    if _settings is None or reload:
        _settings = Settings.from_env()
    return _settings
