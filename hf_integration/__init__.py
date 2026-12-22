"""Aethroxis Brain <-> Hugging Face integration package.

Exports the five HF systems plus the real MCP/Hub clients, the universal
connector manager and the Brain bridge. ``create_hf_manager`` wires everything
to the existing ``EmbeddingService`` and shared ``VectorStore`` without
replacing any existing Brain component.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from hf_integration.base import HFModule
from hf_integration.brain_bridge import HFBrainBridge, detect_intent
from hf_integration.connector_manager import (
    REQUIRED_SYSTEMS,
    UniversalConnectorManager,
)
from hf_integration.dataset_discovery import DatasetDiscovery
from hf_integration.dataset_ingestion import DatasetIngestion
from hf_integration.hub_client import HubClient
from hf_integration.knowledge_retrieval import KnowledgeRetrieval
from hf_integration.mcp_client import MCPClient, MCPError
from hf_integration.model_discovery import ModelDiscovery
from hf_integration.paths import ensure_hf_dirs, resolve_hf_dirs
from hf_integration.registry import SystemRegistry
from hf_integration.training_pipeline import TrainingPipeline

__all__ = [
    "DatasetDiscovery",
    "DatasetIngestion",
    "HFBrainBridge",
    "HFModule",
    "HubClient",
    "KnowledgeRetrieval",
    "MCPClient",
    "MCPError",
    "ModelDiscovery",
    "REQUIRED_SYSTEMS",
    "SystemRegistry",
    "TrainingPipeline",
    "UniversalConnectorManager",
    "create_hf_manager",
    "detect_intent",
    "ensure_hf_dirs",
    "resolve_hf_dirs",
]


def create_hf_manager(settings: Any, *, embedder: Any, vectors: Any,
                      initialize: bool = True) -> UniversalConnectorManager:
    """Build the real HF integration around existing Brain services.

    No network calls happen during construction. ``manager.connect_mcp()`` (or
    ``initialize_network()``) performs the real MCP handshake + tools/list.
    """
    dirs = ensure_hf_dirs(settings)
    token = str(getattr(settings, "hf_token", "") or "").strip()
    secrets = (token,) if token else ()
    primary_url = str(getattr(settings, "hf_mcp_url", "") or "").strip()
    fallback_url = None
    if (
        not token
        and bool(getattr(settings, "hf_mcp_anonymous_fallback", True))
        and "huggingface.co/mcp" in primary_url
        and ("login" in primary_url.lower())
    ):
        fallback_url = "https://huggingface.co/mcp"
    log_dir = str(Path(dirs["hf_logs_dir"]) / "mcp")
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    mcp = MCPClient(
        primary_url,
        token=token,
        timeout=float(getattr(settings, "hf_mcp_timeout_seconds", 30.0) or 30.0),
        connect_timeout=float(getattr(settings, "hf_mcp_connect_timeout_seconds", 10.0) or 10.0),
        max_retries=int(getattr(settings, "hf_mcp_max_retries", 2) or 2),
        anonymous_fallback_url=fallback_url,
        log_dir=log_dir,
    )
    hub = HubClient(
        token=token,
        timeout=float(getattr(settings, "hf_http_timeout_seconds", 30.0) or 30.0),
        max_retries=int(getattr(settings, "hf_mcp_max_retries", 2) or 2),
    )
    model_discovery = ModelDiscovery(settings, hub, mcp=mcp, secrets=secrets)
    dataset_discovery = DatasetDiscovery(settings, hub, mcp=mcp, secrets=secrets)
    dataset_ingestion = DatasetIngestion(
        settings, hub, discovery=dataset_discovery, secrets=secrets
    )
    knowledge_retrieval = KnowledgeRetrieval(
        settings, dataset_ingestion, embedder, vectors, secrets=secrets
    )
    training_pipeline = TrainingPipeline(
        settings,
        hub,
        model_discovery=model_discovery,
        dataset_discovery=dataset_discovery,
        ingestion=dataset_ingestion,
        secrets=secrets,
    )
    manager = UniversalConnectorManager(
        settings,
        mcp=mcp,
        hub=hub,
        model_discovery=model_discovery,
        dataset_discovery=dataset_discovery,
        dataset_ingestion=dataset_ingestion,
        knowledge_retrieval=knowledge_retrieval,
        training_pipeline=training_pipeline,
    )
    if initialize:
        manager.initialize()
    return manager
