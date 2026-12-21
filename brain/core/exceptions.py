"""
Aethroxis Brain - Exceptions

Custom exceptions for the AI Brain system.
"""

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


class BrainError(Exception):
    """Base exception for all Brain-related errors."""
    
    def __init__(self, message: str, error_code: str = "BRAIN_ERROR", details: Any = None):
        self.message = message
        self.error_code = error_code
        self.details = details
        super().__init__(self.message)


class ModelError(BrainError):
    """Exception for model-related errors.

    ``retryable``/``accepted`` mirror ``ProviderError`` so callers (for example
    the orchestration step retry loop) never retry a request that the backend
    already accepted or rejected for a non-transient reason.
    """

    def __init__(self, message: str, model_name: str = "", **kwargs: Any):
        retryable = kwargs.pop("retryable", True)
        accepted = kwargs.pop("accepted", False)
        super().__init__(
            message=f"Model error: {message}" + (f" for model: {model_name}" if model_name else ""),
            error_code=kwargs.pop("error_code", "MODEL_ERROR"),
            details=kwargs.pop("details", None),
            **kwargs,
        )
        self.accepted = bool(accepted)
        self.retryable = bool(retryable) and not self.accepted


class RetrievalError(BrainError):
    """Exception for knowledge retrieval errors."""
    
    def __init__(self, message: str, query: str = "", domain: str = "", **kwargs: Any):
        super().__init__(
            message=f"Retrieval error: {message}",
            error_code="RETRIEVAL_ERROR",
            details={"query": query, "domain": domain},
        )


class ConfigurationError(BrainError):
    """Exception for configuration errors."""
    
    def __init__(self, message: str, **kwargs: Any):
        super().__init__(message=f"Configuration error: {message}", error_code="CONFIG_ERROR", **kwargs)


class AuthenticationError(BrainError):
    """Exception for authentication errors."""
    
    def __init__(self, message: str = "Authentication failed", **kwargs: Any):
        super().__init__(message=f"Authentication error: {message}", error_code="AUTH_ERROR", **kwargs)


class TenantIsolationError(BrainError):
    """Exception for tenant isolation violations."""
    
    def __init__(self, message: str, tenant_id: str = "", **kwargs: Any):
        super().__init__(
            message=f"Tenant isolation error: {message}",
            error_code="TENANT_ISOLATION_ERROR",
            details={"tenant_id": tenant_id},
        )


class InsufficientContextError(BrainError):
    """Exception when insufficient context is available for answering."""
    
    def __init__(self, question: str, available_domains: list = None, **kwargs: Any):
        super().__init__(
            message=f"Insufficient context to answer: {question}",
            error_code="INSUFFICIENT_CONTEXT",
            details={
                "question": question,
                "available_domains": available_domains or [],
            },
        )


class StorageError(BrainError):
    """Raised when the metadata database cannot complete an operation."""

    def __init__(self, message: str, **kwargs: Any):
        super().__init__(message=message, error_code="STORAGE_ERROR", **kwargs)


class VectorStoreError(BrainError):
    """Raised when the vector store cannot complete an operation."""

    def __init__(self, message: str, **kwargs: Any):
        super().__init__(message=message, error_code="VECTOR_STORE_ERROR", **kwargs)


class EmbeddingError(BrainError):
    """Raised when an embedding backend fails or returns an invalid vector."""

    def __init__(self, message: str, **kwargs: Any):
        super().__init__(message=message, error_code="EMBEDDING_ERROR", **kwargs)


class DocumentParseError(BrainError):
    """Raised when a document cannot be parsed or is empty/corrupt."""

    def __init__(self, message: str, **kwargs: Any):
        super().__init__(message=message, error_code="PARSE_ERROR", **kwargs)


class ConversationNotFoundError(BrainError):
    """Conversation does not exist or belongs to another tenant."""

    def __init__(self, message: str = "conversation not found", **kwargs: Any):
        super().__init__(message=message, error_code="CONVERSATION_NOT_FOUND", **kwargs)