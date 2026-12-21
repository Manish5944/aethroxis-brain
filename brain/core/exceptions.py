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
    """Exception for model-related errors."""
    
    def __init__(self, message: str, model_name: str = "", **kwargs: Any):
        super().__init__(
            message=f"Model error: {message}" + (f" for model: {model_name}" if model_name else ""),
            error_code="MODEL_ERROR",
            **kwargs,
        )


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