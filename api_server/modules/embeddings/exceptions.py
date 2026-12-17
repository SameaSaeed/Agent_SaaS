"""Embedding-specific exceptions."""


class EmbeddingError(ValueError):
    """Base exception for all embedding-related failures."""


class UnsupportedProviderError(EmbeddingError):
    """Raised when a configured provider is not registered."""


class ProviderConfigurationError(EmbeddingError):
    """Raised when a provider cannot be initialized."""


class ProviderRuntimeError(EmbeddingError):
    """Raised when a provider fails during embedding calls."""
