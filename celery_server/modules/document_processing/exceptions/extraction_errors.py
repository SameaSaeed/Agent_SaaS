"""Document-processing exceptions."""


class ExtractionError(ValueError):
    """Base class for document extraction errors."""


class UnsupportedDocumentTypeError(ExtractionError):
    """Raised when no extractor supports the provided document type."""


class StorageAccessError(ExtractionError):
    """Raised when the configured storage adapter fails."""
