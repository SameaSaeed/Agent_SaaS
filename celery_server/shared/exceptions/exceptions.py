"""Canonical application exceptions."""


class ApplicationError(Exception):
    pass


class AuthenticationError(ApplicationError):
    pass


class AuthorizationError(ApplicationError):
    pass


class TenantIsolationError(AuthorizationError):
    pass


class ResourceNotFoundError(ApplicationError):
    pass


class ConfigurationError(ApplicationError):
    pass


class ProviderError(ApplicationError):
    pass
