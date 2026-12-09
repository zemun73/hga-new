"""Provider errors, classified so the router knows what to do with each."""

from __future__ import annotations


class ProviderError(Exception):
    """Base class. ``permanent`` errors are never retried on the same model."""

    permanent: bool = False

    def __init__(
        self, message: str, *, provider: str = "", status: int | None = None
    ) -> None:
        """Keep the provider and HTTP status with the message."""
        super().__init__(message)
        self.provider = provider
        self.status = status


class TransientError(ProviderError):
    """Timeout, connection failure, 408 or 5xx: may succeed later."""


class RateLimitedError(ProviderError):
    """429 or a quota answer. ``retry_after`` is seconds when the server said."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        status: int | None = 429,
        retry_after: float | None = None,
    ) -> None:
        """Keep the server's Retry-After, if any."""
        super().__init__(message, provider=provider, status=status)
        self.retry_after = retry_after


class AuthError(ProviderError):
    """401/403: the key is missing, wrong or revoked. Retrying cannot help."""

    permanent = True


class BadRequestError(ProviderError):
    """400/422: this request is wrong for this model (e.g. tools unsupported)."""

    permanent = True


class ModelGoneError(ProviderError):
    """404: the model id is not served (renamed, retired, free period over)."""

    permanent = True


class NoModelAvailableError(Exception):
    """Every candidate was skipped or failed; ``attempts`` says why."""

    def __init__(self, message: str, attempts: list | None = None) -> None:
        """Keep the attempt log for the audit and the user."""
        super().__init__(message)
        self.attempts = attempts or []
