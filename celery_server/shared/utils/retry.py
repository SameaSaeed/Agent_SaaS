"""Small async retry helper for transient provider/network failures."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx

T = TypeVar("T")

RETRYABLE_TIMEOUTS = (TimeoutError, httpx.TimeoutException, httpx.TransportError)


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    retry_on: tuple[type[BaseException], ...] = RETRYABLE_TIMEOUTS,
    operation_name: str,
    logger: logging.Logger,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.5,
    context: dict[str, object] | None = None,
) -> T:
    """Retry a transient async operation, then re-raise its final exception.

    ``max_attempts`` includes the initial attempt. Delays grow exponentially
    (0.5s, 1s by default). Exceptions are inspected through their ``__cause__``
    chain so wrapped provider timeouts are retried without retrying other errors.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(1, max_attempts + 1):
        try:
            return await operation()
        except Exception as exc:
            root_cause: BaseException = exc
            while root_cause.__cause__ is not None:
                root_cause = root_cause.__cause__
            cause: BaseException | None = exc
            is_retryable = False
            while cause is not None:
                if isinstance(cause, retry_on) or "timeout" in type(cause).__name__.casefold():
                    is_retryable = True
                    break
                cause = cause.__cause__
            if not is_retryable:
                raise
            if attempt == max_attempts:
                log_context = {
                    "operation": operation_name,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "root_cause_type": type(root_cause).__name__,
                    "root_cause_message": str(root_cause),
                }
                if context:
                    log_context.update(context)
                logger.exception(
                    "Transient operation failed after retries",
                    extra=log_context,
                )
                raise
            delay = base_delay_seconds * (2 ** (attempt - 1))
            log_context = {
                "operation": operation_name,
                "attempt": attempt,
                "max_attempts": max_attempts,
                "retry_delay_seconds": delay,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "root_cause_type": type(root_cause).__name__,
                "root_cause_message": str(root_cause),
            }
            if context:
                log_context.update(context)
            logger.warning(
                "Transient operation failed; retrying",
                extra=log_context,
                exc_info=True,
            )
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable retry state")