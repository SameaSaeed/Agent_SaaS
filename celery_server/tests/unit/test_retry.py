"""Tests for transient async retry behavior."""

import asyncio
import logging

import httpx
import pytest

from shared.utils.retry import retry_async


def test_retry_async_retries_timeout_then_returns_result():
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpx.ConnectTimeout("temporary timeout")
        return "ok"

    result = asyncio.run(
        retry_async(
            operation,
            operation_name="test_operation",
            logger=logging.getLogger("test.retry"),
            base_delay_seconds=0,
        )
    )

    assert result == "ok"
    assert attempts == 3


def test_retry_async_does_not_retry_non_timeout_errors():
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        asyncio.run(
            retry_async(
                operation,
                operation_name="test_operation",
                logger=logging.getLogger("test.retry"),
                base_delay_seconds=0,
            )
        )

    assert attempts == 1


def test_retry_async_retries_wrapped_timeout():
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            try:
                raise httpx.ReadTimeout("slow read")
            except httpx.TimeoutException as exc:
                raise RuntimeError("provider wrapped timeout") from exc
        return "ok"

    result = asyncio.run(
        retry_async(
            operation,
            operation_name="test_operation",
            logger=logging.getLogger("test.retry"),
            base_delay_seconds=0,
        )
    )

    assert result == "ok"
    assert attempts == 2


def test_retry_async_retries_connection_errors():
    attempts = 0

    async def operation():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpx.ConnectError("connection refused")
        return "ok"

    result = asyncio.run(
        retry_async(
            operation,
            operation_name="test_connection",
            logger=logging.getLogger("test.retry"),
            base_delay_seconds=0,
        )
    )

    assert result == "ok"
    assert attempts == 3
