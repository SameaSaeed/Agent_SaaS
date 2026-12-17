"""The task runner must not wait for abandoned parsing threads."""

import asyncio
import time

from worker.runtime import run_async


def test_run_async_returns_without_waiting_for_abandoned_threads():
    async def cancelled_parse() -> str:
        task = asyncio.ensure_future(asyncio.to_thread(time.sleep, 3))
        await asyncio.sleep(0.05)
        task.cancel()
        return "cancelled"

    started = time.monotonic()
    assert run_async(cancelled_parse()) == "cancelled"
    assert time.monotonic() - started < 1


def test_run_async_returns_results_and_can_run_again():
    async def value(n: int) -> int:
        return await asyncio.to_thread(lambda: n * 2)

    assert run_async(value(2)) == 4
    assert run_async(value(3)) == 6
