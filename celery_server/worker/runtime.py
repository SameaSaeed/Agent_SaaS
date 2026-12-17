"""Run a task's async code without letting leftover threads block the worker."""

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def run_async(coroutine: Coroutine[Any, Any, T]) -> T:
    """Like ``asyncio.run`` but does not wait for the default thread pool.

    Parsing runs in threads (``asyncio.to_thread``) and a thread cannot be
    stopped. When a job is cancelled mid-parse, ``asyncio.run`` would wait for
    that thread to finish (minutes for a large PDF) and the worker could not take
    the next job. Here the loop closes and the abandoned thread finishes in the
    background; its result is discarded.
    """
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coroutine)
    finally:
        try:
            pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()  # shuts the thread pool down with wait=False
