"""Redis client lifecycle interface."""

from typing import Protocol


class RedisClientProvider(Protocol):
    """Expose an application-scoped Redis client."""

    async def get_client(self) -> object: ...

    async def close(self) -> None: ...
