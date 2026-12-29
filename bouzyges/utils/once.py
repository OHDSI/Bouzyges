"""\
Sharing of awaited work between concurrent callers.
"""

import asyncio
from collections.abc import Awaitable, Callable, Hashable
from typing import Any


class Once:
    """Await `make()` once per key: later and concurrent callers share it."""

    def __init__(self) -> None:
        self._tasks: dict[Hashable, asyncio.Task] = {}

    async def __call__(
        self, key: Hashable, make: Callable[[], Awaitable]
    ) -> Any:
        if key not in self._tasks:
            self._tasks[key] = asyncio.ensure_future(make())
        try:
            return await self._tasks[key]
        except BaseException:
            self._tasks.pop(key, None)  # Failures are not remembered
            raise
