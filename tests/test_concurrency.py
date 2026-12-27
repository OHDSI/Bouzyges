import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, mock

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.parameters import PARAMS


class TestWorkerConcurrency(IsolatedAsyncioTestCase):
    async def test_max_concurrent_workers_is_respected(self):
        running = peak = 0

        class FakeWorker:
            def __init__(self, idx, portrait, bouzyges):
                self.idx = idx

            async def run(self, report_progress):
                nonlocal running, peak
                running += 1
                peak = max(peak, running)
                await asyncio.sleep(0.01)
                running -= 1
                return self.idx

        bouzyges = Bouzyges.__new__(Bouzyges)
        bouzyges.logger = mock.Mock()
        bouzyges.portraits = dict.fromkeys(range(5))
        bouzyges.snomed = SimpleNamespace(async_client=mock.AsyncMock())

        with (
            mock.patch("bouzyges.core.bouzyges.BouzygesWorker", FakeWorker),
            mock.patch.object(PARAMS.api, "max_concurrent_workers", 2),
        ):
            self.assertTrue(await bouzyges._run(lambda *_: None))

        self.assertEqual(peak, 2)
        self.assertEqual(bouzyges.results, list(range(5)))
