import asyncio
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, mock

from frozendict import frozendict

from bouzyges.core.bouzyges import Bouzyges
from bouzyges.history import History
from bouzyges.models import SemanticPortrait
from bouzyges.parameters import PARAMS


class TestWorkerConcurrency(IsolatedAsyncioTestCase):
    async def test_max_concurrent_workers_is_respected(self):
        running = peak = 0

        class FakeWorker:
            def __init__(self, idx, portrait, bouzyges):
                self.idx = idx
                self.portrait = SimpleNamespace(job_id=portrait)

            async def run(self, report_progress):
                nonlocal running, peak
                running += 1
                peak = max(peak, running)
                await asyncio.sleep(0.01)
                running -= 1
                return self.idx

        bouzyges = Bouzyges.__new__(Bouzyges)
        bouzyges.logger = mock.Mock()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        bouzyges.run_dir = directory.name
        bouzyges.history = History()
        bouzyges._record_start = mock.AsyncMock()
        bouzyges._record_done = mock.AsyncMock()
        bouzyges.resume = None
        bouzyges.portraits = {i: i for i in range(5)}
        bouzyges.snomed = SimpleNamespace(async_client=mock.AsyncMock())

        with (
            mock.patch("bouzyges.core.bouzyges.BouzygesWorker", FakeWorker),
            mock.patch.object(PARAMS.run, "max_concurrent_workers", 2),
        ):
            self.assertTrue(await bouzyges._run(lambda *_: None))

        self.assertEqual(peak, 2)
        self.assertEqual(bouzyges.results, list(range(5)))


class TestJobs(TestCase):
    @staticmethod
    def portrait(vocab="A", code="1", term="Gout", context=()):
        return SemanticPortrait(
            term, context, frozendict(vocab=vocab, code=code)
        )

    def jobs(self, *portraits) -> list:
        job = Bouzyges(mock.Mock(), mock.Mock(), portraits, run_dir="")
        return list(job.portraits.values())

    def test_rows_sharing_a_term_are_separate_jobs(self):
        rows = [
            self.portrait(),
            self.portrait(vocab="B"),
            self.portrait(code="2"),
            self.portrait(context=("left",)),
        ]
        self.assertEqual(self.jobs(*rows), rows)

    def test_exact_duplicate_runs_once_with_a_warning(self):
        first = self.portrait()
        with self.assertLogs("Bouzyges", "WARNING") as logs:
            self.assertEqual(self.jobs(first, self.portrait()), [first])
        self.assertIn("Duplicate input row", logs.output[0])
