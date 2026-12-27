"""Bounds of the retries around every request."""

import datetime
import email.utils
import unittest
from unittest import mock

import httpx2
import openai

from bouzyges.prompter.openai import is_transient_api_error
from bouzyges.snomed import HermesAPI, SnowstormAPI
from bouzyges.utils.decorators import (
    RetryPolicy,
    bounded_retry,
    is_transient_request_error,
)
from bouzyges.utils.exceptions import SnomedRequestError


def status_error(status: int, **headers: str) -> SnomedRequestError:
    request = httpx2.Request("GET", "http://server.test/")
    response = httpx2.Response(status, headers=headers, request=request)
    return SnomedRequestError(f"status {status}", response)


class TestBoundedRetry(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.waits: list[float] = []
        self.clock = 0.0

        async def sleep(seconds):
            self.waits.append(seconds)
            self.clock += seconds

        for patch in (
            mock.patch("asyncio.sleep", sleep),
            mock.patch("time.monotonic", lambda: self.clock),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    async def call(self, *errors, attempts=4, budget=100.0, max_wait=4.0):
        self.calls = 0
        outcomes = list(errors)

        @bounded_retry(RetryPolicy(attempts, budget, max_wait))
        async def request():
            self.calls += 1
            if outcomes:
                raise outcomes.pop(0)
            return "done"

        return await request()

    async def test_gives_up_by_raising_the_last_error(self):
        errors = [httpx2.ConnectError(str(i)) for i in range(10)]
        with self.assertRaisesRegex(httpx2.ConnectError, "3"):
            await self.call(*errors)
        self.assertEqual(self.calls, 4)

    async def test_backoff_grows_with_jitter_up_to_the_limit(self):
        errors = [httpx2.ConnectError("down")] * 5
        await self.call(*errors, attempts=6)
        for wait, longest in zip(self.waits, (1, 2, 4, 4, 4), strict=True):
            self.assertTrue(longest / 2 <= wait <= longest, self.waits)

    async def test_total_time_is_bounded(self):
        errors = [httpx2.ConnectError("down")] * 100
        with self.assertRaises(httpx2.ConnectError):
            await self.call(*errors, attempts=100, budget=20)
        self.assertLessEqual(sum(self.waits), 20)

    async def test_retry_after_is_obeyed(self):
        await self.call(status_error(429, **{"retry-after": "30"}))
        self.assertTrue(30 <= self.waits[0] <= 31, self.waits)

    async def test_retry_after_may_be_a_date(self):
        later = datetime.datetime.now(datetime.UTC) + datetime.timedelta(0, 40)
        header = email.utils.format_datetime(later, usegmt=True)
        await self.call(status_error(429, **{"retry-after": header}))
        self.assertTrue(35 <= self.waits[0] <= 41, self.waits)

    async def test_retry_after_beyond_the_budget_gives_up_at_once(self):
        with self.assertRaises(SnomedRequestError):
            await self.call(status_error(429, **{"retry-after": "3600"}))
        self.assertEqual((self.calls, self.waits), (1, []))

    async def test_retry_after_in_milliseconds(self):
        await self.call(status_error(429, **{"retry-after-ms": "30500"}))
        self.assertTrue(30.5 <= self.waits[0] <= 31.5, self.waits)

    async def test_small_retry_after_does_not_shorten_the_backoff(self):
        errors = [status_error(503, **{"retry-after": "0"})] * 5
        await self.call(*errors, attempts=6)
        for wait, longest in zip(self.waits, (1, 2, 4, 4, 4), strict=True):
            self.assertGreaterEqual(wait, longest / 2, self.waits)

    def test_llm_timeouts_and_conflicts_are_retried(self):
        request = httpx2.Request("POST", "http://openai.test/")
        for status in (408, 409):
            with self.subTest(status=status):
                response = httpx2.Response(status, request=request)
                error = openai.APIStatusError(
                    "busy", response=response, body=None
                )
                self.assertTrue(is_transient_api_error(error))

    async def test_lasting_errors_are_not_retried(self):
        for error in (
            status_error(401),
            status_error(404),
            httpx2.UnsupportedProtocol("no scheme"),
            ValueError("bug"),
        ):
            with self.subTest(error=error):
                with self.assertRaises(type(error)):
                    await self.call(error)
                self.assertEqual(self.calls, 1)

    async def test_backends_retry_busy_server_and_then_raise(self):
        for backend in (SnowstormAPI, HermesAPI):
            with self.subTest(backend=backend.__name__):
                seen = []

                def busy(request, seen=seen):
                    seen.append(request)
                    return httpx2.Response(503)

                transport = httpx2.MockTransport(busy)
                async with httpx2.AsyncClient(transport=transport) as client:
                    api = backend("http://server.test/", client)
                    with self.assertRaises(SnomedRequestError):
                        await api._get("version")
                self.assertEqual(len(seen), 6)

    async def test_pings_give_up_soon(self):
        for backend in (SnowstormAPI, HermesAPI):
            with self.subTest(backend=backend.__name__):
                seen = []

                def down(request, seen=seen):
                    seen.append(request)
                    raise httpx2.ConnectError("down", request=request)

                transport = httpx2.MockTransport(down)
                async with httpx2.AsyncClient(transport=transport) as client:
                    api = backend("http://server.test/", client)
                    with self.assertRaises(httpx2.ConnectError):
                        await api.ping()
                self.assertEqual(len(seen), 2)
                self.assertEqual(seen[0].extensions["timeout"]["connect"], 5)

    def test_transient_statuses(self):
        for status in (408, 429, 500, 502, 503, 504):
            self.assertTrue(is_transient_request_error(status_error(status)))


if __name__ == "__main__":
    unittest.main()
