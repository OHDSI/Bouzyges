"""Bounds of the retries around every request."""

import asyncio
import datetime
import email.utils
import os
import unittest
from unittest import mock

import httpx2
import openai

from bouzyges.core.bouzyges import _is_server_failure, _refuses_everything
from bouzyges.parameters import APIParameters
from bouzyges.prompt import OpenAIPromptFormat, Prompt
from bouzyges.prompter import OpenAIAzurePrompter, OpenAIPrompter
from bouzyges.prompter.openai import is_transient_api_error
from bouzyges.snomed import HermesAPI, SnowstormAPI
from bouzyges.utils.decorators import (
    LLM_RETRIES,
    SNOMED_RETRIES,
    RetryPolicy,
    bounded_retry,
    is_transient_request_error,
)
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.exceptions import (
    PrompterError,
    PrompterInitError,
    SnomedRequestError,
)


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

    async def test_requests_outlast_an_outage_of_minutes(self):
        for policy in (SNOMED_RETRIES, LLM_RETRIES):
            self.waits.clear()
            with self.assertRaises(httpx2.ConnectError):
                await self.call(
                    *[httpx2.ConnectError("down")] * 100, **policy._asdict()
                )
            self.assertGreaterEqual(sum(self.waits), 180)

    async def test_rate_limit_is_waited_out_longer(self):
        await self.call(
            *[status_error(429)] * 3, attempts=6, max_wait=60.0, budget=600
        )
        for wait in self.waits:
            self.assertGreaterEqual(wait, 10, self.waits)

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
                self.assertEqual(len(seen), 12)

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

    async def test_slow_server_has_a_minute_to_answer_each_check(self):
        for backend in (SnowstormAPI, HermesAPI):
            with self.subTest(backend=backend.__name__):
                seen = []

                def hung(request, seen=seen):
                    seen.append(request)
                    self.clock += request.extensions["timeout"]["read"]
                    raise httpx2.ReadTimeout("slow", request=request)

                transport = httpx2.MockTransport(hung)
                async with httpx2.AsyncClient(transport=transport) as client:
                    api = backend("http://server.test/", client)
                    with self.assertRaises(httpx2.ReadTimeout):
                        await api.ping()
                timeouts = [r.extensions["timeout"] for r in seen]
                self.assertEqual(
                    [(t["connect"], t["read"]) for t in timeouts],
                    [(5, 60), (5, 60)],
                )

    def test_transient_statuses(self):
        for status in (408, 429, 500, 502, 503, 504):
            self.assertTrue(is_transient_request_error(status_error(status)))


class TestServerFailure(unittest.TestCase):
    """What counts toward giving up on the run."""

    @staticmethod
    def llm_error(status: int) -> PrompterError:
        request = httpx2.Request("POST", "http://openai.test/")
        response = httpx2.Response(status, request=request)
        kind = openai.NotFoundError if status == 404 else openai.APIStatusError
        try:
            raise PrompterError("Failed to get a response") from (
                kind("no", response=response, body=None)
            )
        except PrompterError as e:
            return e

    def test_server_trouble_counts(self):
        request = httpx2.Request("GET", "http://server.test/")
        errors = [
            httpx2.ConnectError("down"),
            openai.APIConnectionError(request=request),
        ]
        for status in (401, 403, 408, 429, 500, 502, 503, 504):
            errors += [status_error(status), self.llm_error(status)]
        # Of a completion: the model or the endpoint is gone
        errors.append(self.llm_error(404))
        for error in errors:
            with self.subTest(error=error, cause=error.__cause__):
                self.assertTrue(_is_server_failure(error))

    def test_snomed_not_found_is_fatal(self):
        self.assertTrue(_refuses_everything(status_error(404)))
        self.assertFalse(_refuses_everything(status_error(400)))

    def test_rejected_term_does_not_count(self):
        errors = [
            PrompterError("Failed to parse the answer"),
            KeyError(1),
        ]
        errors.append(status_error(404))  # Fatal by itself, not counted
        for status in (400, 413, 422):
            errors += [status_error(status), self.llm_error(status)]
        for error in errors:
            with self.subTest(error=error, cause=error.__cause__):
                self.assertFalse(_is_server_failure(error))


class TestCheckConnection(unittest.IsolatedAsyncioTestCase):
    MODEL = {"id": "listed", "object": "model"}
    LIST = {"object": "list", "data": [MODEL]}

    def setUp(self):
        self.clock = 0.0

        async def sleep(seconds):
            self.clock += seconds

        for patch in (
            mock.patch("asyncio.sleep", sleep),
            mock.patch("time.monotonic", lambda: self.clock),
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": "key"}),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def prompter(self, answer, model="listed", cls=OpenAIPrompter, **kwargs):
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
        self.addAsyncCleanup(client.aclose)
        return cls(
            api_parameters=APIParameters(cache_db=None),
            prompt_format=OpenAIPromptFormat(),
            http_client=client,
            model=model,
            **kwargs,
        )

    async def check(self, answer, **kwargs) -> None:
        await self.prompter(answer, **kwargs).check_connection()

    def listing(self, *ids: str):
        data = [{"id": i, "object": "model"} for i in ids]
        return lambda request: httpx2.Response(
            200, json={"object": "list", "data": data}
        )

    async def test_model_the_server_does_not_offer(self):
        with self.assertRaisesRegex(
            PrompterInitError, "'absent'.*first, second"
        ):
            await self.check(self.listing("first", "second"), model="absent")

    async def test_untagged_name_of_a_latest_model(self):
        await self.check(self.listing("llama:latest"), model="llama")

    async def test_azure_deployment_is_only_warned_about(self):
        with self.assertLogs(LOGGER, "WARNING") as logs:
            await self.check(
                self.listing("base-model"),
                model="deployment",
                cls=OpenAIAzurePrompter,
                api_key="key",
                azure_endpoint="https://azure.test/",
            )
        self.assertIn("'deployment'", "".join(logs.output))

    def azure(self, answer, model="my-deployment"):
        return self.prompter(
            answer,
            model=model,
            cls=OpenAIAzurePrompter,
            api_key="key",
            azure_endpoint="https://azure.test/",
        )

    async def test_azure_warning_says_that_deployments_are_not_listed(self):
        prompter = self.azure(self.listing("base-model"))
        with self.assertLogs(LOGGER, "WARNING") as logs:
            await prompter.check_connection()
        self.assertIn("deployment 'my-deployment'", "".join(logs.output))
        self.assertIn("base models", "".join(logs.output))
        self.assertTrue(await asyncio.to_thread(prompter.ping))

    def deployments(self, *names: str):
        """Answers of a resource that lists base models and deployments."""
        models = self.listing("base-model")

        def answer(request):
            if not request.url.path.endswith("/openai/deployments"):
                return models(request)
            self.assertEqual(request.headers["api-key"], "key")
            data = [{"id": n, "object": "deployment"} for n in names]
            return httpx2.Response(200, json={"data": data})

        return answer

    async def test_listed_azure_deployment_is_verified(self):
        prompter = self.azure(self.deployments("other", "my-deployment"))
        self.assertIsNone(await prompter.check_connection())

    async def test_unlisted_azure_deployment_stops_the_run(self):
        with self.assertRaisesRegex(
            PrompterInitError, "no deployment named 'my-deployment'.*other"
        ):
            await self.azure(self.deployments("other")).check_connection()

    async def test_missing_azure_deployment_is_named(self):
        body = {"error": {"code": "DeploymentNotFound", "message": "gone"}}
        prompter = self.azure(lambda r: httpx2.Response(404, json=body))
        with self.assertRaisesRegex(
            PrompterError,
            "no deployment named 'my-deployment'.*llm_model_id",
        ) as raised:
            await prompter._prompt_answer(Prompt(()), str, 1)
        self.assertTrue(_is_server_failure(raised.exception))
        self.assertTrue(_refuses_everything(raised.exception))

    async def test_empty_list_is_only_warned_about(self):
        with self.assertLogs(LOGGER, "WARNING") as logs:
            await self.check(self.listing())
        self.assertIn("listed no models", "".join(logs.output))
        self.assertNotIn("not available", "".join(logs.output))

    async def test_ping_agrees_with_the_check(self):
        for ids, expected in (
            (("listed",), True),
            ((), True),
            (("other",), False),
        ):
            with self.subTest(ids=ids):
                prompter = self.prompter(self.listing(*ids))
                # ping runs an event loop of its own
                self.assertIs(await asyncio.to_thread(prompter.ping), expected)

    async def test_reply_that_is_no_list_of_models(self):
        for body in ([self.MODEL], "models", {"data": ["listed"]}, {}):
            with self.subTest(body=body):
                with self.assertRaisesRegex(PrompterInitError, "list"):
                    await self.check(
                        lambda r, body=body: httpx2.Response(200, json=body)
                    )

    async def test_loading_server_is_waited_for(self):
        def loading(request):
            if self.clock < 120:
                return httpx2.Response(503)
            return httpx2.Response(200, json=self.LIST)

        await self.check(loading)

    async def test_server_that_stays_unavailable_is_given_up(self):
        with self.assertRaises(PrompterInitError):
            await self.check(lambda request: httpx2.Response(503))
        self.assertTrue(120 < self.clock <= 300, self.clock)


if __name__ == "__main__":
    unittest.main()
