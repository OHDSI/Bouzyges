from typing import Callable
import openai
import itertools
import json

import httpx2
from bouzyges.parameters.endpoints import ENDPOINTS
from bouzyges.history import record_usage
from bouzyges.parameters import LLMParameters
from bouzyges.prompt import OpenAIPromptFormat, Prompt
from bouzyges.utils.exceptions import PrompterError, PrompterInitError
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.decorators import (
    LLM_RETRIES,
    PING_TIMEOUT,
    bounded_retry,
    fail_fast,
)

from .base import Prompter
import os

## tiktoken
try:
    import tiktoken
except ImportError:
    LOGGER.warning(
        "tiktoken package is not installed. "
        "Will not be able to use track token usage"
    )
    tiktoken = None


# A slow server, as a local one often is, gets twice the time after every
# request that it did not answer in time
TIMEOUT_ATTEMPTS = 6
LONGEST_TIMEOUT = 600.0  # Unless a longer one is configured


def is_slow_answer(error: BaseException) -> bool:
    """\
Did the server take the request and not answer in time?
"""
    return isinstance(error, openai.APITimeoutError) and not isinstance(
        error.__cause__, (httpx2.ConnectTimeout, httpx2.PoolTimeout)
    )


def is_retried_completion(error: BaseException) -> bool:
    # Slow answers have attempts of their own
    return is_transient_api_error(error) and not is_slow_answer(error)


def is_transient_api_error(error: BaseException) -> bool:
    """\
Is the error worth waiting out? Running out of credit, bad credentials and
invalid requests do not fix themselves, so retrying them only hangs the run.
"""
    if isinstance(error, openai.RateLimitError):
        return error.code != "insufficient_quota"
    # Request timeout and lock conflict: the client would retry these itself
    if isinstance(error, openai.APIStatusError) and error.status_code in (
        408,
        409,
    ):
        return True
    return isinstance(
        error, (openai.APIConnectionError, openai.InternalServerError)
    )


class OpenAIPrompter(Prompter):
    """\
A prompter that interfaces with the OpenAI API using.
"""

    prompt_format: OpenAIPromptFormat
    # The timeout that a slow server was last answered within
    _learned_timeout: float = 0

    def __init__(
        self,
        llm_parameters: LLMParameters,
        *args,
        http_client: httpx2.AsyncClient,
        repeat_prompts: int | None = None,
        model: str,
        **kwargs,
    ):
        super().__init__(llm_parameters, *args, **kwargs)

        self._model_id = model
        self._request_timeout = llm_parameters.request_timeout
        self._endpoint = ENDPOINTS["openai"].client_argument(
            llm_parameters.openai_endpoint
        )
        self._init_client(*args, http_client=http_client, **kwargs)

        if repeat_prompts is not None:
            self.min_attempts = repeat_prompts

        self._estimated_token_usage: dict[Prompt, int] = {}
        self._actual_token_usage: dict[Prompt, int] = {}
        if tiktoken is not None:
            try:
                self._estimation_encoding = tiktoken.encoding_for_model(
                    self._model_id
                )
            except KeyError:
                self.logger.warning("Model not found in the tokenizer")
                self._estimation_encoding = None
        else:
            self.logger.warning(
                "Tiktoken not installed, can't track token usage"
            )
            self._estimation_encoding = None

    def _init_client(self, *args, http_client: httpx2.AsyncClient, **kwargs):
        self.logger.info("Initializing the OpenAI API client...")
        _ = args, kwargs
        # API Key will be picked up from env variables
        # self._api_key = api_key
        if not os.getenv("OPENAI_API_KEY"):
            raise PrompterInitError(
                f"Can not initialize {self} without OPENAI_API_KEY"
            )

        self._client = openai.AsyncOpenAI(
            base_url=self._endpoint,
            http_client=http_client,
            max_retries=0,  # Retries are our own, to count and bound them
        )
        self._ping_headers = {}

    @bounded_retry(LLM_RETRIES, is_transient_api_error)
    async def _list_models(self):
        return await self._client.models.list(
            extra_headers=self._ping_headers, timeout=PING_TIMEOUT
        )

    async def _ping(self):
        try:
            with fail_fast():
                return await self._list_models()
        except Exception as e:
            self.logger.warning(f"Connection failed: {e}", exc_info=e)
            raise

    async def check_connection(self) -> str | None:
        """\
Raise if the endpoint can not serve a run: it is unreachable, is not this API,
turns the credentials down, or does not offer the model. Where that can not be
told, as from an empty list, only warn, and return it as a sentence.
"""
        self.logger.info("Checking the connection to the OpenAI API...")
        not_a_list = (
            "The endpoint did not list its models: is it an "
            "OpenAI-compatible API?"
        )
        try:
            models = await self._ping()
            if not isinstance(getattr(models, "data", None), list):
                raise PrompterInitError(not_a_list)
            return self._check_model(models)
        except openai.APIStatusError as e:
            status = e.status_code
            if status not in (401, 403, 404) and status < 500:
                # The server is there, leave it to the run
                return (
                    f"The server answered the check with status {status}, so "
                    f"the model '{self._model_id}' was not checked: {e}"
                )
            raise PrompterInitError(f"API is not available: {e}") from e
        except openai.APIError as e:
            raise PrompterInitError(f"API is not available: {e}") from e
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            # What a reply of some other shape or format raises
            raise PrompterInitError(not_a_list) from e

    def _check_model(self, models) -> str | None:
        """\
Raise if the server lists models, but not the configured one. Return what could
not be checked, if anything.
"""
        data = models.model_dump()["data"]
        self.logger.info("API is available")
        self.logger.debug(f"Models: {json.dumps(data, indent=2)}")
        offered = [obj["id"] for obj in data]
        if not offered:
            unchecked = (
                f"The API listed no models, so '{self._model_id}' can not be "
                "checked"
            )
            self.logger.warning(unchecked)
            return f"{unchecked}."
        # Ollama lists the tag that a name without one stands for
        if {self._model_id, f"{self._model_id}:latest"} & set(offered):
            return None
        self._model_not_listed(offered)

    def _model_not_listed(self, offered: list[str]) -> None:
        raise PrompterInitError(
            f"The server does not offer the model '{self._model_id}'. It "
            f"offers: {', '.join(sorted(offered))}"
        )

    def _describe_api_error(self, error: openai.APIError) -> str:
        return f"Failed to get a response from the API: {error}"

    async def _prompt_bool_answer(
        self, prompt: Prompt, record_attempt: int
    ) -> bool:
        return await self._prompt_answer(
            prompt, self._read_bool_answer, record_attempt
        )

    async def _prompt_class_answer(
        self, allow_escape, options, prompt, record_attempt
    ):
        return await self._prompt_answer(
            prompt,
            lambda x: self._read_class_answer(x, options, prompt.escape_hatch),
            record_attempt,
        )

    async def compress_note(self, section: str) -> str:
        def parse(answer: str | None) -> str:
            if answer and (note := answer.strip()):
                return note
            raise PrompterError("Empty answer")

        prompt = self.prompt_format.form_note_compression(section)
        return await self._prompt_answer(prompt, parse, 1)

    async def _prompt_answer[T](
        self,
        prompt: Prompt,
        parser: Callable[[str], T],
        attempt,
        parse_retries_left=3,
    ) -> T:
        self.logger.info("Trying cache for answer...")
        if cached_answer := self.cache_get(prompt, attempt):
            answer = parser(cached_answer)
            self.logger.info("Cache hit!")
            return answer
        else:
            self.logger.info("Cache miss")

        self.logger.info("Prompting the OpenAI API for an answer...")

        if self._estimation_encoding:
            token_count = len(
                self._estimation_encoding.encode(
                    json.dumps(prompt.prompt_message)
                )
            )
            self._estimated_token_usage[prompt] = token_count
            self.logger.debug(
                f"Estimated token usage for prompt: {token_count}"
            )
        else:
            self.logger.warning(
                "Token usage will not be estimated: unknown model"
            )

        self.logger.debug(
            f"Prompt message {json.dumps(prompt.prompt_message, indent=2)}"
        )

        if isinstance(prompt.prompt_message, str):
            messages = [
                {
                    "role": "system",
                    "message": prompt.prompt_message,
                },
            ]
        else:
            messages = prompt.prompt_message

        try:
            brain_answer = await self._get_completion(
                messages=messages,  # type: ignore
                **(prompt.api_options or {}),
            )
        except openai.APIError as e:
            self.logger.error(f"API error: {e}", exc_info=e)
            raise PrompterError(self._describe_api_error(e)) from e

        # A model may give no text at all: an answer to retry, like any other
        response_message = brain_answer.choices[0].message.content or ""
        if self._estimation_encoding:
            token_count = len(
                self._estimation_encoding.encode(response_message)
            )
            self._estimated_token_usage[prompt] = (
                self._estimated_token_usage.get(prompt, 0) + token_count
            )
            self.logger.debug(
                f"Estimated token usage for answer: {token_count}"
            )

        usage = brain_answer.usage
        record_usage(
            "llm",
            self._model_id,
            (usage and usage.prompt_tokens) or 0,
            (usage and usage.completion_tokens) or 0,
        )
        # Optional: some OpenAI-compatible servers omit it
        if brain_answer.usage:
            self._actual_token_usage[prompt] = (
                self._actual_token_usage.get(prompt, 0)
                + brain_answer.usage.total_tokens
            )

        self.logger.debug(f"Literal response: {response_message}")
        # Before parsing: an answer that can not be read is recorded too
        self._record_answer(prompt, response_message, attempt, cached=False)
        try:
            answer = parser(response_message)
            self.cache_remember(prompt, response_message, attempt)
            return answer
        except PrompterError as e:
            # Recursively call self if LLM fails to provide a parsable answer
            self.logger.error(f"Error parsing response: {e}")
            if parse_retries_left > 0:
                self.logger.warning(
                    f"Retrying parsing the answer, "
                    f"attempts left: {parse_retries_left}",
                    exc_info=e,
                )
                return await self._prompt_answer(
                    prompt, parser, attempt, parse_retries_left - 1
                )
            raise PrompterError(f"Failed to parse the answer. {e}") from e

    @bounded_retry(LLM_RETRIES, is_retried_completion)
    async def _get_completion(self, messages, **kwargs):
        configured = self._request_timeout
        timeout = configured and max(configured, self._learned_timeout)
        longest = max(configured, LONGEST_TIMEOUT)
        for attempt in itertools.count(1):
            try:
                completion = await self._client.chat.completions.create(
                    messages=messages,  # type: ignore
                    model=self._model_id,
                    timeout=timeout or None,
                    extra_body=kwargs,
                )
            except openai.APITimeoutError as e:
                last = attempt == TIMEOUT_ATTEMPTS
                if last or not timeout or not is_slow_answer(e):
                    raise
                timeout = min(2 * timeout, longest)
                self.logger.warning(
                    f"No answer in time, waiting up to {timeout:g} s"
                )
            else:
                if attempt > 1:
                    self._learned_timeout = timeout
                return completion

    def report_usage(self) -> None:
        self.logger.info("Reporting usage to the OpenAI API...")
        if self._estimated_token_usage:
            n_prompts = len(self._estimated_token_usage)
            total_tokens = sum(self._estimated_token_usage.values())
            self.logger.info(
                f"Estimation: reporting {n_prompts} prompts with a total of "
                f"{total_tokens} tokens"
            )
        else:
            self.logger.warning("No estimation of token usage to report")

        n_prompts = len(self._actual_token_usage)
        total_tokens = sum(self._actual_token_usage.values())
        self.logger.info(
            f"Actual: reporting {n_prompts} prompts with a total of "
            f"{total_tokens} tokens"
        )


class OpenAIAzurePrompter(OpenAIPrompter):
    """\
A prompter that interfaces with the OpenAI API using Azure.
"""

    DEFAULT_VERSION = "2024-10-21"  # Has structured output
    # The last GA data-plane version known to list deployments
    DEPLOYMENTS_VERSION = "2024-10-21"

    def _init_client(
        self,
        http_client: httpx2.AsyncClient,
        api_key: str,
        azure_endpoint: str | None,
        **kwargs,
    ):
        _ = kwargs  # Settings of the base classes, passed along
        self.logger.info("Initializing the Azure API client...")
        self._client = openai.AsyncAzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=self.DEFAULT_VERSION,
            http_client=http_client,
            max_retries=0,  # Retries are our own, to count and bound them
        )
        self._ping_headers = {"api-key": self._client.api_key}
        self._http_client = http_client
        # The client knows the address even if it read it from the environment
        base_url = str(self._client.base_url).rstrip("/")
        self._deployments_url = f"{base_url}/deployments"

    # Azure lists base models, while completions name a deployment
    def _check_model(self, models) -> str:
        super()._check_model(models)
        return f"The deployment name {self._model_id} was not verified."

    def _model_not_listed(self, offered: list[str]) -> None:
        pass  # Deployments are looked up by check_connection

    async def _list_deployments(self) -> list[str] | None:
        """Names of the deployments of the resource, None if it can not tell."""
        # HACK: Microsoft documents listing deployments only on the management
        # plane, which needs an Entra ID sign-in. This old data-plane route
        # takes the API key and costs no tokens, as used by OpenUsage:
        # https://openusage.sh/docs/providers/azure-openai/
        # It may vanish at any time, so any unexpected reply is not an error
        try:
            response = await self._http_client.get(
                self._deployments_url,
                params={"api-version": self.DEPLOYMENTS_VERSION},
                headers=self._ping_headers,
                timeout=PING_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()["data"]
            names = [d["id"] for d in data if d["object"] == "deployment"]
        except (httpx2.HTTPError, ValueError, KeyError, TypeError) as e:
            self.logger.info(f"Could not list the deployments: {e}")
            return None
        # An empty list may as well mean that the route no longer works
        return names or None

    async def check_connection(self) -> str | None:
        warning = await super().check_connection()
        deployments = await self._list_deployments()
        if deployments is None:
            self.logger.warning(
                f"Can not tell whether the deployment '{self._model_id}' "
                "exists: Azure lists base models, not deployments"
            )
            return warning
        if self._model_id not in deployments:
            raise PrompterInitError(
                f"Azure has no deployment named '{self._model_id}'. It has: "
                f"{', '.join(sorted(deployments))}"
            )
        return None

    def _describe_api_error(self, error: openai.APIError) -> str:
        if getattr(error, "code", None) != "DeploymentNotFound":
            return super()._describe_api_error(error)
        return (
            f"Azure has no deployment named '{self._model_id}'. For Azure, "
            "llm.model_id is the name of your deployment, not of the model: "
            f"{error}"
        )
