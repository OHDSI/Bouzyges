"""\
Client of a System One model, which answers closed questions about one `state`
with probabilities: POST /v1/systemone, see https://docs.typesafe.ai/api
"""

from __future__ import annotations

import functools
import json
import math
import os
import sqlite3
from typing import Annotated, TypedDict, cast

import httpx2
import pydantic
from typesafe_sdk import ChoiceModel, JSONContent, NoulModel

from bouzyges.history import record_usage
from bouzyges.utils.decorators import (
    LLM_RETRIES,
    bounded_retry,
    fail_fast,
    is_transient_request_error,
    request_timeout,
)
from bouzyges.utils.exceptions import (
    SystemOneError,
    SystemOneUnavailableError,
)
from bouzyges.utils.logger import LOGGER

# Not a registered status: the server is overloaded
OVERLOADED = 529
# The request itself is turned down, and another one may well be answered
REQUEST_REJECTED = frozenset({400, 413, 422})
# Most tokens that one request may hold, and its state with any one question
REQUEST_TOKEN_LIMIT = 64_000
QUESTION_TOKEN_LIMIT = 32_000
# The tokenizer of System One is not at hand: fill only this share of a limit
TOKEN_MARGIN = 0.75


@functools.cache
def _encoding():
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base")
    except Exception as e:  # noqa: BLE001, not installed or not downloaded
        LOGGER.warning(f"Can not count tokens, splitting by bytes: {e}")
        return None


def estimate_tokens(value: object) -> int:
    """About how many tokens a part of a request takes."""
    text = json.dumps(value, ensure_ascii=False)
    if (encoding := _encoding()) is None:
        # No token is shorter than a byte
        return len(text.encode())
    return len(encoding.encode(text, disallowed_special=()))


def is_transient_s1_error(error: BaseException) -> bool:
    return is_transient_request_error(error) or (
        isinstance(error, httpx2.HTTPStatusError)
        and error.response.status_code == OVERLOADED
    )


def _is_probability(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def _answers_question(question: Question, answer: object) -> bool:
    """Is the answer one that can be read for this question?"""
    if not isinstance(answer, dict):
        return False
    if question["type"] == "noul":
        return _is_probability(answer.get("noul"))
    probabilities = answer.get("probabilities")
    return (
        isinstance(probabilities, dict)
        and bool(probabilities.keys() & question["criteria"].keys())
        and all(map(_is_probability, probabilities.values()))
    )


# The most options of a choice, `maxProperties` in
# https://api.typesafe.ai/openapi.json. The types of the SDK do not say
MAX_CHOICES = 255
Question = NoulModel | ChoiceModel


class Asked(TypedDict):
    """What a request asks, apart from the model that is to answer."""

    state: JSONContent
    questions: dict[
        str, Annotated[Question, pydantic.Field(discriminator="type")]
    ]


_ASKED = pydantic.TypeAdapter(Asked)


def format_problems(asked: object) -> list[str]:
    """Why this is not what a request may ask."""
    try:
        _ASKED.validate_python(asked, extra="forbid")
    except pydantic.ValidationError as e:
        return [
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}."
            for error in e.errors()[:3]
        ]
    return []


class NoulAnswer(TypedDict):
    noul: float  # The probability of "yes"


class ChoiceAnswer(TypedDict):
    probabilities: dict[str, float]


Answer = NoulAnswer | ChoiceAnswer


class AnswerCache:
    """\
Answers kept question by question, not request by request, so that they are
found again however the questions are batched. They hold the probabilities, to
which whatever thresholds are configured apply.
"""

    def __init__(self, path: str):
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS s1_answer ("
            "model TEXT NOT NULL, request TEXT NOT NULL, "
            "response TEXT NOT NULL, PRIMARY KEY (model, request))"
        )
        self.connection.commit()
        self.logger = LOGGER.getChild("AnswerCache")

    @staticmethod
    def key(state: object, question: Question) -> str:
        return json.dumps([state, question], sort_keys=True)

    def get(self, model: str, key: str) -> Answer | None:
        try:
            row = self.connection.execute(
                "SELECT response FROM s1_answer "
                "WHERE model = ? AND request = ?",
                (model, key),
            ).fetchone()
            return json.loads(row[0]) if row else None
        except (sqlite3.Error, ValueError) as e:
            self.logger.warning(f"Cache access failed: {e}")
            return None

    def remember(self, model: str, key: str, answer: Answer) -> None:
        try:
            self.connection.execute(
                "INSERT OR REPLACE INTO s1_answer VALUES (?, ?, ?)",
                (model, key, json.dumps(answer)),
            )
            self.connection.commit()
        except sqlite3.Error as e:
            self.logger.warning(f"Cache access failed: {e}")


class SystemOneClient:
    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: str,
        http_client: httpx2.AsyncClient,
        timeout: float,
        cache: AnswerCache | None = None,
    ):
        self.endpoint = endpoint
        self.model = model
        self._api_key = api_key
        self._http_client = http_client
        self._timeout = timeout
        self.cache = cache
        self.requests = 0
        self.input_tokens = 0
        self.logger = LOGGER.getChild(type(self).__name__)

    async def ask(
        self, state: object, questions: dict[str, Question]
    ) -> dict[str, Answer]:
        """\
The answer to every question, by its name. Those that are not cached are sent
in one request.
"""
        answers: dict[str, Answer] = {}
        keys: dict[str, str] = {}
        for name, question in questions.items():
            keys[name] = AnswerCache.key(state, question)
            if not self.cache:
                continue
            cached = self.cache.get(self.model, keys[name])
            if _answers_question(question, cached):
                answers[name] = cast(Answer, cached)
                record_usage("s1", self.model, cached=True)
        unknown = {
            name: question
            for name, question in questions.items()
            if name not in answers
        }
        if not unknown:
            return answers
        for name, answer in (await self._request(state, unknown)).items():
            if self.cache:
                self.cache.remember(self.model, keys[name], answer)
            answers[name] = answer
        return answers

    async def check_connection(self) -> str | None:
        """\
Raise if a run can not get answers, without asking a question, which is billed:
the server has to list the model, at `models` beside the endpoint. Where that
can not be told, only warn, and return it as a sentence.
"""
        self.logger.info("Checking the connection to System One...")
        try:
            endpoint = httpx2.URL(self.endpoint)
            beside = endpoint.copy_with(
                path=endpoint.path.rstrip("/").rpartition("/")[0] + "/",
                query=None,
            )
            openrouter = endpoint.host == "openrouter.ai"
            with fail_fast():
                if openrouter:
                    # Its list of models is public: this one checks the key
                    await self._get(beside.join("key"))
                url = beside.join("models")
                if openrouter:
                    # Decision models are left out of the plain list
                    url = url.copy_with(params={"output_modalities": "all"})
                response = await self._get(url)
        except httpx2.HTTPStatusError as e:
            status = e.response.status_code
            message = (
                f"System One answered the check with status {status}: "
                f"{e.response.text[:500]}"
            )
            if status in (401, 403, 404, 429) or status >= 500:
                raise SystemOneUnavailableError(message) from e
            return self._unchecked(message)
        except (httpx2.HTTPError, httpx2.InvalidURL) as e:
            raise SystemOneUnavailableError(
                f"Could not reach System One at {self.endpoint}: {e!r}"
            ) from e
        return self._check_model(response)

    def _check_model(self, response: httpx2.Response) -> str | None:
        """Raise if models are listed, but not the configured one."""
        try:
            data = response.json()
            # The TypeSafe API, else the OpenAI one, as of OpenRouter
            if "models" in data:
                models = {model["name"]: model for model in data["models"]}
            else:
                models = {model["id"]: model for model in data["data"]}
            # OpenRouter marks its aliases with a tilde
            names = {name.removeprefix("~") for name in models}
            # Of a list of all kinds of models, name those that decide
            offered = [
                name
                for name, model in models.items()
                if "architecture" not in model
                or "decisions" in model["architecture"]["output_modalities"]
            ]
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise SystemOneUnavailableError(
                f"{response.url} did not list models: is "
                f"{self.endpoint} a System One endpoint?"
            ) from e
        if not models:
            return self._unchecked("No models are listed")
        if self.model.removeprefix("~") in names:
            return None
        raise SystemOneUnavailableError(
            f"The server does not offer the model '{self.model}'. It offers: "
            f"{', '.join(sorted(offered))}"
        )

    def _unchecked(self, reason: str) -> str:
        message = f"{reason}, so the model '{self.model}' was not checked."
        self.logger.warning(message)
        return message

    @bounded_retry(LLM_RETRIES, is_transient_s1_error)
    async def _get(self, url: httpx2.URL) -> httpx2.Response:
        response = await self._http_client.get(
            url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=request_timeout(self._timeout),
        )
        response.raise_for_status()
        return response

    @bounded_retry(LLM_RETRIES, is_transient_s1_error)
    async def _post(self, body: dict) -> httpx2.Response:
        response = await self._http_client.post(
            self.endpoint,
            json=body,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=request_timeout(self._timeout),
        )
        response.raise_for_status()
        return response

    async def _request(
        self, state: object, questions: dict[str, Question]
    ) -> dict[str, Answer]:
        body = {"model": self.model, "state": state, "questions": questions}
        try:
            response = await self._post(body)
        except httpx2.HTTPStatusError as e:
            status = e.response.status_code
            message = (
                f"System One answered with status {status}: "
                f"{e.response.text[:500]}"
            )
            if status in REQUEST_REJECTED:
                raise SystemOneError(message) from e
            raise SystemOneUnavailableError(message) from e
        except (httpx2.HTTPError, httpx2.InvalidURL) as e:
            raise SystemOneUnavailableError(
                f"Could not reach System One at {self.endpoint}: {e!r}"
            ) from e

        try:
            data = response.json()
            answers = {name: data["answers"][name] for name in questions}
        except (ValueError, KeyError, TypeError) as e:
            raise SystemOneUnavailableError(
                f"{self.endpoint} did not reply as a System One API does: "
                f"{response.text[:500]}"
            ) from e
        for name, question in questions.items():
            if not _answers_question(question, answers[name]):
                raise SystemOneUnavailableError(
                    f"System One gave no usable answer: {answers[name]}"
                )

        self.requests += 1
        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        self.input_tokens += usage.get("input_tokens") or 0
        record_usage("s1", self.model, usage.get("input_tokens") or 0)
        self.logger.debug(f"System One answers: {answers}")
        return answers

    def report_usage(self) -> None:
        self.logger.info(
            f"System One: {self.requests} requests with a total of "
            f"{self.input_tokens} input tokens"
        )
