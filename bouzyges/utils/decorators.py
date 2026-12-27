"""\
Retrying of requests to the servers Bouzyges depends on.

Every retry is bounded, by the number of attempts and by the total time. Once
it gives up, the error of the last attempt is raised.
"""

import contextlib
import contextvars
import datetime
import email.utils
import random
from collections.abc import Callable, Iterator
from typing import NamedTuple

import httpx2
import tenacity

from .exceptions import SnomedRequestError
from .logger import LOGGER

# Statuses that a server may get over by itself
TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


class RetryPolicy(NamedTuple):
    attempts: int  # Including the first one
    budget: float  # Seconds, no retry starts later than this
    max_wait: float  # Longest backoff; a Retry-After header may ask for more


# Enough to ride out a restart or a rate limit of a few minutes
SNOMED_RETRIES = RetryPolicy(attempts=12, budget=600, max_wait=60)
LLM_RETRIES = RetryPolicy(attempts=12, budget=600, max_wait=60)
GUIDE_RETRIES = RetryPolicy(attempts=4, budget=60, max_wait=8)
# Least backoff ceiling when throttled: waits are between a half of it and it
RATE_LIMIT_BACKOFF = 20
# Connection checks: a wrong endpoint has to be reported within seconds, but a
# busy server has a minute to answer
PING_RETRIES = RetryPolicy(attempts=2, budget=130, max_wait=1)
PING_TIMEOUT = httpx2.Timeout(60, connect=5)
# A server that answers 503 to a check may still be loading its data or model
LOADING_RETRIES = RetryPolicy(attempts=60, budget=300, max_wait=10)

_failing_fast = contextvars.ContextVar("failing_fast", default=False)


@contextlib.contextmanager
def fail_fast() -> Iterator[None]:
    """\
Make the requests of the block, and of the tasks started in it, give up soon.
"""
    token = _failing_fast.set(True)
    try:
        yield
    finally:
        _failing_fast.reset(token)


def request_timeout(usual: float) -> float | httpx2.Timeout:
    return PING_TIMEOUT if _failing_fast.get() else usual


def _active(policy: RetryPolicy, state: tenacity.RetryCallState) -> RetryPolicy:
    if not _failing_fast.get():
        return policy
    error = state.outcome.exception() if state.outcome else None
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 503:
        return LOADING_RETRIES
    return PING_RETRIES


def is_transient_request_error(error: BaseException) -> bool:
    """\
Is a failed HTTP request worth repeating?
"""
    if isinstance(error, (SnomedRequestError, httpx2.HTTPStatusError)):
        return error.response.status_code in TRANSIENT_STATUSES
    # An unsupported protocol is a mistake in the URL
    return isinstance(error, httpx2.TransportError) and not isinstance(
        error, httpx2.UnsupportedProtocol
    )


def _retry_after(error: BaseException | None) -> float | None:
    """\
Seconds the server asks to wait, given in the response that the error carries.
"""
    headers = getattr(getattr(error, "response", None), "headers", None)
    if headers is None:
        return None
    # OpenAI and Azure give the more precise value in a header of their own
    try:
        return max(0.0, float(headers.get("retry-after-ms")) / 1000)
    except TypeError, ValueError:
        pass
    value = headers.get("retry-after")
    if not isinstance(value, str):
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        date = email.utils.parsedate_to_datetime(value)
        left = date - datetime.datetime.now(datetime.UTC)
    except TypeError, ValueError:
        return None
    return max(0.0, left.total_seconds())


def _backoff(policy: RetryPolicy, state: tenacity.RetryCallState) -> float:
    error = state.outcome.exception() if state.outcome else None
    longest = 2 ** (state.attempt_number - 1)
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 429:
        longest = max(longest, RATE_LIMIT_BACKOFF)
    longest = min(policy.max_wait, longest)
    backoff = random.uniform(longest / 2, longest)
    if (asked := _retry_after(error)) is None:
        return backoff
    # A server may ask to wait next to nothing and still not be ready
    return max(asked + random.random(), backoff)


def _log_retry(state: tenacity.RetryCallState) -> None:
    error = state.outcome.exception() if state.outcome else None
    LOGGER.warning(
        f"Attempt {state.attempt_number} failed, retrying in "
        f"{state.upcoming_sleep:.1f} s: {error!r}"
    )


def bounded_retry(
    policy: RetryPolicy,
    retry_if: Callable[[BaseException], bool] = is_transient_request_error,
):
    """\
Retry with exponential backoff and jitter, only for exceptions accepted by
`retry_if`. Any other exception is raised at once. A Retry-After header is
obeyed, though never shortening the backoff; if it asks to wait beyond the budget, give up immediately.
"""

    def stop(state: tenacity.RetryCallState) -> bool:
        active = _active(policy, state)
        # Giving up before the sleep that would exceed the budget
        return (
            tenacity.stop_after_attempt(active.attempts)
            | tenacity.stop_before_delay(active.budget)
        )(state)

    return tenacity.retry(
        wait=lambda state: _backoff(_active(policy, state), state),
        stop=stop,
        retry=tenacity.retry_if_exception(retry_if),
        before_sleep=_log_retry,
        reraise=True,
    )
