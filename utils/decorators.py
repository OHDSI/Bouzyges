from collections.abc import Callable

import tenacity
from .logger import LOGGER


## Request retrying decorators
def log_retry_error(state: tenacity.RetryCallState) -> None:
    result = state.outcome
    if result and result.failed:
        exception = result.exception()
        LOGGER.error(f"Retry failed: {result}", exc_info=exception)


retry_fixed = tenacity.retry(
    wait=tenacity.wait_fixed(15),
    stop=tenacity.stop_never,
    retry_error_callback=log_retry_error,
)


def retry_exponential(retry_if: Callable[[BaseException], bool]):
    """\
Retry with randomized exponential backoff, only for exceptions accepted by
`retry_if`. Any other exception is raised at once.
"""
    return tenacity.retry(
        wait=tenacity.wait_random_exponential(multiplier=1, max=60),
        retry=tenacity.retry_if_exception(retry_if),
        retry_error_callback=log_retry_error,
    )
