"""\
"Test connection": ask a server whether it answers, without freezing the window.

How pings and their retries behave is up to the SNOMED APIs and prompters;
here they only get a time limit and a way to give up.
"""

import asyncio
import contextlib
import logging
import re
from collections.abc import Awaitable, Callable, Iterator

import httpx2
import qasync
from PyQt6 import QtWidgets

from bouzyges.parameters import PARAMS, APIParameters, EnvironmentParameters
from bouzyges.prompt import OpenAIPromptFormat
from bouzyges.prompter import OpenAIAzurePrompter, OpenAIPrompter
from bouzyges.snomed import AVAILABLE_SCHEMAS
from bouzyges.snomed.editorial_guide import list_editions
from bouzyges.utils.constants import AVAILABLE_SNOMED_SCHEMAS
from bouzyges.utils.exceptions import BouzygesError
from bouzyges.utils.logger import LOGGER

from .widgets import hint

SERVER_TIMEOUT = 15.0
LLM_TIMEOUT = 30.0
# Reading a whole release takes a while
RF2_TIMEOUT = 600.0


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextlib.contextmanager
def _warnings() -> Iterator[list[str]]:
    """Collect what is warned about, to show why a ping said no."""
    handler = _Warnings()
    LOGGER.addHandler(handler)
    try:
        yield handler.messages
    finally:
        LOGGER.removeHandler(handler)


def snomed_timeout() -> float:
    if PARAMS.api.snomed_api_schema == "rf2":
        return RF2_TIMEOUT
    return SERVER_TIMEOUT


async def ping_snomed() -> str:
    schema = PARAMS.api.snomed_api_schema
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(60.0)) as client:
        await AVAILABLE_SCHEMAS[schema](PARAMS.api.snomed_url, client).ping()
    if schema == "rf2":
        return "The release was loaded."
    return f"{AVAILABLE_SNOMED_SCHEMAS[schema]} answered."


async def ping_guide() -> str:
    repository = PARAMS.api.editorial_guide_repo
    tag = PARAMS.api.editorial_guide_tag
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(60.0)) as client:
        tags = await list_editions(client, repository)
    if tag:
        if tag not in tags:
            raise BouzygesError(f"{repository} has no tag {tag}.")
        return f"{repository} has the tag {tag}."
    editions = [t for t in tags if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t)]
    if not editions:
        raise BouzygesError(f"{repository} has no date-named tags.")
    return (
        f"{repository} has {len(editions)} editions, the newest is "
        f"{max(editions)}."
    )


def _ping_model(params: APIParameters, env: EnvironmentParameters) -> str:
    """Blocks, and runs an event loop of its own: call it in a thread."""
    client = httpx2.AsyncClient(
        limits=httpx2.Limits(max_keepalive_connections=0),
        timeout=httpx2.Timeout(60.0),
    )
    with _warnings() as warnings:
        common = {
            "prompt_format": OpenAIPromptFormat(),
            "api_parameters": params,
            "http_client": client,
            "model": params.llm_model_id,
        }
        match params.prompter:
            case "openai":
                prompter = OpenAIPrompter(**common)
            case "azure":
                prompter = OpenAIAzurePrompter(
                    api_key=env.AZURE_API_KEY,
                    azure_endpoint=params.azure_endpoint
                    or env.AZURE_API_ENDPOINT,
                    **common,
                )
            case _:
                raise BouzygesError("Choose a prompter first.")
        try:
            if params.prompter == "azure":
                return _ping_azure(prompter, params.llm_model_id)
            answered = prompter.ping()
        finally:
            asyncio.run(client.aclose())
    if not answered:
        reason = warnings[-1] if warnings else "The API did not answer."
        raise BouzygesError(reason)
    return f"The API answered and lists the model {params.llm_model_id}."


def _ping_azure(prompter: OpenAIAzurePrompter, deployment: str) -> str:
    """\
Azure lists base models, not deployments, so `ping` can not be asked about the
deployment: only whether the endpoint answers with a list.
"""
    models = asyncio.run(prompter._ping())
    if not isinstance(getattr(models, "data", None), list):
        raise BouzygesError(
            "The endpoint did not list its models: is it an Azure OpenAI one?"
        )
    return (
        f"The connection works. The deployment name {deployment} was not "
        "verified."
    )


async def ping_model() -> str:
    # A test must not create the prompt cache
    params = PARAMS.api.model_copy(update={"cache_db": None})
    env = PARAMS.env.model_copy()
    # The prompter runs its own event loop, which a running one forbids
    return await asyncio.to_thread(_ping_model, params, env)


class ConnectionTest(QtWidgets.QWidget):
    """A button that runs `probe`, and what came of it."""

    def __init__(
        self,
        probe: Callable[[], Awaitable[str]],
        timeout: Callable[[], float],
    ) -> None:
        super().__init__()
        self.probe = probe
        self.timeout = timeout
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self._task: asyncio.Future | None = None
        # Tells the outcome of an abandoned test from the current one
        self._generation = 0

        self.button = QtWidgets.QPushButton("Test connection")
        self.button.clicked.connect(self.clicked)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.status = hint()

        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.button)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.button.setEnabled(not busy)
        self.cancel_button.setVisible(busy)

    @qasync.asyncSlot()
    async def clicked(self) -> None:
        await self.run()

    async def run(self) -> None:
        if self._task is not None:
            return
        self._generation += 1
        generation = self._generation
        limit = self.timeout()
        self._set_busy(True)
        self.status.setText("Testing...")
        self._task = asyncio.ensure_future(
            asyncio.wait_for(self.probe(), limit)
        )
        try:
            outcome = f"\u2713 {await self._task}"
        except TimeoutError:
            outcome = (
                f"No answer within {limit:g} s. Is the server running and "
                "reachable? The log may say more."
            )
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            outcome = "Cancelled."
        except Exception as e:  # anything the server or client raises
            self.logger.warning(f"Connection test failed: {e}")
            outcome = f"Connection failed: {str(e) or type(e).__name__}"
        if generation == self._generation:
            self._task = None
            self._set_busy(False)
            self.status.setText(outcome)

    def cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()

    def reset(self) -> None:
        """Abandon the test and forget its outcome: the settings changed."""
        self._generation += 1
        self.cancel()
        self._task = None
        self._set_busy(False)
        self.status.clear()
