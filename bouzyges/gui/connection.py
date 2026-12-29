"""\
"Test connection": ask a server whether it answers, without freezing the window.

How pings and their retries behave is up to the SNOMED APIs and prompters;
here they only get a time limit and a way to give up.
"""

import asyncio
import os
import re
from collections.abc import Awaitable, Callable

import httpx2
import qasync
from PyQt6 import QtWidgets

from bouzyges.parameters import PARAMS, APIParameters, EnvironmentParameters
from bouzyges.parameters.defaults import DEFAULT_S1_ENDPOINT
from bouzyges.prompt import OpenAIPromptFormat
from bouzyges.prompter import OpenAIAzurePrompter, OpenAIPrompter
from bouzyges.snomed import AVAILABLE_SCHEMAS
from bouzyges.snomed.editorial_guide import list_editions
from bouzyges.systemone import SystemOneClient
from bouzyges.utils.constants import AVAILABLE_SNOMED_SCHEMAS
from bouzyges.utils.decorators import LOADING_RETRIES, PING_TIMEOUT
from bouzyges.utils.exceptions import BouzygesError
from bouzyges.utils.logger import LOGGER

from .widgets import hint

# As long as a run waits for a server that is still loading
SERVER_TIMEOUT = LOADING_RETRIES.budget + PING_TIMEOUT.read
LLM_TIMEOUT = SERVER_TIMEOUT
# Reading a whole release takes a while
RF2_TIMEOUT = 600.0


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


async def look_up_entry_domains(sctids: list[int]):
    """What the configured SNOMED source says about these SCTIDs."""
    schema = PARAMS.api.snomed_api_schema
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(60.0)) as client:
        api = AVAILABLE_SCHEMAS[schema](PARAMS.api.snomed_url, client)
        await api.ping()
        found, problems = await api.find_entry_domains(sctids)
        warnings = await api.entry_domain_warnings(found.values())
    return found, problems, warnings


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


def _create_prompter(
    params: APIParameters,
    env: EnvironmentParameters,
    http_client: httpx2.AsyncClient,
) -> OpenAIPrompter:
    """The prompter that a run would use."""
    common = {
        "prompt_format": OpenAIPromptFormat(),
        "api_parameters": params,
        "http_client": http_client,
        "model": params.llm_model_id,
    }
    match params.prompter:
        case "openai":
            return OpenAIPrompter(**common)
        case "azure":
            return OpenAIAzurePrompter(
                api_key=env.AZURE_API_KEY,
                azure_endpoint=params.azure_endpoint or env.AZURE_API_ENDPOINT,
                **common,
            )
        case _:
            raise BouzygesError("Choose a prompter first.")


async def ping_model() -> str:
    """The check that a run starts with."""
    # A test must not create the prompt cache
    params = PARAMS.api.model_copy(update={"cache_db": None})
    env = PARAMS.env.model_copy()
    async with httpx2.AsyncClient(
        limits=httpx2.Limits(max_keepalive_connections=0),
        timeout=httpx2.Timeout(60.0),
    ) as client:
        # Creating a prompter may download a tokenizer: keep the window alive
        prompter = await asyncio.to_thread(
            _create_prompter, params, env, client
        )
        unchecked = await prompter.check_connection()
    if unchecked is None:
        return f"The API answered and lists the model {params.llm_model_id}."
    return f"The connection works. {unchecked}"


async def ping_systemone() -> str:
    """The check that a run with System One starts with."""
    api_key = os.getenv("S1_API_KEY")
    if not api_key:
        raise BouzygesError("S1_API_KEY is not set.")
    async with httpx2.AsyncClient(
        limits=httpx2.Limits(max_keepalive_connections=0),
        timeout=httpx2.Timeout(60.0),
    ) as client:
        unchecked = await SystemOneClient(
            PARAMS.s1.endpoint
            or os.getenv("S1_ENDPOINT")
            or DEFAULT_S1_ENDPOINT,
            PARAMS.s1.model,
            api_key,
            client,
            PARAMS.s1.request_timeout,
        ).check_connection()
    if unchecked is None:
        return f"The API answered and lists the model {PARAMS.s1.model}."
    return f"The connection works. {unchecked}"


class ConnectionTest(QtWidgets.QWidget):
    """A button that runs `probe`, and what came of it."""

    def __init__(
        self,
        probe: Callable[[], Awaitable[str]],
        timeout: Callable[[], float],
        label: str = "Test connection",
        failure: str = "Connection failed",
    ) -> None:
        super().__init__()
        self.failure = failure
        self.probe = probe
        self.timeout = timeout
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self._task: asyncio.Future | None = None
        # Tells the outcome of an abandoned test from the current one
        self._generation = 0

        self.button = QtWidgets.QPushButton(label)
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
            self.logger.warning(f"{self.failure}: {e}")
            outcome = f"{self.failure}: {str(e) or type(e).__name__}"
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
