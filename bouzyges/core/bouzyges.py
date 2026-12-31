import asyncio
import dataclasses
import contextlib
import datetime
import importlib.metadata
import logging
import os
import sys
from bouzyges.snomed import AVAILABLE_SCHEMAS, SnomedAPI
from bouzyges.snomed.editorial_guide import EditorialGuide
from bouzyges.parameters import PARAMS
from bouzyges.history import (
    HISTORY_FILE,
    SCHEMA_VERSION,
    Answers,
    History,
    concept_ref,
    end_last_line,
)
from bouzyges.resume import Resume
from bouzyges.decider import CascadeDecider, Decider, LLMDecider
from bouzyges.systemone import AnswerCache, SystemOneClient

from bouzyges.utils.logger import LOGGER
from .worker import BouzygesWorker
from bouzyges.file_io import FileReader, FileWriter

from typing import (
    Callable,
    Iterable,
    Self,
)
from bouzyges.utils.exceptions import (
    BouzygesError,
    OutputError,
    SnomedRequestError,
    SystemOneUnavailableError,
)
from bouzyges.utils.decorators import TRANSIENT_STATUSES

import httpx2
import openai
from bouzyges.prompt import (
    OpenAIPromptFormat,
)
from bouzyges.prompt.validation import run_prompt_problems
from bouzyges.parameters.defaults import (
    DEFAULT_GUIDE_CACHE_DIR,
    DEFAULT_REPEAT_PROMPTS,
    DEFAULT_S1_ENDPOINT,
)

from bouzyges.prompter import (
    Prompter,
    OpenAIAzurePrompter,
    OpenAIPrompter,
)
from bouzyges.models import (
    FailedTerm,
    SemanticPortrait,
    WrappedResult,
)


# After this many terms fail in a row, the servers are checked
MAX_CONSECUTIVE_FAILURES = 5


# Trouble that may pass, and rejected credentials
SERVER_FAILURE_STATUSES = TRANSIENT_STATUSES | {401, 403, 409}


class _ServerDownError(BouzygesError):
    """Raised to abandon the run."""


def _is_server_failure(error: BaseException | None) -> bool:
    """\
Is a server in trouble, or turning us down altogether? Not so if it only
rejected a request, as one about a term too long for the model.
"""
    while error is not None:
        if isinstance(
            error,
            (openai.APIStatusError, SnomedRequestError, httpx2.HTTPStatusError),
        ):
            return (
                # A completion is not found if the model or endpoint is gone
                isinstance(
                    error, (openai.InternalServerError, openai.NotFoundError)
                )
                or error.response.status_code in SERVER_FAILURE_STATUSES
            )
        if isinstance(
            error, (httpx2.TransportError, openai.APIConnectionError)
        ):
            return True
        error = error.__cause__
    return False


def _refuses_everything(error: BaseException | None) -> bool:
    """\
Is the run beyond saving, whatever the next term is? So if the LLM API rejects
the key, has run out of credit or does not find the model, or the SNOMED server
answers 404: it is only asked for concepts that are built in or came from it.
"""
    while error is not None:
        if isinstance(
            error, (openai.NotFoundError, openai.AuthenticationError)
        ):
            return True
        if isinstance(error, (SnomedRequestError, httpx2.HTTPStatusError)):
            return error.response.status_code == 404
        if isinstance(error, openai.RateLimitError):
            return error.code == "insufficient_quota"
        error = error.__cause__
    return False


# Main logic host
class Bouzyges:
    """\
Main logic host for the Bouzyges system.
"""

    # Answers the questions of the workers, None to ask the prompter
    decider: Decider | None = None

    def __init__(
        self,
        snomed: SnomedAPI,
        prompter: Prompter,
        portraits: Iterable[SemanticPortrait],
        guide: EditorialGuide | None = None,
        *,
        run_dir: str,
        resume: Resume | None = None,
        decider: Decider | None = None,
    ):
        self.decider = decider
        self.run_dir = run_dir
        self.history = History()
        self.resume = resume
        self.answers: dict[str, Answers] = resume.answers if resume else {}
        self.guide = guide
        self.snomed = snomed
        self.prompter = prompter
        self.logger = LOGGER.getChild(self.__class__.__name__)

        self.portraits: dict[str, SemanticPortrait] = {}
        for portrait in portraits:
            if portrait.job_id in self.portraits:
                self.logger.warning(
                    "Duplicate input row, processed once: "
                    f"'{portrait.source_term}' {dict(portrait.metadata)}"
                )
                continue
            self.portraits[portrait.job_id] = portrait

        self.results: list[WrappedResult] = []
        self.failures: list[FailedTerm] = []

    @staticmethod
    async def read_file(
        logger: logging.Logger,
        http_client: httpx2.AsyncClient,
        prep_dict: dict,
        ready_callback: Callable,
    ) -> None:
        """\
Read the input file and parse it into a list of SemanticPortrait objects.
"""
        _ = http_client
        # Read file for portraits
        if not PARAMS.read.file:
            raise BouzygesError("No input file specified!")
        logger.info("Reading input file...")
        reader = FileReader(PARAMS.read)
        reader.read()
        if reader.content is None:
            raise BouzygesError("Could not read the input file")
        portraits = reader.parse()
        logger.info(f"Read {len(portraits)} portraits")
        prep_dict["portraits"] = portraits
        logger.info("FILE READ")
        ready_callback()

    @staticmethod
    async def get_snomed(
        logger: logging.Logger,
        http_client: httpx2.AsyncClient,
        prep_dict: dict,
        ready_callback: Callable,
    ) -> None:
        """\
Initialize the SnomedAPI object for the configured schema.
"""
        logger.info("Initializing SNOMED server connection...")
        try:
            snomed = await AVAILABLE_SCHEMAS[PARAMS.snomed.api_schema].init(
                PARAMS.snomed.url, http_client
            )
        except Exception as e:
            logger.error("Could not connect to SNOMED server", exc_info=e)
            raise
        await snomed.load_entry_domains(PARAMS.snomed.entry_domain_sctid)
        prep_dict["snomed"] = snomed
        logger.info("SNOMED SERVER INITIALIZED")
        ready_callback()

    @staticmethod
    async def get_guide(
        logger: logging.Logger,
        http_client: httpx2.AsyncClient,
        snomed: SnomedAPI,
    ) -> EditorialGuide | None:
        """\
Load the Editorial Guide for the release of the SNOMED server, if enabled.
"""
        if not PARAMS.eg.enabled:
            logger.info("Editorial Guide definitions are turned off")
            return None
        logger.info("Loading SNOMED CT Editorial Guide...")
        try:
            guide = await EditorialGuide.load(
                await snomed.get_release_date(),
                http_client,
                PARAMS.eg.dir or DEFAULT_GUIDE_CACHE_DIR,
                PARAMS.eg.tag,
                PARAMS.eg.repo,
            )
        except Exception as e:
            logger.error(
                "Could not load the Editorial Guide. It can be turned off "
                'with the "eg.enabled" option.',
                exc_info=e,
            )
            raise
        logger.info("EDITORIAL GUIDE LOADED")
        return guide

    @staticmethod
    async def get_prompter(
        logger: logging.Logger,
        http_client: httpx2.AsyncClient,
        prep_dict: dict,
        ready_callback: Callable,
    ):
        logger.info("Initializing prompter...")
        repeat_prompts = (
            DEFAULT_REPEAT_PROMPTS
            if PARAMS.llm.repeat_prompts is None
            else PARAMS.llm.repeat_prompts
        )
        prompter: Prompter
        match PARAMS.llm.prompter:
            case "openai":
                prompter = OpenAIPrompter(
                    prompt_format=OpenAIPromptFormat(
                        PARAMS.llm.prompts, PARAMS.llm.api_options
                    ),
                    llm_parameters=PARAMS.llm,
                    cache_db=PARAMS.run.cache_db,
                    http_client=http_client,
                    repeat_prompts=repeat_prompts,
                    model=PARAMS.llm.model_id,
                )

            case "azure":
                prompter = OpenAIAzurePrompter(
                    prompt_format=OpenAIPromptFormat(
                        PARAMS.llm.prompts, PARAMS.llm.api_options
                    ),
                    llm_parameters=PARAMS.llm,
                    cache_db=PARAMS.run.cache_db,
                    http_client=http_client,
                    repeat_prompts=repeat_prompts,
                    api_key=PARAMS.env.AZURE_API_KEY,
                    azure_endpoint=PARAMS.llm.azure_endpoint
                    or PARAMS.env.AZURE_API_ENDPOINT,
                    model=PARAMS.llm.model_id,
                )

            case _:
                raise ValueError("Invalid prompter option")
        await prompter.check_connection()
        prep_dict["prompter"] = prompter
        logger.info("PROMPTER INITIALIZED")
        ready_callback()

    @staticmethod
    async def get_decider(
        http_client: httpx2.AsyncClient, prompter: Prompter
    ) -> Decider | None:
        """A cascade from System One to the LLM, if asked for."""
        if not PARAMS.s1.enabled:
            return None
        api_key = os.getenv("S1_API_KEY") or PARAMS.env.S1_API_KEY
        if not api_key:
            raise BouzygesError("Can not use System One without S1_API_KEY")
        cache = None
        if PARAMS.run.cache_db is not None:
            cache = AnswerCache(PARAMS.run.cache_db)
        client = SystemOneClient(
            PARAMS.s1.endpoint
            or os.getenv("S1_ENDPOINT")
            or DEFAULT_S1_ENDPOINT,
            PARAMS.s1.model,
            api_key,
            http_client,
            PARAMS.s1.request_timeout,
            cache,
        )
        decider = CascadeDecider(client, LLMDecider(prompter), PARAMS.s1)
        await decider.check_connection()
        return decider

    @classmethod
    async def prepare(
        cls, progress_callback, run_dir: str, resume: Resume | None = None
    ) -> Self:
        logger = LOGGER.getChild(cls.__name__)
        if problems := run_prompt_problems(PARAMS):
            raise BouzygesError(f"Invalid prompts. {' '.join(problems)}")
        progress_callback(0, 3)

        prep_dict = {}

        def report_completion():
            progress_callback(len(prep_dict), 3)

        limits = httpx2.Limits(
            max_connections=20, max_keepalive_connections=0, keepalive_expiry=0
        )
        timeout = httpx2.Timeout(60.0)
        http_client = httpx2.AsyncClient(limits=limits, timeout=timeout)
        futures = []
        for task in (cls.get_snomed, cls.get_prompter, cls.read_file):
            futures.append(
                task(logger, http_client, prep_dict, report_completion)
            )

        await asyncio.gather(*futures)
        decider = await cls.get_decider(http_client, prep_dict["prompter"])
        if resume:
            await resume.check_release(prep_dict["snomed"])
        guide = await cls.get_guide(logger, http_client, prep_dict["snomed"])
        if guide and PARAMS.eg.compress:
            prompter = prep_dict["prompter"]
            guide.compress_with(prompter.compress_note)

        return cls(
            **prep_dict,
            guide=guide,
            run_dir=run_dir,
            resume=resume,
            decider=decider,
        )

    async def _check_servers(self) -> None:
        """Raise if the SNOMED server or a model API can not be used."""
        await self.snomed.check_server()
        await self.prompter.check_connection()
        if self.decider:
            await self.decider.check_connection()

    async def _record_start(self, job_ids: set[str]) -> None:
        """Head the history with what its staleness is judged by, and jobs."""
        if self.history.path is None:
            return
        prompt_format = self.prompter.prompt_format
        prompts = None
        if isinstance(prompt_format, OpenAIPromptFormat):
            prompts = {
                "templates": {
                    name: [dict(message) for message in template]
                    for name, template in prompt_format.templates.items()
                },
                "words": dataclasses.asdict(prompt_format.words),
                "api_options": dict(prompt_format.default_api_options),
            }
        release = await self.snomed.get_release_date()
        self.history.write(
            "run",
            format=SCHEMA_VERSION,
            run=os.path.basename(self.run_dir),
            app_version=importlib.metadata.version("Bouzyges"),
            snomed_release=release and release.isoformat(),
            model=self.prompter.model_id,
            repeat_prompts=self.prompter.min_attempts,
            s1=self.decider and self.decider.describe(),
            editorial_guide_tag=self.guide and self.guide.tag,
            prompts=prompts,
            # To be found when resuming from another directory
            input_file=os.path.abspath(PARAMS.read.file),
            # Holds no secrets: those are not part of a config
            config=PARAMS.model_dump(),
        )
        for job_id, portrait in self.portraits.items():
            if job_id not in job_ids:
                continue
            self.history.for_job(job_id).write(
                "job",
                vocab=portrait.metadata.get("vocab"),
                code=portrait.metadata.get("code"),
                term=portrait.source_term,
                context=list(portrait.context or ()),
            )

    def _record_done(self, job_id: str, result: WrappedResult) -> None:
        if self.history.path is None:
            return
        portrait = result.portrait
        names = result.attribute_names
        self.history.for_job(job_id).write(
            "done",
            anchors=[concept_ref(*item) for item in result.name_map.items()],
            attributes=[
                {
                    "attribute": attribute,
                    "value": value,
                    "attribute_term": names.get(attribute),
                    "value_term": names.get(value),
                }
                for attribute, value in portrait.attributes.items()
            ],
            scg=portrait.to_scg(),
        )

    async def _run(self, progress_callback) -> bool:
        """Main routine"""
        start_time = datetime.datetime.now()
        self.logger.info(f"Started at: {start_time}")

        self.history = History(
            os.path.join(self.run_dir, HISTORY_FILE),
            rules=PARAMS.history.rules,
            llm_detail=PARAMS.history.llm_detail,
        )
        # Terms that a resumed run has finished already are left alone
        finished = self.resume.done if self.resume else set()
        failed_before = self.resume.failed if self.resume else set()
        rejected = self.resume.rejected if self.resume else {}
        if self.resume and self.history.path:
            end_last_line(self.history.path)
        # Jobs that have no terminal event yet
        unfinished = set(self.portraits) - finished

        workers = [
            BouzygesWorker(i, portrait, self)
            for i, (job_id, portrait) in enumerate(self.portraits.items())
            if job_id in unfinished
        ]

        for worker in workers:
            job_id = worker.portrait.job_id
            if job_id in rejected:
                worker.replaces = rejected[job_id]
                worker.rejected = True

        done: list[BouzygesWorker] = []

        def report_progress(worker: BouzygesWorker):
            done.append(worker)
            # Of all terms: a resumed run has some of them behind it
            progress_callback(len(finished) + len(done), len(self.portraits))

        progress_callback(len(finished), len(self.portraits))

        semaphore = asyncio.Semaphore(PARAMS.run.max_concurrent_workers)
        writer = FileWriter(
            os.path.join(self.run_dir, PARAMS.write.file),
            write_parameters=PARAMS.write,
            format=PARAMS.format,
            append=True,
            logger=self.logger,
        )
        self.failures = []
        consecutive_failures = 0
        checking = asyncio.Lock()

        async def abort_if_down(error: Exception) -> None:
            nonlocal consecutive_failures
            async with checking:
                # Others wait here for the check, which may clear the count
                if consecutive_failures < MAX_CONSECUTIVE_FAILURES:
                    return
                reason = (
                    f"{consecutive_failures} terms in a row got no answer "
                    f"from a server, the last one: {error}"
                )
                try:
                    await self._check_servers()
                except Exception as down:
                    raise _ServerDownError(
                        f"{reason}; the server check failed: {down}"
                    ) from down
                self.logger.warning(
                    f"{reason}. The servers pass their check, so going on"
                )
                consecutive_failures = 0

        def forget_failure(portrait: SemanticPortrait) -> None:
            """Take out what an earlier attempt at a term has left behind."""
            if portrait.job_id not in failed_before:
                return
            try:
                writer.remove_failure(portrait)
            except (OSError, ValueError) as e:
                raise OutputError(f"Could not write to the output: {e}") from e

        async def run_limited(worker: BouzygesWorker) -> WrappedResult | None:
            nonlocal consecutive_failures
            async with semaphore:
                try:
                    result = await worker.run(report_progress)
                except OutputError, SystemOneUnavailableError:
                    # No fault of the term, and the run can not go on
                    raise
                except Exception as e:  # noqa: BLE001, logged by the worker
                    failure = FailedTerm(
                        worker.portrait, f"{type(e).__name__}: {e}"
                    )
                    self.failures.append(failure)
                    forget_failure(worker.portrait)
                    try:
                        worker.forget_rejected()
                    except (OSError, ValueError) as error:
                        raise OutputError(
                            f"Could not write to the output: {error}"
                        ) from error
                    writer.write_failures([failure])
                    job_id = worker.portrait.job_id
                    self.history.for_job(job_id).write(
                        "failed", error=failure.error
                    )
                    unfinished.discard(job_id)
                    report_progress(worker)
                    if _refuses_everything(e):
                        raise _ServerDownError(failure.error) from e
                    if not _is_server_failure(e):
                        consecutive_failures = 0
                        return None
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        await abort_if_down(e)
                    return None
                consecutive_failures = 0
                forget_failure(worker.portrait)
                job_id = worker.portrait.job_id
                self._record_done(job_id, result)
                unfinished.discard(job_id)
                return result

        tasks: list[asyncio.Task[WrappedResult | None]] = []
        completed = True
        try:
            await self._record_start(set(unfinished))
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(run_limited(w)) for w in workers]
        except* Exception as errors:
            completed = False
            self.logger.error(
                f"Run aborted: {errors.exceptions[0]} "
                f"({len(workers) - len(done)} terms were not processed)"
            )
        finally:
            stopped = isinstance(sys.exception(), asyncio.CancelledError)
            # An unwritable history must not hide why the run ended
            with contextlib.suppress(OutputError):
                for job_id in sorted(unfinished):
                    self.history.for_job(job_id).write(
                        "stopped", reason="cancelled" if stopped else "aborted"
                    )
            self.logger.info("Closing SNOMED server connection")
            await self.snomed.async_client.aclose()

        self.results = [
            result
            for task in tasks
            if not task.cancelled()
            and task.exception() is None
            and (result := task.result()) is not None
        ]
        if self.failures:
            self.logger.error(
                f"{len(self.failures)} of {len(workers)} terms failed; "
                f"recorded in "
                + (
                    self.history.path
                    if PARAMS.format == "history_only"
                    else writer.failures_path
                )
            )

        self.logger.info("Routine finished")
        self.logger.info(
            f"Time taken (s): "
            f"{(datetime.datetime.now() - start_time).total_seconds()}"
        )

        return completed and not self.failures

    async def run(self, progress_callback) -> bool:
        """\
Run the Bouzyges system. Return whether every term got a result.
"""
        return await self._run(progress_callback)
