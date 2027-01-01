import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Collection, Coroutine
from functools import wraps
from typing import Any, TypeVar

from bouzyges.history import current_history, record_usage
from bouzyges.parameters import LLMParameters
from bouzyges.prompt import Prompt, PromptFormat, StructuredPromptFormat
from bouzyges.parameters.defaults import DEFAULT_REPEAT_PROMPTS
from bouzyges.utils.constants import NULL_ANSWER
from bouzyges.utils.exceptions import PrompterError, PrompterInitError
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.types import (
    BooleanAnswer,
    EscapeHatch,
    SCTDescription,
)

from .cache import PromptCache

AttemptCount = int
PromptAnswerT = TypeVar("PromptAnswerT", bool, SCTDescription | EscapeHatch)


def ask_many(method: Callable[..., Coroutine[Any, Any, PromptAnswerT]]):
    """\
Decorator for methods that require prompting. Will repeat the prompt until
enough correct answers are received.
"""

    @wraps(method)
    async def wrapper(self, *args, **kwargs) -> PromptAnswerT:
        attempt = 1
        winning_attempts = math.ceil(self.min_attempts / 2)
        options_count: Counter[SCTDescription | bool | EscapeHatch] = Counter()
        while True:
            kwargs["attempt"] = attempt
            answer = await method(self, *args, **kwargs)
            options_count.update([answer])
            if options_count[answer] >= winning_attempts:
                current_history().llm_vote(
                    answer,
                    {str(k): n for k, n in options_count.items()},
                )
                return answer
            attempt += 1

    return wrapper


class Prompter(ABC):
    """\
Interfaces prompts to the LLM agent and parses answers.
"""

    _model_id: str = "UNKNOWN"
    min_attempts: int = DEFAULT_REPEAT_PROMPTS

    @property
    def model_id(self) -> str:
        return self._model_id

    def __init__(
        self,
        llm_parameters: LLMParameters,
        *args,
        cache_db: str | None,
        prompt_format: PromptFormat,
        **kwargs,
    ):
        _ = args, kwargs
        self.prompt_format = prompt_format
        self.logger = LOGGER.getChild(self.__class__.__name__)
        if cache_db is not None:
            try:
                self.cache = PromptCache.use_db(cache_db)
            except Exception as e:
                self.logger.error(
                    "Could not connect (create) to the cache DB", exc_info=e
                )
                raise PrompterInitError(e)
        else:
            self.cache = None

    @staticmethod
    def unwrap_class_answer(
        answer: str,
        options: Collection[SCTDescription] = (),
        escape_hatch: SCTDescription | None = EscapeHatch.WORD,
    ) -> SCTDescription | EscapeHatch:
        """\
Check if answer has exactly one valid option.

Assumes that the answer is a valid option if it is wrapped in brackets.
"""
        last_line = answer.strip().splitlines()[-1]
        # Try to parse the last line, then the answer as a whole
        look_at = [last_line, answer]

        if not options:
            for text in look_at:
                # Return the answer in brackets, if there is one
                if text.count("[") == text.count("]") == 1:
                    start = text.index("[") + 1
                    end = text.index("]")
                    return SCTDescription(text[start:end])

            raise PrompterError(
                "Could not find a unique option in the answer:", last_line
            )

        wrapped_options = {
            PromptFormat.wrap_term(option): option for option in options
        }

        if escape_hatch is not None:
            wrapped_options = {
                **wrapped_options,
                escape_hatch: escape_hatch,
            }

        for text in look_at:
            counts = {}
            for option in wrapped_options:
                counts[option] = text.count(option)

            # Check if there is exactly one option present
            if sum(map(bool, counts.values())) == 1:
                for option, count in counts.items():
                    if count:
                        return (
                            SCTDescription(option[1:-1])
                            if option != escape_hatch
                            else NULL_ANSWER
                        )

            # Return the last encountered option in brackets
            indices: dict[SCTDescription | EscapeHatch, int] = {
                option: text.rfind(wrapped)
                for wrapped, option in wrapped_options.items()
            }
            if any(index != -1 for index in indices.values()):
                last = max(indices, key=lambda k: indices.get(k, -1))
                return NULL_ANSWER if last == escape_hatch else last

        raise PrompterError(
            "Could not find a unique option in the answer:", last_line
        )

    @staticmethod
    def unwrap_bool_answer(
        answer: str,
        yes: str = BooleanAnswer.YES,
        no: str = BooleanAnswer.NO,
    ) -> bool:
        """\
Check if the answer contains a yes or no option.
"""
        # Try to parse the last line, then the answer as a whole. Stripping
        # leaves no empty last line, and an empty answer has no lines at all
        for text in (*answer.strip().splitlines()[-1:], answer):
            if (yes in text) != (no in text):
                return yes in text

        raise PrompterError(
            "Could not find an unambiguous boolean answer in the response"
        )

    def _read_bool_answer(self, answer: str) -> bool:
        words = self.prompt_format.words
        if isinstance(self.prompt_format, StructuredPromptFormat):
            answers = (words.yes, words.no)
            return self.prompt_format.read_answer(answer, answers) == words.yes
        return self.unwrap_bool_answer(answer, words.yes, words.no)

    def _read_class_answer(
        self,
        answer: str,
        options: Collection[SCTDescription],
        escape_hatch: SCTDescription | None,
    ) -> SCTDescription | EscapeHatch:
        if not isinstance(self.prompt_format, StructuredPromptFormat):
            return self.unwrap_class_answer(answer, options, escape_hatch)
        answers = [*options]
        if escape_hatch is not None:
            answers.append(escape_hatch)
        read = self.prompt_format.read_answer(answer, answers)
        return NULL_ANSWER if read == escape_hatch else read

    async def _choose(
        self,
        options: Collection[SCTDescription],
        allow_escape: bool,
        ask: Callable[
            [Collection[SCTDescription]],
            Coroutine[Any, Any, SCTDescription | EscapeHatch],
        ],
    ) -> SCTDescription | EscapeHatch:
        """\
Ask about a list too long for one question in parts, then about the winners of
the parts, in as many rounds as it takes.
"""
        parts = self.prompt_format.split_options(options, allow_escape)
        if len(parts) == 1:
            return await ask(options)
        self.logger.info(
            f"Asking about {len(options)} options in {len(parts)} parts"
        )
        winners: list[SCTDescription] = []
        for part in parts:
            answer = await ask(part)
            if not isinstance(answer, EscapeHatch):
                winners.append(answer)
        if not winners:
            return NULL_ANSWER
        if len(winners) == 1:
            return winners[0]
        return await self._choose(winners, allow_escape, ask)

    async def prompt_supertype(
        self,
        term: str,
        options: Collection[SCTDescription],
        allow_escape: bool = True,
        term_context: str | None = None,
        options_context: dict[SCTDescription, str] | None = None,
    ) -> SCTDescription | EscapeHatch:
        """\
Prompt the model to choose the best matching proximal ancestor for a term.
"""
        return await self._choose(
            options,
            allow_escape,
            lambda part: self._vote_supertype(
                term, part, allow_escape, term_context, options_context
            ),
        )

    @ask_many
    async def _vote_supertype(
        self,
        term: str,
        options: Collection[SCTDescription],
        allow_escape: bool,
        term_context: str | None,
        options_context: dict[SCTDescription, str] | None,
        attempt: int = 1,
    ) -> SCTDescription | EscapeHatch:
        # Construct the prompt
        prompt: Prompt = self.prompt_format.form_supertype(
            term, options, allow_escape, term_context, options_context
        )
        self.logger.debug(f"Constructed prompt: f{prompt.prompt_message}")
        self.logger.debug(f"Getting answer #{attempt}")

        if cached_answer := self.cache_get(prompt, attempt):
            answer = self._read_class_answer(
                cached_answer, options, prompt.escape_hatch
            )
        else:
            # Get the answer
            answer = await self._prompt_class_answer(
                allow_escape, options, prompt, attempt
            )
        self.logger.info(f"Agent answer: {answer} is a supertype of {term}")
        return answer

    @ask_many
    async def prompt_attr_presence(
        self,
        term: str,
        attribute: SCTDescription,
        term_context: str | None = None,
        attribute_context: str | None = None,
        attempt: int = 1,
    ) -> bool:
        prompt: Prompt = self.prompt_format.form_attr_presence(
            term, attribute, term_context, attribute_context
        )
        self.logger.debug(f"Constructed prompt: f{prompt.prompt_message}")
        self.logger.debug(f"Getting answer #{attempt}")

        if cached_answer := self.cache_get(prompt, attempt):
            answer = self._read_bool_answer(cached_answer)
        else:
            answer = await self._prompt_bool_answer(prompt, attempt)
        self.logger.info(
            f"Agent answer: The attribute '{attribute}' is "
            f"{'present' if answer else 'absent'} in '{term}'"
        )
        return answer

    async def prompt_attr_value(
        self,
        term: str,
        attribute: SCTDescription,
        options: Collection[SCTDescription],
        term_context: str | None = None,
        attribute_context: str | None = None,
        options_context: dict[SCTDescription, str] | None = None,
        allow_escape: bool = True,
        current_value: SCTDescription | None = None,
    ) -> SCTDescription | EscapeHatch:
        """\
Prompt the model to choose the value of an attribute in a term.
"""
        return await self._choose(
            options,
            allow_escape,
            lambda part: self._vote_attr_value(
                term,
                attribute,
                part,
                term_context,
                attribute_context,
                options_context,
                allow_escape,
                current_value,
            ),
        )

    @ask_many
    async def _vote_attr_value(
        self,
        term: str,
        attribute: SCTDescription,
        options: Collection[SCTDescription],
        term_context: str | None,
        attribute_context: str | None,
        options_context: dict[SCTDescription, str] | None,
        allow_escape: bool,
        current_value: SCTDescription | None,
        attempt: int = 1,
    ) -> SCTDescription | EscapeHatch:
        prompt: Prompt = self.prompt_format.form_attr_value(
            term,
            attribute,
            options,
            term_context,
            attribute_context,
            options_context,
            allow_escape,
            **{"current_value": current_value} if current_value else {},
        )
        self.logger.debug(f"Constructed prompt: f{prompt.prompt_message}")
        self.logger.debug(f"Getting answer #{attempt}")

        if cached_answer := self.cache_get(prompt, attempt):
            answer = self._read_class_answer(
                cached_answer, options, prompt.escape_hatch
            )
        else:
            answer = await self._prompt_class_answer(
                allow_escape, options, prompt, attempt
            )

        self.logger.info(
            f"Agent answer: The value of the attribute '{attribute}' in "
            f"'{term}' is '{answer}'"
        )
        return answer

    @ask_many
    async def prompt_subsumption(
        self,
        term: str,
        prospective_supertype: SCTDescription,
        term_context: str | None = None,
        supertype_context: str | None = None,
        attempt: int = 1,
        domain: str | None = None,
    ) -> bool:
        """\
Prompt the model to decide if a term is a subtype of a prospective supertype.

Only meant to be used for Primitive concepts: use Bouzyges.check_subsumption for
Fully Defined concepts.
"""
        prompt: Prompt = self.prompt_format.form_subsumption(
            term,
            prospective_supertype,
            term_context,
            supertype_context,
            domain,
        )
        self.logger.debug(f"Constructed prompt: f{prompt.prompt_message}")
        self.logger.debug(f"Getting answer #{attempt}")

        if cached_answer := self.cache_get(prompt, attempt):
            answer = self._read_bool_answer(cached_answer)
        else:
            answer = await self._prompt_bool_answer(prompt, attempt)

        self.logger.info(
            f"From cache: The term '{term}' is "
            f"{'a subtype' if answer else 'not a subtype'} "
            f"of '{prospective_supertype}'"
        )
        return answer

    async def compress_note(self, section: str) -> str:
        """\
Distil a section of the Editorial Guide. Only LLM prompters can do that.
"""
        raise PrompterError(f"{type(self).__name__} can not compress texts")

    async def check_connection(self) -> str | None:
        """\
Raise if a run can not get answers. To be awaited before a run.
Return what could not be checked, if anything.
"""

    @staticmethod
    def _record_answer(
        prompt: Prompt, response: str | None, attempt: int, *, cached: bool
    ) -> None:
        current_history().llm_response(
            messages=prompt.prompt_message,
            response=response,
            attempt=attempt,
            cached=cached,
        )

    def cache_remember(self, prompt: Prompt, answer: str, attempt: int) -> None:
        if self.cache:
            self.cache.remember(self._model_id, prompt, answer, attempt)

    def cache_get(self, prompt: Prompt, attempt: int) -> str | None:
        if not self.cache:
            return None
        if answer := self.cache.get(self._model_id, prompt, attempt):
            # Every answer found is used: record it here, for all questions
            self._record_answer(prompt, answer, attempt, cached=True)
            record_usage("llm", self._model_id, cached=True)
        return answer

    # Following methods are abstract and represent common queries to the model
    @abstractmethod
    async def _prompt_bool_answer(
        self, prompt: Prompt, record_attempt: int
    ) -> bool:
        """\
Send a prompt to the counterpart agent to obtain the answer
"""

    @abstractmethod
    async def _prompt_class_answer(
        self,
        allow_escape: bool,
        options: Collection[SCTDescription],
        prompt: Prompt,
        record_attempt: int,
    ) -> SCTDescription | EscapeHatch:
        """\
Send a prompt to the counterpart agent to obtain a single choice answer.
"""

    @abstractmethod
    def report_usage(self) -> None:
        """\
Report the usage of the API to the provider.

Form is not specified, as it is provider-specific.
"""
