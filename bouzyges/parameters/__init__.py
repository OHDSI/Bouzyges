import json
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import pydantic
import yaml
from pydantic.json_schema import SkipJsonSchema

from bouzyges import snomedctl
from bouzyges.parameters.defaults import (
    DEFAULT_API_OPTIONS,
    DEFAULT_ENTRY_DOMAINS,
    DEFAULT_GUIDE_REPOSITORY,
    DEFAULT_MODEL,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_S1_CHOICE_BAND,
    DEFAULT_S1_CHOICE_MIN_PROBABILITY,
    DEFAULT_S1_MODEL,
    DEFAULT_S1_NOUL_ACCEPT,
    DEFAULT_S1_NOUL_REJECT,
    DEFAULT_S1_REQUEST_TIMEOUT,
    DEFAULT_SNOMED_URLS,
)
from bouzyges.parameters.endpoints import ENDPOINTS
from bouzyges.utils import env as env_files_loader
from bouzyges.utils import paths
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.types import (
    OutFormat,
    PrompterOption,
    SnomedSchemaOption,
    Url,
)


class ConfigModel(pydantic.BaseModel):
    """\
A part of the run configuration. Settings may be omitted, unknown ones are
rejected, and the docstring of a field is its documentation.
"""

    model_config = pydantic.ConfigDict(
        extra="forbid", use_attribute_docstrings=True
    )


class LoggingParameters(ConfigModel):
    """\
Parameters to control logging.
"""

    log_to_file: bool = True
    """Also write the log of each run to a file in its directory"""
    logging_level: Literal[10, 20, 30, 40] = 30
    """10 for DEBUG, 20 for INFO, 30 for WARNING, 40 for ERROR"""

    def update(self, level):
        self.logging_level = level
        LOGGER.setLevel(level=self.logging_level)


class HistoryParameters(ConfigModel):
    """\
Parameters of the history of each run, `history.jsonl` in its directory.
"""

    rules: bool = True
    """Also record what is decided by rules, without asking the LLM"""
    llm_detail: bool = False
    """\
Also record the messages sent to the LLM, every raw answer, whether it was
cached and the outcome of the vote. Takes much more space
"""


def repeated_sctids(sctids: list[int]) -> list[int]:
    return [sctid for sctid, n in Counter(sctids).items() if n > 1]


def repeated_message(sctids: list[int]) -> str:
    return f"Listed more than once: {', '.join(map(str, sctids))}"


class RF2Parameters(ConfigModel):
    """\
Which release the "rf2" schema reads: a downloaded one, named by `release`, or a
Snapshot directory of your own. With neither, the newest downloaded release.
"""

    release: int | None = pydantic.Field(None, ge=19000000, le=99999999)
    """\
Date of a downloaded International Edition release as YYYYMMDD, the version date
of its core module. `snomedctl download` fetches it; a run never does
"""
    filepath: str | None = None
    """\
Path to the `Snapshot` directory of an RF2 release, instead of a downloaded one
"""

    @pydantic.field_validator("release")
    @classmethod
    def a_date(cls, release: int | None) -> int | None:
        if release is not None:
            try:
                snomedctl.parse_release(str(release))
            except snomedctl.ReleaseError as e:
                raise ValueError(str(e)) from e
        return release

    @pydantic.model_validator(mode="after")
    def one_or_the_other(self):
        if self.release is not None and self.filepath is not None:
            raise ValueError("Set `release` or `filepath`, not both")
        return self

    def snapshot(self) -> Path:
        """The Snapshot directory to read. Nothing is downloaded."""
        if self.filepath is None:
            release = None if self.release is None else str(self.release)
            return snomedctl.find(release).path
        if not self.filepath.strip():
            raise snomedctl.ReleaseError(
                "Set `snomed.rf2.filepath` to the path of an RF2 Snapshot "
                "directory"
            )
        return Path(self.filepath.strip()).expanduser()


class SnomedParameters(ConfigModel):
    """\
Where SNOMED CT comes from. With the "rf2" schema, the default, Bouzyges reads
the files of a release itself, as `rf2` says. "snowstorm" and "hermes" are
terminology servers, and `url` is the endpoint of the one used.
"""

    api_schema: SnomedSchemaOption = "rf2"
    """\
Kind of the SNOMED CT source: "rf2" to read release files without a server, a
Snowstorm server, or a Hermes server
"""
    url: Url = DEFAULT_SNOMED_URLS["rf2"]
    """\
URL of the terminology server, not used with "rf2". If omitted, the default of
`api_schema` is used: "http://localhost:8080/" for snowstorm,
"http://localhost:8090/" for hermes. `SNOWSTORM_ENDPOINT` and
`HERMES_ENDPOINT` win over this
"""
    rf2: RF2Parameters = pydantic.Field(default_factory=RF2Parameters)
    """The release that the "rf2" schema reads"""
    entry_domain_sctid: list[pydantic.PositiveInt] = pydantic.Field(
        default_factory=lambda: list(DEFAULT_ENTRY_DOMAINS), min_length=1
    )
    """\
SCTIDs of the concepts a term can start from, Clinical finding and Procedure by
default. Any active concept will do. The model picks one for each term, and can
not refuse all; a single one is used without asking
"""
    hermes_upstream_only: bool = True
    """\
For development, not shown in the window: with "hermes", build attribute
suggestions from the routes of upstream Hermes only. Turn off to use
`/mrcm-domain-attributes`, which only a fork of Hermes has
"""

    @pydantic.field_validator("entry_domain_sctid")
    @classmethod
    def refuse_repeated_domains(cls, sctids: list[int]) -> list[int]:
        if repeated := repeated_sctids(sctids):
            raise ValueError(repeated_message(repeated))
        return sctids

    @pydantic.field_validator("rf2", mode="before")
    @classmethod
    def _unset_section(cls, value):
        # A section whose settings are all commented out parses as null
        return {} if value is None else value

    @pydantic.model_validator(mode="after")
    def default_url_of_schema(self):
        # An empty address is none
        if not self.url or "url" not in self.model_fields_set:
            self.use_default_url()
        elif self.api_schema == "rf2":
            raise ValueError(
                "`url` is the address of a terminology server. Set "
                "`api_schema` to the kind of yours, or remove `url` and give "
                "the path of a Snapshot directory as `rf2.filepath`"
            )
        return self

    def server_url(self) -> Url:
        """\
Where the source is: for a server, its variable wins over `url`; for "rf2", the
Snapshot directory, if the release is there.
"""
        if self.api_schema == "rf2":
            return Url(self.rf2.snapshot())
        endpoint = ENDPOINTS.get(self.api_schema)
        return self.url if endpoint is None else Url(endpoint.url(self.url))

    def use_default_url(self) -> None:
        """Follow the schema, as if no address had been given."""
        self.url = DEFAULT_SNOMED_URLS[self.api_schema]
        self.model_fields_set.discard("url")

    def warn_if_overridden(self, logger: logging.Logger) -> None:
        if endpoint := ENDPOINTS.get(self.api_schema):
            configured = self.url if "url" in self.model_fields_set else None
            endpoint.warn_if_overridden(configured, logger)


class EditorialGuideParameters(ConfigModel):
    """\
The SNOMED CT Editorial Guide, which defines the attributes asked about.
"""

    enabled: bool = True
    """\
Give the LLM the SNOMED CT Editorial Guide definition of the attribute asked
about. The guide is downloaded from GitHub
"""
    repo: str = DEFAULT_GUIDE_REPOSITORY
    """\
GitHub repository of the guide, as owner/name, e.g. a fork. Editions of a
repository other than the official one are kept in a subdirectory of their own
"""
    tag: str | None = None
    """Guide tag to use instead of the one matching the SNOMED CT release"""
    compress: bool = True
    """\
Have the LLM distil each definition from the whole section of the guide, instead
of taking its first sentence. Answers are kept in the cache of `run.cache_db`;
without one it is done again every run
"""
    dir: str | None = None
    """\
Directory for downloaded guide editions, "editorial_guide_cache" in the cache
directory of the user if null. The text of the guide has no licence, so keep it
out of version control
"""


class _CustomText(ConfigModel):
    """Settings that are only written out where they were changed."""

    @pydantic.model_serializer(mode="wrap")
    def only_what_is_set(self, handler):
        return {
            key: value
            for key, value in handler(self).items()
            if value is not None and value != {}
        }


class S1ChoicePrompt(_CustomText):
    """\
The text of a System One choice; the options are added by Bouzyges. Null is the
default.
"""

    instructions: str | None = None
    """What is asked"""


class S1NoulPrompt(S1ChoicePrompt):
    """The text of a System One yes-or-no question. Null is the default."""

    when_true: str | None = None
    """What a "yes" means"""
    when_false: str | None = None
    """What a "no" means"""


_EG_BACKGROUND = """\
Appended to the instructions when the Editorial Guide defines the attribute,
with {eg_attribute_context}
"""


class S1AttributeChoicePrompt(S1ChoicePrompt):
    """A System One choice about an attribute. Null is the default."""

    eg_background: str | None = pydantic.Field(None, description=_EG_BACKGROUND)


class S1AttributeNoulPrompt(S1NoulPrompt):
    """\
A System One yes-or-no question about an attribute. Null is the default.
"""

    eg_background: str | None = pydantic.Field(None, description=_EG_BACKGROUND)


class S1PromptParameters(_CustomText):
    """\
Texts of the System One questions, and the state sent with them, that replace
the default ones. Null is the default.
"""

    state: dict[str, Any] | None = None
    """\
What is sent about the term: a JSON object with {term} and {term_context} in its
texts. A text with an empty placeholder is left out with its key
"""
    supertype: S1ChoicePrompt | None = None
    """Choice of a supertype, with {term}"""
    attr_presence: S1AttributeNoulPrompt | None = None
    """Presence of an attribute, with {term} and {attribute}"""
    subsumption: S1NoulPrompt | None = None
    """Whether the term is a subtype of a concept, with {term} and {supertype}"""
    attr_value: S1AttributeChoicePrompt | None = None
    """Choice of an attribute value, with {term} and {attribute}"""
    attr_value_narrow: S1AttributeChoicePrompt | None = None
    """\
Choice of a narrower value than the one found, with {term}, {attribute} and
{current}
"""
    any_value_fits: S1AttributeNoulPrompt | None = None
    """\
Whether any value fits at all, with {term}, {attribute} and {options}
"""
    any_value_fits_narrow: S1AttributeNoulPrompt | None = None
    """\
Whether any narrower value is justified, with {term}, {attribute}, {current} and
{options}
"""


class SystemOneParameters(ConfigModel):
    """\
A System One decision model that answers the questions first, to spend less on
the LLM: only the answers it is not sure of are asked of the LLM. Its API key is
read from `S1_API_KEY`. The default thresholds are guesses, not tuned on data.
"""

    enabled: bool = True
    """\
Ask the System One model first. The run stops if it can not be reached
"""
    endpoint: Url | None = None
    """\
URL that questions are posted to, e.g.
"https://openrouter.ai/api/v1/systemone", by default that of the TypeSafe API.
`S1_ENDPOINT` wins over this
"""
    model: str = DEFAULT_S1_MODEL
    """Model to ask, e.g. "typesafe/jev-1.14" on OpenRouter"""
    request_timeout: float = pydantic.Field(DEFAULT_S1_REQUEST_TIMEOUT, gt=0)
    """Seconds to wait for a single request"""
    noul_reject: float = pydantic.Field(DEFAULT_S1_NOUL_REJECT, ge=0, le=1)
    """\
A yes-or-no question is answered "no" at this probability of "yes" or less
"""
    noul_accept: float = pydantic.Field(DEFAULT_S1_NOUL_ACCEPT, ge=0, le=1)
    """\
A yes-or-no question is answered "yes" at this probability or more. Between
`noul_reject` and this it goes to the LLM
"""
    choice_band: float = pydantic.Field(DEFAULT_S1_CHOICE_BAND, ge=0, le=1)
    """\
A choice goes to the LLM if another option is within this much probability of
the leading one. The LLM is offered only the options within it, except for the
starting concept of a term, where it is offered all
"""
    choice_min_probability: float = pydantic.Field(
        DEFAULT_S1_CHOICE_MIN_PROBABILITY, ge=0, le=1
    )
    """A choice whose leading option is less probable goes to the LLM too"""
    prompts: S1PromptParameters = pydantic.Field(
        default_factory=S1PromptParameters
    )
    """Custom prompts, only those that differ from the default ones"""

    @pydantic.model_validator(mode="after")
    def thresholds_in_order(self):
        if self.noul_reject > self.noul_accept:
            raise ValueError("noul_reject must not exceed noul_accept")
        return self


class WordParameters(_CustomText):
    """\
The words that answers are recognised by, and the texts that offer an escape
from a choice. Null is the default.
"""

    aye: str | None = None
    """The "yes" answer, "AYE" by default; prompts write it as [AYE]"""
    nay: str | None = None
    """The "no" answer, "NAY" by default; prompts write it as [NAY]"""
    none: str | None = None
    """The answer that refuses every option, "NONE" by default"""
    escape_instruction: str | None = None
    """\
The instruction that allows to refuse every option. It must contain {none}
"""
    none_of_the_above: str | None = None
    """What the refusal is called in a list of options"""


class _QuestionPrompts(_CustomText):
    """The prompts of the questions about a term, and the special words."""

    supertype: list[Any] | None = None
    """\
Choice of a supertype, with {term}, {term_context}, {options} and
{escape_instruction}
"""
    attr_presence: list[Any] | None = None
    """\
Presence of an attribute, with {term}, {attribute}, {term_context},
{eg_attribute_context}, {yes} and {no}
"""
    attr_value: list[Any] | None = None
    """\
Choice of an attribute value, with {term}, {attribute}, {term_context},
{eg_attribute_context}, {options} and {escape_instruction}
"""
    subsumption: list[Any] | None = None
    """\
Whether the term is a subtype of a concept, with {term}, {supertype},
{term_context}, {supertype_context}, {yes} and {no}
"""
    words: WordParameters | None = None
    """Special words"""


class PromptParameters(_QuestionPrompts):
    """\
Prompts of the "openai" and "azure" prompters that replace the default ones,
each a list of chat messages as the OpenAI API takes them. A message with
`only_if_filled: true` is sent only when every placeholder of it has a value.
Null is the default.
"""


class StructuredPromptParameters(_QuestionPrompts):
    """\
Like `prompts`, for `structured_output`. The words are the values that an
answer may have: "True", "False" and "None" by default, written without
brackets.
"""


class CompressionPromptParameters(_CustomText):
    """\
Like `prompts`, for `eg.compress`. Compression is free text, whatever
`structured_output` says.
"""

    note_compression: list[Any] | None = None
    """Compression of an Editorial Guide section, with {section}"""


class LLMParameters(ConfigModel):
    """\
The large language model that is asked.
"""

    prompter: PrompterOption = "openai"
    """\
LLM interface to use: "openai" for the OpenAI API and servers compatible with
it, "azure" for Azure OpenAI
"""
    model_id: str = DEFAULT_MODEL
    """\
Model to ask. For Azure, the name of your deployment, not of the model
"""
    openai_endpoint: Url | None = None
    """\
OpenAI-compatible server for the "openai" prompter, by default the OpenAI API.
`OPENAI_BASE_URL` wins over this
"""
    azure_endpoint: Url | None = None
    """\
Azure OpenAI resource for the "azure" prompter. `AZURE_OPENAI_ENDPOINT`, or
else `AZURE_API_ENDPOINT`, wins over this
"""
    repeat_prompts: int | None = pydantic.Field(None, ge=1)
    """\
Size of the vote on each answer, null for the default of 3. A question is
asked until one answer has been given by half of this number, rounded up, so a
higher number costs more tokens
"""
    request_timeout: float = pydantic.Field(DEFAULT_REQUEST_TIMEOUT, ge=0)
    """\
Seconds to wait for a single LLM completion, 0 to wait indefinitely. Doubled
for every answer that does not come in time
"""
    api_options: dict[str, pydantic.JsonValue] = pydantic.Field(
        default_factory=lambda: dict(DEFAULT_API_OPTIONS)
    )
    """\
Parameters added to the request of every question, as the server names them,
such as `temperature` or `reasoning_effort`. What is set here replaces the
default, so keep `presence_penalty` in it to still send that
"""
    prompts: PromptParameters = pydantic.Field(default_factory=PromptParameters)
    """Custom prompts, only those that differ from the default ones"""
    structured_output: bool = True
    """\
Ask for a JSON object that a schema restricts to the offered answers, with
`response_format`. The server and the model have to support it; false reads
the answer out of free text instead
"""
    structured_prompts: StructuredPromptParameters = pydantic.Field(
        default_factory=StructuredPromptParameters
    )
    """Custom prompts of structured output, only what differs from default"""
    compression_prompts: CompressionPromptParameters = pydantic.Field(
        default_factory=CompressionPromptParameters
    )
    """Custom prompt for the compression of the Editorial Guide"""

    @pydantic.field_validator("api_options", mode="before")
    @classmethod
    def _unset_options(cls, value):
        # A section whose settings are all commented out parses as null
        return dict(DEFAULT_API_OPTIONS) if value is None else value

    @pydantic.field_validator("api_options")
    @classmethod
    def _leave_the_request(cls, value):
        if taken := sorted({"model", "messages", "stream"} & set(value or ())):
            raise ValueError(f"set by Bouzyges itself: {', '.join(taken)}")
        return value


class ExecutionParameters(ConfigModel):
    """\
Settings of a run as a whole.
"""

    cache_db: str | None = pydantic.Field(
        default_factory=lambda: str(paths.cache_dir() / "prompt_cache.db")
    )
    """\
SQLite file that caches LLM and System One answers, null to disable. The same
question to the same model with the same options is answered from it, across
runs. By default, "prompt_cache.db" in the cache directory of the user
"""
    max_concurrent_workers: int = pydantic.Field(8, ge=1)
    """\
Number of terms processed at the same time. Lower it if the LLM API throttles
requests or a local server can not keep up
"""


class EnvironmentParameters(pydantic.BaseModel):
    """\
Parameters that reflect the environment variables.
"""

    OPENAI_API_KEY: str | None = None
    AZURE_API_KEY: str | None = None
    AZURE_OPENAI_ENDPOINT: str | None = None
    AZURE_API_ENDPOINT: str | None = None
    OPENAI_BASE_URL: str | None = None
    S1_API_KEY: str | None = None
    S1_ENDPOINT: str | None = None
    SNOWSTORM_ENDPOINT: str | None = None
    HERMES_ENDPOINT: str | None = None
    MLDS_USERNAME: str | None = None
    MLDS_PASSWORD: str | None = None
    UMLS_API_KEY: str | None = None

    def fill_from_env(self) -> None:
        """\
Take values from the environment. An unset or empty variable keeps the current
value, so nothing entered by the user is lost.
"""
        for env in type(self).model_fields:
            if env_value := os.getenv(env):
                setattr(self, env, env_value)


class IOParameters(ConfigModel):
    """\
The CSV dialect of the input and of the output.
"""

    sep: Literal[",", ";", "Tab"] = "Tab"
    """CSV separator"""
    quotechar: str = '"'
    """CSV quote character"""
    quoting: Literal[0, 1, 2, 3] = 0
    """\
CSV quoting when writing: 0 minimal, 1 all, 2 non-numeric, 3 none. Not used to
read the input
"""


class InputParameters(IOParameters):
    """\
Parameters for reading the input terms.
"""

    file: str = ""
    """CSV file with the terms to process, has to be set"""


class OutputParameters(IOParameters):
    """\
Parameters for writing the results. The CSV options have no effect on JSON.
"""


def read_config(file: str) -> dict:
    """\
Read the settings in a YAML config file, or in a JSON one saved by an earlier
version.
"""
    with open(file, encoding="utf-8") as f:
        text = f.read()
    try:
        # YAML parsers misread some JSON escapes, so try JSON first
        data = json.loads(text)
    except json.JSONDecodeError:
        data = yaml.safe_load(text)
    if data is None:
        # Nothing but comments: all defaults
        return {}
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
        raise ValueError("A config file must be a mapping of setting names")
    if "env" in data:
        raise ValueError(
            "Secrets come from the environment or .env files, not the config "
            "file; list those in env_files"
        )
    return data


class RunParameters(ConfigModel):
    """\
Parameters for the run of the program.
"""

    snomed: SnomedParameters = pydantic.Field(default_factory=SnomedParameters)
    """SNOMED CT server"""
    eg: EditorialGuideParameters = pydantic.Field(
        default_factory=EditorialGuideParameters
    )
    """SNOMED CT Editorial Guide"""
    llm: LLMParameters = pydantic.Field(default_factory=LLMParameters)
    """Large language model"""
    s1: SystemOneParameters = pydantic.Field(
        default_factory=SystemOneParameters
    )
    """System One decision model, asked before the LLM"""
    run: ExecutionParameters = pydantic.Field(
        default_factory=ExecutionParameters
    )
    """Workers and cache"""
    env: SkipJsonSchema[EnvironmentParameters] = pydantic.Field(
        exclude=True, default_factory=EnvironmentParameters
    )
    log: LoggingParameters = pydantic.Field(default_factory=LoggingParameters)
    """Logging"""
    history: HistoryParameters = pydantic.Field(
        default_factory=HistoryParameters
    )
    """History of each run"""
    read: InputParameters = pydantic.Field(default_factory=InputParameters)
    """Input"""
    write: OutputParameters = pydantic.Field(default_factory=OutputParameters)
    """Output"""
    env_files: list[str] = pydantic.Field(default_factory=list)
    """\
`.env` files with API keys and endpoints, read in order. A later file wins over
an earlier one and over the environment Bouzyges was started with; files given
with `--env` win over these. Every file has to exist
"""
    format: OutFormat = "JSON"
    """\
Output format: "JSON" (recommended), "SCG" for a table of SNOMED CT
Compositional Grammar expressions, "CRS" for a table in the layout of the
OMOP Concept Relationship Stage, or "history_only" to write no output file and
export the results later
"""
    out_dir: str = pydantic.Field(default_factory=lambda: str(paths.work_dir()))
    """\
Where each run makes a directory of its own for what it writes, by default
"Bouzyges" in the documents of the user. It is created if needed
"""

    @property
    def output_file(self) -> str:
        """The name of the output file in the directory of a run."""
        return "output.json" if self.format == "JSON" else "output.csv"

    @pydantic.model_validator(mode="before")
    @classmethod
    def drop_empty_sections(cls, data):
        # A section whose settings are all commented out parses as null
        if isinstance(data, dict):
            return {
                k: v
                for k, v in data.items()
                if v is not None or k not in cls.model_fields
            }
        return data

    @classmethod
    def from_file(cls, file: str) -> RunParameters:
        params = RunParameters(**read_config(file))
        # Environment variables are not stored in the config file
        params.env.fill_from_env()
        return params

    def load_environment(self) -> list[str]:
        """\
Read `env_files` and take the secrets from the environment. Returns why files
could not be read.
"""
        changed, problems = env_files_loader.apply_files(self.env_files)
        for name in changed & set(EnvironmentParameters.model_fields):
            setattr(self.env, name, os.getenv(name))
        self.env.fill_from_env()
        return problems

    def warn_relative_paths(self) -> None:
        """Say where the relative paths of the settings lead."""
        named = {
            "read.file": self.read.file,
            "out_dir": self.out_dir,
            "run.cache_db": self.run.cache_db,
            "eg.dir": self.eg.dir,
            "snomed.url": (
                self.snomed.url if self.snomed.api_schema == "rf2" else None
            ),
        } | {f"env_files[{i}]": path for i, path in enumerate(self.env_files)}
        for name, path in named.items():
            if path and not os.path.isabs(os.path.expanduser(path)):
                LOGGER.warning(
                    f"{name} is a relative path: {path!r} is taken as "
                    f"{os.path.abspath(path)}"
                )

    def update(self, data: dict) -> None:
        # Secrets are not part of a config file: carry them over
        env = getattr(self, "env", EnvironmentParameters())
        self.__init__(**data)
        self.env = env
        self.env.fill_from_env()
        self.log.update(self.log.logging_level)

    def save(self, file: str) -> None:
        with open(file, "w", encoding="utf-8") as f:
            # An address nobody gave stays out, so as not to count as one
            unset = "url" not in self.snomed.model_fields_set
            exclude = {"snomed": {"url"}} if unset else None
            f.write(config_yaml(self.model_dump(exclude=exclude)))


def config_yaml(config: dict) -> str:
    """A configuration as it is written to a file."""
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


# Default
PARAMS = RunParameters()
