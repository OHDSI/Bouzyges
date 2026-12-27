import json
import os

import pydantic
import yaml

from bouzyges.parameters.defaults import (
    DEFAULT_MODEL,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_SNOMED_URLS,
)
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.types import (
    OutFormat,
    PrompterOption,
    SnomedSchemaOption,
    Url,
)


class ProfilingParameters(pydantic.BaseModel):
    """\
Parameters to control profiling of the program.
"""

    enabled: bool
    stop_profiling_after_seconds: int | None


class LoggingParameters(pydantic.BaseModel):
    """\
Parameters to control logging.
"""

    log_to_file: bool
    logging_level: int

    def update(self, level):
        self.logging_level = level
        LOGGER.setLevel(level=self.logging_level)


class APIParameters(pydantic.BaseModel):
    """\
Parameters to control the interface to the SNOMED server, cache and LLMs.

`snomed_api_schema` selects the SNOMED server API dialect ("snowstorm" or "hermes")
and `snomed_url` is the endpoint of the server speaking that dialect. With "rf2"
there is no server: `snomed_url` is the path to an RF2 Snapshot directory. Config files
from before 1.0.0 (`snowstorm_url`, `snomed_provider`) are rejected.
"""

    model_config = pydantic.ConfigDict(extra="forbid")

    prompter: PrompterOption
    repeat_prompts: int | None
    snomed_url: Url
    snomed_api_schema: SnomedSchemaOption
    llm_model_id: str
    # OpenAI-compatible server for the "openai" prompter. If unset, the client
    # falls back to `OPENAI_BASE_URL`, then to the OpenAI API
    openai_endpoint: Url | None = None
    cache_db: str | None
    max_concurrent_workers: int
    # Seconds to wait for a single LLM completion, 0 to wait indefinitely
    request_timeout: float = pydantic.Field(DEFAULT_REQUEST_TIMEOUT, ge=0)
    # NOTE: Hidden from the GUI: build attribute suggestions from routes of
    # upstream Hermes only, assuming `/mrcm-domain-attributes` not YET exists
    hermes_upstream_only: bool = False
    # Give the LLM the Editorial Guide definition of the attribute asked about
    editorial_guide: bool = True
    # Guide tag to use instead of the one matching the SNOMED release
    editorial_guide_tag: str | None = None
    # Have the LLM distil the definition from the whole section of the guide
    editorial_guide_compress: bool = False
    # Directory for downloaded guide editions, if not the default one
    editorial_guide_dir: str | None = None

    @pydantic.model_validator(mode="before")
    @classmethod
    def reject_pre_1_0_keys(cls, data):
        if isinstance(data, dict):
            old = [k for k in ("snowstorm_url", "snomed_provider") if k in data]
            if old:
                raise ValueError(
                    f"Config uses removed key(s) {', '.join(old)}: the "
                    "configuration format changed in version 1.0.0. Replace "
                    "`snowstorm_url` with `snomed_url` and `snomed_provider` "
                    'with `snomed_api_schema` ("snowstorm" or "hermes"), or '
                    "re-create the config file."
                )
        return data


class EnvironmentParameters(pydantic.BaseModel):
    """\
Parameters that reflect the environment variables.
"""

    OPENAI_API_KEY: str | None = None
    AZURE_API_KEY: str | None = None
    AZURE_API_ENDPOINT: str | None = None

    def fill_from_env(self) -> None:
        """\
Take values from the environment. An unset or empty variable keeps the current
value, so nothing entered by the user is lost.
"""
        for env in type(self).model_fields:
            if env_value := os.getenv(env):
                setattr(self, env, env_value)


class IOParameters(pydantic.BaseModel):
    """\
Parameters for reading and writing CSV file data.
"""

    file: str
    sep: str
    quotechar: str
    quoting: int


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
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
        raise ValueError("A config file must be a mapping of setting names")
    return data


class RunParameters(pydantic.BaseModel):
    """\
Parameters for the run of the program.
"""

    api: APIParameters
    env: EnvironmentParameters = pydantic.Field(
        exclude=True, default_factory=EnvironmentParameters
    )
    log: LoggingParameters
    prof: ProfilingParameters
    read: IOParameters
    write: IOParameters
    format: OutFormat
    out_dir: str = pydantic.Field(default_factory=os.getcwd)

    @classmethod
    def from_file(cls, file: str) -> RunParameters:
        params = RunParameters(**read_config(file))
        # Environment variables are not stored in the config file
        params.env.fill_from_env()
        return params

    def update(self, data: dict) -> None:
        # Secrets are not part of a config file: carry them over
        env = getattr(self, "env", EnvironmentParameters())
        self.__init__(**data)
        self.env = env
        self.env.fill_from_env()
        self.log.update(self.log.logging_level)

    def save(self, file: str) -> None:
        with open(file, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.model_dump(), f, sort_keys=False, allow_unicode=True
            )


# Default
PARAMS = RunParameters.model_validate(
    {
        "api": {
            "prompter": "openai",
            "repeat_prompts": None,
            "snomed_url": DEFAULT_SNOMED_URLS["snowstorm"],
            "snomed_api_schema": "snowstorm",
            "llm_model_id": DEFAULT_MODEL,
            "cache_db": "prompt_cache.db",
            "max_concurrent_workers": 8,
        },
        "log": {"log_to_file": True, "logging_level": 10},
        "prof": {"enabled": False, "stop_profiling_after_seconds": None},
        "read": {
            "file": "Test.csv",
            "sep": "Tab",
            "quotechar": '"',
            "quoting": 0,
        },
        "write": {
            "file": "bouzyges_output.json",
            "sep": "Tab",
            "quotechar": '"',
            "quoting": 0,
        },
        "format": "JSON",
    }
)
