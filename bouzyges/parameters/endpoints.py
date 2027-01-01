"""\
Where each server is. An environment variable wins over the config file, which
wins over the built-in default.
"""

import dataclasses
import logging
import os

from .defaults import DEFAULT_S1_ENDPOINT, DEFAULT_SNOMED_URLS

# What the OpenAI client uses if it is given no address
OPENAI_API = "https://api.openai.com/v1"


@dataclasses.dataclass(frozen=True)
class Endpoint:
    title: str
    variables: tuple[str, ...]
    """The environment variables that override it, the winning one first"""
    default: str | None = None
    """None if the address has to be given"""
    library_variable: str | None = None
    """The one of `variables` that the client library reads by itself"""

    def override(self) -> str | None:
        """The name of the variable in effect, if any."""
        return next((v for v in self.variables if os.environ.get(v)), None)

    def url(self, configured: str | None) -> str | None:
        """The address in effect."""
        if variable := self.override():
            return os.environ[variable]
        return configured or self.default

    def client_argument(self, configured: str | None) -> str | None:
        """\
What to pass to a client library: None leaves it to the library, to use its own
variable or default.
"""
        variable = self.override()
        if variable is None:
            return configured
        if variable == self.library_variable:
            return None
        return os.environ[variable]

    def describe(self, configured: str | None) -> str:
        if variable := self.override():
            return f"endpoint from {variable}"
        return configured or "default endpoint"

    def warn_if_overridden(
        self, configured: str | None, logger: logging.Logger
    ) -> None:
        variable = self.override()
        if variable and configured:
            logger.warning(
                f"The configuration sets the {self.title} endpoint to "
                f"{configured}, but {variable} is set: "
                f"{os.environ[variable]} is used instead"
            )


# By prompter, System One and SNOMED CT schema. "rf2" reads files, not a server
ENDPOINTS: dict[str, Endpoint] = {
    "openai": Endpoint(
        "OpenAI",
        ("OPENAI_BASE_URL",),
        OPENAI_API,
        library_variable="OPENAI_BASE_URL",
    ),
    "azure": Endpoint(
        "Azure OpenAI",
        ("AZURE_OPENAI_ENDPOINT", "AZURE_API_ENDPOINT"),
        library_variable="AZURE_OPENAI_ENDPOINT",
    ),
    "systemone": Endpoint("System One", ("S1_ENDPOINT",), DEFAULT_S1_ENDPOINT),
    "snowstorm": Endpoint(
        "Snowstorm",
        ("SNOWSTORM_ENDPOINT",),
        DEFAULT_SNOMED_URLS["snowstorm"],
    ),
    "hermes": Endpoint(
        "Hermes", ("HERMES_ENDPOINT",), DEFAULT_SNOMED_URLS["hermes"]
    ),
}
