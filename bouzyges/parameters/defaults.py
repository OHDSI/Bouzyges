from bouzyges.utils import paths
from bouzyges.utils.constants.sctid import WHITELISTED_SUPERTYPES
from bouzyges.utils.types import SnomedSchemaOption, Url

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_SNOMED_URLS: dict[SnomedSchemaOption, Url] = {
    "snowstorm": "http://localhost:8080/",
    "hermes": "http://localhost:8090/",
    # A directory, not a URL: there is no sensible default
    "rf2": "",
}

### Default prompt repetition count
DEFAULT_REPEAT_PROMPTS: int = 3

### Parameters added to every LLM question unless the settings say otherwise
DEFAULT_API_OPTIONS = {
    # We want responses to use tokens we provide
    "presence_penalty": -0.25,
    # "max_tokens": 1024,
}

### Default LLM request timeout, in seconds
DEFAULT_REQUEST_TIMEOUT: float = 15

### System One, the decision model that can answer before the LLM
DEFAULT_S1_ENDPOINT: Url = Url("https://api.typesafe.ai/v1/systemone")
DEFAULT_S1_MODEL = "jev-latest"
DEFAULT_S1_REQUEST_TIMEOUT: float = 30
# Guesses, not tuned on data
DEFAULT_S1_NOUL_REJECT = 0.2
DEFAULT_S1_NOUL_ACCEPT = 0.8
DEFAULT_S1_CHOICE_BAND = 0.2
DEFAULT_S1_CHOICE_MIN_PROBABILITY = 0.6

### GitHub repository of the SNOMED CT Editorial Guide
DEFAULT_GUIDE_REPOSITORY = "SNOMED-Documents/snomed-editorial-guide"

### Downloaded SNOMED CT Editorial Guide editions
DEFAULT_GUIDE_CACHE_DIR = str(paths.cache_dir() / "editorial_guide_cache")

# Clinical finding and Procedure
DEFAULT_ENTRY_DOMAINS = sorted(map(int, WHITELISTED_SUPERTYPES))
