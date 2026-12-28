from bouzyges.utils.constants.sctid import WHITELISTED_SUPERTYPES
from bouzyges.utils.types import SnomedSchemaOption, Url

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_SNOMED_URLS: dict[SnomedSchemaOption, Url] = {
    "snowstorm": "http://localhost:8080/",
    "hermes": "http://127.0.0.1:8090/",
    # A directory, not a URL: there is no sensible default
    "rf2": "",
}

### Default prompt repetition count
DEFAULT_REPEAT_PROMPTS: int = 3

### Default LLM request timeout, in seconds
DEFAULT_REQUEST_TIMEOUT: float = 15

### GitHub repository of the SNOMED CT Editorial Guide
DEFAULT_GUIDE_REPOSITORY = "SNOMED-Documents/snomed-editorial-guide"

### Downloaded SNOMED CT Editorial Guide editions
DEFAULT_GUIDE_CACHE_DIR = "editorial_guide_cache"

# Clinical finding and Procedure
DEFAULT_ENTRY_DOMAINS = sorted(map(int, WHITELISTED_SUPERTYPES))
