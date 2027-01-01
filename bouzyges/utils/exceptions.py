import json
from .logger import LOGGER


## Exceptions
class BouzygesError(Exception):
    """Base class for Bouzyges errors."""


class SnomedAPIError(Exception):
    """Raised when the SNOMED CT server returns a bad response."""


class SnomedRequestError(SnomedAPIError):
    """Raised when the SNOMED CT server returns a non-200 response"""

    def __init__(self, text, response, *_):
        super().__init__(text)
        self.response = response

    @classmethod
    def from_response(cls, response):
        LOGGER.error(
            f"Request: {response.request.method}, {response.request.url}"
        )
        if response:
            try:
                body = json.dumps(response.json(), indent=2)
            except ValueError:
                body = response.text
            LOGGER.error(f"Response: {body}")
        return cls(
            f"SNOMED CT server returned {response.status_code} status code",
            response,
        )


class InputError(BouzygesError):
    """Raised when the content of the input file is not acceptable."""


class OutputError(BouzygesError):
    """Raised when the results can not be written: the run can not go on."""


class SystemOneError(BouzygesError):
    """Raised when the System One model gives no answer."""


class SystemOneUnavailableError(SystemOneError):
    """Raised when System One can not be used: the run can not go on."""


class EditorialGuideError(BouzygesError):
    """Raised when the SNOMED CT Editorial Guide can not be obtained."""


class PrompterError(Exception):
    """Raised when the prompter encounters an error."""


class PrompterInitError(PrompterError):
    """Raised when prompter can not be initialized"""
