from ..types import (
    PrompterOption,
    SnomedSchemaOption,
    EscapeHatch,
)
import csv

AVAILABLE_PROMPTERS: dict[PrompterOption, str] = {
    "openai": "OpenAI",
    "azure": "Azure OpenAI",
}
# The recommended one first
AVAILABLE_SNOMED_SCHEMAS: dict[SnomedSchemaOption, str] = {
    "rf2": "RF2",
    "snowstorm": "Snowstorm",
    "hermes": "Hermes",
}
CSV_SEPARATORS: dict[str, str] = {
    ",": ",",
    ";": ";",
    "Tab": "\t",
}
QUOTECHARS: list[str] = ['"', "'"]
QUOTING_POLICY: dict[int, str] = {
    csv.QUOTE_MINIMAL: "Quote minimal",
    csv.QUOTE_ALL: "Quote all",
    csv.QUOTE_NONNUMERIC: "Quote string",
    csv.QUOTE_NONE: "No quoting",
}


## Logic constants
### Escape hatch sentinel
NULL_ANSWER = EscapeHatch()
