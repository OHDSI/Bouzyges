from ..types import (
    PrompterOption,
    SnomedSchemaOption,
    EscapeHatch,
)
import csv

AVAILABLE_PROMPTERS: dict[PrompterOption, str] = {
    "openai": "OpenAI",
    "azure": "Azure OpenAI",
    "human": "Human",
}
AVAILABLE_SNOMED_SCHEMAS: dict[SnomedSchemaOption, str] = {
    "snowstorm": "Snowstorm",
    "hermes": "Hermes",
    "rf2": "RF2",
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
