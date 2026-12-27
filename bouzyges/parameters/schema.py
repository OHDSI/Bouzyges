"""\
JSON Schema of the config file, generated from the pydantic models.

Regenerate the committed copy with `python -m bouzyges.parameters.schema`.
"""

import json
from pathlib import Path

from bouzyges.parameters import RunParameters

SCHEMA_PATH = Path(__file__).parent.parent / "config.schema.json"


def schema_text() -> str:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **RunParameters.model_json_schema(),
    }
    return json.dumps(schema, indent=2) + "\n"


if __name__ == "__main__":
    SCHEMA_PATH.write_text(schema_text(), encoding="utf-8")
