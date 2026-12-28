"""\
Write the configuration reference page of the documentation from the committed
JSON Schema, which a test keeps equal to the settings models. Run it before
building the site.
"""

import json
from pathlib import Path

SCHEMA = Path(__file__).parent.parent / "bouzyges" / "config.schema.json"
PAGE = Path(__file__).parent.parent / "userdocs/developer/configuration.md"

INTRO = """\
# Configuration reference

All settings of a run are in one YAML file, apart from secrets: API keys come
from the environment or the `.env` file. So do endpoints, unless the file sets
them. The window edits the same settings.

Any setting may be omitted and takes its default, and unknown settings are
rejected. Relative paths are resolved against the current directory.
`bouzyges --print-config` prints a file with every setting.

The [JSON Schema](https://github.com/OHDSI/Bouzyges/blob/dev/bouzyges/config.schema.json)
of the file gives completion and checks in editors with a YAML language server,
if the file starts with a line like:

```yaml
# yaml-language-server: $schema=/path/to/Bouzyges/bouzyges/config.schema.json
```

After changing the settings models, regenerate the schema with
`python -m bouzyges.parameters.schema`.
"""


def type_of(spec: dict) -> str:
    if "enum" in spec:
        # "human" is a debugging aid, not for users
        values = [v for v in spec["enum"] if v != "human"]
        return " or ".join(f"`{json.dumps(v)}`" for v in values)
    if "anyOf" in spec:
        return ", or ".join(type_of(s) for s in spec["anyOf"])
    name = spec.get("type", "object")
    name = {"array": "list", "object": "mapping"}.get(name, name)
    if "minimum" in spec:
        name += f", at least {spec['minimum']}"
    return name


def section_of(spec: dict) -> str | None:
    """Name of the model that a setting is a section of, if it is one."""
    for option in [spec, *spec.get("anyOf", [])]:
        if "$ref" in option:
            return option["$ref"].rsplit("/", 1)[-1]
    return None


def render(path: str, spec: dict, schema: dict, level: int) -> list[str]:
    lines = [f"{'#' * level} `{path.rsplit('.', 1)[-1]}`", ""]
    model = section_of(spec)
    if model:
        definition = schema["$defs"][model]
        lines += [definition.get("description", ""), ""]
        for name, child in definition["properties"].items():
            lines += render(f"{path}.{name}", child, schema, level + 1)
        return lines

    lines += [f"- Key: `{path}`", f"- Type: {type_of(spec)}"]
    if "default" in spec:
        lines.append(f"- Default: `{json.dumps(spec['default'])}`")
    return [*lines, "", spec.get("description", ""), ""]


def reference() -> str:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    lines = [INTRO]
    # Settings of the file itself first, then its sections
    items = sorted(
        schema["properties"].items(), key=lambda i: bool(section_of(i[1]))
    )
    lines += ["## General", ""]
    for name, spec in items:
        if not section_of(spec):
            lines += render(name, spec, schema, 3)
    for name, spec in items:
        if section_of(spec):
            lines += render(name, spec, schema, 2)
    return "\n".join(lines)


if __name__ == "__main__":
    PAGE.write_text(reference(), encoding="utf-8")
