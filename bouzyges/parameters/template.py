"""\
A commented YAML config file with every setting at its default, generated from
the pydantic models.
"""

import textwrap
from typing import get_args, get_origin, Literal

import pydantic
import yaml

from bouzyges.parameters import RunParameters

HEADER = """\
# Bouzyges run configuration, with every setting at its default.
# Any setting may be omitted. Relative paths are resolved against the current
# directory. Secrets (API keys) are not set here: use the environment or the
# files of env_files.
"""


def _choices(annotation) -> list:
    if get_origin(annotation) is Literal:
        return list(get_args(annotation))
    return []


# Defaults that differ between machines: writing them out would pin them
MACHINE_DEFAULTS = {
    "out_dir": "/path/to/output",
    "cache_db": "/path/to/prompt_cache.db",
}


def _comment(field: pydantic.fields.FieldInfo, indent: str) -> list[str]:
    text = " ".join((field.description or "").split())
    if choices := _choices(field.annotation):
        text += f". One of: {', '.join(repr(c) for c in choices)}"
    return textwrap.wrap(
        text,
        width=79,
        initial_indent=f"{indent}# ",
        subsequent_indent=f"{indent}# ",
        break_long_words=False,
        break_on_hyphens=False,
    )


def _setting(name: str, value, indent: str) -> str:
    dumped = yaml.safe_dump(
        {name: value}, allow_unicode=True, width=float("inf")
    )
    return textwrap.indent(dumped.rstrip("\n"), indent)


def _entry(
    name: str, field: pydantic.fields.FieldInfo, value, indent: str
) -> list[str]:
    """The lines of one setting, or of a section and all that is in it."""
    lines = _comment(field, indent)
    if name in MACHINE_DEFAULTS:
        lines.append(f"{indent}# {name}: {MACHINE_DEFAULTS[name]}")
    elif not isinstance(value, pydantic.BaseModel):
        lines.append(_setting(name, value, indent))
    elif not value.model_dump():
        # Nothing is set by default
        lines.append(f"{indent}{name}: {{}}")
    else:
        lines.append(f"{indent}{name}:")
        for key, sub in type(value).model_fields.items():
            lines += _entry(key, sub, getattr(value, key), indent + "  ")
    return lines


def config_template() -> str:
    defaults = RunParameters()
    lines = [HEADER]
    for name, field in RunParameters.model_fields.items():
        if name == "env":
            continue
        lines += _entry(name, field, getattr(defaults, name), "")
        lines.append("")
    return "\n".join(lines)
