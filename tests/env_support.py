"""Tests that do not depend on the environment of the shell they run in."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bouzyges.parameters import PARAMS, EnvironmentParameters
from bouzyges.utils import env, paths

# What Bouzyges reads, and what the OpenAI client reads for Azure
VARIABLES = (
    *EnvironmentParameters.model_fields,
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
)


def isolate_environment(test: unittest.TestCase) -> None:
    """\
Unset the variables for the duration of `test`, and forget what PARAMS has taken
from them. The directories of the user are temporary ones.
"""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    for name in ("cache_dir", "config_dir", "documents_dir"):
        patch = mock.patch.object(
            paths, name, return_value=Path(directory.name) / name
        )
        patch.start().return_value.mkdir()
        test.addCleanup(patch.stop)

    environment = mock.patch.dict(os.environ)
    environment.start()
    test.addCleanup(environment.stop)
    for name in VARIABLES:
        os.environ.pop(name, None)
    # Before the environment is put back
    test.addCleanup(env.set_overrides, [])
    test.addCleanup(env.restore)
    test.addCleanup(env.set_session, {})

    test.addCleanup(setattr, PARAMS, "env", PARAMS.env)
    PARAMS.env = EnvironmentParameters()
