"""Tests that do not depend on the environment of the shell they run in."""

import os
import unittest
from unittest import mock

from bouzyges.parameters import PARAMS, EnvironmentParameters

# What Bouzyges reads, and what the OpenAI client reads for Azure
VARIABLES = (
    *EnvironmentParameters.model_fields,
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
)


def isolate_environment(test: unittest.TestCase) -> None:
    """\
Unset the variables for the duration of `test`, and forget what PARAMS has taken
from them.
"""
    environment = mock.patch.dict(os.environ)
    environment.start()
    test.addCleanup(environment.stop)
    for name in VARIABLES:
        os.environ.pop(name, None)

    test.addCleanup(setattr, PARAMS, "env", PARAMS.env)
    PARAMS.env = EnvironmentParameters()
