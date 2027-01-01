"""
Module that hosts the APIs to access the SNOMED CT hierarchy.

SnomedAPI is the interface the rest of the program uses; SnowstormAPI and
HermesAPI implement it for the respective terminology servers, RF2API from the
files of a release.
"""

from bouzyges.utils.types import SnomedSchemaOption

from .base import SnomedAPI
from .hermes import HermesAPI
from .rf2 import RF2API
from .snowstorm import SnowstormAPI


AVAILABLE_SCHEMAS: dict[SnomedSchemaOption, type[SnomedAPI]] = {
    "snowstorm": SnowstormAPI,
    "hermes": HermesAPI,
    "rf2": RF2API,
}

__all__ = [
    "AVAILABLE_SCHEMAS",
    "RF2API",
    "HermesAPI",
    "SnomedAPI",
    "SnowstormAPI",
]
