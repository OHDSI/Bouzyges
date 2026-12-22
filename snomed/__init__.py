"""
Module that hosts the APIs to access the SNOMED hierarchy.

SnomedAPI is the interface the rest of the program uses; SnowstormAPI and
HermesAPI implement it for the respective terminology servers.
"""

from utils.types import SnomedSchemaOption

from .base import SnomedAPI
from .hermes import HermesAPI
from .snowstorm import SnowstormAPI


AVAILABLE_SCHEMAS: dict[SnomedSchemaOption, type[SnomedAPI]] = {
    "snowstorm": SnowstormAPI,
    "hermes": HermesAPI,
}

__all__ = ["AVAILABLE_SCHEMAS", "HermesAPI", "SnomedAPI", "SnowstormAPI"]
