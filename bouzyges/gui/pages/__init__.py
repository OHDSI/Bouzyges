"""The steps of the configuration, one widget each."""

from .advanced import AdvancedPage
from .base import StepPage
from .environment import EnvironmentPage
from .guide import GuidePage
from .imports import ImportPage
from .inputs import InputPage
from .model import ModelPage
from .output import OutputPage
from .review import ReviewPage
from .snomed import SnomedPage
from .systemone import SystemOnePage

__all__ = [
    "AdvancedPage",
    "EnvironmentPage",
    "GuidePage",
    "ImportPage",
    "InputPage",
    "ModelPage",
    "OutputPage",
    "ReviewPage",
    "SnomedPage",
    "StepPage",
    "SystemOnePage",
]
