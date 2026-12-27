"""The steps of the configuration, one widget each."""

from .advanced import AdvancedPage
from .base import StepPage
from .guide import GuidePage
from .inputs import InputPage
from .model import ModelPage
from .output import OutputPage
from .review import ReviewPage
from .snomed import SnomedPage

__all__ = [
    "AdvancedPage",
    "GuidePage",
    "InputPage",
    "ModelPage",
    "OutputPage",
    "ReviewPage",
    "SnomedPage",
    "StepPage",
]
