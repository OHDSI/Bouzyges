"""
Module that abstracts submitting the prompt to the LLM half of Bouzyges
"""

from .base import Prompter

from .openai import OpenAIPrompter, OpenAIAzurePrompter


__all__ = [
    "Prompter",
    "OpenAIPrompter",
    "OpenAIAzurePrompter",
]
