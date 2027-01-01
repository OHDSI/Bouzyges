"""Where Bouzyges keeps its files by default, as the platform has it."""

from pathlib import Path

import platformdirs

APP_NAME = "Bouzyges"
# The folder above that of the application, on Windows only
APP_AUTHOR = "OHDSI"


def cache_dir() -> Path:
    """What can be made again: LLM answers, downloaded guide editions."""
    return platformdirs.user_cache_path(APP_NAME, appauthor=APP_AUTHOR)


def config_dir() -> Path:
    return platformdirs.user_config_path(APP_NAME, appauthor=APP_AUTHOR)


def documents_dir() -> Path:
    return platformdirs.user_documents_path()


def work_dir() -> Path:
    """The directory of the user for runs and configurations."""
    return documents_dir() / APP_NAME
