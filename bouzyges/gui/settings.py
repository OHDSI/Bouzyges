"""What the window remembers between launches. Paths only, never secrets."""

import json

from bouzyges.utils import paths
from bouzyges.utils.logger import LOGGER


def _file():
    return paths.config_dir() / "gui.json"


def config_dialog_dir() -> str:
    """Where the dialogs of configuration files start."""
    directory = paths.work_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        LOGGER.warning(f"Could not create {directory}: {e}")
    return str(directory)


def remembered_env_files() -> list[str]:
    try:
        files = json.loads(_file().read_text(encoding="utf-8"))["env_files"]
        if not all(isinstance(f, str) for f in files):
            raise ValueError("env_files must be paths")
        return list(files)
    except FileNotFoundError:
        return []
    except (OSError, ValueError, TypeError, KeyError) as e:
        LOGGER.warning(f"Could not read {_file()}: {e}")
        return []


def remember_env_files(files: list[str]) -> None:
    try:
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text(
            json.dumps({"env_files": files}, indent=2), encoding="utf-8"
        )
    except OSError as e:
        LOGGER.warning(f"Could not write {_file()}: {e}")
