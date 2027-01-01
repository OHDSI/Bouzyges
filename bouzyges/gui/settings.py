"""Where the dialogs of the window start."""

from bouzyges.utils import paths
from bouzyges.utils.logger import LOGGER


def config_dialog_dir() -> str:
    """Where the dialogs of configuration files start."""
    directory = paths.work_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        LOGGER.warning(f"Could not create {directory}: {e}")
    return str(directory)
