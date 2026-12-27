import os

from .logger import LOGGER


def load_dotenv(path: str | None = None) -> None:
    """\
Load environment variables for API access from a dotenv file, `./.env` unless
`path` is given. Variables already set in the environment win.

Raises FileNotFoundError if a file asked for by `path` does not exist.
"""
    if path is not None and not os.path.isfile(path):
        raise FileNotFoundError(f"No such environment file: {path}")

    try:
        import dotenv
    except ImportError:
        LOGGER.info(
            "python-dotenv package not installed. "
            "Relying on explicit environment variables"
        )
        return

    env_file = ".env" if path is None else path
    LOGGER.info(f"Loading environment variables from {env_file}")
    if os.path.exists(env_file):
        # Without a path, dotenv would search from the folder of this module
        dotenv.load_dotenv(env_file)
    else:
        LOGGER.warning("No .env file found")
