import os

from .logger import LOGGER


def load_dotenv() -> None:
    """Load environment variables for API access from .env, if possible."""
    try:
        import dotenv
    except ImportError:
        LOGGER.info(
            "python-dotenv package not installed. "
            "Relying on explicit environment variables"
        )
        return

    LOGGER.info("Loading environment variables from .env")
    if os.path.exists(".env"):
        dotenv.load_dotenv()
    else:
        LOGGER.warning("No .env file found")
