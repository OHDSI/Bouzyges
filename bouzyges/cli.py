"""\
Command line entry point.
"""

from bouzyges.utils.env import load_dotenv


def main() -> None:
    load_dotenv()
    from bouzyges.gui.app import run_gui

    run_gui()
