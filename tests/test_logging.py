"""Who configures logging: the programs, never an import."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Imports every module of the package, and reports what that has done
IMPORT_ALL = """
import importlib, json, logging, pathlib, sys

def names():
    for file in sorted(pathlib.Path("bouzyges").rglob("*.py")):
        parts = file.with_suffix("").parts
        if parts[-1] != "__main__":  # Runs the program
            yield ".".join(p for p in parts if p != "__init__")

for name in names():
    importlib.import_module(name)

loggers = [logging.getLogger()] + [
    logging.getLogger(n) for n in logging.Logger.manager.loggerDict
    if n.split(".")[0] in ("Bouzyges", "httpx2", "httpcore")
]
print(json.dumps({
    "modules": len(list(names())),
    "handlers": [repr(h) for l in loggers for h in l.handlers
                 if not isinstance(h, logging.NullHandler)],
    "levels": [l.name for l in loggers[1:] if l.level],
    "root_level": logging.getLogger().level,
}))
"""


def python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )


class LoggingTest(unittest.TestCase):
    def test_imports_configure_nothing_and_print_nothing(self):
        result = python(IMPORT_ALL)
        self.assertEqual(result.stderr, "")
        found = json.loads(result.stdout)  # Nothing else was printed
        self.assertGreater(found["modules"], 50)
        self.assertEqual(found["handlers"], [])
        self.assertEqual(found["levels"], [])
        self.assertEqual(found["root_level"], 30)  # As it is by default

    def test_the_program_logs_as_before(self):
        result = python(
            "from bouzyges.utils.logger import LOGGER, configure_logging\n"
            "configure_logging(); configure_logging()\n"
            "LOGGER.warning('careful')\n"
        )
        self.assertEqual(result.stdout.count("careful"), 1)
        self.assertRegex(result.stdout, r"^\[.*\] WARNING \[Bouzyges\.")
        # What the root logger prints, as it did when imports configured it
        self.assertEqual(
            result.stderr.splitlines(),
            [
                "INFO:Bouzyges:Logging started",
                "INFO:Bouzyges:Logging started",
                "WARNING:Bouzyges:careful",
            ],
        )
