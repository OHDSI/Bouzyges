"""The directory that everything one run writes goes to."""

import datetime
import os

from coolname import generate_slug


def create_run_directory(parent: str) -> str:
    """\
Create a new `adjective-noun-YYYYMMDD` directory in `parent`, creating that too
if needed, and return its path.
"""
    parent = os.path.expanduser(parent)
    os.makedirs(parent, exist_ok=True)
    date = datetime.date.today().strftime("%Y%m%d")
    while True:
        path = os.path.join(parent, f"{generate_slug(2)}-{date}")
        try:
            os.mkdir(path)
        except FileExistsError:
            continue  # Taken by an earlier run: another name
        return path
