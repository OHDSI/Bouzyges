# Getting started

## Installation

Bouzyges requires Python 3.14 or later. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/OHDSI/Bouzyges.git
cd Bouzyges
uv sync
uv run bouzyges
```

With [pip](https://pip.pypa.io/), run it from the clone as `python -m bouzyges`:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m bouzyges
```

### Installing without Qt

The graphical interface needs [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) and [qasync](https://github.com/CabbageDevelopment/qasync), which are in the `gui` extra. In a clone, `uv sync` installs them by default, through the dependency group of the same name. For headless runs only, leave the group out:

```bash
uv sync --no-group gui
export UV_NO_GROUP=gui  # or `uv run` installs the group again
uv run bouzyges --headless --config run.yaml
```

Installing the package itself takes Qt only if asked for:

```bash
pip install .              # headless only
pip install ".[gui]"       # with the graphical interface
uv tool install ".[gui]"   # the same, as a uv tool
```

`requirements.txt` includes Qt.

`snomedctl`, which [downloads SNOMED CT](guide/snomed.md#downloading-a-release), needs no Qt. With pip from a clone, run it as `python -m bouzyges.snomedctl`.

## First run

You need three things before a run:

1. [SNOMED CT](guide/snomed.md). Bouzyges can [download a release](guide/snomed.md#downloading-a-release) with your MLDS or UMLS credentials, or read RF2 files or a terminology server of yours. You need your own SNOMED CT licence.
2. An API key for [System One](guide/system-one.md), which answers the questions, in `S1_API_KEY`, from the environment or [`.env` files](guide/language-models.md#api-keys-and-the-env-file) that you list.
3. A [language model](guide/language-models.md) and its API key, from the same places. It takes the questions System One is not sure about.

Then start the program:

```bash
uv run bouzyges
```

For a first try, use a small input file: a run can consume many tokens.

To run without a window, see [Headless runs](developer/headless.md).
