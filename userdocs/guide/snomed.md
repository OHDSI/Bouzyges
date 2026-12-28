# SNOMED CT sources

Bouzyges gets SNOMED CT from a terminology server over REST, or reads an RF2 release itself. Three schemas are supported, chosen with `snomed_api_schema` in the config file or the "Source" box on the "SNOMED source" step of the GUI:

- `snowstorm` (default endpoint `http://localhost:8080/`)
- `hermes` (default endpoint `http://127.0.0.1:8090/`)
- `rf2` (no server; `snomed_url` is the path to the `Snapshot` directory of a release)

Set `snomed_url` in the config file, or the "Endpoint URL" field in the GUI, to the endpoint of your server. If `snomed_url` is omitted from the config file, or the GUI field is left empty, the default for the selected schema is used.

## Entry domains

Entry domains are the concepts a term can start from. The default is Clinical finding (`404684003`) and Procedure (`71388002`). You can list any active concepts instead, by SCTID:

```yaml
api:
  entry_domain_sctid: [404684003, 272379006]
```

In the window, edit "Entry domains" on the "SNOMED source" step. "Verify" shows the preferred term of each one.

- The model picks one entry domain for each term and can not refuse all of them, so your input terms should fit the list. If you list only one, it is used without asking.
- An unknown or inactive SCTID stops the run before it starts. An empty list or a repeated SCTID is an error.
- If one entry domain is a subtype of another, you get a warning and the run goes on.

!!! warning

    Entry domains other than findings and procedures have not been tested with a model.

## The `rf2` backend

Install its optional dependencies with `uv sync --extra rf2` (with pip: `pip install rustworkx` on top of `requirements.txt`). Run with `uv run --extra rf2 bouzyges`, then choose "RF2 files" in the "Source" box, or set in the config file:

```yaml
api:
  snomed_api_schema: rf2
  snomed_url: /path/to/SnomedCT_InternationalRF2_PRODUCTION_.../Snapshot
```

It serves active concepts of the International Edition with en-US terms. The release is parsed at every start, which takes several seconds; no cache is written.

Configuration files saved before version 1.0.0 (with `snowstorm_url` and `snomed_provider`) are rejected and must be re-created.

Snowstorm version 10 with SNOMED International (July 2024 release) was tested. We recommend using the Docker image provided by SNOMED International to run Snowstorm locally and loading the SNOMED RF2 release archive via the Swagger UI.

## External links

- [Snowstorm GitHub repository](https://github.com/IHTSDO/snowstorm)
- [Using Snowstorm with Docker](https://github.com/IHTSDO/snowstorm/blob/master/docs/using-docker.md)
- [SNOMED International release in RF2 format](https://www.nlm.nih.gov/healthit/snomedct/international.html) (hosted by NLM)
