# Editorial Guide

Each question about an attribute can carry the attribute's definition from the
[SNOMED CT Editorial Guide](https://github.com/SNOMED-Documents/snomed-editorial-guide).
The guide is downloaded from GitHub for the SNOMED release of your server and
saved in `editorial_guide_cache/`, unless another directory is set. Available editions are checked on every run;
if GitHub can not be reached after a few attempts, a saved copy is used.

Five settings in the `api` section of the config file, also in the GUI:

- `editorial_guide` (default `true`): set to `false` to ask without definitions.
- `editorial_guide_repo`: the GitHub repository of the guide, as `owner/name`,
  if not the official one, e.g. a fork. Its editions are kept in a subdirectory
  of their own.
- `editorial_guide_tag`: use this guide tag instead of the one matching the
  release.
- `editorial_guide_dir`: keep downloaded editions in this directory. The text
  of the guide has no licence, so keep it out of version control.
- `editorial_guide_compress` (default `false`): have the LLM distil each
  definition from the whole section of the guide, instead of taking its first
  sentence. Answers are kept in the prompt cache (`cache_db`); without one, it
  is done again every run.
