# Editorial Guide

Questions about attributes can carry their definitions from the [SNOMED CT Editorial Guide](https://github.com/SNOMED-Documents/snomed-editorial-guide). Available editions are checked on every run; if GitHub can not be reached after a few attempts, a saved copy is used.

Settings in the `eg` section of the config file:

- `enabled` (default `true`)
- `repo`: `owner/name` of the repository. The editions of a fork are kept in a subdirectory of their own.
- `tag`
- `dir` (default `editorial_guide_cache` in the [cache directory](input-output.md#where-files-go)): the text of the guide has no licence, so keep it out of version control.
- `compress` (default `false`): without it, the first sentence of a definition is used. Compressed definitions are kept in the prompt cache (`run.cache_db`); without one, this is done again every run.
