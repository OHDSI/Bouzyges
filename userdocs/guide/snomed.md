# SNOMED CT sources

Bouzyges reads SNOMED CT from the files of an RF2 release, or from a terminology server over REST. Reading the files is the default and the recommended way, as there is no server to set up. Bouzyges can download the release for you.

The source is chosen with `snomed.api_schema` in the config file, or in the "Source" box on the "SNOMED CT source" step of the GUI:

- `rf2` (default; no server)
- `snowstorm` (default endpoint `http://localhost:8080/`)
- `hermes` (default endpoint `http://localhost:8090/`)

## Downloading a release

Bouzyges downloads and keeps releases of the International Edition. You can get one from either of two providers:

| Provider | Environment variables | Account |
| --- | --- | --- |
| [MLDS](https://mlds.ihtsdotools.org/), of SNOMED International | `MLDS_USERNAME`, `MLDS_PASSWORD` | your MLDS login |
| [NLM](https://uts.nlm.nih.gov/uts/), the National Library of Medicine | `UMLS_API_KEY` | the API key in your UTS profile |

The window asks NLM unless you choose MLDS in its "Source" box. `snomedctl` uses the provider whose credentials you have set, and MLDS if you have set both. Set the variables as you set [API keys](language-models.md#api-keys-and-the-env-file): in the environment, in `.env` files, or in the window for one session.

In the window, press "SNOMED CT releases" on the home screen, or "Manage releases" on the "SNOMED CT source" step. The window lists the releases you have and those the provider offers, downloads one and deletes one.

Without the window, use `snomedctl`:

```bash
uv run snomedctl list                  # downloaded and available releases
uv run snomedctl download              # the latest release
uv run snomedctl download 20261201     # a particular one
uv run snomedctl delete 20261201
```

NLM does not say how large a download is, so progress is measured against the size that the public MLDS feed gives for the same release. Without it, only the amount downloaded is shown.

`snomedctl` prints its result as JSON on stdout, and nothing else there: progress, logs and errors go to stderr.

```json
{
  "command": "download",
  "release": "20261201",
  "date": "2026-12-01",
  "downloaded": true,
  "path": "/home/me/.cache/Bouzyges/rf2_releases/20261201",
  "size": 1072693248,
  "source": "nlm",
  "already_downloaded": false,
  "error": null
}
```

- `delete` gives `command`, `release`, `date`, `downloaded`, `path`, `size` and `error`.
- `list` gives `command`, `source`, `directory`, `releases` and `error`. Each of the `releases` has `release`, `date`, `downloaded`, `path`, `size` and `available`.
- `path` and `size`, in bytes, are `null` for a release that is not downloaded. `source` is `null` if no provider had to be asked.
- If a command fails, `error` says why and the exit code is not `0`. The document then has `command` and `error` only, except that `list` still has the downloaded releases when the provider can not be asked, with `available` as `null`.
- A command line that can not be understood gives no JSON: the exit code is `2` and the usage is on stderr.

`list` and `download` take `--source mlds` or `--source nlm`. To read the variables from a file, put `--env PATH` before the command: `uv run snomedctl --env keys.env download`. `snomedctl` does not read the `env_files` of a config file.

A new release appears every month. OHDSI Vocabularies are not built on every one of them, so you may want an older release than the latest. In the release window, "What OHDSI Athena has today?" shows the International Edition date in the vocabularies that [OHDSI Athena](https://athena.ohdsi.org/) offers for download, and marks that release in the list. Your own copy of the vocabularies may be older. Athena tells only the version of its vocabulary release, so the date comes from the [release notes on GitHub](https://github.com/OHDSI/Vocabulary-v5.0/releases). If the notes do not give one clear date, the window says that the version is unknown, and why. The button sends one anonymous request to each of the two sites, and nothing is sent unless you press it. The window shows dates as `YYYY-MM-DD`; the config file and `snomedctl` take `YYYYMMDD`.

A download is about 600 MB. Of it, Bouzyges keeps the files it reads, about 1 GB per release, so have 2 GB free while it downloads. Releases are kept in the `rf2_releases` folder of your cache directory, which `snomedctl list` shows. Nothing removes them but you. A download that fails or is interrupted keeps nothing, and the next one starts from the beginning. MLDS publishes a checksum, which is verified. NLM publishes none.

## Choosing a release

On the "SNOMED CT source" step, "Match OHDSI Athena" under "A downloaded release" asks the same and chooses that release for the run. If you do not have it, the button "Download it..." opens the release window on it, and it is chosen when you close the window after the download. If the version is unknown, your choice stays as it was.

A run never downloads. By default it reads the newest release you have downloaded. To name one, choose it under "A downloaded release" on the "SNOMED CT source" step, or set in the config file the date of the release as `YYYYMMDD`:

```yaml
snomed:
  rf2:
    release: 20261201
```

If the release is not there, the window asks whether to download SNOMED CT first, and a headless run stops with the command that downloads it. [Resuming](resume.md) a run needs the release that the run used.

### Your own RF2 files

Any RF2 release can be used, such as a national edition or a release you already have, but your mileage may vary: only the International Edition is supported, with en-US terms. Choose "My own RF2 Snapshot folder" on the "SNOMED CT source" step, or set the path of its `Snapshot` directory:

```yaml
snomed:
  rf2:
    filepath: /path/to/SnomedCT_InternationalRF2_PRODUCTION_.../Snapshot
```

Set `release` or `filepath`, not both. Releases of your own are not listed among the downloaded ones.

Only active concepts are served. The release is parsed at every start, which takes several seconds.

## Terminology servers

Set `snomed.api_schema` to `snowstorm` or `hermes`, and `snomed.url` to the endpoint of your server. If it is omitted, the default of the schema is used. `SNOWSTORM_ENDPOINT` and `HERMES_ENDPOINT` [win over it](language-models.md#endpoints). `snomed.url` is for servers only.

Snowstorm version 10 with SNOMED International (July 2024 release) was tested. We recommend using the Docker image provided by SNOMED International to run Snowstorm locally and loading the SNOMED CT RF2 release archive via the Swagger UI.

## Entry domains

Entry domains are the concepts a term can start from. The default is Clinical finding (`404684003`) and Procedure (`71388002`). You can list any active concepts instead, by SCTID:

```yaml
snomed:
  entry_domain_sctid: [404684003, 272379006]
```

- The model can not refuse all of the entry domains, so your input terms should fit the list. A single domain is used without asking.
- An unknown or inactive SCTID stops the run before it starts. An empty list or a repeated SCTID is an error.
- If one entry domain is a subtype of another, you get a warning and the run goes on.

!!! warning

    Entry domains other than findings and procedures have not been tested with a model.

## Licence

You need your own SNOMED CT licence to download and use SNOMED CT.

> "This material includes SNOMED Clinical Terms® (SNOMED CT®) which is used by permission of the International Health Terminology Standards Development Organisation (IHTSDO). All rights reserved. SNOMED CT®, was originally created by The College of American Pathologists. "SNOMED" and "SNOMED CT" are registered trademarks of the IHTSDO."

## External links

- [Snowstorm GitHub repository](https://github.com/IHTSDO/snowstorm)
- [Using Snowstorm with Docker](https://github.com/IHTSDO/snowstorm/blob/master/docs/using-docker.md)
- [Hermes GitHub repository](https://github.com/wardle/hermes)
- [SNOMED CT Member Licensing and Distribution Service (MLDS)](https://mlds.ihtsdotools.org/), to license and download releases
- [SNOMED International release in RF2 format](https://www.nlm.nih.gov/healthit/snomedct/international.html) (hosted by NLM)
