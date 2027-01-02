"""\
Which SNOMED CT release the vocabularies of the public OHDSI demo instance of
Atlas are built on, asked of its WebAPI. Only when the user asks for it: the
requests are anonymous and carry nothing about the user.
"""

import dataclasses
import datetime
import re

import httpx2

from bouzyges.releases import ReleaseError, providers

WEBAPI = "https://atlas-demo.ohdsi.org/WebAPI"
# One of the parts of a vocabulary version, which "; " separates
_INTERNATIONAL = re.compile(
    r"(?:^|;)\s*(\d{4}-\d{2}-\d{2}) SNOMED CT International Edition\s*(?:;|$)"
)


@dataclasses.dataclass(frozen=True)
class AtlasVersion:
    source_key: str
    source_name: str
    release: str
    """YYYYMMDD"""


def _get(client: httpx2.Client, path: str) -> object:
    try:
        response = client.get(f"{WEBAPI}/{path}")
    except (httpx2.HTTPError, httpx2.InvalidURL) as e:
        raise ReleaseError(
            f"Could not reach the OHDSI demo Atlas: {type(e).__name__}: {e}"
        ) from e
    if response.status_code != 200:
        raise ReleaseError(
            f"The OHDSI demo Atlas answered HTTP {response.status_code}"
        )
    try:
        return response.json()
    except ValueError as e:
        raise ReleaseError(
            "The OHDSI demo Atlas did not answer with JSON"
        ) from e


def snomed_version(client: httpx2.Client | None = None) -> AtlasVersion:
    """\
The International Edition release in the vocabularies of the source that Atlas
looks concepts up in.
"""
    with client or providers._client() as used:
        source = _get(used, "source/priorityVocabulary")
        try:
            key = str(source["sourceKey"])
            name = str(source.get("sourceName") or key)
        except (KeyError, TypeError) as e:
            raise ReleaseError(
                "The OHDSI demo Atlas named no vocabulary source"
            ) from e
        vocabularies = _get(used, f"vocabulary/{key}/vocabularies")
    try:
        version = next(
            str(v["VOCABULARY_VERSION"])
            for v in vocabularies
            if v["VOCABULARY_ID"] == "SNOMED"
        )
    except (StopIteration, KeyError, TypeError) as e:
        raise ReleaseError(f"Source {name} lists no SNOMED vocabulary") from e

    found = _INTERNATIONAL.search(version)
    try:
        date = datetime.date.fromisoformat(found[1]) if found else None
    except ValueError:
        date = None
    if date is None:
        raise ReleaseError(
            f"Source {name} names no International Edition date in '{version}'"
        )
    return AtlasVersion(key, name, date.strftime("%Y%m%d"))
