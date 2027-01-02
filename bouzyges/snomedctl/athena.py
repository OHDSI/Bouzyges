"""\
Which SNOMED CT release the OHDSI Vocabularies on public Athena are built on.
Athena tells the version of its vocabulary release to anyone, but not the SNOMED
CT version, which is read from the release notes of OHDSI/Vocabulary-v5.0 on
GitHub. Only when the user asks for it: the requests are anonymous and carry
nothing about the user.
"""

import dataclasses
import datetime
import re
from collections.abc import Callable

import httpx2

from bouzyges.snomedctl import ReleaseError, providers

ATHENA = "https://athena.ohdsi.org/api/v1/vocabularies/release-version"
NOTES = "https://api.github.com/repos/OHDSI/Vocabulary-v5.0/releases"
_VERSION = re.compile(r"v\d{8}")
_INTERNATIONAL = re.compile(r"(\d{4}-\d{2}-\d{2}) SNOMED CT International\b")
# Says that a release changed SNOMED CT (SNOMED Veterinary is something else)
_UPDATED = re.compile(r"SNOMED(?: CT)? (?:has been|was) (?:updated|refreshed)")


@dataclasses.dataclass(frozen=True)
class AthenaVersion:
    vocabulary_release: str
    """As Athena names it: vYYYYMMDD"""
    release: str
    """SNOMED CT International Edition, YYYYMMDD"""
    noted_in: str
    """The vocabulary release whose notes give that date"""


async def _get(client: httpx2.AsyncClient, url: str, site: str) -> object:
    try:
        response = await client.get(url)
    except (httpx2.HTTPError, httpx2.InvalidURL) as e:
        raise ReleaseError(
            f"Could not reach {site}: {type(e).__name__}: {e}"
        ) from e
    if response.status_code != 200:
        raise ReleaseError(f"{site} answered HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError as e:
        raise ReleaseError(f"{site} did not answer with JSON") from e


async def _athena_release(client: httpx2.AsyncClient) -> str:
    answer = await _get(client, ATHENA, "OHDSI Athena")
    version = (
        answer.get("vocabularyVersion") if isinstance(answer, dict) else None
    )
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ReleaseError("OHDSI Athena named no vocabulary release")
    return version


async def _release_notes(
    client: httpx2.AsyncClient,
) -> list[tuple[str, str]]:
    """Vocabulary releases and their notes, the latest first."""
    answer = await _get(client, f"{NOTES}?per_page=10", "GitHub")
    try:
        notes = [
            (str(r["tag_name"]).partition("_")[0], str(r["body"] or ""))
            for r in answer
            if not (r.get("draft") or r.get("prerelease"))
        ]
    except (KeyError, TypeError, AttributeError) as e:
        raise ReleaseError("GitHub listed no vocabulary releases") from e
    return sorted((n for n in notes if _VERSION.fullmatch(n[0])), reverse=True)


def _date_in(noted_in: str, body: str) -> str | None:
    """\
The date in the notes of one release, or None if it left SNOMED CT alone. Raises
rather than choose between dates or pass over an update it can not read.
"""
    found = set(_INTERNATIONAL.findall(body))
    if not found and not _UPDATED.search(body):
        return None
    if len(found) == 1:
        try:
            date = datetime.date.fromisoformat(found.pop())
        except ValueError:
            pass
        else:
            return date.strftime("%Y%m%d")
    raise ReleaseError(
        f"The release notes of {noted_in} name no single International "
        "Edition date"
    )


async def snomed_version(
    client: httpx2.AsyncClient | None = None,
    asking_github: Callable[[str], None] = lambda vocabulary_release: None,
) -> AthenaVersion:
    """\
The International Edition release in the vocabulary release that Athena serves.
A vocabulary release that does not update SNOMED CT keeps that of the one before.
"""
    async with providers.session(client) as used:
        current = await _athena_release(used)
        asking_github(current)
        notes = [n for n in await _release_notes(used) if n[0] <= current]
    if not notes or notes[0][0] != current:
        raise ReleaseError(
            f"OHDSI Athena has vocabulary release {current}, which has no "
            "release notes on GitHub"
        )
    for noted_in, body in notes:
        if release := _date_in(noted_in, body):
            return AthenaVersion(current, release, noted_in)
    raise ReleaseError(
        f"No recent release notes up to {current} name an International "
        "Edition date"
    )
