"""\
Where releases can be downloaded from: the Member Licensing and Distribution
Service of SNOMED International (MLDS) and the National Library of Medicine
(NLM). Both publish their release lists openly and ask for credentials only to
download.

The NLM key is part of the download URL, so no URL and no exception of the HTTP
library may reach a message or a log as it is.
"""

import contextlib
import dataclasses
import datetime
import logging
import os
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2

from bouzyges import snomedctl
from bouzyges.snomedctl import CachedRelease, Progress, ReleaseError
from bouzyges.utils.constants.sctid import CORE_MODULE
from bouzyges.utils.logger import LOGGER

MLDS_FEED = "https://mlds.ihtsdotools.org/api/feed"
NLM_RELEASES = "https://uts-ws.nlm.nih.gov/releases"
NLM_DOWNLOAD = "https://uts-ws.nlm.nih.gov/download"

_ATOM = "{http://www.w3.org/2005/Atom}"
_NCTS = (
    "{http://ns.electronichealth.net.au/ncts/syndication/asf/extensions/1.0.0}"
)
_SCT = "{http://snomed.info/syndication/sct-extension/1.0.0}"
_VERSION = re.compile(
    rf"http://snomed\.info/sct/{CORE_MODULE}/version/(\d{{8}})"
)
# Other editions in the feed are versions of the core module too, such as
# "SNOMED CT International Edition (Indonesia)-..."
_TITLE = "SNOMED CT International Edition-"

# As it is in a URL, and as it is in a URL that is a parameter of another one
_KEY_IN_URL = re.compile(r"(apiKey(?:=|%3D))[^&%\s\"']+", re.IGNORECASE)
_SECRETS = ("UMLS_API_KEY", "MLDS_PASSWORD")


def redact(text: str) -> str:
    text = _KEY_IN_URL.sub(r"\1***", text)
    # However else a server or a library may have repeated them
    for name in _SECRETS:
        if len(value := os.getenv(name, "")) >= 6:
            text = text.replace(value, "***")
    return text


def error_message(error: Exception) -> str:
    """What to show of an error, with nothing secret in it."""
    message = str(error)
    if not isinstance(error, ReleaseError):
        message = f"{type(error).__name__}: {message}"
    return redact(message)


class _Redact(logging.Filter):
    """The HTTP library logs the URL of every request."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if (clean := redact(message)) != message:
            record.msg, record.args = clean, ()
        return True


_REDACT = _Redact()


def _redact_library_logs() -> None:
    # Adding the same filter again does nothing
    for name in ("httpx2", "httpcore.http11", "httpcore.http2"):
        logging.getLogger(name).addFilter(_REDACT)


@dataclasses.dataclass(frozen=True)
class AvailableRelease:
    release: str
    """YYYYMMDD"""
    url: str
    md5: str | None = None
    size: int | None = None


def _client() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        timeout=httpx2.Timeout(60.0), follow_redirects=True
    )


@contextlib.asynccontextmanager
async def session(
    client: httpx2.AsyncClient | None = None,
) -> AsyncIterator[httpx2.AsyncClient]:
    """`client`, or one of its own for as long as it is needed."""
    if client is not None:
        yield client
        return
    async with _client() as made:
        yield made


class Provider:
    name: str
    title: str
    variables: tuple[str, ...]
    """The environment variables that hold the credentials"""

    def __init__(self, client: httpx2.AsyncClient | None = None):
        _redact_library_logs()
        self.client = client

    @classmethod
    def configured(cls) -> bool:
        return all(os.getenv(v) for v in cls.variables)

    def require_credentials(self) -> None:
        if missing := [v for v in self.variables if not os.getenv(v)]:
            raise ReleaseError(
                f"To download from {self.title}, set {' and '.join(missing)}"
            )

    async def _get(self, url: str) -> httpx2.Response:
        try:
            async with session(self.client) as client:
                response = await client.get(url)
        except (httpx2.HTTPError, httpx2.InvalidURL) as e:
            raise self._failure(e) from None
        self._check(response)
        return response

    def _failure(self, error: Exception) -> ReleaseError:
        return ReleaseError(
            f"Could not reach {self.title}: {type(error).__name__}: "
            f"{redact(str(error))}"
        )

    def _check(self, response: httpx2.Response) -> None:
        status = response.status_code
        if status in (401, 403):
            raise ReleaseError(
                f"{self.title} refused the credentials (HTTP {status}). Check "
                f"{' and '.join(self.variables)}, and that your account may "
                "have this release"
            )
        if status != 200:
            raise ReleaseError(f"{self.title} answered HTTP {status}")

    async def list_releases(self) -> list[AvailableRelease]:
        """What can be downloaded, newest first. Takes no credentials."""
        raise NotImplementedError

    def _request(self, release: AvailableRelease) -> dict:
        """The arguments of the request that downloads `release`."""
        raise NotImplementedError

    async def expected_size(self, release: AvailableRelease) -> int | None:
        """The size of the archive as published, for showing progress."""
        return release.size

    async def fetch(
        self, release: AvailableRelease, file: Path, progress: Progress
    ) -> str | None:
        """Download the archive to `file` and return its checksum."""
        self.require_credentials()
        expected = await self.expected_size(release) or 0
        try:
            async with (
                session(self.client) as client,
                client.stream("GET", **self._request(release)) as response,
            ):
                self._check(response)
                length = int(response.headers.get("content-length") or 0)
                done = 0
                with open(file, "wb") as sink:
                    async for chunk in response.aiter_bytes(snomedctl.CHUNK):
                        sink.write(chunk)
                        done += len(chunk)
                        if length:
                            progress("Downloading", done, length)
                        elif done <= expected:
                            # An estimate: not complete before the end is seen
                            shown = min(done, expected * 99 // 100)
                            progress("Downloading", shown, expected)
                        else:
                            progress("Downloading", done, 0)
                progress("Downloading", done, done)
        except (httpx2.HTTPError, httpx2.InvalidURL) as e:
            raise self._failure(e) from None
        return release.md5


class MLDS(Provider):
    name = "mlds"
    title = "MLDS"
    variables = ("MLDS_USERNAME", "MLDS_PASSWORD")

    async def list_releases(self) -> list[AvailableRelease]:
        response = await self._get(MLDS_FEED)
        try:
            feed = ElementTree.fromstring(response.content)
        except ElementTree.ParseError as e:
            raise ReleaseError(f"MLDS sent a broken release feed: {e}") from e

        found: dict[str, tuple[str, AvailableRelease]] = {}
        for entry in feed.iter(f"{_ATOM}entry"):
            title = entry.findtext(f"{_ATOM}title", "").strip()
            version = _VERSION.fullmatch(
                entry.findtext(f"{_NCTS}contentItemVersion", "").strip()
            )
            if not version or not title.startswith(_TITLE):
                continue
            for link in entry.iter(f"{_ATOM}link"):
                if (
                    link.get("rel") == "alternate"
                    and link.get("type") == "application/zip"
                ):
                    break
            else:
                continue
            length = link.get("length", "")
            available = AvailableRelease(
                release=version[1],
                url=link.get("href", ""),
                md5=link.get(f"{_SCT}md5Hash"),
                size=int(length) if length.isdecimal() else None,
            )
            # Of several packages of one version, the one updated last
            updated = entry.findtext(f"{_ATOM}updated", "")
            if version[1] not in found or updated > found[version[1]][0]:
                found[version[1]] = (updated, available)
        return [found[r][1] for r in sorted(found, reverse=True)]

    def _request(self, release: AvailableRelease) -> dict:
        url, feed = httpx2.URL(release.url), httpx2.URL(MLDS_FEED)
        # The address comes from the feed: the password goes to MLDS only
        if (url.scheme, url.host, url.port) != (
            feed.scheme,
            feed.host,
            feed.port,
        ):
            raise ReleaseError(
                f"The MLDS feed points to {url.host}, not to MLDS itself"
            )
        return {
            "url": url,
            "auth": (os.environ["MLDS_USERNAME"], os.environ["MLDS_PASSWORD"]),
        }


class NLM(Provider):
    name = "nlm"
    title = "NLM"
    variables = ("UMLS_API_KEY",)

    async def list_releases(self) -> list[AvailableRelease]:
        url = f"{NLM_RELEASES}?releaseType=snomed-ct-international-edition"
        response = await self._get(url)
        found = {}
        try:
            for item in response.json():
                # Older releases are not in RF2
                if "RF2" not in item["fileName"]:
                    continue
                date = datetime.date.fromisoformat(item["releaseVersion"])
                release = date.strftime("%Y%m%d")
                found[release] = AvailableRelease(release, item["downloadUrl"])
        except (ValueError, KeyError, TypeError) as e:
            raise ReleaseError(f"NLM sent a broken release list: {e!r}") from e
        return [found[r] for r in sorted(found, reverse=True)]

    async def expected_size(self, release: AvailableRelease) -> int | None:
        """\
NLM publishes no size and sends none with the file. The MLDS feed, which is
public, gives that of the same release.
"""
        try:
            published = await MLDS(self.client).list_releases()
        except ReleaseError as e:
            LOGGER.info(f"The size of the download is not known: {e}")
            return None
        return next(
            (a.size for a in published if a.release == release.release), None
        )

    def _request(self, release: AvailableRelease) -> dict:
        return {
            "url": NLM_DOWNLOAD,
            "params": {
                "url": release.url,
                "apiKey": os.environ["UMLS_API_KEY"],
            },
        }


# The first one with credentials wins
PROVIDERS: dict[str, type[Provider]] = {"mlds": MLDS, "nlm": NLM}


def provider_for(
    source: str | None = None, client: httpx2.AsyncClient | None = None
) -> Provider:
    """\
The provider asked for, else the first whose credentials are set, else MLDS,
whose list can be read without them.
"""
    if source is None:
        source = next(
            (name for name, p in PROVIDERS.items() if p.configured()), "mlds"
        )
    return PROVIDERS[source](client)


async def download(
    provider: Provider,
    release: str | None = None,
    progress: Progress = lambda stage, done, total: None,
) -> CachedRelease:
    """\
Download a release, by default the newest one, unless it is downloaded already.
"""
    if release is not None:
        snomedctl.parse_release(release)
        if (snomedctl.releases_dir() / release).is_dir():
            return snomedctl.find(release)
    available = await provider.list_releases()
    if not available:
        raise ReleaseError(f"{provider.title} lists no releases")
    if release is None:
        chosen = available[0]
    else:
        chosen = next((a for a in available if a.release == release), None)
        if chosen is None:
            raise ReleaseError(
                f"{provider.title} has no release {snomedctl.iso_date(release)}. "
                "`snomedctl list` shows those it has"
            )
    return await snomedctl.install(
        chosen.release,
        lambda file, report: provider.fetch(chosen, file, report),
        progress,
    )
