"""Archives and providers of releases for tests, all of them invented."""

import hashlib
import io
import zipfile
from pathlib import Path

import httpx2

from bouzyges import releases
from bouzyges.releases import atlas, providers

from tests import rf2_fixture as fx

PACKAGE = "SnomedCT_InternationalRF2_PRODUCTION_{0}T120000Z"


def archive(directory: Path, release: str = "20200101", **extra: str) -> bytes:
    """A release package, with files the loader does not read as well."""
    snapshot = fx.write_release(directory / f"source-{release}")
    root = PACKAGE.format(release)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as zipped:
        for file in sorted(snapshot.rglob("*.txt")):
            below = file.relative_to(snapshot).as_posix()
            zipped.write(file, f"{root}/Snapshot/{below}")
        zipped.writestr(f"{root}/Readme.txt", "read me")
        zipped.writestr(
            f"{root}/Full/Terminology/sct2_Concept_Full_INT.txt", "x"
        )
        zipped.writestr(
            f"{root}/Snapshot/Terminology/sct2_StatedRelationship_Snapshot.txt",
            "x",
        )
        for name, content in extra.items():
            zipped.writestr(name, content)
    return stream.getvalue()


def downloaded(release: str = "20200101") -> Path:
    """Put a loadable release into the cache, and return its directory."""
    return fx.write_release(releases.releases_dir() / f".{release}").rename(
        releases.releases_dir() / release
    )


def entry(
    release: str,
    *,
    title: str = "SNOMED CT International Edition-Some 2020 v1.0",
    module: int = 900000000000207008,
    href: str = "https://mlds.ihtsdotools.org/api/file/{0}",
    md5: str | None = None,
    updated: str = "2020-01-01T00:00:00",
    rel: str = "alternate",
) -> str:
    checksum = f' sct:md5Hash="{md5}"' if md5 else ""
    return f"""
<entry>
  <title>{title}</title>
  <link rel="related" type="application/pdf" href="https://other.test/notes"/>
  <link rel="{rel}" type="application/zip" href="{href.format(release)}"{checksum}/>
  <updated>{updated}</updated>
  <ncts:contentItemVersion>http://snomed.info/sct/{module}/version/{release}</ncts:contentItemVersion>
</entry>"""


def feed(*entries: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:ncts="http://ns.'
        'electronichealth.net.au/ncts/syndication/asf/extensions/1.0.0" '
        'xmlns:sct="http://snomed.info/syndication/sct-extension/1.0.0">'
        f"{''.join(entries)}</feed>"
    )


def nlm_item(release: str, name: str | None = None) -> dict:
    name = name or f"{PACKAGE.format(release)}.zip"
    date = f"{release[:4]}-{release[4:6]}-{release[6:]}"
    return {
        "fileName": name,
        "releaseVersion": date,
        "downloadUrl": f"https://download.nlm.nih.gov/{name}",
    }


def atlas_version(international: str) -> str:
    return (
        f"{international} SNOMED CT International Edition; "
        "2024-09-01 SNOMED CT US Edition"
    )


class FakeServers:
    """\
Stands for both providers: `files` are the archives by release. Keeps the
requests made.
"""

    def __init__(self, files: dict[str, bytes], md5: bool = True):
        self.files = files
        self.md5 = md5
        self.requests: list[httpx2.Request] = []
        self.status = 200
        self.truncate = False
        # What the WebAPI of Atlas says of SNOMED, and its status
        self.atlas_version = atlas_version("2020-01-01")
        self.atlas_status = 200

    def client(self) -> httpx2.Client:
        return httpx2.Client(
            transport=httpx2.MockTransport(self.answer), follow_redirects=True
        )

    def answer(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        url = str(request.url)
        if url.startswith(atlas.WEBAPI):
            if self.atlas_status != 200:
                return httpx2.Response(self.atlas_status)
            if url.endswith("/source/priorityVocabulary"):
                source = {"sourceKey": "DEMO", "sourceName": "Demo counts"}
                return httpx2.Response(200, json=source)
            entry_ = {
                "VOCABULARY_ID": "SNOMED",
                "VOCABULARY_VERSION": self.atlas_version,
            }
            return httpx2.Response(200, json=[{"VOCABULARY_ID": "x"}, entry_])
        if url == providers.MLDS_FEED:
            entries = (
                entry(
                    release,
                    md5=hashlib.md5(data).hexdigest() if self.md5 else None,
                )
                for release, data in self.files.items()
            )
            return httpx2.Response(200, text=feed(*entries))
        if url.startswith(providers.NLM_RELEASES):
            return httpx2.Response(200, json=list(map(nlm_item, self.files)))
        if self.status != 200:
            return httpx2.Response(self.status)
        if url.startswith(providers.NLM_DOWNLOAD):
            url = request.url.params["url"]
        for release, data in self.files.items():
            if release in url:
                if self.truncate:
                    data = data[: len(data) // 2]
                return httpx2.Response(200, content=data)
        return httpx2.Response(404)
