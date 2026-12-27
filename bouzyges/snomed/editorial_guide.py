"""\
Attribute definitions from the SNOMED CT Editorial Guide, to be given to the
LLM along with the questions about an attribute.

The guide has no licence, so its text is never a part of Bouzyges: it is
downloaded from GitHub at runtime, for the edition that matches the SNOMED
release of the terminology server, and kept in a local cache. The editions are
the date-named tags of the guide repository.

Attribute definitions are the sections of the pages with "attribute" in their
path, headed by the preferred term of the attribute. Of a section, only the
opening sentence is used: the rest is usage advice, caveats and examples.
Optionally, an LLM distils the whole section into the definition instead.
"""

import asyncio
import calendar
import datetime
import json
import os
import re
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Mapping
from html.parser import HTMLParser
from pathlib import Path
from typing import NamedTuple, Self

import httpx2
from markdown_it import MarkdownIt
from markdown_it.token import Token

from bouzyges.parameters.defaults import DEFAULT_GUIDE_REPOSITORY
from bouzyges.utils.decorators import (
    GUIDE_RETRIES,
    TRANSIENT_STATUSES,
    bounded_retry,
)
from bouzyges.utils.exceptions import EditorialGuideError
from bouzyges.utils.logger import LOGGER

# The listing that `git ls-remote` reads: needs neither git nor authentication,
# and is not subject to the rate limits of the GitHub API
REFS_URL = "https://github.com/{}.git/info/refs?service=git-upload-pack"
RAW_URL = "https://raw.githubusercontent.com/{}"

# Editions are tagged a few days around the release they belong to
EDITION_DRIFT = datetime.timedelta(days=7)
MAX_AGE_MONTHS = 6
MAX_CONCURRENT_DOWNLOADS = 8

logger = LOGGER.getChild("EditorialGuide")

_ATTRIBUTE_PAGE = re.compile(
    r"\]\(<?([^)>#\s]*attribute[^)>#\s]*\.md)>?\)", re.IGNORECASE
)
_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
# GitBook's own block syntax, which is not Markdown
_CONTENT_REFS = re.compile(
    r"\{%\s*content-ref\b.*?\{%\s*endcontent-ref\s*%\}", re.DOTALL
)
_BLOCK_TAGS = re.compile(r"\{%.*?%\}")
_SENTENCE_BREAK = re.compile(
    r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)\s+(?=[A-Z0-9|(])"
)


class _Text(NamedTuple):
    definition: str  # Opening sentence
    full: str  # The whole section


class _Section(NamedTuple):
    page: str
    text: str
    full: str


class _Compression(NamedTuple):
    compress: Callable[[str, str], Awaitable[str]]  # (instruction, section)
    instruction: str


class _PlainText(HTMLParser):
    """\
Text of an HTML fragment, without images, figures, link targets and buttons.
"""

    BLOCKS = frozenset(
        "p div ul ol table tr blockquote pre br details summary "
        "h1 h2 h3 h4 h5 h6".split()
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipped: str | None = None  # Element being skipped
        self._depth = 0
        self._in_cell = False
        self._cells = 0

    def handle_starttag(self, tag, attrs):
        if self._skipped:
            self._depth += tag == self._skipped
            return
        classes = (dict(attrs).get("class") or "").split()
        if tag == "figure" or (tag == "a" and "button" in classes):
            self._skipped, self._depth = tag, 1
        elif tag in ("td", "th"):
            if self._cells:
                self.parts.append(" | ")
            self._cells += 1
            self._in_cell = True
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in self.BLOCKS:
            if tag == "tr":
                self._cells = 0
            self.parts.append(" " if self._in_cell else "\n")

    def handle_endtag(self, tag):
        if self._skipped:
            self._depth -= tag == self._skipped
            if not self._depth:
                self._skipped = None
        elif tag in ("td", "th"):
            self._in_cell = False
        elif tag in self.BLOCKS:
            self.parts.append(" " if self._in_cell else "\n")

    def handle_data(self, data):
        if not self._skipped:
            self.parts.append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        lines = (
            " ".join(line.split()) for line in "".join(self.parts).split("\n")
        )
        # A list item whose text is in a paragraph
        joined = re.sub(r"(?m)^-\n+", "- ", "\n".join(filter(None, lines)))
        return joined.strip()


def _markdown() -> MarkdownIt:
    # GitBook reads CommonMark with GitHub's extensions
    return MarkdownIt("commonmark").enable(["table", "strikethrough"])


def _render(markdown: MarkdownIt, tokens: list[Token]) -> str:
    parser = _PlainText()
    parser.feed(markdown.renderer.render(tokens, markdown.options, {}))
    parser.close()
    return parser.text()


def _normalise(title: str) -> str:
    """\
Key of an attribute name, as written in a heading or as a preferred term.
"""
    title = re.sub(r"\d{6,}\s*\|([^|]*)\|", r"\1", title)
    title = re.sub(r"\(attribute\)", "", title, flags=re.IGNORECASE)
    return " ".join(title.split()).casefold()


def _definition(markdown: MarkdownIt, tokens: list[Token]) -> str:
    """\
First sentence of the first paragraph with text, or nothing without one.
"""
    for i, token in enumerate(tokens):
        if token.type == "paragraph_open" and (
            text := _render(markdown, tokens[i : i + 3])
        ):
            return _SENTENCE_BREAK.split(text, maxsplit=1)[0]
    return ""


def parse_sections(page: str) -> dict[str, str]:
    """\
Definition of every section below the page title, by normalised heading.
"""
    return {name: text.definition for name, text in _parse(page).items()}


def _parse(page: str) -> dict[str, _Text]:
    """\
Sections below the page title that have a definition, by normalised heading.
"""
    page = _FRONT_MATTER.sub("", page.replace("\r\n", "\n"))
    page = _BLOCK_TAGS.sub("", _CONTENT_REFS.sub("", page))
    markdown = _markdown()
    tokens = markdown.parse(page)

    headings = [
        (i, int(token.tag[1:]))
        for i, token in enumerate(tokens)
        if token.type == "heading_open" and token.level == 0
    ]
    sections: dict[str, _Text] = {}
    for n, (start, level) in enumerate(headings):
        if level < 2:
            continue
        end = next(
            (i for i, other in headings[n + 1 :] if other <= level),
            len(tokens),
        )
        title = _render(markdown, tokens[start : start + 3])
        # Skip the heading itself: its open, inline and close tokens
        body = tokens[start + 3 : end]
        if definition := _definition(markdown, body):
            text = _Text(definition, _render(markdown, body))
            sections.setdefault(_normalise(title), text)
    return sections


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - {"and"}


def _page_covers(page: str, domain: str) -> bool:
    """\
Whether a page is filed under the domain: one of its folders is named after it.
"""
    words = _words(domain)
    return bool(words) and any(words <= _words(f) for f in page.split("/")[:-1])


def _tag_date(tag: str) -> datetime.date | None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", tag):
        return None
    try:
        return datetime.date.fromisoformat(tag)
    except ValueError:
        return None


def _add_months(date: datetime.date, months: int) -> datetime.date:
    year, month = divmod(date.month - 1 + months, 12)
    year, month = date.year + year, month + 1
    day = min(date.day, calendar.monthrange(year, month)[1])
    return datetime.date(year, month, day)


def choose_edition(release: datetime.date, tags: Iterable[str]) -> str:
    """\
The edition of the release, or else the nearest older one. For releases that
predate the guide, the first edition.
"""
    editions = {date: tag for tag in tags if (date := _tag_date(tag))}
    if not editions:
        raise EditorialGuideError("No Editorial Guide editions are known")

    older = [date for date in editions if date <= release + EDITION_DRIFT]
    if older:
        return editions[max(older)]

    first = editions[min(editions)]
    logger.warning(
        f"SNOMED release {release} predates the first Editorial Guide "
        f"edition; using the first one, {first}"
    )
    return first


def _warn_if_outdated(tag: str, release: datetime.date | None) -> None:
    edition = _tag_date(tag)
    if release is None or edition is None:
        logger.warning(
            f"Can not tell whether Editorial Guide {tag} is outdated"
        )
    elif _add_months(edition, MAX_AGE_MONTHS) < release:
        logger.warning(
            f"Editorial Guide is outdated: edition {tag} is more than "
            f"{MAX_AGE_MONTHS} months older than SNOMED release {release}"
        )


@bounded_retry(GUIDE_RETRIES)
async def _request(
    http_client: httpx2.AsyncClient, url: str
) -> httpx2.Response:
    response = await http_client.get(url, follow_redirects=True)
    if response.status_code in TRANSIENT_STATUSES:
        response.raise_for_status()
    return response


async def _get(http_client: httpx2.AsyncClient, url: str) -> httpx2.Response:
    try:
        response = await _request(http_client, url)
    except httpx2.HTTPStatusError as e:
        raise EditorialGuideError(
            f"Could not fetch {url}: status {e.response.status_code}"
        ) from e
    except httpx2.HTTPError as e:
        raise EditorialGuideError(f"Could not fetch {url}: {e!r}") from e
    if response.status_code != 200:
        raise EditorialGuideError(
            f"Could not fetch {url}: status {response.status_code}"
        )
    return response


async def _fetch_tags(
    http_client: httpx2.AsyncClient, repository: str
) -> set[str]:
    url = REFS_URL.format(repository)
    listing = (await _get(http_client, url)).text
    tags = set(re.findall(r"refs/tags/([^\x00\n^]+)", listing))
    if not tags:
        raise EditorialGuideError(f"No tags listed at {url}")
    return tags


async def list_editions(
    http_client: httpx2.AsyncClient, repository: str
) -> set[str]:
    """The tags of the guide repository; raise if it can not be reached."""
    return await _fetch_tags(http_client, repository)


async def _download(
    http_client: httpx2.AsyncClient, tag: str, repository: str
) -> dict[str, str]:
    """\
Markdown of the attribute pages of an edition, in the order of its contents.
"""
    base = f"{RAW_URL.format(repository)}/{tag}"
    contents = (await _get(http_client, f"{base}/SUMMARY.md")).text
    paths = list(dict.fromkeys(_ATTRIBUTE_PAGE.findall(contents)))
    if not paths:
        raise EditorialGuideError(f"Editorial Guide {tag} lists no pages")

    limit = asyncio.Semaphore(MAX_CONCURRENT_DOWNLOADS)

    async def fetch(path: str) -> str:
        async with limit:
            return (await _get(http_client, f"{base}/{path}")).text

    return dict(zip(paths, await asyncio.gather(*map(fetch, paths))))


def _cache_file(cache_dir: Path, tag: str) -> Path:
    return cache_dir / f"{tag.replace('/', '_')}.json"


def _read_cache(cache_dir: Path, tag: str) -> dict[str, str] | None:
    try:
        with open(_cache_file(cache_dir, tag), encoding="utf-8") as f:
            saved = json.load(f)
        return dict(saved["pages"]) if saved["tag"] == tag else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(f"Ignoring broken saved Editorial Guide {tag}: {e}")
        return None


def _write_cache(cache_dir: Path, tag: str, pages: Mapping[str, str]) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Written aside and moved, so a broken copy is never left in place
        handle, temporary = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            json.dump({"tag": tag, "pages": dict(pages)}, f)
        os.replace(temporary, _cache_file(cache_dir, tag))
    except OSError as e:
        logger.warning(f"Could not save Editorial Guide {tag}: {e}")


def _saved_tags(cache_dir: Path) -> set[str]:
    return {path.stem for path in cache_dir.glob("*.json")}


class EditorialGuide:
    """\
Attribute definitions of one edition of the guide.
"""

    def __init__(self, tag: str, pages: Mapping[str, str]) -> None:
        self.tag = tag
        self._sections: dict[str, list[_Section]] = {}
        for page, markdown in pages.items():
            for name, text in _parse(markdown).items():
                section = _Section(page, *text)
                self._sections.setdefault(name, []).append(section)
        self._missing: set[str] = set()  # Attributes already warned about
        self._compression: _Compression | None = None
        # Compressed definitions of this run and their locks, by whole section
        self._notes: dict[str, str] = {}
        self._locks: dict[str, asyncio.Lock] = {}

        if not self._sections:
            raise EditorialGuideError(
                f"Editorial Guide {tag} has no attribute definitions"
            )

    def attribute_note(
        self, attribute: str, domains: Iterable[str] = ()
    ) -> str | None:
        """\
Definition of the attribute, preferably the one filed under one of the domains
(preferred terms of MRCM domains) of the concept being modelled.
"""
        section = self._find(attribute, domains)
        return section and section.text

    def compress_with(
        self,
        compress: Callable[[str, str], Awaitable[str]],
        instruction: str,
    ) -> None:
        """\
Make `note` give LLM compressions of whole sections. `compress` is awaited with
the instruction and the section; keeping answers between runs is up to it.
"""
        self._compression = _Compression(compress, instruction)

    async def note(
        self, attribute: str, domains: Iterable[str] = ()
    ) -> str | None:
        """\
Same as `attribute_note`, but compressed if `compress_with` was called. Every
section is compressed once; if that fails, its opening sentence is used.
"""
        section = self._find(attribute, domains)
        if section is None:
            return None
        if (compression := self._compression) is None:
            return section.text

        async with self._locks.setdefault(section.full, asyncio.Lock()):
            if section.full not in self._notes:
                try:
                    note = await compression.compress(
                        compression.instruction, section.full
                    )
                    note = note.strip()
                    if not note:
                        raise ValueError("empty answer")
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        f"Could not compress the definition of "
                        f"'{attribute}', using its opening sentence: {e}"
                    )
                    note = section.text
                self._notes[section.full] = note
            return self._notes[section.full]

    def _find(
        self, attribute: str, domains: Iterable[str] = ()
    ) -> _Section | None:
        name = _normalise(attribute)
        sections = self._sections.get(name)
        if not sections:
            if name not in self._missing:
                self._missing.add(name)
                logger.warning(
                    f"Editorial Guide {self.tag} does not define "
                    f"'{attribute}'; asking without a definition"
                )
            return None

        for domain in domains:
            for section in sections:
                if _page_covers(section.page, domain):
                    return section
        return sections[0]

    @classmethod
    async def load(
        cls,
        release: datetime.date | None,
        http_client: httpx2.AsyncClient,
        cache_dir: str | os.PathLike,
        forced_tag: str | None = None,
        repository: str = DEFAULT_GUIDE_REPOSITORY,
    ) -> Self:
        """\
Load the edition for the SNOMED release, or the forced one. Editions are listed
online every time, but downloaded only if not saved yet. A saved copy is used
if the listing can not be reached.
"""
        cache = Path(cache_dir)
        if repository != DEFAULT_GUIDE_REPOSITORY:
            # Repositories may use the same tags: keep their editions apart
            cache /= repository.replace("/", "_")
        try:
            tags, offline = await _fetch_tags(http_client, repository), None
        except EditorialGuideError as e:
            logger.warning(f"Could not check Editorial Guide editions: {e}")
            tags, offline = _saved_tags(cache), e

        if offline and not tags:
            raise EditorialGuideError(
                f"{offline}; there is no saved copy of the Editorial Guide"
            ) from offline

        if forced_tag:
            if forced_tag not in tags:
                raise EditorialGuideError(
                    f"There is no saved copy of Editorial Guide {forced_tag}"
                    if offline
                    else f"There is no Editorial Guide tag {forced_tag}"
                )
            tag = forced_tag
        elif release is None:
            raise EditorialGuideError(
                "The SNOMED server did not report its release, so an "
                "Editorial Guide edition has to be set by its tag"
            )
        else:
            tag = choose_edition(release, tags)

        pages = _read_cache(cache, tag)
        downloaded = pages is None
        if pages is None:
            pages = await _download(http_client, tag, repository)
        guide = cls(tag, pages)
        if downloaded:
            _write_cache(cache, tag, pages)

        if offline:
            logger.warning(f"Using the saved copy of Editorial Guide {tag}")
        else:
            logger.info(f"Using Editorial Guide {tag}")
        _warn_if_outdated(tag, release)
        return guide
