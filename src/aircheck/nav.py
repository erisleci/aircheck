"""This app's name, mark and page map. The shell (templates/base.html) draws it."""

from __future__ import annotations

from dataclasses import dataclass

from .listing import under

APP_NAME = "Aircheck"
# The mark on a 32 × 32 grid: the shape, then the part cut out of it.
MARK = ("M16 2a14 14 0 1 0 0 28a14 14 0 1 0 0-28Z", "m8 16 2.5-2.5 4 4 7-7L24 13l-9.5 9.5Z")


@dataclass(frozen=True)
class Item:
    label: str
    url: str
    icon: str
    covers: tuple[str, ...] = ()  # other addresses that belong to this entry
    count: str | None = None  # a key of web.counts(), shown when it isn't zero
    counts_what: str = ""  # said aloud after the number
    bad: bool = False
    live: bool = False  # marked while a recording runs

    def covers_path(self, path: str) -> bool:
        if self.url == "/":
            return path == "/"
        return any(under(path, p) for p in (self.url, *self.covers))


@dataclass(frozen=True)
class Group:
    name: str
    items: tuple[Item, ...]


HOME = Item("Overview", "/", "overview")
GROUPS = (
    Group("Library", (
        Item("Catalog", "/catalog", "catalog", covers=("/copies",)),
        Item("Shows", "/shows", "shows"),
        Item("Archive", "/archive", "archive"),
        Item("Publish", "/publish", "publish"),
        Item("Clips", "/clips", "clips", count="clips_ready", counts_what="ready"),
    )),
    Group("Television", (
        Item("Guide", "/guide", "guide", live=True),
        Item("Watch", "/watch", "watch", count="watch_errors", counts_what="with errors",
             bad=True),
        Item("Aired", "/aired", "aired"),
    )),
    Group("Acquisition", (
        Item("Wanted", "/missing", "wanted"),
        Item("Downloads", "/downloads", "downloads", covers=("/tracker",), count="failed",
             counts_what="failed jobs", bad=True),
    )),
    Group("Review", (
        Item("Matches", "/review", "search", covers=("/match",), count="review",
             counts_what="to match"),
        Item("Trim", "/trim", "trim", count="trim", counts_what="to trim"),
        Item("Episodes", "/episodes", "episodes", count="episodes", counts_what="to identify"),
        Item("Voices", "/voice", "voices", count="voices", counts_what="to check"),
    )),
    Group("System", (
        Item("Sources", "/sources", "sources"),
        Item("Jobs", "/jobs", "jobs"),
    )),
)  # fmt: skip
# The phone's bottom bar after Home: label, icon, the groups it opens.
DOCK = (
    ("Library", "catalog", ("Library",)),
    ("TV", "guide", ("Television",)),
    ("Review", "episodes", ("Review",)),
    ("More", "more", ("Acquisition", "System")),
)


def find(path: str) -> tuple[Group | None, Item | None]:
    """The entry an address belongs to, and its group (none for the overview)."""
    if HOME.covers_path(path):
        return None, HOME
    for g in GROUPS:
        for i in g.items:
            if i.covers_path(path):
                return g, i
    return None, None
