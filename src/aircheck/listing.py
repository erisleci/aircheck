"""What every list page shares: paging, fixed choices for filters and sorts, and local
return targets, so a form can send you back to the list you came from."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit

# A message left over in a page's own address is never carried into another link.
MESSAGE_KEYS = ("msg", "level")
_UNSAFE = re.compile(r"[\\\x00-\x20\x7f]")
_FRAGMENT = re.compile(r"[\w-]+")


def with_query(url: str, **params: object) -> str:
    """The URL with these parameters set (a list repeats one), or dropped when None; a
    #fragment stays last."""
    u = urlsplit(url)
    q = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k not in params]
    for k, v in params.items():
        q += [(k, str(x)) for x in (v if isinstance(v, list) else [v]) if x is not None]
    return u._replace(query=urlencode(q)).geturl()


def under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def local_url(url: str | None, default: str, *prefixes: str) -> str:
    """The return target a page or form sent, if it's a page of this app (below one of the
    prefixes, when given), else the default. An old message is dropped, and so is a return
    target inside it that isn't local itself."""
    if not url or not url.startswith("/") or url.startswith("//") or _UNSAFE.search(url):
        return default
    try:
        u = urlsplit(url)
    except ValueError:
        return default
    if u.scheme or u.netloc or not u.path.startswith("/") or u.path.startswith("//"):
        return default
    if prefixes and not any(under(u.path, p) for p in prefixes):
        return default
    q = []
    for k, v in parse_qsl(u.query, keep_blank_values=True):
        if k == "back_to":  # one level deep: a detail page's own way back to its list
            v = with_query(local_url(v, ""), back_to=None)
            if not v:
                continue
        if k not in MESSAGE_KEYS:
            q.append((k, v))
    fragment = u.fragment if _FRAGMENT.fullmatch(u.fragment) else ""
    return u._replace(query=urlencode(q), fragment=fragment).geturl()


def query_of(url: str) -> dict[str, str]:
    """A page's address read back into its filters and sort."""
    return dict(parse_qsl(urlsplit(url).query, keep_blank_values=True))


def choice(value: str | None, allowed: Iterable[str]) -> str:
    """The value when it's one of the allowed ones, else the first of them."""
    allowed = list(allowed)
    return value if value in allowed else allowed[0]


@dataclass(frozen=True)
class Page:
    """One page of a list. `here` is the list's own address, which its links build on."""

    number: int
    size: int
    total: int
    here: str
    key: str = "page"

    @property
    def last(self) -> int:
        return max(1, -(-self.total // self.size))

    @property
    def offset(self) -> int:
        return (self.number - 1) * self.size

    @property
    def start(self) -> int:
        return self.offset + 1 if self.total else 0

    @property
    def end(self) -> int:
        return min(self.offset + self.size, self.total)

    def url(self, number: int) -> str:
        return with_query(self.here, **{self.key: number if number > 1 else None})

    @property
    def previous(self) -> str | None:
        return self.url(self.number - 1) if self.number > 1 else None

    @property
    def next(self) -> str | None:
        return self.url(self.number + 1) if self.number < self.last else None


def paginate(total: int, size: int, asked: str | None, here: str, key: str = "page") -> Page:
    """The page asked for, kept between the first and the last one."""
    n = int(asked) if asked and re.fullmatch(r"[0-9]{1,9}", asked) else 1
    last = Page(1, size, total, here, key).last
    return Page(min(max(n, 1), last), size, total, here, key)


class Queue:
    """A review queue: the keys of a list in its order, each with whether it still waits
    for a decision. An entry that has just left keeps its place when the list was asked to
    keep it, so what comes after it is known."""

    def __init__(self, entries: Iterable[tuple[str, bool]], at: str | None = None):
        entries = list(entries)
        self.order = [k for k, _ in entries]
        self.waiting = {k for k, waits in entries if waits}
        self.at = at

    @property
    def left(self) -> int:
        return len(self.waiting)

    @property
    def next(self) -> str | None:
        return self.first(self.rest())

    @property
    def previous(self) -> str | None:
        before = self.order[: self.order.index(self.at)] if self.at in self.order else []
        return self.first(before[::-1])

    def rest(self, then: str | None = None) -> list[str]:
        """What comes after the item at hand. When that is gone altogether, it's `then`,
        the next one when the page was drawn, and what comes after it."""
        if self.at in self.order:
            return self.order[self.order.index(self.at) + 1 :]
        return self.order[self.order.index(then) :] if then in self.order else []

    def first(self, keys: Iterable[str] | None = None) -> str | None:
        """The first of these, or of the whole queue, that still waits."""
        return next((k for k in (self.order if keys is None else keys) if k in self.waiting), None)

    def page_of(self, size: int) -> int:
        """The page of the list the item at hand stands on."""
        return self.order.index(self.at) // size + 1 if self.at in self.order else 1
