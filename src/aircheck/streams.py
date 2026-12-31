"""Stream sources: parse standard M3U playlists into channel streams, and test connectivity.

Works with any standard M3U / MPEG-TS playlist (e.g., HDHomeRun, Tvheadend, local DVB
tuners, or user-supplied M3U streams). Playlists are read line by line and capped at
M3U_MAX_BYTES to avoid unbounded memory usage.

A source may have backup addresses (backup_urls): other domains of the same server.
The playlist and its streams are opened on the main address first and, when that can't
be reached or refuses, on the same path at each backup in turn (alternates()).
"""

from __future__ import annotations

import logging
import re
import sqlite3
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

from .channels import BY_KEY, channel_for_stream

log = logging.getLogger(__name__)

UA = {"User-Agent": "Aircheck/0.1"}
M3U_MAX_BYTES = 100 * 10**6
PROBE_S = 8

Stream = tuple[str, str, str, int]  # channel key, stream name, url, priority


def masked(url: str, *, reveal: bool = False) -> str:
    """A source URL safe to display in the UI. A playlist link can carry a login anywhere,
    so only its host is shown unless reveal=True. A local path is shown as it is."""
    if reveal or not url.startswith(("http://", "https://")):
        return url
    return scrub(url)


_URL = re.compile(r"\b([a-z][a-z0-9+.-]*)://([^\s/?#'\"<>]*)([^\s'\"<>]*)", re.I)
_LOGIN = re.compile(r"\b(username|password|user|pass|token)=[^&\s'\"<>]+", re.I)
_CUT = re.compile(r"^(?!\S*://)\S*/\S*/")


def scrub(text: str | None) -> str:
    """An error text fit to show on a page. A stream's address may carry a login in its
    path or query, so an address in the text is cut to its host; so is the rest of one
    whose beginning was cut off when the error was stored."""

    def host(m: re.Match) -> str:
        return f"{m[1]}://{m[2].rpartition('@')[2]}" + ("/…" if len(m[3]) > 1 else "")

    return _LOGIN.sub(r"\1=…", _URL.sub(host, _CUT.sub("…/", text or "")))


def parse_backups(text: str | None) -> list[str]:
    """Backup addresses as typed (one per line, or comma-separated) -> ['http://host:port'].
    Only the scheme, host and port are kept; a bare host gets http://."""
    out: list[str] = []
    for part in re.split(r"[\s,]+", text or ""):
        part = part.strip().rstrip("/")
        if not part:
            continue
        if not re.match(r"^https?://", part, re.IGNORECASE):
            if "://" in part:
                raise ValueError(f"{part} isn't an http:// or https:// address")
            part = "http://" + part
        u = urlsplit(part)
        if not u.hostname or " " in u.netloc:
            raise ValueError(f"{part} isn't an address")
        base = f"{u.scheme.lower()}://{u.netloc.lower()}"
        if base not in out:
            out.append(base)
    return out


def backups_of(src: Mapping | sqlite3.Row | None) -> list[str]:
    """A source row's backup addresses (none when the row has no such column)."""
    if src is None or "backup_urls" not in src.keys():
        return []
    try:
        return parse_backups(src["backup_urls"])
    except ValueError:
        return []


def alternates(url: str, backups: list[str] | str | None) -> list[str]:
    """The URL, then the same path and query on each backup address. A local path has
    no alternates."""
    if isinstance(backups, str) or backups is None:
        backups = parse_backups(backups)
    if not url.startswith(("http://", "https://")):
        return [url]
    u = urlsplit(url)
    out = [url]
    for b in backups:
        bu = urlsplit(b)
        alt = urlunsplit((bu.scheme, bu.netloc, u.path, u.query, u.fragment))
        if alt not in out:
            out.append(alt)
    return out


def stream_urls(url: str, main_url: str | None, backups: list[str] | str | None) -> list[str]:
    """A stream's URL, then the same stream on the source's other addresses: its main
    address (when the playlist was read from a backup) and every backup. A stream on
    some other host (a playlist may point anywhere) has no alternates."""
    if isinstance(backups, str) or backups is None:
        backups = parse_backups(backups)
    hosts = list(backups)
    if main_url and main_url.startswith(("http://", "https://")):
        m = urlsplit(main_url)
        hosts.insert(0, f"{m.scheme.lower()}://{m.netloc.lower()}")
    if not url.startswith(("http://", "https://")):
        return [url]
    u = urlsplit(url)
    if f"{u.scheme.lower()}://{u.netloc.lower()}" not in hosts:
        return [url]
    return alternates(url, hosts)


_ATTR = re.compile(r'([\w-]+)="([^"]*)"')


def _parse_m3u_lines(lines) -> list[Stream]:
    found: list[Stream] = []
    info: tuple[str, str | None] | None = None
    read = 0
    for raw in lines:
        read += len(raw) + 1
        if read > M3U_MAX_BYTES:
            raise ValueError(f"the playlist is over {M3U_MAX_BYTES // 10**6} MB")
        line = raw.strip()
        if line.startswith("#EXTINF"):
            attrs = dict(_ATTR.findall(line))
            name = line.rsplit(",", 1)[-1].strip() if "," in line else attrs.get("tvg-name", "")
            info = (name or attrs.get("tvg-name", ""), attrs.get("group-title"))
        elif line and not line.startswith("#") and info:
            hit = channel_for_stream(*info)
            if hit:
                found.append((hit[0].key, info[0], line, hit[1]))
            info = None
    return found


def m3u_streams(url: str, client: httpx.Client) -> list[Stream]:
    """Read an M3U playlist from an HTTP(S) URL or a local file path."""
    if not url.startswith(("http://", "https://")):
        with Path(url).open("r", encoding="utf-8", errors="replace") as f:
            return _parse_m3u_lines(f)
    with client.stream("GET", url, headers=UA, timeout=120) as r:
        r.raise_for_status()
        return _parse_m3u_lines(r.iter_lines())


def _m3u_any(urls: list[str], client: httpx.Client) -> list[Stream]:
    """Read the playlist from the first of its addresses that can be read."""
    err: Exception | None = None
    for url in urls:
        try:
            return m3u_streams(url, client)
        except httpx.HTTPError as e:
            log.info("playlist %s: %s", url.split("?")[0], e)
            err = err or e
    assert err is not None
    raise err


def find_streams(src: sqlite3.Row, client: httpx.Client) -> list[Stream]:
    found = _m3u_any(alternates(src["m3u_url"], backups_of(src)), client)
    # One row per URL; a playlist may list a stream in more than one group.
    seen: dict[str, Stream] = {}
    for s in found:
        if s[2] not in seen or s[3] < seen[s[2]][3]:
            seen[s[2]] = s
    return sorted(seen.values(), key=lambda s: (s[0], s[3], s[1]))


def save_streams(conn: sqlite3.Connection, source_id: int, streams: list[Stream]) -> None:
    """Replace a source's channel streams, leaving out the ones in stream_skips."""
    skipped = {
        (r["channel"], r["name"])
        for r in conn.execute("SELECT * FROM stream_skips WHERE source_id = ?", (source_id,))
    }
    with conn:
        conn.execute("DELETE FROM channel_streams WHERE source_id = ?", (source_id,))
        conn.executemany(
            """INSERT OR IGNORE INTO channel_streams
                   (channel, source_id, name, stream_url, priority) VALUES (?, ?, ?, ?, ?)""",
            [(k, source_id, n, u, p) for k, n, u, p in streams if (k, n) not in skipped],
        )


def skip_stream(
    conn: sqlite3.Connection, source_name: str, name: str, note: str | None = None
) -> list[str]:
    """Stop recording from a source's stream, now and after every refresh: for a stream
    that carries a different channel than its label says. Returns the affected channels."""
    src = conn.execute("SELECT id FROM iptv_sources WHERE name = ?", (source_name,)).fetchone()
    if src is None:
        raise ValueError(f"no source named {source_name!r}")
    channels = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT channel FROM channel_streams WHERE source_id = ? AND name = ?",
            (src["id"], name),
        )
    ]
    if not channels:
        hit = channel_for_stream(name)
        if hit is None:
            raise ValueError(f"{source_name} has no stream {name!r} for any configured channel")
        channels = [hit[0].key]
    with conn:
        for ch in channels:
            conn.execute(
                """INSERT OR REPLACE INTO stream_skips (source_id, channel, name, note)
                   VALUES (?, ?, ?, ?)""",
                (src["id"], ch, name, note),
            )
        conn.execute(
            "DELETE FROM channel_streams WHERE source_id = ? AND name = ?", (src["id"], name)
        )
    return channels


def unskip_stream(conn: sqlite3.Connection, source_name: str, name: str) -> int:
    """Undo skip_stream; the stream comes back on the next refresh. Returns rows removed."""
    with conn:
        return conn.execute(
            """DELETE FROM stream_skips WHERE name = ?
               AND source_id = (SELECT id FROM iptv_sources WHERE name = ?)""",
            (name, source_name),
        ).rowcount


def sync_streams(conn: sqlite3.Connection, client: httpx.Client | None = None) -> int:
    """Refresh channel_streams from every enabled non-watch-only source. One that can't
    be read keeps its old rows. Returns the number of streams found."""
    own = client is None
    client = client or httpx.Client(follow_redirects=True)
    total = 0
    try:
        for src in conn.execute(
            "SELECT * FROM iptv_sources WHERE enabled = 1 AND watch_only = 0"
        ).fetchall():
            try:
                streams = find_streams(src, client)
            except Exception as e:  # noqa: BLE001
                log.warning("stream source %s: channel list failed: %s", src["name"], e)
                continue
            save_streams(conn, src["id"], streams)
            total += len(streams)
            log.info("stream source %s: %d channel streams", src["name"], len(streams))
    finally:
        if own:
            client.close()
    return total


@dataclass(frozen=True)
class LiveStream:
    name: str
    group: str | None
    url: str
    stream_id: str | None = None


def search_live_streams(
    src: Mapping | sqlite3.Row,
    query: str,
    client: httpx.Client | None = None,
    *,
    limit: int = 50,
) -> list[LiveStream]:
    """Find entries in an M3U source whose name (or group-title) contains every word of `query`."""
    terms = [t.casefold() for t in re.split(r"\s+", query.strip()) if t]
    own = client is None
    client = client or httpx.Client(follow_redirects=True)
    out: list[LiveStream] = []

    def scan(lines) -> None:
        info: tuple[str, str | None] | None = None
        read = 0
        for raw in lines:
            read += len(raw) + 1
            if read > M3U_MAX_BYTES:
                break
            line = raw.strip()
            if line.startswith("#EXTINF"):
                attrs = dict(_ATTR.findall(line))
                name = line.rsplit(",", 1)[-1].strip() if "," in line else attrs.get("tvg-name", "")
                info = (name or attrs.get("tvg-name", ""), attrs.get("group-title"))
            elif line and not line.startswith("#") and info:
                hay = f"{info[0]} {info[1] or ''}".casefold()
                if all(t in hay for t in terms):
                    out.append(LiveStream(name=info[0], group=info[1], url=line))
                    if len(out) >= limit:
                        break
                info = None

    try:
        err: Exception | None = None
        for url in alternates(src["m3u_url"], backups_of(src)):
            if not url.startswith(("http://", "https://")):
                with Path(url).open("r", encoding="utf-8", errors="replace") as f:
                    scan(f)
                err = None
                break
            try:
                with client.stream("GET", url, headers=UA, timeout=120) as r:
                    r.raise_for_status()
                    scan(r.iter_lines())
                err = None
                break
            except httpx.HTTPError as e:
                err = err or e
        if err is not None:
            raise err
    finally:
        if own:
            client.close()
    return out


def resolve_any(urls: list[str], client: httpx.Client | None = None) -> str:
    """resolve() the first of these URLs that opens; the first one's error otherwise."""
    err: Exception | None = None
    for url in urls:
        try:
            return resolve(url, client)
        except Exception as e:  # noqa: BLE001
            log.info("stream %s won't open: %s", urlsplit(url).netloc, e)
            err = err or e
    assert err is not None
    raise err


def resolve(url: str, client: httpx.Client | None = None) -> str:
    """Follow HTTP redirects to a final stream URL (closing immediately so no tuner
    connection is held). Non-HTTP paths/URLs are returned unchanged."""
    if not url.startswith(("http://", "https://")):
        return url
    own = client is None
    client = client or httpx.Client(follow_redirects=True)
    try:
        with client.stream("GET", url, headers=UA, timeout=30) as r:
            r.raise_for_status()
            return str(r.url)
    finally:
        if own:
            client.close()


# ---- testing a source --------------------------------------------------------------


@dataclass
class TestResult:
    ok: bool
    lines: list[str] = field(default_factory=list)
    expires_at: int | None = None
    max_connections: int | None = None
    streams: list[Stream] = field(default_factory=list)

    @property
    def note(self) -> str:
        return " · ".join(self.lines)


def probe(url: str, seconds: int = PROBE_S) -> str | None:
    """Read a few seconds of a stream. None when it plays, else what went wrong."""
    try:
        final = resolve(url)
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-rw_timeout", "15000000", "-user_agent", UA["User-Agent"],
             "-read_intervals", f"%+{seconds}",
             "-show_entries", "stream=codec_type,codec_name,height",
             "-of", "csv=p=0", final],
            capture_output=True, text=True, timeout=45,
        )  # fmt: skip
    except Exception as e:  # noqa: BLE001
        return str(e)[:200]
    if p.returncode != 0 or "video" not in p.stdout:
        return (p.stderr.strip().splitlines() or ["no video in the stream"])[-1][:200]
    return None


def test(src: sqlite3.Row, client: httpx.Client | None = None, play: bool = True) -> TestResult:
    """Read the playlist and (when `play`) probe a few seconds of one stream."""
    own = client is None
    client = client or httpx.Client(follow_redirects=True)
    out = TestResult(ok=False)
    try:
        out.streams = find_streams(src, client)
        chans = {s[0] for s in out.streams}
        missing = [c.name for k, c in BY_KEY.items() if k not in chans]
        out.lines.append(
            f"{len(out.streams)} streams for {len(chans)} of {len(BY_KEY)} channels"
            + (f" (none for {', '.join(missing)})" if missing else "")
        )
        if not out.streams:
            return out
        if play:
            first = min(out.streams, key=lambda s: (s[3], s[0]))
            err = probe(first[2])
            if err:
                out.lines.append(f"{first[1]} didn't play: {err}")
                return out
            out.lines.append(f"{first[1]} plays")
        out.ok = True
        return out
    except httpx.ConnectError:
        out.lines.append("can't reach the server: check the address and port")
        return out
    except httpx.TimeoutException:
        out.lines.append("the server didn't answer in time")
        return out
    except httpx.HTTPStatusError as e:
        out.lines.append(f"the server answered HTTP {e.response.status_code}")
        return out
    except Exception as e:  # noqa: BLE001
        out.lines.append(f"{type(e).__name__}: {str(e)[:200]}")
        return out
    finally:
        if own:
            client.close()
