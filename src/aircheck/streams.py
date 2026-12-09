"""Stream sources: parse standard M3U playlists into channel streams, and test connectivity.

Works with any standard M3U / MPEG-TS playlist (e.g., HDHomeRun, Tvheadend, local DVB
tuners, or user-supplied M3U streams). Playlists are read line by line and capped at
M3U_MAX_BYTES to avoid unbounded memory usage.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .channels import BY_KEY, channel_for_stream

log = logging.getLogger(__name__)

UA = {"User-Agent": "Aircheck/0.1"}
M3U_MAX_BYTES = 100 * 10**6
PROBE_S = 8

Stream = tuple[str, str, str, int]  # channel key, stream name, url, priority


def masked(url: str, *, reveal: bool = False) -> str:
    """A source URL safe to display in the UI: query parameters are redacted unless reveal=True."""
    if reveal or not url.startswith(("http://", "https://")):
        return url
    u = urlparse(url)
    host = u.hostname or u.netloc
    port = f":{u.port}" if u.port else ""
    return f"{u.scheme}://{host}{port}{u.path}" + ("?…" if u.query else "")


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


def find_streams(src: sqlite3.Row, client: httpx.Client) -> list[Stream]:
    found = m3u_streams(src["m3u_url"], client)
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
    """Refresh channel_streams from every enabled source. One that can't be read keeps
    its old rows. Returns the number of streams found."""
    own = client is None
    client = client or httpx.Client(follow_redirects=True)
    total = 0
    try:
        for src in conn.execute("SELECT * FROM iptv_sources WHERE enabled = 1").fetchall():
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
