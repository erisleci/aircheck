import argparse
import logging
from pathlib import Path

from .config import Settings


def serve(settings: Settings) -> None:
    import uvicorn

    from .app import create_app

    uvicorn.run(create_app(settings), host=settings.http_host, port=settings.http_port)


def match(settings: Settings, args: argparse.Namespace) -> None:
    """Try the matcher by hand. Confident matches are written to the catalog."""
    from . import db
    from .matcher import Matcher, Query
    from .tmdb import TmdbClient

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    key = settings.tmdb_api_key
    tmdb = TmdbClient(key.get_secret_value()) if key else None
    if tmdb is None:
        print("TMDB_API_KEY is not set: only the aliases table will be checked.")
    q = Query(
        title_sq=args.sq,
        title_en=args.en,
        original_title=args.original,
        year=args.year,
        source="cli",
    )
    r = Matcher(conn, tmdb).match(q)
    print(f"{r.status}  method={r.method}  confidence={r.confidence}")
    if r.title_id:
        t = conn.execute("SELECT * FROM titles WHERE id = ?", (r.title_id,)).fetchone()
        print(
            f"  #{t['id']} {t['title_en']} ({t['year']}) sq={t['title_sq']!r} "
            f"tmdb={t['tmdb_id']} animated={bool(t['animated'])}"
        )
    for c in r.candidates:
        print(f"  ? tmdb={c.tmdb_id} {c.title} ({c.year}) score={c.score} animated={c.animated}")


def ingest(settings: Settings, args: argparse.Namespace) -> None:
    """Ingest one file now, in the foreground."""
    from pathlib import Path

    from . import db, services
    from .ingest import Hints, load_hints

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    path = Path(args.path).resolve()
    hints = load_hints(path)
    overrides = {
        "tmdb_id": args.tmdb,
        "dub_label": args.label,
        "title_sq": args.sq,
        "year": args.year,
        "audio_lang": args.lang,
        "source_kind": args.source,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(hints, k, v)
    if args.check_lang:
        hints.check_language = True
    hints = Hints.from_dict(hints.__dict__)
    r = services.ingester(settings, conn).ingest(path, hints)
    if r.copy_id:
        services.queue_after_ingest(settings, conn, r.copy_id)
    print(f"{r.status}: {r.path}")
    print(
        f"  health={r.health} audio_lang={r.audio_lang} title_id={r.title_id} copy_id={r.copy_id}"
    )
    for n in r.notes:
        print(f"  - {n}")


def epg_cmd(settings: Settings, args: argparse.Namespace) -> None:
    """Read the guide now, or list what it has."""
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from . import db, epg, services, streams
    from .channels import BY_KEY

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    db.sync_iptv_sources(conn, settings.iptv_sources)
    if args.action in ("skip", "unskip"):
        if not args.provider or not args.stream:
            raise SystemExit(
                f'usage: aircheck epg {args.action} --provider tuner1 --stream "AL: FAMILY HD"'
            )
        try:
            if args.action == "skip":
                chans = streams.skip_stream(conn, args.provider, args.stream, args.note)
                print(f"{args.provider} {args.stream!r}: skipped for {', '.join(chans)}")
            else:
                n = streams.unskip_stream(conn, args.provider, args.stream)
                print(f"{args.provider} {args.stream!r}: " + (
                    "back on the next refresh (aircheck epg streams)" if n else "wasn't skipped"
                ))  # fmt: skip
        except ValueError as e:
            raise SystemExit(str(e)) from None
        return
    if args.action == "streams":
        n = streams.sync_streams(conn)
        print(f"{n} channel streams")
        for r in conn.execute(
            """SELECT cs.channel, cs.name, cs.priority, s.name AS provider FROM channel_streams cs
               JOIN iptv_sources s ON s.id = cs.source_id ORDER BY cs.channel, cs.priority"""
        ):
            print(f"  {r['channel']:<13} {r['priority']}  {r['name']} ({r['provider']})")
        skips = conn.execute(
            """SELECT k.*, s.name AS provider FROM stream_skips k
               JOIN iptv_sources s ON s.id = k.source_id ORDER BY k.channel"""
        ).fetchall()
        if skips:
            print("skipped (aircheck epg unskip to undo):")
        for r in skips:
            note = f" - {r['note']}" if r["note"] else ""
            print(f"  {r['channel']:<13}    {r['name']} ({r['provider']}){note}")
        return
    if args.action == "kind":
        from . import kinds

        if not args.title or args.kind not in ("film", "series"):
            raise SystemExit('usage: aircheck epg kind --title "Merry Madagascar" --kind film')
        k = kinds.key(args.title, None)
        if not conn.execute("SELECT 1 FROM epg_programmes WHERE show_key = ?", (k,)).fetchone():
            raise SystemExit(f"no guide title matches {args.title!r} (use the original title)")
        kinds.set_by_hand(conn, k, "movie" if args.kind == "film" else "series")
        epg.skip_series(conn)
        print(f"{args.title}: {args.kind}, for every airing")
        return
    if args.action == "aired":
        from . import aired

        tz = ZoneInfo(settings.tz)
        fmt = lambda t: datetime.fromtimestamp(t, tz).strftime("%Y-%m-%d %H:%M") if t else "-"  # noqa: E731
        start = aired.since(conn)
        print(f"history from {fmt(start)}; animated, before {settings.year_cutoff}")
        for a in aired.history(conn, settings.year_cutoff):
            last = (
                f"{fmt(a.last)} {BY_KEY[a.last_channel].name if a.last_channel in BY_KEY else ''}"
            )
            print(
                f"  {a.kind:<4} {a.name} ({a.year or '?'}): last {last.strip()},"
                f" {a.count}x, next {fmt(a.next)}{'  [' + a.state + ']' if a.state else ''}"
            )
        return
    if args.action == "kinds":
        for r in conn.execute("SELECT * FROM programme_kinds ORDER BY kind, key"):
            print(f"  {r['kind']:<6} {r['source']:<5} {r['key']}  - {r['reason']}")
        return
    if args.action == "refresh":
        streams.sync_streams(conn)
        out = epg.refresh(conn, settings, services.ingester(settings, conn).matcher)
        for k, n in out.items():
            print(f"  {k:<13} {'failed' if n < 0 else f'{n} programmes'}")
    tz = ZoneInfo(settings.tz)
    now = int(time.time())
    for p in epg.programmes(conn, now - 3600, now + epg.DAYS * 86400):
        st = epg.status(conn, p, settings)
        rec = f" [{p['rec_status']}]" if p["rec_status"] else ""
        when = datetime.fromtimestamp(p["start"], tz).strftime("%a %d %H:%M")
        print(
            f"{p['id']:>6} {when} {BY_KEY[p['channel']].name:<12} {p['title']}"
            f" ({p['year'] or '?'}) - {st.state} {st.reason}{rec}"
        )


def followed_cmd(settings: Settings, conn, args: argparse.Namespace) -> None:
    """Follow or unfollow a show (its episodes are recorded), or list the followed ones."""
    from . import epg, series, services

    tmdb = services.ingester(settings, conn).matcher.tmdb
    if args.action in ("follow", "unfollow"):
        tv_id = series.parse_tv_ref(args.tmdb) if args.tmdb else None
        if not args.title and tv_id is None:
            raise SystemExit(f'usage: aircheck shows {args.action} --title "Peppa Pig" | --tmdb ID')
        try:
            if args.action == "follow":
                sid = series.follow(conn, tmdb, title=args.title, tv_id=tv_id)
                if args.per_day is not None:
                    with conn:
                        conn.execute(
                            "UPDATE series_follow SET max_per_day = ? WHERE title_id = ?",
                            (args.per_day, sid),
                        )
                n = len(epg.auto_schedule_episodes(conn, settings))
                have, total = series.progress(conn, sid)
                print(f"following; {have} of {total} episodes owned, {n} airings scheduled")
            else:
                rows = series.guide_rows(conn, args.title) if args.title else []
                ids = {r["title_id"] for r in rows if r["title_id"]}
                if tv_id is not None:
                    t = conn.execute(
                        "SELECT id FROM titles WHERE kind = 'show' AND tmdb_id = ?", (tv_id,)
                    ).fetchone()
                    ids |= {t["id"]} if t else set()
                if not ids:
                    raise SystemExit("not a show you follow")
                for i in ids:
                    series.unfollow(conn, i)
                print("unfollowed")
        except series.SeriesError as e:
            raise SystemExit(str(e)) from e
    for r in series.followed(conn):
        have, total = series.progress(conn, r["id"])
        cap = series.cap_text(series.daily_cap(r["max_per_day"], settings))
        print(
            f"  {r['title_sq'] or r['title_en']} / {r['title_en']} ({r['year'] or '?'},"
            f" tmdb tv {r['tmdb_id']}): {have}/{total} episodes, {cap}"
        )


def shows_cmd(settings: Settings, args: argparse.Namespace) -> None:
    """Track the guide's shows now, or list them."""
    from . import db, services, shows, telegram

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    if args.action == "test-telegram":
        ok = telegram.send(settings, "Aircheck: Telegram works.")
        print("sent" if ok else "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID aren't set in .env")
        return
    if args.action == "track":
        sent = shows.track(conn, settings, services.ingester(settings, conn).matcher.tmdb)
        print(f"announced {len(sent)} shows" if sent else "nothing new to announce")
    if args.action in ("follow", "unfollow", "followed"):
        followed_cmd(settings, conn, args)
        return
    where = "" if args.all else " WHERE animated = 1 AND year < ?"
    params = () if args.all else (settings.year_cutoff,)
    follows = {r[0] for r in conn.execute("SELECT title_id FROM series_follow")}
    for r in conn.execute(f"SELECT * FROM shows{where} ORDER BY year, title", params):
        mark = (
            "follow"
            if r["title_id"] in follows
            else "sent"
            if r["notified_at"]
            else ("wanted" if shows.wanted(r, settings.year_cutoff) else "-")
        )
        tmdb = f"tmdb {r['tmdb_id']}" if r["tmdb_id"] else "not on TMDB"
        print(
            f"{r['year'] or '?':>4} {'anim' if r['animated'] else '    '} {mark:<6}"
            f" {r['title']} / {r['tmdb_name'] or r['original_title']} ({tmdb}, {r['channel']})"
        )


def archive(settings: Settings, args: argparse.Namespace) -> None:
    from . import db, jellyfin, services

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    ing = services.ingester(settings, conn)
    ing.refresh = None
    n = ing.rewrite_nfos()
    print(f"rewrote {n} .nfo files from the reference catalog")
    if n:
        jellyfin.refresh_library(settings)


def sites(settings: Settings, args: argparse.Namespace) -> None:
    from . import db, sources
    from .matcher import Matcher
    from .tmdb import client_from_settings

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    if args.action == "discover":
        names = [args.site] if args.site else list(sources.ALL_SITES)
        matcher = Matcher(conn, client_from_settings(settings))
        for name in names:
            stats = sources.module(name).discover(
                conn, matcher, year_cutoff=settings.year_cutoff, limit=args.limit
            )
            line = f"{name}: {stats.posts} posts, {stats.new} new"
            line += f", {stats.series} skipped (series and such)" if stats.series else ""
            line += f", {stats.failed} pages failed" if getattr(stats, "failed", 0) else ""
            print(
                f"{line}, {stats.matched} matched, {stats.review} need review,"
                f" {stats.wanted} wanted"
            )
        return
    if args.site and not sources.can_fetch(args.site):
        print(f"{args.site} is catalog only: its wanted films are on the Missing page")
        return
    names = [args.site] if args.site else list(sources.SITES)
    items = sources.wanted_items(conn, year_cutoff=settings.year_cutoff, sites=names)
    if args.item:
        items = [i for i in items if i["id"] in args.item]
    if args.limit:
        items = items[: args.limit]
    for i in items:
        line = f"#{i['id']:<4} {i['t_year']}  {i['title_sq'] or i['title_en']}"
        line += f" ({i['title_en']})" if i["title_sq"] and i["title_en"] else ""
        print(f"{line}  [{i['dub_label'] or 'unknown'}]  {i['site']}")
        if args.action == "fetch":
            jid = sources.queue(conn, i["id"], now=args.now)
            print(f"       queued as job {jid}" + ("" if args.now else ", runs 01:00-07:00"))
    if not items:
        print("nothing wanted")


def window_cmd(settings: Settings, args: argparse.Namespace) -> None:
    from datetime import datetime

    from . import db
    from . import window as win

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    if args.clear:
        win.clear(conn)
        print("extension removed")
    elif args.until is not None:
        until = win.extend(conn, settings, args.until)
        print(f"downloads stay open until {until:%H:%M on %a %d %b}; the next night is as usual")
    usual = f"{settings.download_window_start:02d}:00-{settings.download_window_end:02d}:00"
    ext = win.extension_night(settings, win.extended_until(conn))
    if ext and ext[1] > datetime.now(ext[1].tzinfo):
        print(f"window: {usual}, extended to {ext[1]:%H:%M} on {ext[1]:%a %d %b}")
    else:
        print(f"window: {usual}")


def _copies(conn, args) -> list[int]:
    if args.copy:
        return args.copy
    where = "source_kind = 'iptv' AND needs_trim = 0" if args.all else "0"
    return [r[0] for r in conn.execute(f"SELECT id FROM copies WHERE {where} ORDER BY id")]


def check_cmd(settings: Settings, args) -> None:
    """Check copies for faults the recording left (docs/DESIGN.md "Checks")."""
    from . import checks, db, services

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    ing = services.ingester(settings, conn) if args.swap else None
    ids = _copies(conn, args)
    if not ids:
        print("name copies with --copy, or --all for every trimmed recording")
    for cid in ids:
        problems = checks.check(conn, cid, to_trash=ing._to_trash if ing else None)
        path = conn.execute("SELECT path FROM copies WHERE id = ?", (cid,)).fetchone()
        name = Path(path[0]).name if path else "?"
        if problems is None:
            print(f"{cid:5d}  not on disk  {name}")
        elif not problems:
            print(f"{cid:5d}  clean  {name}")
        else:
            print(f"{cid:5d}  {name}")
            for p in problems:
                print(f"         {checks.describe(p)}")


def autotrim_cmd(settings: Settings, args) -> None:
    """plan: where auto-trim would cut (nothing is changed); run: plan and queue the
    trim when sure (docs/DESIGN.md "Auto-trim")."""
    from . import autotrim, db

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    ids = args.copy or [
        r[0] for r in conn.execute("SELECT id FROM copies WHERE needs_trim = 1 ORDER BY id")
    ]
    for cid in ids:
        c = conn.execute("SELECT * FROM copies WHERE id = ?", (cid,)).fetchone()
        if c is None:
            print(f"{cid:5d}  no such copy")
            continue
        if args.action == "run":
            p = autotrim.run(conn, cid)
            if p is None:
                print(f"{cid:5d}  left alone (trimmed, queued, or undone before)")
                continue
        else:
            p = autotrim.plan(conn, c)
        rng = (
            f"{autotrim.trim_clock(p.start_s)}-{autotrim.trim_clock(p.end_s)}"
            if p.start_s is not None and p.end_s is not None
            else "-"
        )
        verdict = "sure" if p.sure else "unsure"
        print(f"{cid:5d}  {verdict:6s} {rng:17s} {Path(c['path']).name}")
        print(f"         {'; '.join(p.notes) if p.sure else p.why}")


def watch_cmd(settings: Settings, args: argparse.Namespace) -> None:
    """Manage continuous channel watches, or run a one-shot live movie detection probe."""
    from . import db, streams, watch

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    db.sync_iptv_sources(conn, settings.iptv_sources)

    def get_source(name: str):
        src = conn.execute("SELECT * FROM iptv_sources WHERE name = ?", (name,)).fetchone()
        if src is None:
            raise SystemExit(f"no stream source named {name!r}")
        return src

    if args.action == "list":
        rows = conn.execute(
            """SELECT w.*, s.name AS provider, s.watch_only
               FROM stream_watches w JOIN iptv_sources s ON s.id = w.source_id
               ORDER BY w.id"""
        ).fetchall()
        if not rows:
            print("No channel watches configured.")
            return
        for w in rows:
            flags = [w["status"]]
            if not w["enabled"]:
                flags.append("paused")
            if w["watch_only"]:
                flags.append("reserved")
            cur = (
                conn.execute(
                    "SELECT * FROM watch_airings WHERE id = ?", (w["current_airing_id"],)
                ).fetchone()
                if w["current_airing_id"]
                else None
            )
            now_playing = (
                f" | now: {cur['detected_title']} ({cur['detected_year'] or '?'})"
                f" [{cur['confidence']}]"
                if cur
                else ""
            )
            print(
                f"#{w['id']}  {w['stream_name']} ({w['provider']})  "
                f"[{', '.join(flags)}]  every {w['probe_interval_s']}s{now_playing}"
            )
        return

    if args.action == "search":
        if not args.provider or not args.query:
            raise SystemExit('usage: aircheck watch search --provider tuner1 --query "Cinema"')
        src = get_source(args.provider)
        hits = streams.search_live_streams(src, args.query, limit=30)
        print(f"{len(hits)} matching streams on {args.provider}:")
        for h in hits:
            grp = f" [{h.group}]" if h.group else ""
            print(f"  {h.name}{grp}")
        return

    if args.action == "add":
        if not args.provider or not args.stream:
            raise SystemExit('usage: aircheck watch add --provider tuner1 --stream "Kids Cinema"')
        src = get_source(args.provider)
        if args.url:
            stream_name, stream_url = args.stream, args.url
        else:
            hits = streams.search_live_streams(src, args.stream, limit=20)
            exact = [h for h in hits if h.name.casefold() == args.stream.casefold()]
            pick = exact[0] if exact else (hits[0] if len(hits) == 1 else None)
            if pick is None:
                if not hits:
                    raise SystemExit(f"no stream matching {args.stream!r} on {args.provider}")
                print("Multiple streams matched; pass the exact --stream name:")
                for h in hits:
                    print(f"  {h.name}")
                raise SystemExit(1)
            stream_name, stream_url = pick.name, pick.url
        wid = watch.create_watch(
            conn,
            source_id=src["id"],
            stream_name=stream_name,
            stream_url=stream_url,
            reserve_provider=not args.no_reserve,
            auto_record=not args.no_auto_record,
            probe_interval_s=args.interval,
        )
        print(
            f"Added watch #{wid}: {stream_name} on {args.provider}"
            + (" (source reserved: watch_only=1)" if not args.no_reserve else "")
        )
        return

    if args.action == "remove":
        if not args.id:
            raise SystemExit("usage: aircheck watch remove --id <watch_id> [--unreserve]")
        row = conn.execute(
            "SELECT * FROM stream_watches WHERE id = ?", (args.id,)
        ).fetchone()
        if row is None:
            raise SystemExit(f"no watch #{args.id}")
        with conn:
            conn.execute("DELETE FROM stream_watches WHERE id = ?", (args.id,))
            if args.unreserve:
                conn.execute(
                    "UPDATE iptv_sources SET watch_only = 0 WHERE id = ?", (row["source_id"],)
                )
        print(f"Removed watch #{args.id} ({row['stream_name']}).")
        return

    if args.action == "probe":
        if args.id:
            w = conn.execute("SELECT * FROM stream_watches WHERE id = ?", (args.id,)).fetchone()
            if w is None:
                raise SystemExit(f"no watch #{args.id}")
            src = conn.execute(
                "SELECT * FROM iptv_sources WHERE id = ?", (w["source_id"],)
            ).fetchone()
            stream_name, stream_url = w["stream_name"], w["stream_url"]
        else:
            if not args.provider or not args.stream:
                raise SystemExit(
                    'usage: aircheck watch probe --provider tuner1 --stream "Kids Cinema"'
                )
            src = get_source(args.provider)
            hits = streams.search_live_streams(src, args.stream, limit=20)
            exact = [h for h in hits if h.name.casefold() == args.stream.casefold()]
            pick = exact[0] if exact else (hits[0] if len(hits) == 1 else None)
            if pick is None:
                raise SystemExit(f"could not uniquely resolve {args.stream!r} on {args.provider}")
            stream_name, stream_url = pick.name, pick.url
        print(f"Capturing {args.seconds}s of {stream_name} ({src['name']}) and running Gemini…")
        res = watch.probe_stream_once(
            conn, settings, source=src, stream_url=stream_url, seconds=args.seconds
        )
        print(f"  kind:       {res.kind}")
        print(f"  detected:   {res.title!r} ({res.year})")
        print(f"  confidence: {res.confidence}  credits={res.is_credits}")
        if res.tmdb_id:
            print(
                f"  tmdb:       #{res.tmdb_id} {res.resolved_title!r} ({res.resolved_year})"
                f"  wanted={res.wanted}"
                + (f" ({res.wanted_reason})" if res.wanted_reason else "")
            )
        print(f"  reasoning:  {res.reasoning}")
        if res.sheet_path:
            print(f"  sheet:      {res.sheet_path}")
        return


def voice_cmd(settings: Settings, args: argparse.Namespace) -> None:
    """Voice-actor recognition: status, models, analyze, or enroll."""
    from . import db, services, voice

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    if args.action == "status":
        missing = voice.missing_models(settings.models_dir)
        s = voice.summary(conn)
        state = "ready" if not missing else f"missing ({', '.join(missing)})"
        print(f"models:   {state} [{voice.voice_models_dir(settings.models_dir)}]")
        print(
            f"films:    {s['analyzed_copies']}/{s['eligible_copies']} analyzed"
            f" ({s['unanalyzed_copies']} remaining)"
        )
        print(f"actors:   {s['enrolled_actors']} enrolled")
        print(
            f"pending:  {s['dub_pending']} dub checks, {s['actor_pending']} actor suggestions"
        )
        print(
            f"decided:  {s['auto_applied']} auto, {s['accepted']} accepted,"
            f" {s['rejected']} rejected"
        )
        return

    if args.action == "models":
        paths = voice.ensure_models(settings.models_dir, download=True)
        for name, path in sorted(paths.items()):
            size_mb = path.stat().st_size / 1e6 if path.exists() else 0.0
            print(f"  {name:<16} {size_mb:6.1f} MB  {path}")
        return

    if args.action == "analyze":
        if args.copy:
            for cid in args.copy:
                n = voice.analyze_copy(
                    conn,
                    cid,
                    settings.models_dir,
                    force=args.force,
                    threads=args.threads,
                )
                voice.check_languages(conn, services.detector(settings).probs, copy_id=cid)
                print(f"copy #{cid}: {n} speaker clusters")
        elif args.all:
            res = voice.backfill(
                conn,
                settings.models_dir,
                limit=args.limit,
                threads=args.threads,
                detect=services.detector(settings).probs,
                progress=lambda *p: print(f"  progress: {p}", flush=True),
            )
            print(
                f"backfill: {res['analyzed']} analyzed, {res['failed']} failed,"
                f" {res.get('remaining', 0)} remaining"
            )
        else:
            raise SystemExit("usage: aircheck voice analyze --copy ID | --all [--limit N]")
        return

    if args.action == "enroll":
        st = voice.enroll_and_score(
            conn,
            min_films=args.min_films,
            auto_prob=args.auto_prob,
            suggest_prob=args.suggest_prob,
        )
        print(
            f"known_films={st.known_films} enrolled_actors={st.enrolled_actors}"
            f" scored_copies={st.scored_copies} auto={st.auto_applied}"
            f" suggested={st.suggested} dub_checks={st.dub_checks}"
        )
        return


def _fmt_bytes(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    return f"{n} B"


def publish_cmd(settings: Settings, args: argparse.Namespace) -> None:
    """Transcode/remux movie copies, upload to R2, and export static catalog.json."""
    import sqlite3

    from . import db, publish

    if args.dry_run and not args.export_only and settings.db_path.is_file():
        conn = sqlite3.connect(f"file:{settings.db_path}?mode=ro", uri=True, timeout=30)
        conn.row_factory = sqlite3.Row
    else:
        conn = db.connect(settings.db_path)
        db.migrate(conn)

    try:
        out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
        if args.export_only:
            if out_dir is None:
                raise SystemExit("--export-only requires --out-dir PATH")
            cat = publish.export_catalog(
                conn,
                settings,
                out_dir=out_dir,
                include_unpublished=args.include_unpublished,
            )
            dub_count = sum(len(m["dubs"]) for m in cat["movies"])
            print(
                f"Exported {len(cat['movies'])} movies ({dub_count} dubs) to "
                f"{out_dir / 'catalog.json'}"
            )
            return

        strategy: publish.Strategy = args.strategy
        rows = publish.select_copies(
            conn,
            strategy=strategy,
            title_id=args.title_id,
            limit=args.limit,
        )
        if not rows:
            print("Nothing to publish.")
            if out_dir is not None and not args.dry_run:
                cat = publish.export_catalog(
                    conn,
                    settings,
                    out_dir=out_dir,
                    include_unpublished=args.include_unpublished,
                )
                print(f"Exported {len(cat['movies'])} movies to {out_dir / 'catalog.json'}")
            return

        r2: publish.R2Client | None = None
        if not args.dry_run:
            try:
                r2 = publish.R2Client.from_settings(settings)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None

        counts: dict[str, int] = {"remux": 0, "audio_transcode": 0, "reencode": 0, "skip": 0}
        failed = 0
        total_src = 0
        total_est = 0
        total_out = 0

        max_gb = args.max_gb if args.max_gb is not None else publish.get_max_gb(conn)

        try:
            for row in rows:
                if not args.dry_run and publish.over_storage_cap(conn, max_gb):
                    used_gb = publish.total_published_bytes(conn) / 1e9
                    print(f"Storage cap reached ({used_gb:.2f} GB >= {max_gb:g} GB); stopping.")
                    break
                res = publish.publish_copy(
                    conn,
                    settings,
                    row,
                    r2=r2,
                    strategy=strategy,
                    dry_run=args.dry_run,
                )
                p = res.plan
                counts[p.action] = counts.get(p.action, 0) + 1
                src_bytes = p.media.size_bytes if p.media else 0
                if p.action != "skip":
                    total_src += src_bytes
                    total_est += p.estimated_size_bytes
                if res.output_size:
                    total_out += res.output_size
                if res.status == "failed":
                    failed += 1

                yr = f" ({res.year})" if res.year else ""
                if p.media:
                    info = (
                        f"{p.media.video_codec or '?'}/{p.media.pix_fmt or '?'} "
                        f"{p.media.width or '?'}x{p.media.height or '?'} "
                        f"{p.media.total_bitrate // 1000}k {_fmt_bytes(src_bytes)}"
                    )
                else:
                    info = "no-probe"
                extra = (
                    f" -> {_fmt_bytes(p.estimated_size_bytes)}"
                    if args.dry_run and p.action != "skip"
                    else ""
                )
                if res.r2_key:
                    extra = f" -> {res.r2_key} ({_fmt_bytes(res.output_size or 0)}, {res.status})"
                elif res.error:
                    extra = f" -> FAILED: {res.error}"
                print(
                    f"#{p.copy_id:<5d} [{p.action:<15s}] {res.title_label}{yr} [{res.studio}] "
                    f"| {info} | {p.reason}{extra}"
                )
                for w in p.warnings:
                    print(f"       WARNING: {w}")
        finally:
            if r2 is not None:
                r2.close()

        summary = (
            f"Summary (strategy {strategy.upper()}): "
            f"remux={counts['remux']} audio_transcode={counts['audio_transcode']} "
            f"reencode={counts['reencode']} skip={counts['skip']}"
        )
        if failed:
            summary += f" failed={failed}"
        if args.dry_run:
            saved_pct = (1.0 - total_est / total_src) * 100 if total_src else 0.0
            summary += (
                f" | source={_fmt_bytes(total_src)} -> est={_fmt_bytes(total_est)} "
                f"({saved_pct:+.1f}% savings)"
            )
        elif total_out:
            summary += f" | source={_fmt_bytes(total_src)} -> output={_fmt_bytes(total_out)}"
        print(summary)

        if out_dir is not None and not args.dry_run:
            cat = publish.export_catalog(
                conn,
                settings,
                out_dir=out_dir,
                include_unpublished=args.include_unpublished,
            )
            dub_count = sum(len(m["dubs"]) for m in cat["movies"])
            print(
                f"Exported {len(cat['movies'])} movies ({dub_count} dubs) to "
                f"{out_dir / 'catalog.json'}"
            )
    finally:
        conn.close()


def main() -> None:
    from .sources import ALL_SITES

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # httpx logs every request URL at INFO, and a TMDB v3 key travels in the URL.
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="aircheck")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("serve", help="run the app (default)")
    m = sub.add_parser("match", help="match a title against the catalog and TMDB")
    m.add_argument("--sq", help="Albanian title")
    m.add_argument("--en", help="English title")
    m.add_argument("--original", help="original title")
    m.add_argument("--year", type=int)
    i = sub.add_parser("ingest", help="ingest one file now (normally the inbox does this)")
    i.add_argument("path")
    i.add_argument("--tmdb", type=int, help="TMDB id, skips matching")
    i.add_argument("--label", help="dub label, e.g. the dub studio")
    i.add_argument("--sq", help="Albanian title")
    i.add_argument("--year", type=int)
    i.add_argument("--lang", help="audio language, default sq")
    i.add_argument("--source", choices=["site", "youtube", "iptv", "manual"])
    i.add_argument(
        "--check-lang", action="store_true", help="run the Whisper spoken-language check"
    )
    st = sub.add_parser("sites", help="source sites: discover, list wanted, queue downloads")
    st.add_argument("action", choices=["discover", "wanted", "fetch"])
    st.add_argument("--site", choices=ALL_SITES, help="default: every site")
    st.add_argument("--limit", type=int)
    st.add_argument("--item", type=int, action="append", help="site item id (from 'wanted')")
    st.add_argument("--now", action="store_true", help="download now, not in the night window")
    wn = sub.add_parser("window", help="show the download window, or extend it for one night")
    wn.add_argument(
        "--until", type=int, metavar="HOUR", help="keep tonight's window open until HOUR:00"
    )
    wn.add_argument("--clear", action="store_true", help="drop an extension")
    ep = sub.add_parser("epg", help="TV guide: read it now, list its films, or the streams")
    ep.add_argument(
        "action",
        choices=["refresh", "list", "streams", "skip", "unskip", "kind", "kinds", "aired"],
        nargs="?",
        default="list",
    )
    ep.add_argument("--title", help="kind: the guide title (original title works best)")
    ep.add_argument("--kind", choices=["film", "series"], help="kind: what the title is")
    ep.add_argument("--provider", help="skip/unskip: the source's name, e.g. tuner1")
    ep.add_argument("--stream", help='skip/unskip: the stream\'s name, e.g. "AL: FAMILY HD"')
    ep.add_argument("--note", help="skip: why (what the stream really carries)")
    sh = sub.add_parser("shows", help="shows in the TV guide: track now, list, test Telegram")
    sh.add_argument(
        "action",
        choices=["track", "list", "test-telegram", "follow", "unfollow", "followed"],
        nargs="?",
        default="list",
    )
    sh.add_argument("--all", action="store_true", help="list every show, not only wanted ones")
    sh.add_argument("--title", help="follow/unfollow: the show's name in the guide")
    sh.add_argument("--tmdb", help="follow/unfollow: its TMDB TV id or themoviedb.org/tv link")
    sh.add_argument(
        "--per-day", type=int, help="follow: unnumbered airings a day (default all; 0: none)"
    )
    ar = sub.add_parser("archive", help="reference catalog: rewrite .nfo files")
    ar.add_argument("action", choices=["nfo"], default="nfo", nargs="?")
    ck = sub.add_parser("check", help="check recorded copies for replays and holes in the sound")
    ck.add_argument("--copy", type=int, action="append", help="copy id (repeatable)")
    ck.add_argument("--all", action="store_true", help="every trimmed recording")
    ck.add_argument("--swap", action="store_true", help="swap in a kept repeat that is better")
    at = sub.add_parser("autotrim", help="trim recordings by their channel's idents")
    at.add_argument("action", choices=["plan", "run"], nargs="?", default="plan")
    at.add_argument("--copy", type=int, action="append", help="copy id (default: the queue)")
    wt = sub.add_parser("watch", help="continuous channel watch and visual movie detection")
    wt.add_argument(
        "action", choices=["list", "search", "add", "remove", "probe"], nargs="?", default="list"
    )
    wt.add_argument("--id", type=int, help="watch id (for remove/probe)")
    wt.add_argument("--provider", help="stream source name (e.g. tuner1)")
    wt.add_argument("--query", help="search term for live streams")
    wt.add_argument("--stream", help="live stream name (or unique search term)")
    wt.add_argument("--url", help="explicit stream URL (skips playlist search)")
    wt.add_argument("--interval", type=int, default=300, help="probe interval in seconds")
    wt.add_argument("--seconds", type=int, default=20, help="clip length for one-shot probe")
    wt.add_argument(
        "--no-reserve", action="store_true", help="do not mark the source watch-only"
    )
    wt.add_argument(
        "--no-auto-record", action="store_true", help="detect movies without auto-recording"
    )
    wt.add_argument(
        "--unreserve", action="store_true", help="clear watch_only on source when removing"
    )
    vc = sub.add_parser("voice", help="voice-actor recognition: status, models, analyze, enroll")
    vc.add_argument(
        "action",
        choices=["status", "models", "analyze", "enroll"],
        nargs="?",
        default="status",
    )
    vc.add_argument("--copy", type=int, action="append", help="analyze: copy id (repeatable)")
    vc.add_argument("--all", action="store_true", help="analyze: every unanalyzed movie copy")
    vc.add_argument("--limit", type=int, help="analyze --all: max copies to analyze")
    vc.add_argument("--force", action="store_true", help="analyze: re-analyze even if done")
    vc.add_argument("--threads", type=int, default=2, help="analyze: ONNX/CPU threads")
    vc.add_argument("--min-films", type=int, default=3, help="enroll: minimum films per actor")
    vc.add_argument("--auto-prob", type=float, default=0.95, help="enroll: auto-apply threshold")
    vc.add_argument("--suggest-prob", type=float, default=0.55, help="enroll: suggest threshold")
    pb = sub.add_parser(
        "publish", help="transcode/remux movie copies, upload to R2, and export catalog.json"
    )
    pb.add_argument(
        "--strategy",
        choices=["c", "e"],
        default="c",
        help="encoding budget strategy: c (default) or e (tighter bitrate cap)",
    )
    pb.add_argument("--limit", type=int, help="process at most N unpublished movies")
    pb.add_argument(
        "--dry-run",
        action="store_true",
        help="probe and print plan + estimated final size without encoding or uploading",
    )
    pb.add_argument(
        "--export-only",
        action="store_true",
        help="only write catalog.json and posters to --out-dir",
    )
    pb.add_argument("--out-dir", help="directory to write catalog.json and posters/")
    pb.add_argument("--title-id", type=int, help="publish a single specific title id")
    pb.add_argument(
        "--include-unpublished",
        action="store_true",
        help="export catalog including unpublished copies (for local preview)",
    )
    pb.add_argument(
        "--max-gb",
        type=float,
        help="stop publishing once total R2 storage reaches this decimal GB cap",
    )
    args = parser.parse_args()

    settings = Settings()
    if args.cmd == "match":
        match(settings, args)
    elif args.cmd == "ingest":
        ingest(settings, args)
    elif args.cmd == "sites":
        sites(settings, args)
    elif args.cmd == "window":
        window_cmd(settings, args)
    elif args.cmd == "epg":
        epg_cmd(settings, args)
    elif args.cmd == "shows":
        shows_cmd(settings, args)
    elif args.cmd == "archive":
        archive(settings, args)
    elif args.cmd == "check":
        check_cmd(settings, args)
    elif args.cmd == "autotrim":
        autotrim_cmd(settings, args)
    elif args.cmd == "watch":
        watch_cmd(settings, args)
    elif args.cmd == "voice":
        voice_cmd(settings, args)
    elif args.cmd == "publish":
        publish_cmd(settings, args)
    else:
        serve(settings)


if __name__ == "__main__":
    main()
