"""Phase 0: pick the benchmark films and write /srv/scratch/voice-proto/phase0/manifest.json.

Read-only on the catalog. A film qualifies when its copy is health 'ok', has Albanian audio, exists on
disk, and the archive names its dub's cast for the copy's own studio (`extras_for` says the studio was not
inferred). The three prototype films are always in (Megamind's label is 'unknown', so its cast is
inferred; the manifest says so). Copies of one film made by different studios go in together as
`is_multi_dub_pair` negative controls: same film, same script, different voices.

Needs the app's packages (rapidfuzz), so run it with the project:

    uv run --project ../.. python bench_select.py [--jess 32] [--other 24] [--out DIR]
"""

import argparse
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from aircheck import reference as R

DB = os.environ.get("AIRCHECK_DB", "/srv/appdata/aircheck/catalog.db")
OUT = Path(os.environ.get("VOICE_PROTO_DIR", "/srv/scratch/voice-proto")) / "phase0"
PROTOTYPE = {254: "megamind", 202: "smurfs", 25: "yogi"}
MIN_DURATION, MAX_DURATION = 2700.0, 8400.0
MIN_CAST = 5
PAIR_TITLES = {  # title_id: copy ids (two studios, two casts)
    230: (15, 214),  # Pinocchio: Albatrade / Top Albania Radio
    285: (24, 215),  # The Sword in the Stone: Albania Production / Jess
    284: (43, 216),  # The Little Mermaid: Albatrade / Jess
    7: (144, 219),  # Barbie as the Princess and the Pauper: Jess / Albatrade
}
ACTOR_CAP = 15  # an actor in more films than this adds nothing to the greedy score


def connect():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def key_of(name):
    return re.sub(r"[​-‍﻿]", "", name).strip().casefold()


def canonical_people(conn):
    """name (casefold) -> lowest ref_people id: both archives list the same actor as two rows."""
    out = {}
    for r in conn.execute("SELECT id, name FROM ref_people ORDER BY id"):
        out.setdefault(key_of(r["name"]), r["id"])
    return out


def candidates(conn):
    people = canonical_people(conn)
    rows = conn.execute(
        """SELECT c.*, t.title_en, t.year, t.tmdb_id FROM copies c JOIN titles t ON t.id = c.title_id
           WHERE t.kind = 'movie' AND c.health = 'ok' AND c.audio_lang = 'sq'
           ORDER BY c.id"""
    ).fetchall()
    out = []
    for r in rows:
        if not Path(r["path"]).exists() or not r["duration_s"]:
            continue
        ex = R.extras_for(conn, r["title_id"], r["dub_label"])
        if not ex or not ex.actors:
            continue
        studio = R.dub_key(r["dub_label"])
        out.append(
            {
                "copy_id": r["id"],
                "title_id": r["title_id"],
                "tmdb_id": r["tmdb_id"],
                "title_en": r["title_en"],
                "year": r["year"],
                "studio": studio or "jess",
                "dub_label": r["dub_label"],
                "path": r["path"],
                "duration_s": round(float(r["duration_s"]), 1),
                "cast_inferred": bool(ex.studio_inferred),
                "cast": [
                    {"person_id": people.get(key_of(n)), "name": n, "role": role}
                    for n, role, _photo in ex.actors
                ],
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jess", type=int, default=32, help="target Jess films (incl. forced ones)")
    ap.add_argument("--other", type=int, default=24, help="target non-Jess films (incl. forced)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    conn = connect()
    allc = candidates(conn)
    by_id = {c["copy_id"]: c for c in allc}
    freq = Counter()  # actor -> films in the whole pool (explicit-cast copies)
    pool = []
    for c in allc:
        ok_dur = MIN_DURATION <= c["duration_s"] <= MAX_DURATION
        if c["copy_id"] in PROTOTYPE or (
            not c["cast_inferred"] and ok_dur and len(c["cast"]) >= MIN_CAST
        ):
            pool.append(c)
    for c in pool:
        for n in {x["name"] for x in c["cast"]}:
            freq[n] += 1

    chosen: dict[int, dict] = {}
    for cid in PROTOTYPE:
        if cid in by_id:
            chosen[cid] = {**by_id[cid], "is_multi_dub_pair": False}
    for tid, ids in PAIR_TITLES.items():
        for cid in ids:
            if cid in by_id and not by_id[cid]["cast_inferred"]:
                chosen[cid] = {**by_id[cid], "is_multi_dub_pair": True}

    seen = Counter()
    for c in chosen.values():
        for n in {x["name"] for x in c["cast"]}:
            seen[n] += 1

    def n_of(group):
        return sum(1 for c in chosen.values() if (c["studio"] == "jess") == (group == "jess"))

    def gain(c, era_need):
        g = sum(1 for n in {x["name"] for x in c["cast"]} if seen[n] < ACTOR_CAP and freq[n] >= 5)
        g += sum(1 for n in {x["name"] for x in c["cast"]} if seen[n] < 3)  # spread over rare actors too
        if era_need and c["year"] < 2000:
            g *= 1.6
        return g

    # non-Jess first: take as many as the target allows, then Jess; pre-2000 favoured until 14 of them
    for group, target in (("other", a.other), ("jess", a.jess)):
        while n_of(group) < target:
            pre = sum(1 for c in chosen.values() if c["year"] < 2000)
            best = None
            for c in pool:
                if c["copy_id"] in chosen or (c["studio"] == "jess") != (group == "jess"):
                    continue
                if c["tmdb_id"] in {x["tmdb_id"] for x in chosen.values()}:
                    continue  # one copy per film, apart from the deliberate pairs
                s = gain(c, pre < 14)
                if best is None or s > best[0]:
                    best = (s, c)
            if best is None:
                break
            c = best[1]
            chosen[c["copy_id"]] = {**c, "is_multi_dub_pair": False}
            for n in {x["name"] for x in c["cast"]}:
                seen[n] += 1

    films = sorted(chosen.values(), key=lambda c: (c["year"], c["copy_id"]))
    for f in films:
        for k in ("dub_label",):
            f.pop(k)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "manifest.json").write_text(json.dumps({"films": films}, indent=1, ensure_ascii=False))

    # summary
    eras = Counter("<2000" if f["year"] < 2000 else ">=2000" for f in films)
    studios = Counter(f["studio"] for f in films)
    actor_films = defaultdict(set)
    for f in films:
        for x in f["cast"]:
            actor_films[x["name"]].add(f["copy_id"])
    top = sorted(actor_films.items(), key=lambda kv: -len(kv[1]))
    print(f"{len(films)} films; eras {dict(eras)}; studios {dict(studios)}")
    print(f"pairs: {[f['copy_id'] for f in films if f['is_multi_dub_pair']]}")
    print(f"inferred casts: {[f['copy_id'] for f in films if f['cast_inferred']]}")
    print(f"total runtime {sum(f['duration_s'] for f in films) / 3600:.1f} h")
    print("top actors:", [(n, len(s)) for n, s in top[:34]])
    print("actors in >=5 films:", sum(1 for _, s in top if len(s) >= 5),
          " >=3:", sum(1 for _, s in top if len(s) >= 3), " total:", len(top))
    print(f"wrote {a.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
