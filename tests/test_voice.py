import json
import shutil
import subprocess

import numpy as np
import pytest

from aircheck import db, jobs, voice

# ---- helpers --------------------------------------------------------------------------------


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "catalog.db")
    db.migrate(c)
    yield c
    c.close()


def unit(v):
    return v / np.linalg.norm(v)


def naive_upgma(emb, k):
    """Textbook average linkage, for comparison."""
    d = 1 - emb @ emb.T
    groups = [[i] for i in range(len(emb))]
    while len(groups) > k:
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                m = np.mean([d[i, j] for i in groups[a] for j in groups[b]])
                if best is None or m < best[0]:
                    best = (m, a, b)
        _, a, b = best
        groups[a] += groups[b]
        del groups[b]
    return {frozenset(g) for g in groups}


# ---- front end ------------------------------------------------------------------------------


def test_kaldi_fbank_shape_and_cmn():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, 16000).astype(np.float32)
    f = voice.kaldi_fbank(x)
    assert f.shape == (98, 80)
    assert f.dtype == np.float32
    assert np.abs(f.mean(axis=0)).max() < 1e-4  # mean-normalised, not variance-normalised
    assert f.std(axis=0).min() > 0
    assert voice.kaldi_fbank(x[:300]).shape == (0, 80)


def test_kaldi_fbank_matches_kaldi_native_fbank():
    knf = pytest.importorskip("kaldi_native_fbank")
    rng = np.random.default_rng(1)
    x = (rng.normal(0, 0.1, 24000) * np.hanning(24000)).astype(np.float32)
    o = knf.FbankOptions()
    o.frame_opts.dither = 0
    o.frame_opts.samp_freq = 16000
    o.frame_opts.snip_edges = True
    o.frame_opts.window_type = "hamming"
    o.mel_opts.num_bins = 80
    o.energy_floor = 1.0
    fb = knf.OnlineFbank(o)
    fb.accept_waveform(16000, x * 32768.0)
    fb.input_finished()
    ref = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    ref -= ref.mean(0, keepdims=True)
    mine = voice.kaldi_fbank(x)
    assert mine.shape == ref.shape
    assert np.allclose(mine, ref, atol=1e-2)


def test_segments_and_turns():
    n = 1000
    p = np.zeros(n, np.float32)
    p[100:140] = 0.95  # 1.3 s of speech
    p[300:320] = 0.9  # 0.64 s, too short for a turn but a segment
    p[500:900] = 0.95  # 12.8 s: must be cut
    p[600:603] = 0.6  # a dip that stays above the closing level
    segs = voice._segments_from_probs(p)
    assert len(segs) == 3
    assert segs[0][0] == pytest.approx(100 * 512 / 16000 - 0.06, abs=1e-6)
    # audio that is quiet at 8.0 s into the long segment
    x = np.full(40 * 16000, 3000, np.int16)
    start = segs[2][0]
    quiet = int((start + 6.0) * 16000)
    x[quiet : quiet + 3200] = 0
    turns = voice._split_turns(x, segs)
    assert all(voice.TURN_MIN_S <= e - s <= voice.TURN_MAX_S + 1e-6 for s, e, _ in turns)
    long_turns = [t for t in turns if t[0] >= segs[2][0] - 1e-6]
    assert len(long_turns) == 2
    assert abs(long_turns[0][1] - (start + 6.1)) < 0.5  # cut in the quiet spot


# ---- clustering -----------------------------------------------------------------------------


def test_ahc_recovers_well_separated_groups():
    rng = np.random.default_rng(3)
    centers = unit(rng.normal(size=(3, 32)).T).T if False else rng.normal(size=(3, 32))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    pts, truth = [], []
    for g in range(3):
        for _ in range(10):
            pts.append(centers[g] + 0.05 * rng.normal(size=32))
            truth.append(g)
    emb = np.array(pts)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    lab = voice.ahc_average(emb, 3)
    assert lab.shape == (30,)
    assert sorted(set(lab)) == [0, 1, 2]
    assert lab[0] == 0  # numbered by first appearance
    for g in range(3):
        assert len(set(lab[np.array(truth) == g])) == 1


def test_ahc_matches_textbook_average_linkage():
    rng = np.random.default_rng(4)
    emb = rng.normal(size=(40, 16))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    for k in (2, 7, 15):
        lab = voice.ahc_average(emb, k)
        got = {frozenset(np.flatnonzero(lab == c)) for c in set(lab)}
        assert got == naive_upgma(emb, k)


def test_ahc_distance_threshold_and_edges():
    a = np.array([[1.0, 0], [1.0, 0.01], [0, 1.0], [0.01, 1.0]])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    lab = voice.ahc_average(a, 0, dist_thr=0.45)  # merge only what is within 0.45
    assert list(lab) == [0, 0, 1, 1]
    assert list(voice.ahc_average(a, 0, dist_thr=1e-9)) == [0, 1, 2, 3]
    assert list(voice.ahc_average(a, 1)) == [0, 0, 0, 0]
    assert voice.ahc_average(np.zeros((0, 4)), 3).shape == (0,)
    assert list(voice.ahc_average(a[:1], 3)) == [0]


def test_ahc_is_fast_enough_for_a_film():
    import time

    rng = np.random.default_rng(5)
    emb = rng.normal(size=(360, 512))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    t = time.time()
    lab = voice.ahc_average(emb, 26)
    assert time.time() - t < 2.0
    assert len(set(lab)) == 26


def test_fit_logistic_separates_and_falls_back():
    rng = np.random.default_rng(6)
    n = 400
    y = (rng.random(n) < 0.2).astype(np.float32)
    X = rng.normal(size=(n, voice.FEATURES))
    X[:, 1] += 4.0 * y
    X[:, 2] += 1.5 * y
    m = voice._fit_logistic(X, y)
    p = voice._predict(m, X)
    assert p[y == 1].mean() > 0.8
    assert p[y == 0].mean() < 0.1
    assert ((p > 0.5) == (y > 0)).mean() > 0.9
    few = voice._fit_logistic(X[:30], np.zeros(30))  # no positives: fixed fallback
    assert few["w"] == voice._HEURISTIC["w"]
    assert 0 < voice._predict(few, X[:3]).min() < 1


# ---- models ---------------------------------------------------------------------------------


def test_models_listing_and_download(tmp_path, monkeypatch):
    assert voice.voice_models_dir(tmp_path) == tmp_path / "voice"
    assert voice.missing_models(tmp_path) == ["vad", "campp", "r34"]
    with pytest.raises(FileNotFoundError):
        voice.ensure_models(tmp_path, download=False)
    fetched = []

    def fake_download(url, dest):
        fetched.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")

    monkeypatch.setattr(voice, "_download", fake_download)
    paths = voice.ensure_models(tmp_path)
    assert set(paths) == {"vad", "campp", "r34"}
    assert all(p.is_file() for p in paths.values())
    assert len(fetched) == 3
    assert voice.missing_models(tmp_path) == []
    voice.ensure_models(tmp_path)
    assert len(fetched) == 3  # nothing downloaded twice


# ---- analyse a copy, with stand-in models ---------------------------------------------------

SPEAKERS_HZ = (220.0, 440.0, 880.0)


class FakeEncoder:
    """Stands in for the speaker models: a spectral fingerprint of the audio."""

    def __init__(self, path, threads):
        self.dim = 64 if "campp" in str(path) else 32

    def embed(self, x):
        x = np.asarray(x, np.float32)
        mag = np.abs(np.fft.rfft(x[: 3 * 16000], n=3 * 16000)) / max(len(x), 1)
        edges = np.geomspace(150, 4000, self.dim + 1) * 3  # bins at 1/3 Hz
        idx = np.unique(edges.astype(int))
        v = np.log1p(1000 * np.add.reduceat(mag, idx[:-1]))
        v = np.pad(v, (0, self.dim - len(v)))
        return (v / np.linalg.norm(v)).astype(np.float32)


def synthetic_film(turns_per_speaker=40):
    """Three speakers (tones with noise) taking turns of 3-5 s with half a second between.
    Returns the int16 audio and each turn's (start_s, end_s, speaker)."""
    rng = np.random.default_rng(7)
    parts, timeline, t = [], [], 0.0
    order = [s for _ in range(turns_per_speaker) for s in range(3)]
    for s in order:
        dur = float(rng.uniform(3.0, 5.0))
        n = int(dur * 16000)
        tt = np.arange(n) / 16000
        a = 0.3 * np.sin(2 * np.pi * SPEAKERS_HZ[s] * tt) + 0.1 * rng.normal(size=n)
        parts += [a, np.zeros(8000)]
        timeline.append((t, t + dur, s))
        t += dur + 0.5
    return (np.concatenate(parts) * 32767).astype(np.int16), timeline


def add_title(conn, tid, title="Film", kind="movie"):
    conn.execute(
        "INSERT INTO titles (id, kind, title_en, year) VALUES (?, ?, ?, 2000)", (tid, kind, title)
    )


def add_copy(conn, cid, tid, tmp_path, label="unknown", health="ok", lang="sq"):
    p = tmp_path / f"copy{cid}.mkv"
    p.write_bytes(b"x")
    conn.execute(
        """INSERT INTO copies (id, title_id, dub_label, audio_lang, path, source_kind, health,
               duration_s) VALUES (?, ?, ?, ?, ?, 'manual', ?, 5400)""",
        (cid, tid, label, lang, str(p), health),
    )
    return p


@pytest.fixture
def fake_models(monkeypatch, tmp_path):
    audio = {}

    def fake_ensure(models_dir, *, download=True):
        return {k: tmp_path / f"{k}.onnx" for k in ("vad", "campp", "r34")}

    def fake_vad(x16, vad_path):
        n = len(x16) // voice.VAD_WIN
        rms = np.sqrt((x16[: n * voice.VAD_WIN].astype(np.float32).reshape(n, -1) ** 2).mean(1))
        return np.where(rms > 300, 0.95, 0.05).astype(np.float32)

    monkeypatch.setattr(voice, "ensure_models", fake_ensure)
    monkeypatch.setattr(voice, "_Encoder", FakeEncoder)
    monkeypatch.setattr(voice, "_vad_probs", fake_vad)
    monkeypatch.setattr(voice, "_decode", lambda path: audio[str(path)])
    return audio


def test_analyze_copy_finds_pure_voices(conn, tmp_path, fake_models):
    add_title(conn, 1)
    path = add_copy(conn, 1, 1, tmp_path)
    x, timeline = synthetic_film()
    fake_models[str(path)] = x
    n = voice.analyze_copy(conn, 1, tmp_path)
    assert n >= 3
    rows = conn.execute("SELECT * FROM voice_clusters WHERE copy_id = 1").fetchall()
    assert {r["model"] for r in rows} == {"campp", "r34"}
    assert len(rows) == 2 * n
    dims = {r["model"]: len(r["embedding"]) // 4 for r in rows}
    assert dims == {"campp": 64, "r34": 32}
    for r in rows:
        v = np.frombuffer(r["embedding"], np.float32)
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)
        assert r["speech_s"] >= voice.MIN_CLUSTER_S
        assert r["turn_count"] >= voice.MIN_CLUSTER_TURNS
        assert 0.0 < r["intra_cos"] <= 1.0
        clips = json.loads(r["clips_json"])
        assert 1 <= len(clips) <= 3
        speakers = set()
        for a, b in clips:
            assert b - a <= 10.01
            mid = (a + b) / 2
            who = [s for ts, te, s in timeline if ts - 0.1 <= mid <= te + 0.1]
            assert who, "a clip must sit on speech"
            speakers.add(who[0])
        assert len(speakers) == 1  # every cluster is one voice
    # the three voices are all found
    found = set()
    for r in rows:
        if r["model"] == "campp":
            a, _b = json.loads(r["clips_json"])[0]
            found.add([s for ts, te, s in timeline if ts - 0.1 <= (a + 0.5) <= te + 0.1][0])
    assert found == {0, 1, 2}
    # analysed copies are not redone, unless forced
    fake_models[str(path)] = np.zeros(16000, np.int16)
    assert voice.analyze_copy(conn, 1, tmp_path) == n
    assert voice.analyze_copy(conn, 1, tmp_path, force=True) == 0
    assert (
        conn.execute("SELECT count(*) FROM voice_clusters WHERE cluster_idx >= 0").fetchone()[0]
        == 0
    )


def test_silent_copy_is_marked_analysed(conn, tmp_path, fake_models):
    add_title(conn, 1)
    path = add_copy(conn, 1, 1, tmp_path)
    fake_models[str(path)] = np.zeros(16000 * 5, np.int16)
    assert [r["id"] for r in voice.unanalyzed_copies(conn)] == [1]
    assert voice.analyze_copy(conn, 1, tmp_path) == 0
    assert voice.unanalyzed_copies(conn) == []
    info = voice.copy_voice_info(conn, 1)
    assert info["clusters"] == 0
    assert voice.summary(conn)["analyzed_copies"] == 1


def test_unanalyzed_copies_filters(conn, tmp_path):
    add_title(conn, 1)
    add_title(conn, 2, kind="show")
    add_copy(conn, 1, 1, tmp_path)  # the only eligible one
    add_copy(conn, 2, 1, tmp_path, health="suspect")
    add_copy(conn, 3, 1, tmp_path, lang="en")
    add_copy(conn, 4, 2, tmp_path)
    add_copy(conn, 5, 1, tmp_path).unlink()  # file gone
    got = voice.unanalyzed_copies(conn)
    assert [r["id"] for r in got] == [1]
    assert got[0]["path"].endswith("copy1.mkv")
    assert voice.unanalyzed_copies(conn, limit=0) == []


def test_backfill_analyses_scores_and_reports(conn, tmp_path, fake_models):
    for i in (1, 2, 3):
        add_title(conn, i)
        fake_models[str(add_copy(conn, i, i, tmp_path))] = (
            synthetic_film(10)[0] if i != 2 else np.zeros(16000, np.int16)
        )
    seen = []
    out = voice.backfill(conn, tmp_path, limit=2, progress=lambda i, n, label: seen.append((i, n)))
    assert out == {"analyzed": 2, "failed": 0, "remaining": 1}
    assert seen == [(0, 2), (1, 2)]
    out = voice.backfill(conn, tmp_path, stop=lambda: True)
    assert out["analyzed"] == 0 and out["remaining"] == 1
    fake_models.pop(next(iter(fake_models)))  # copy 1's audio now fails to decode
    del fake_models[str(tmp_path / "copy3.mkv")]
    out = voice.backfill(conn, tmp_path)
    assert out == {"analyzed": 0, "failed": 1, "remaining": 1}


# ---- enrolment and scoring on synthetic embeddings ------------------------------------------

N_ACTORS = 8
ACTOR_NAMES = [f"Actor {c}" for c in "ABCDEFGH"]


class World:
    """A catalog of films whose voices are random actor signatures plus film noise."""

    def __init__(self, conn, tmp_path, seed=11):
        self.conn, self.tmp = conn, tmp_path
        self.rng = np.random.default_rng(seed)
        self.sig = {
            m: unit(self.rng.normal(size=(N_ACTORS + 40, d)).T).T
            for m, d in (("campp", 512), ("r34", 256))
        }
        self.shared = {m: unit(self.rng.normal(size=d)) for m, d in (("campp", 512), ("r34", 256))}
        self.people = []
        for i, name in enumerate(ACTOR_NAMES):
            self.people.append(self.person(name, f"https://img/{i}.jpg" if i % 2 == 0 else None))
        # the same actor under a second page, as two archives list them
        self.dupe = conn.execute(
            "INSERT INTO ref_people (source, page, name, photo) VALUES ('other', 'a0', ?, NULL)",
            (ACTOR_NAMES[0].upper(),),
        ).lastrowid
        self.next_title = 1
        self.next_copy = 1
        self.next_ref = 1

    def person(self, name, photo=None):
        return self.conn.execute(
            "INSERT INTO ref_people (source, page, name, photo) VALUES ('archive', ?, ?, ?)",
            (name.replace(" ", "-").lower(), name, photo),
        ).lastrowid

    def vec(self, who, film_noise):
        """Voice number `who` (an actor 0..7, or 8+ for strangers) as heard in one film."""
        out = {}
        for m in ("campp", "r34"):
            v = self.sig[m][who] + 0.35 * unit(self.rng.normal(size=len(self.shared[m])))
            out[m] = unit(unit(v) + 0.8 * self.shared[m] + film_noise[m])
        return out

    def clusters(self, copy_id, voices, speech=(20.0, 40.0)):
        noise = {m: 0.15 * unit(self.rng.normal(size=len(self.shared[m]))) for m in self.shared}
        with self.conn:
            for idx, who in enumerate(voices):
                e = self.vec(who, noise)
                for m in ("campp", "r34"):
                    self.conn.execute(
                        """INSERT INTO voice_clusters (copy_id, model, cluster_idx, speech_s,
                               turn_count, intra_cos, embedding, clips_json)
                           VALUES (?, ?, ?, ?, 6, 0.8, ?, ?)""",
                        (
                            copy_id, m, idx, float(self.rng.uniform(*speech)),
                            e[m].astype(np.float32).tobytes(),
                            json.dumps([[10.0 * idx, 10.0 * idx + 6.0]]),
                        ),
                    )  # fmt: skip

    def film(self, cast=None, voices=None, label="Studio One Dub", studio="Studio One"):
        """A film with one copy; with a cast the archive names it as a dub of `studio`."""
        tid, cid = self.next_title, self.next_copy
        self.next_title += 1
        self.next_copy += 1
        add_title(self.conn, tid, f"Film {tid}")
        add_copy(self.conn, cid, tid, self.tmp, label=label)
        if cast is not None:
            self.archive(tid, studio, cast)
        self.clusters(cid, voices if voices is not None else list(cast) + [20 + tid % 10])
        return tid, cid

    def archive(self, tid, studio, cast, source="archive"):
        rid = self.conn.execute(
            """INSERT INTO ref_titles (source, page, kind, title_id, match)
               VALUES (?, ?, 'movie', ?, 'matched')""",
            (source, f"page{self.next_ref}", tid),
        ).lastrowid
        self.next_ref += 1
        did = self.conn.execute(
            "INSERT INTO ref_dubs (ref_title_id, position, studio) VALUES (?, 0, ?)", (rid, studio)
        ).lastrowid
        for pos, a in enumerate(cast):
            # actor 0 is credited under the page without a photo in odd films
            pid = self.dupe if (a == 0 and tid % 2) else self.people[a]
            self.conn.execute(
                "INSERT INTO ref_credits (dub_id, position, kind, person_id, name) "
                "VALUES (?, ?, 'cast', ?, ?)",
                (did, pos, pid, ACTOR_NAMES[a]),
            )
        return did

    def training(self, n=14):
        out = []
        for i in range(n):
            cast = [(i + k) % N_ACTORS for k in range(4)]
            out.append(self.film(cast))
        self.conn.commit()
        return out


@pytest.fixture
def world(conn, tmp_path):
    return World(conn, tmp_path)


def person_ids(conn, rows):
    names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM ref_people")}
    return {names[r["person_id"]] for r in rows}


def test_enroll_and_score_names_the_voices_of_a_castless_film(conn, world):
    world.training(14)
    _, new_cid = world.film(voices=[0, 1, 2, 30])  # no archive entry
    stats = voice.enroll_and_score(conn)
    assert stats.known_films == 14
    assert stats.enrolled_actors == N_ACTORS  # the duplicate page does not make a ninth
    assert stats.scored_copies == 1
    assert stats.auto_applied + stats.suggested >= 3

    actors = conn.execute("SELECT * FROM voice_actors").fetchall()
    assert len(actors) == N_ACTORS
    for a in actors:
        assert a["model"] == voice.ENSEMBLE_MODEL
        assert len(a["embedding"]) // 4 == 768
        assert np.linalg.norm(np.frombuffer(a["embedding"], np.float32)) == pytest.approx(
            1.0, abs=1e-4
        )
        assert a["n_films"] >= 3
        assert a["asnorm_sd"] >= 0.04
        assert a["sample_copy_id"] is not None and a["sample_end_s"] > a["sample_start_s"]
    canon = {
        r["name"]: r["id"]
        for r in conn.execute("SELECT id, name FROM ref_people WHERE source = 'archive'")
    }
    assert conn.execute(
        "SELECT person_id FROM voice_actors WHERE person_id = ?", (canon["Actor A"],)
    ).fetchone()  # the page with the photo is the canonical one

    cal = json.loads(
        conn.execute("SELECT value FROM app_state WHERE key = 'voice_calibrator'").fetchone()[0]
    )
    assert cal["mode"] == "logistic"
    assert cal["kind"] == "ensemble"

    preds = conn.execute("SELECT * FROM voice_predictions WHERE copy_id = ?", (new_cid,)).fetchall()
    assert {"Actor A", "Actor B", "Actor C"} <= person_ids(conn, preds)
    assert person_ids(conn, preds) <= {"Actor A", "Actor B", "Actor C"} | {
        f"Actor {c}" for c in "DEFGH"
    }
    for p in preds:
        assert p["status"] in ("auto", "suggested")
        assert voice.SUGGEST_PROB <= p["prob"] <= 1
        assert p["model"] == "ensemble"
        if p["status"] == "auto":
            assert p["prob"] >= voice.AUTO_PROB and p["speech_s"] >= voice.MIN_ENROLL_SPEECH_S
    top = {p["person_id"]: p for p in preds}
    assert top[canon["Actor B"]]["cluster_idx"] == 1
    assert top[canon["Actor C"]]["cluster_idx"] == 2

    # confident matches became the copy's cast, in a ref_titles row of their own
    auto = [p for p in preds if p["status"] == "auto"]
    ref = conn.execute("SELECT * FROM ref_titles WHERE source = 'voice'").fetchall()
    assert len(auto) >= 1 and len(ref) == 1
    assert ref[0]["page"] == f"copy-{new_cid}" and ref[0]["match"] == "user"
    assert (
        ref[0]["title_id"]
        == conn.execute("SELECT title_id FROM copies WHERE id = ?", (new_cid,)).fetchone()[0]
    )
    credits = conn.execute(
        "SELECT cr.* FROM ref_credits cr JOIN ref_dubs d ON d.id = cr.dub_id "
        "WHERE d.ref_title_id = ?",
        (ref[0]["id"],),
    ).fetchall()
    assert len(credits) == len(auto)
    assert all(c["kind"] == "cast" and c["role"] is None for c in credits)
    dub = conn.execute("SELECT * FROM ref_dubs WHERE ref_title_id = ?", (ref[0]["id"],)).fetchone()
    assert dub["studio"] == "Studio One" and dub["studio_source"] is None
    assert jobs.pending(conn, "nfo", "title_id", ref[0]["title_id"])

    # the training films are not scored
    assert (
        conn.execute(
            "SELECT count(*) FROM voice_predictions WHERE copy_id <> ?", (new_cid,)
        ).fetchone()[0]
        == 0
    )


def test_small_catalog_uses_the_fixed_calibration(conn, world):
    world.training(6)
    world.film(voices=[0, 1, 2, 30])
    stats = voice.enroll_and_score(conn, min_films=3)
    assert stats.enrolled_actors >= 3
    cal = json.loads(
        conn.execute("SELECT value FROM app_state WHERE key = 'voice_calibrator'").fetchone()[0]
    )
    assert cal["mode"] == "heuristic"
    assert conn.execute("SELECT count(*) FROM voice_predictions").fetchone()[0] >= 1


def test_too_few_known_films_enrol_nobody(conn, world):
    world.training(2)
    world.film(voices=[0, 1])
    stats = voice.enroll_and_score(conn)
    assert (stats.known_films, stats.enrolled_actors, stats.scored_copies) == (2, 0, 0)
    assert conn.execute("SELECT count(*) FROM voice_actors").fetchone()[0] == 0
    assert voice.score_copy(conn, 3) == {"auto": 0, "suggested": 0, "dub_checks": 0}


def test_progress_is_reported(conn, world):
    world.training(6)
    world.film(voices=[0, 1, 2])
    seen = []
    voice.enroll_and_score(conn, progress=lambda d, n, label: seen.append((d, n, label)))
    assert seen and all(isinstance(label, str) for _, _, label in seen)


def test_human_decisions_survive_a_new_run(conn, world):
    world.training(14)
    _, cid = world.film(voices=[0, 1, 2, 30])
    voice.enroll_and_score(conn)
    preds = {
        p["actor_name"]: p
        for p in voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)
    }
    assert {"Actor A", "Actor B", "Actor C"} <= set(preds)
    rejected = voice.reject_prediction(conn, preds["Actor B"]["id"])
    assert rejected["status"] == "rejected" and rejected["decided_at"]
    accepted = voice.accept_prediction(conn, preds["Actor C"]["id"])
    assert accepted["status"] == "accepted"

    voice.enroll_and_score(conn)
    now = {
        r["person_id"]: r["status"]
        for r in conn.execute("SELECT * FROM voice_predictions WHERE copy_id = ?", (cid,))
    }
    assert now[preds["Actor B"]["person_id"]] == "rejected"
    assert now[preds["Actor C"]["person_id"]] == "accepted"

    # the cast follows the decisions: Actor B is out, Actor C is in
    names = {
        r["name"]
        for r in conn.execute(
            """SELECT cr.name FROM ref_credits cr JOIN ref_dubs d ON d.id = cr.dub_id
               JOIN ref_titles rt ON rt.id = d.ref_title_id WHERE rt.source = 'voice'"""
        )
    }
    assert "Actor B" not in names and "Actor C" in names

    reset = voice.reset_prediction(conn, preds["Actor B"]["id"])
    assert reset["status"] in ("auto", "suggested") and reset["decided_at"] is None
    assert voice.accept_prediction(conn, 99999) is None
    assert voice.reject_prediction(conn, 99999) is None
    assert voice.reset_prediction(conn, 99999) is None


def test_voice_credits_disappear_with_the_last_prediction(conn, world):
    world.training(14)
    _, cid = world.film(voices=[0, 1, 2, 30])
    voice.enroll_and_score(conn)
    rows = conn.execute("SELECT id FROM voice_predictions WHERE copy_id = ?", (cid,)).fetchall()
    assert conn.execute("SELECT count(*) FROM ref_titles WHERE source = 'voice'").fetchone()[0] == 1
    for r in rows:
        voice.reject_prediction(conn, r["id"])
    assert conn.execute("SELECT count(*) FROM ref_titles WHERE source = 'voice'").fetchone()[0] == 0
    assert (
        conn.execute(
            "SELECT count(*) FROM ref_credits cr JOIN ref_dubs d ON d.id = cr.dub_id "
            "JOIN ref_titles rt ON rt.id = d.ref_title_id WHERE rt.source = 'voice'"
        ).fetchone()[0]
        == 0
    )
    assert voice.sync_voice_credits(conn, cid) == 0


def test_sync_is_idempotent_and_never_replaces_an_archive_cast(conn, world):
    world.training(14)
    tid, cid = world.film(voices=[0, 1, 2, 30])
    voice.enroll_and_score(conn)
    n = voice.sync_voice_credits(conn, cid)
    assert n >= 1
    ref_id = conn.execute("SELECT id FROM ref_titles WHERE source = 'voice'").fetchone()[0]
    conn.execute("DELETE FROM jobs")
    conn.commit()
    assert voice.sync_voice_credits(conn, cid) == n
    assert conn.execute("SELECT id FROM ref_titles WHERE source = 'voice'").fetchone()[0] == ref_id
    assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0  # nothing changed

    # the archive learns the dub's cast: its names win, and the voice-made ones go
    world.archive(tid, "Studio One", [3, 4, 5])
    conn.commit()
    assert voice.sync_voice_credits(conn, cid) == 0
    assert conn.execute("SELECT count(*) FROM ref_titles WHERE source = 'voice'").fetchone()[0] == 0
    # a copy of a known film with a stray prediction is left alone
    known_cid = 1
    assert (
        conn.execute("SELECT count(*) FROM voice_predictions WHERE copy_id = 1").fetchone()[0] == 0
    )
    conn.execute(
        """INSERT INTO voice_predictions (copy_id, person_id, model, cluster_idx, raw_score,
               asnorm, margin, speech_s, prob, status)
           VALUES (1, ?, 'ensemble', 0, .9, 5, 2, 30, .99, 'auto')""",
        (world.people[7],),
    )
    assert voice.sync_voice_credits(conn, known_cid) == 0
    assert voice.sync_voice_credits(conn, 12345) == 0


def test_score_copy_scores_a_new_copy_from_the_stored_enrolment(conn, world):
    world.training(14)
    voice.enroll_and_score(conn)
    _, cid = world.film(voices=[3, 4, 31])
    res = voice.score_copy(conn, cid)
    assert res["auto"] + res["suggested"] >= 2
    assert res["dub_checks"] == 0
    got = {
        p["actor_name"]
        for p in voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)
    }
    assert {"Actor D", "Actor E"} <= got
    # scoring again replaces the machine's rows rather than duplicating them
    voice.score_copy(conn, cid)
    assert conn.execute(
        "SELECT count(*) FROM voice_predictions WHERE copy_id = ?", (cid,)
    ).fetchone()[0] == len(got)
    assert voice.score_copy(conn, 99999) == {"auto": 0, "suggested": 0, "dub_checks": 0}


def test_english_songs_are_neither_matched_nor_enrolled(conn, world, monkeypatch):
    world.training()
    _, cid = world.film(cast=None, voices=[0, 5, 20], label="unknown")
    conn.commit()
    voice.enroll_and_score(conn)
    rows = voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)
    song = next(r for r in rows if r["actor_name"].lower() == "actor f")["cluster_idx"]
    assert voice.unchecked_voices(conn)[0]["open_match"]

    # the clip start tells the voices apart (see World.clusters)
    monkeypatch.setattr(
        voice, "_read_clips", lambda p, clips: np.full(voice.SR, clips[0][0], np.float32)
    )

    def detect(x):
        if x[0] == 10.0 * song:
            return {"en": 0.9, "sq": 0.0}
        return {"hu": 0.9, "sq": 0.02, "en": 0.03}  # misheard Albanian stays

    assert voice.check_languages(conn, detect, budget_s=0)["checked"] == 0
    res = voice.check_languages(conn, detect, copy_id=cid)
    assert res == {"checked": 3, "songs": 1, "remaining": 0}
    left = voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)
    assert "actor f" not in {r["actor_name"].lower() for r in left}
    assert "actor a" in {r["actor_name"].lower() for r in left}
    assert voice.copy_voice_info(conn, cid)["songs"] == 1
    assert song not in voice._load_clusters(conn, cid)[cid]
    voice.enroll_and_score(conn)
    again = voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)
    assert "actor f" not in {r["actor_name"].lower() for r in again}


def test_copy_with_only_songs_loses_its_matches(conn, world, monkeypatch):
    world.training()
    _, cid = world.film(cast=None, voices=[0, 5], label="unknown")
    conn.commit()
    voice.enroll_and_score(conn)
    assert voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)
    monkeypatch.setattr(voice, "_read_clips", lambda p, clips: np.ones(voice.SR, np.float32))
    voice.check_languages(conn, lambda x: {"en": 0.9}, copy_id=cid)
    assert not voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)


def test_strangers_are_not_named(conn, world):
    world.training(14)
    _, cid = world.film(voices=[30, 31, 32, 33])
    voice.enroll_and_score(conn)
    rows = voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)
    assert [r for r in rows if r["prob"] >= voice.AUTO_PROB] == []


def test_accepted_predictions_train_the_next_run(conn, world):
    world.training(14)
    _, cid = world.film(voices=[0, 1, 2, 30])
    s1 = voice.enroll_and_score(conn)
    p = voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=cid)[0]
    voice.accept_prediction(conn, p["id"])
    s2 = voice.enroll_and_score(conn)
    assert s2.known_films == s1.known_films + 1


def test_dub_checks_name_the_studio_of_an_unknown_copy(conn, world):
    world.training(14)
    tid, cid = world.film(voices=[0, 1, 2, 3, 30], label="unknown")
    world.archive(tid, "Studio One", [0, 1, 2, 3])
    world.archive(tid, "Studio Two", [4, 5, 6, 7])
    other_tid, other_cid = world.film(voices=[4, 5, 6, 7, 30], label="unknown")
    world.archive(other_tid, "Studio One", [0, 1, 2, 3])
    world.archive(other_tid, "Studio Two", [4, 5, 6, 7])
    conn.commit()
    stats = voice.enroll_and_score(conn)
    assert stats.dub_checks == 2

    checks = {c["copy_id"]: c for c in voice.list_dub_checks(conn)}
    assert set(checks) == {cid, other_cid}
    a, b = checks[cid], checks[other_cid]
    assert a["studio"] == "Studio One" and b["studio"] == "Studio Two"
    for c in (a, b):
        assert c["prob"] >= voice.DUB_SUGGEST_PROB
        assert c["status"] == "suggested"
        assert c["enrolled_n"] == 4 and c["cast_n"] == 4 and c["matched_n"] >= 3
        assert c["title"] and c["year"] == 2000 and c["dub_label"] == "unknown"
        assert len(c["sample_actors"]) == 4
    assert set(a) == {
        "id", "copy_id", "title_id", "title", "year", "poster_url", "dub_label", "dub_id",
        "studio", "prob", "score", "matched_n", "enrolled_n", "cast_n", "status", "sample_actors",
    }  # fmt: skip

    jobs_before = conn.execute("SELECT count(*) FROM jobs WHERE type = 'relabel'").fetchone()[0]
    row = voice.accept_dub_check(conn, a["id"])
    assert row["status"] == "accepted"
    relabel = conn.execute("SELECT payload FROM jobs WHERE type = 'relabel'").fetchall()
    assert len(relabel) == jobs_before + 1
    assert json.loads(relabel[-1]["payload"]) == {"copy_id": cid, "label": "Studio One"}
    assert jobs.pending(conn, "nfo", "title_id", tid)
    assert voice.list_dub_checks(conn, status="accepted")[0]["id"] == a["id"]

    rej = voice.reject_dub_check(conn, b["id"])
    assert rej["status"] == "rejected"
    assert voice.list_dub_checks(conn) == []
    assert voice.accept_dub_check(conn, 9999) is None and voice.reject_dub_check(conn, 9999) is None

    # a new run keeps what was decided
    voice.enroll_and_score(conn)
    assert {c["status"] for c in voice.list_dub_checks(conn, status="all")} == {
        "accepted",
        "rejected",
    }


def test_accepting_one_dub_rejects_its_rivals_and_leaves_known_labels(conn, world):
    world.training(14)
    tid, cid = world.film(voices=[0, 1, 2, 3, 30], label="unknown")
    d1 = world.archive(tid, "Studio One", [0, 1, 2, 3])
    d2 = world.archive(tid, "Studio Two", [2, 3, 4, 5])
    conn.commit()
    voice.enroll_and_score(conn)
    one = conn.execute(
        "SELECT * FROM voice_dub_checks WHERE copy_id = ? AND dub_id = ?", (cid, d1)
    ).fetchone()
    assert one is not None
    # make a rival suggestion by hand and a copy that already has a label
    conn.execute(
        """INSERT OR REPLACE INTO voice_dub_checks (copy_id, dub_id, studio, score, matched_n,
               enrolled_n, cast_n, prob) VALUES (?, ?, 'Studio Two', 3, 2, 4, 4, .8)""",
        (cid, d2),
    )
    conn.execute("UPDATE copies SET dub_label = 'Studio One Dub' WHERE id = ?", (cid,))
    conn.commit()
    voice.accept_dub_check(conn, one["id"])
    st = {
        r["dub_id"]: r["status"]
        for r in conn.execute("SELECT * FROM voice_dub_checks WHERE copy_id = ?", (cid,))
    }
    assert st == {d1: "accepted", d2: "rejected"}
    assert (
        conn.execute("SELECT count(*) FROM jobs WHERE type = 'relabel'").fetchone()[0] == 0
    )  # already labelled


def test_listings_have_the_documented_shapes(conn, world):
    world.training(14)
    tid, cid = world.film(voices=[0, 1, 2, 30])
    voice.enroll_and_score(conn)
    rows = voice.list_predictions(conn, statuses=("auto", "suggested"))
    assert rows and rows == sorted(rows, key=lambda r: -r["prob"])
    r = rows[0]
    assert set(r) == {
        "id", "copy_id", "title_id", "title", "year", "poster_url", "dub_label", "person_id",
        "actor_name", "actor_photo", "cluster_idx", "prob", "raw_score", "asnorm", "margin",
        "speech_s", "intra_cos", "status", "clips", "ref_copy_id", "ref_title", "ref_clip",
    }  # fmt: skip
    assert r["copy_id"] == cid and r["title"] == f"Film {tid}"
    assert r["clips"] and r["clips"][0][1] > r["clips"][0][0]
    assert r["ref_copy_id"] is not None and r["ref_title"].startswith("Film ")
    assert len(r["ref_clip"]) == 2
    assert voice.list_predictions(conn, statuses=("rejected",)) == []
    assert len(voice.list_predictions(conn, statuses=("auto", "suggested"), limit=1)) == 1
    assert voice.list_predictions(conn, statuses=("auto", "suggested"), copy_id=999) == []

    info = voice.copy_voice_info(conn, cid)
    assert set(info) == {"clusters", "songs", "predictions", "dub_checks"}
    assert info["clusters"] == 4
    assert len(info["predictions"]) == len(rows)
    assert info["dub_checks"] == []

    s = voice.summary(conn)
    assert set(s) == {
        "eligible_copies", "analyzed_copies", "unanalyzed_copies", "enrolled_actors",
        "dub_pending", "actor_pending", "auto_applied", "accepted", "rejected",
    }  # fmt: skip
    assert s["eligible_copies"] == 15 and s["analyzed_copies"] == 15 and s["unanalyzed_copies"] == 0
    assert s["enrolled_actors"] == N_ACTORS
    assert s["auto_applied"] + s["actor_pending"] == len(rows)
    add_title(conn, 99)
    add_copy(conn, 99, 99, world.tmp)
    assert voice.summary(conn)["unanalyzed_copies"] == 1


def test_embeddings_of_only_one_model_still_work(conn, world):
    world.training(10)
    _, cid = world.film(voices=[0, 1, 2])
    conn.execute("DELETE FROM voice_clusters WHERE model = 'r34'")
    conn.commit()
    stats = voice.enroll_and_score(conn)
    assert stats.enrolled_actors == N_ACTORS
    assert conn.execute("SELECT DISTINCT model FROM voice_actors").fetchall()[0][0] == "campp"
    assert len(conn.execute("SELECT embedding FROM voice_actors").fetchone()[0]) // 4 == 512
    assert voice.score_copy(conn, cid)["auto"] + voice.score_copy(conn, cid)["suggested"] >= 1


# ---- listening ------------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_render_clip_cuts_caches_and_clamps(tmp_path):
    src = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=40",
         "-ac", "2", str(src)],
        check=True,
    )  # fmt: skip
    clips = tmp_path / "clips"
    out = voice.render_clip(src, 7, 1.0, 4.0, clips)
    assert out == clips / "c7_10_30.mp3"
    assert out.stat().st_size > 1000
    mtime = out.stat().st_mtime_ns
    assert voice.render_clip(src, 7, 1.0, 4.0, clips) == out
    assert out.stat().st_mtime_ns == mtime  # cached
    assert not [p for p in clips.iterdir() if p.name.startswith(".")]
    long = voice.render_clip(src, 7, -5.0, 35.0, clips)  # start clamped to 0, 15 s at most
    assert long.name == f"c7_0_{int(voice.MAX_CLIP_S * 10)}.mp3"
    short = voice.render_clip(src, 7, 2.0, 2.2, clips)  # at least a second
    assert short.name == "c7_20_10.mp3"
    with pytest.raises(RuntimeError):
        voice.render_clip(tmp_path / "missing.wav", 8, 0, 3, clips)
    assert not (clips / "c8_0_30.mp3").exists()


def test_unknown_label_voice_credits_name_no_studio(conn, world):
    world.training(14)
    tid, cid = world.film(voices=[0, 1, 2, 3, 30], label="unknown")
    world.archive(tid, "Studio One", [0, 1, 2, 3])
    world.archive(tid, "Studio Two", [4, 5, 6, 7])
    conn.commit()
    voice.enroll_and_score(conn)
    ref = conn.execute("SELECT id FROM ref_titles WHERE source = 'voice'").fetchone()
    assert ref is not None
    dub = conn.execute("SELECT * FROM ref_dubs WHERE ref_title_id = ?", (ref["id"],)).fetchone()
    assert dub["studio"] is None and dub["studio_source"] is None and dub["name"] is None


def test_dub_checks_dedup_sample_actors_and_filter_junk(conn, tmp_path):
    from aircheck import reference

    add_title(conn, 1, "Multi Role Film")
    add_copy(conn, 1, 1, tmp_path, label="unknown")
    with conn:
        p_real = conn.execute(
            "INSERT INTO ref_people (source, page, name, photo)"
            " VALUES ('arc', 'p1', 'Mërkur Bozgo', 'p/mb.jpg')"
        ).lastrowid
        p_ascii = conn.execute(
            "INSERT INTO ref_people (source, page, name) VALUES ('arc', 'p2', 'Merkur Bozgo')"
        ).lastrowid
        p_junk = conn.execute(
            "INSERT INTO ref_people (source, page, name) VALUES ('arc', 'p3', 'Broken Entry]')"
        ).lastrowid
        p_zw = conn.execute(
            "INSERT INTO ref_people (source, page, name) VALUES ('arc', 'p4', '\u200bSuela Tukaj')"
        ).lastrowid
        rt = conn.execute(
            "INSERT INTO ref_titles (source, page, kind, title_en, title_id, match)"
            " VALUES ('arc', 'f1', 'movie', 'Multi Role Film', 1, 'matched')"
        ).lastrowid
        dub = conn.execute(
            "INSERT INTO ref_dubs (ref_title_id, position, studio, studio_source)"
            " VALUES (?, 0, 'Studio One', 'archive')",
            (rt,),
        ).lastrowid
        for i, (pid, name, role) in enumerate(
            [
                (p_real, "Mërkur Bozgo", "Role 1"),
                (p_ascii, "Merkur Bozgo", "Role 2"),
                (p_junk, "Broken Entry]", "Role 3"),
                (p_zw, "\u200bSuela Tukaj", "Role 4"),
                (p_zw, "Suela Tukaj", "Role 5"),
            ]
        ):
            conn.execute(
                "INSERT INTO ref_credits (dub_id, position, kind, person_id, name, role)"
                " VALUES (?, ?, 'cast', ?, ?, ?)",
                (dub, i, pid, name, role),
            )
        conn.execute(
            """INSERT INTO voice_dub_checks
               (copy_id, dub_id, studio, score, matched_n, enrolled_n, cast_n, prob, status)
               VALUES (1, ?, 'Studio One', 4.0, 2, 2, 2, 0.95, 'suggested')""",
            (dub,),
        )
    ppl = voice._people(conn)
    assert p_junk not in ppl.canon
    assert ppl.canon[p_ascii] == p_real
    checks = voice.list_dub_checks(conn, status="suggested")
    assert len(checks) == 1
    assert checks[0]["sample_actors"] == ["Mërkur Bozgo", "Suela Tukaj"]

    ex = reference.extras_for(conn, 1, "Studio One")
    assert ex is not None
    names = [a[0] for a in ex.actors]
    assert names.count("Mërkur Bozgo") == 1
    assert "Merkur Bozgo" not in names
    assert names.count("Suela Tukaj") == 1
