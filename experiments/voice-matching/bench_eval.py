"""Weakly-supervised voice enrollment and zero-leakage evaluation harness.

Evaluates speaker-cluster embeddings exported by Phase 0 against ground-truth
film cast lists using:
  - Studio + year (+/-3) smoothed actor-frequency prior baseline
  - Zero-leakage preprocessing: raw, global centering, film centering, and NAP
    (removing between-studio variance + shared nuisance across disjoint-cast pairs)
  - Method A: Diverse-Density / Differential-Centroid Set-Intersection Mining (EM-DD)
  - Method B: Unbalanced Sinkhorn EM with sink class & multi-prototype actors (+ WCCN)
  - Method C: Film-disjoint discriminative LDA/metric projection
  - Open-set AS-Norm scoring, QMF logistic calibration, ECE, and dub verification
  - 5-fold title-grouped CV, cross-studio, cross-era, and multi-dub negative control

Usage:
  uv run --no-project --with numpy --with scipy --with scikit-learn \
      python tools/voice-proto/bench_eval.py --model <name>
  uv run --no-project --with numpy --with scipy --with scikit-learn \
      python tools/voice-proto/bench_eval.py --synthetic-test --verify-dub
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

DEFAULT_MANIFEST = Path("/srv/scratch/voice-proto/phase0/manifest.json")
DEFAULT_CLUSTERS_DIR = Path("/srv/scratch/voice-proto/phase0/clusters")
DEFAULT_DB = Path("/srv/appdata/aircheck/catalog.db")


@dataclass
class FilmRecord:
    copy_id: int
    title_id: int
    tmdb_id: int | None
    title_en: str
    year: int | None
    studio: str
    duration_s: float
    is_multi_dub_pair: bool
    cast_ids: list[str]
    cast_names: dict[str, str]
    embeddings: np.ndarray  # (K, D) float32 L2-normalized
    durations_s: np.ndarray  # (K,) float32
    turn_counts: np.ndarray  # (K,) int32
    mean_vad: np.ndarray  # (K,) float32
    intra_cos: np.ndarray  # (K,) float32


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return (x / max(n, eps)).astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def norm_studio(s: str | None) -> str:
    if not s:
        return "unknown"
    return " ".join(s.strip().split()).lower()


def load_manifest_and_clusters(
    manifest_path: Path, clusters_dir: Path, model_name: str
) -> list[FilmRecord]:
    manifest = json.loads(manifest_path.read_text())
    model_dir = clusters_dir / model_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Clusters directory not found: {model_dir}")

    films: list[FilmRecord] = []
    skipped = 0
    for item in manifest.get("films", []):
        cid = int(item["copy_id"])
        npz_path = model_dir / f"{cid}.npz"
        if not npz_path.exists():
            skipped += 1
            continue
        data = np.load(npz_path)
        emb = np.asarray(data["embeddings"], dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] == 0:
            skipped += 1
            continue
        emb = l2_normalize(emb)
        dur = np.asarray(data["durations_s"], dtype=np.float32)
        turns = np.asarray(data["turn_counts"], dtype=np.int32)
        vad = np.asarray(data["mean_vad"], dtype=np.float32)
        intra = np.asarray(data["intra_cos"], dtype=np.float32)

        cast_ids: list[str] = []
        cast_names: dict[str, str] = {}
        seen: set[str] = set()
        for c in item.get("cast", []):
            pid = c.get("person_id")
            name = str(c.get("name") or "").strip()
            if not name and pid is None:
                continue
            aid = f"p:{pid}" if pid is not None else f"n:{name.lower()}"
            if aid not in seen:
                seen.add(aid)
                cast_ids.append(aid)
                cast_names[aid] = name or aid

        films.append(
            FilmRecord(
                copy_id=cid,
                title_id=int(item.get("title_id") or cid),
                tmdb_id=item.get("tmdb_id"),
                title_en=str(item.get("title_en") or f"copy_{cid}"),
                year=int(item["year"]) if item.get("year") is not None else None,
                studio=norm_studio(item.get("studio")),
                duration_s=float(item.get("duration_s") or 0.0),
                is_multi_dub_pair=bool(item.get("is_multi_dub_pair", False)),
                cast_ids=cast_ids,
                cast_names=cast_names,
                embeddings=emb,
                durations_s=dur,
                turn_counts=turns,
                mean_vad=vad,
                intra_cos=intra,
            )
        )
    if skipped:
        print(
            f"Loaded {len(films)} films for model '{model_name}' (skipped {skipped} missing/empty)."
        )
    return films


# ---------------------------------------------------------------------------
# Synthetic benchmark on top of real catalog cast graph
# ---------------------------------------------------------------------------


def _load_real_cast_graph(db_path: Path) -> list[dict]:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found for --synthetic-test: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT c.id AS copy_id, c.title_id, c.dub_label, c.duration_s,
                   t.tmdb_id, t.title_en, t.year,
                   rd.id AS dub_id, rd.name AS dub_name, rd.studio AS dub_studio
            FROM copies c
            JOIN titles t ON t.id = c.title_id
            JOIN ref_titles rt ON rt.title_id = t.id
            JOIN ref_dubs rd ON rd.ref_title_id = rt.id
            WHERE t.kind = 'movie'
            ORDER BY c.id, rd.position
            """
        ).fetchall()

        by_copy: dict[int, list[sqlite3.Row]] = defaultdict(list)
        for r in rows:
            by_copy[int(r["copy_id"])].append(r)

        # Pick the best matching ref_dub per copy (unique dub, or matching dub_label)
        chosen: list[sqlite3.Row] = []
        for _cid, cand in by_copy.items():
            if len(cand) == 1:
                chosen.append(cand[0])
                continue
            dl = (cand[0]["dub_label"] or "").lower()
            matched = None
            if dl and dl != "unknown":
                for r in cand:
                    st = (r["dub_studio"] or r["dub_name"] or "").lower()
                    if st and (dl.split()[0] in st or st.split()[0] in dl):
                        matched = r
                        break
            chosen.append(matched or cand[0])

        title_counts = Counter(int(r["title_id"]) for r in chosen)

        dub_ids = sorted({int(r["dub_id"]) for r in chosen})
        cast_by_dub: dict[int, list[dict]] = defaultdict(list)
        for did_chunk in [dub_ids[i : i + 200] for i in range(0, len(dub_ids), 200)]:
            marks = ",".join("?" * len(did_chunk))
            crows = conn.execute(
                f"""
                SELECT dub_id, person_id, name, role
                FROM ref_credits
                WHERE kind = 'cast' AND dub_id IN ({marks})
                ORDER BY position
                """,
                did_chunk,
            ).fetchall()
            for cr in crows:
                cast_by_dub[int(cr["dub_id"])].append(
                    {
                        "person_id": cr["person_id"],
                        "name": cr["name"],
                        "role": cr["role"],
                    }
                )

        films: list[dict] = []
        for r in chosen:
            cast = cast_by_dub.get(int(r["dub_id"]), [])
            if len(cast) < 3:
                continue
            studio = r["dub_studio"] or (
                r["dub_label"] if r["dub_label"] and r["dub_label"] != "unknown" else "unknown"
            )
            films.append(
                {
                    "copy_id": int(r["copy_id"]),
                    "title_id": int(r["title_id"]),
                    "tmdb_id": r["tmdb_id"],
                    "title_en": r["title_en"] or f"copy_{r['copy_id']}",
                    "year": r["year"],
                    "studio": studio,
                    "duration_s": float(r["duration_s"] or 4200.0),
                    "is_multi_dub_pair": title_counts[int(r["title_id"])] > 1,
                    "cast": cast,
                }
            )
        return films
    finally:
        conn.close()


def generate_synthetic_dataset(db_path: Path, seed: int = 42, dim: int = 192) -> list[FilmRecord]:
    """Generate realistic synthetic clusters on top of the real cast graph.

    Models:
      - Per-actor latent voice prototypes (2 distinct character modes for 25% of actors)
      - Studio acoustic channel shift + low-rank studio nuisance subspace
      - Shared original music/SFX component across multi-dub pairs (same title_id)
      - Over-segmentation (1-4 clusters/actor), double-casting, ~12% silent minor roles
      - Unlisted/crowd/song sink clusters (2-5/film)
    """
    rng = np.random.default_rng(seed)
    raw_films = _load_real_cast_graph(db_path)

    all_actors: set[str] = set()
    all_studios: set[str] = set()
    all_titles: set[int] = set()
    for f in raw_films:
        all_studios.add(norm_studio(f["studio"]))
        all_titles.add(int(f["title_id"]))
        for c in f["cast"]:
            aid = f"p:{c['person_id']}" if c["person_id"] is not None else f"n:{c['name'].lower()}"
            all_actors.add(aid)

    # Low-rank nuisance subspace (rank 8) shared across films/studios
    nuisance_basis = l2_normalize(rng.normal(size=(8, dim)).astype(np.float32))
    studio_vec = {
        st: l2_normalize(
            rng.normal(size=dim).astype(np.float32) + 0.8 * (rng.normal(size=8) @ nuisance_basis)
        )
        for st in all_studios
    }
    title_music_vec = {
        tid: l2_normalize(rng.normal(size=dim).astype(np.float32)) for tid in all_titles
    }

    actor_protos: dict[str, list[np.ndarray]] = {}
    for aid in sorted(all_actors):
        v1 = l2_normalize(rng.normal(size=dim).astype(np.float32))
        if rng.random() < 0.25:
            # Second character voice mode (correlated but shifted)
            v2 = l2_normalize(
                0.55 * v1 + 0.83 * l2_normalize(rng.normal(size=dim).astype(np.float32))
            )
            actor_protos[aid] = [v1, v2]
        else:
            actor_protos[aid] = [v1]

    records: list[FilmRecord] = []
    for f in raw_films:
        st = norm_studio(f["studio"])
        tid = int(f["title_id"])
        s_vec = studio_vec[st]
        m_vec = title_music_vec[tid]
        film_ambient = l2_normalize(
            0.65 * s_vec + 0.45 * m_vec + 0.4 * (rng.normal(size=8) @ nuisance_basis)
        )

        cast_ids: list[str] = []
        cast_names: dict[str, str] = {}
        seen: set[str] = set()
        for c in f["cast"]:
            aid = f"p:{c['person_id']}" if c["person_id"] is not None else f"n:{c['name'].lower()}"
            if aid not in seen:
                seen.add(aid)
                cast_ids.append(aid)
                cast_names[aid] = c["name"]

        embs = []
        durs = []
        turns = []
        vads = []
        intras = []

        for idx_a, aid in enumerate(cast_ids):
            # Minor roles toward the end of cast list sometimes absent/unclustered
            absent_prob = 0.05 if idx_a < 4 else 0.18
            if rng.random() < absent_prob:
                continue
            n_clusters = int(rng.choice([1, 2, 3], p=[0.45, 0.38, 0.17]))
            if idx_a >= 6:
                n_clusters = 1
            for _ in range(n_clusters):
                proto = actor_protos[aid][int(rng.integers(0, len(actor_protos[aid])))]
                dur = float(rng.uniform(14.0, 140.0) if idx_a < 5 else rng.uniform(7.0, 45.0))
                # Occasional double-casting / mild contamination
                noise = rng.normal(scale=0.16, size=dim).astype(np.float32)
                if rng.random() < 0.10 and len(cast_ids) > 1:
                    other_aid = cast_ids[int(rng.integers(0, len(cast_ids)))]
                    other_p = actor_protos[other_aid][0]
                    vec = 0.72 * proto + 0.25 * other_p + 0.28 * film_ambient + noise
                    intra = float(rng.uniform(0.48, 0.70))
                else:
                    vec = 0.80 * proto + 0.28 * film_ambient + noise
                    intra = float(rng.uniform(0.62, 0.88))
                embs.append(l2_normalize(vec))
                durs.append(dur)
                turns.append(max(2, int(dur / rng.uniform(2.5, 5.5))))
                vads.append(float(rng.uniform(0.75, 0.98)))
                intras.append(intra)

        # Add 2-5 unlisted / sink / crowd / song clusters
        n_sink = int(rng.integers(2, 6))
        for _ in range(n_sink):
            rand_v = l2_normalize(rng.normal(size=dim).astype(np.float32))
            vec = (
                0.55 * rand_v
                + 0.50 * film_ambient
                + rng.normal(scale=0.20, size=dim).astype(np.float32)
            )
            dur = float(rng.uniform(8.0, 50.0))
            embs.append(l2_normalize(vec))
            durs.append(dur)
            turns.append(max(2, int(dur / 3.5)))
            vads.append(float(rng.uniform(0.45, 0.85)))
            intras.append(float(rng.uniform(0.32, 0.58)))

        if not embs:
            continue

        order = rng.permutation(len(embs))
        records.append(
            FilmRecord(
                copy_id=f["copy_id"],
                title_id=tid,
                tmdb_id=f["tmdb_id"],
                title_en=f["title_en"],
                year=f["year"],
                studio=st,
                duration_s=f["duration_s"],
                is_multi_dub_pair=f["is_multi_dub_pair"],
                cast_ids=cast_ids,
                cast_names=cast_names,
                embeddings=np.stack([embs[i] for i in order]).astype(np.float32),
                durations_s=np.array([durs[i] for i in order], dtype=np.float32),
                turn_counts=np.array([turns[i] for i in order], dtype=np.int32),
                mean_vad=np.array([vads[i] for i in order], dtype=np.float32),
                intra_cos=np.array([intras[i] for i in order], dtype=np.float32),
            )
        )
    return records


# ---------------------------------------------------------------------------
# Zero-leakage Preprocessor (raw, global_center, film_center, nap)
# ---------------------------------------------------------------------------


class Preprocessor:
    def __init__(self, mode: str = "nap", nap_rank: int = 12, min_score_s: float = 8.0):
        self.mode = mode
        self.nap_rank = nap_rank
        self.min_score_s = min_score_s
        self.global_mean: np.ndarray | None = None
        self.nap_proj: np.ndarray | None = None  # (D, r) nuisance subspace

    def fit(self, train_films: list[FilmRecord]) -> Preprocessor:
        if self.mode in ("raw", "film_center"):
            return self

        all_emb = []
        all_w = []
        for f in train_films:
            all_emb.append(f.embeddings)
            all_w.append(np.maximum(1.0, f.durations_s))
        X = np.vstack(all_emb)
        w = np.concatenate(all_w)
        mu = np.average(X, axis=0, weights=w).astype(np.float32)
        self.global_mean = mu
        if self.mode == "global_center":
            return self

        # NAP: combine between-studio scatter + high-sim disjoint-cast cross-film midpoints
        dim = X.shape[1]
        C_studio = np.zeros((dim, dim), dtype=np.float64)
        by_studio: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
        for f in train_films:
            by_studio[f.studio].append((f.embeddings - mu, np.maximum(1.0, f.durations_s)))
        for _st, items in by_studio.items():
            if len(items) < 2:
                continue
            st_x = np.vstack([x for x, _ in items])
            st_w = np.concatenate([wt for _, wt in items])
            st_mu = np.average(st_x, axis=0, weights=st_w)
            C_studio += len(items) * np.outer(st_mu, st_mu)

        # Collect clusters passing min_score_s for disjoint-cast pair mining
        c_embs = []
        c_fidx = []
        for fi, f in enumerate(train_films):
            mask = f.durations_s >= self.min_score_s
            if not np.any(mask):
                continue
            Xc = l2_normalize(f.embeddings[mask] - mu)
            c_embs.append(Xc)
            c_fidx.extend([fi] * Xc.shape[0])

        C_disjoint = np.zeros((dim, dim), dtype=np.float64)
        if c_embs:
            Xc_all = np.vstack(c_embs)
            fidx_arr = np.array(c_fidx, dtype=np.int32)
            # Subsample if huge to keep memory and speed bounded
            if Xc_all.shape[0] > 3500:
                step = Xc_all.shape[0] / 3500.0
                take = np.unique((np.arange(3500) * step).astype(int))
                Xc_all = Xc_all[take]
                fidx_arr = fidx_arr[take]

            n_f = len(train_films)
            actor_sets = [set(f.cast_ids) for f in train_films]
            overlap = np.zeros((n_f, n_f), dtype=bool)
            for i in range(n_f):
                overlap[i, i] = True
                ai = actor_sets[i]
                for j in range(i + 1, n_f):
                    if ai & actor_sets[j]:
                        overlap[i, j] = overlap[j, i] = True

            sim = Xc_all @ Xc_all.T
            disjoint_mask = ~overlap[fidx_arr[:, None], fidx_arr[None, :]]
            iu = np.triu_indices(Xc_all.shape[0], k=1)
            valid = disjoint_mask[iu] & (sim[iu] > 0.30)
            if np.any(valid):
                vi = iu[0][valid]
                vj = iu[1][valid]
                vs = sim[vi, vj]
                top_k = min(1000, len(vs))
                top_idx = np.argpartition(vs, -top_k)[-top_k:]
                mids = 0.5 * (Xc_all[vi[top_idx]] + Xc_all[vj[top_idx]])
                wts = np.maximum(0.0, vs[top_idx])
                C_disjoint = (mids * wts[:, None]).T @ mids

        C_total = np.zeros((dim, dim), dtype=np.float64)
        tr_st = float(np.trace(C_studio))
        tr_dj = float(np.trace(C_disjoint))
        if tr_st > 1e-8:
            C_total += C_studio / tr_st
        if tr_dj > 1e-8:
            C_total += C_disjoint / tr_dj

        if float(np.trace(C_total)) > 1e-8:
            r = min(self.nap_rank, dim - 1)
            _, vecs = eigh(C_total, subset_by_index=[dim - r, dim - 1])
            self.nap_proj = vecs.astype(np.float32)
        return self

    def transform_film(self, film: FilmRecord) -> np.ndarray:
        X = film.embeddings
        if self.mode == "raw":
            return l2_normalize(X)
        if self.mode == "film_center":
            if X.shape[0] <= 1:
                return l2_normalize(X)
            w = np.maximum(1.0, film.durations_s)
            f_mu = np.average(X, axis=0, weights=w).astype(np.float32)
            return l2_normalize(X - f_mu)
        assert self.global_mean is not None
        Xc = X - self.global_mean
        if self.mode == "nap" and self.nap_proj is not None:
            Xc = Xc - (Xc @ self.nap_proj) @ self.nap_proj.T
        return l2_normalize(Xc)


# ---------------------------------------------------------------------------
# Prior Baseline: Studio + Year (+/-3) smoothed actor frequency
# ---------------------------------------------------------------------------


class PriorModel:
    def __init__(self, m_studio: float = 5.0, m_year: float = 4.0):
        self.m_studio = m_studio
        self.m_year = m_year
        self.train_films: list[FilmRecord] = []
        self.n_total = 0
        self.global_counts: Counter[str] = Counter()
        self.studio_totals: Counter[str] = Counter()
        self.studio_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.actors: list[str] = []

    def fit(self, train_films: list[FilmRecord], enrolled_actors: list[str]) -> PriorModel:
        self.train_films = train_films
        self.n_total = len(train_films)
        self.actors = list(enrolled_actors)
        self.global_counts.clear()
        self.studio_totals.clear()
        self.studio_counts.clear()
        for f in train_films:
            self.studio_totals[f.studio] += 1
            for a in f.cast_ids:
                self.global_counts[a] += 1
                self.studio_counts[f.studio][a] += 1
        return self

    def score_film(self, film: FilmRecord) -> np.ndarray:
        scores = np.zeros(len(self.actors), dtype=np.float32)
        st = film.studio
        yr = film.year
        # Pre-collect year-window counts for this film's studio
        sy_total = 0
        sy_counts: Counter[str] = Counter()
        if yr is not None:
            for tf in self.train_films:
                if tf.studio == st and tf.year is not None and abs(tf.year - yr) <= 3:
                    sy_total += 1
                    for a in tf.cast_ids:
                        sy_counts[a] += 1
        n_st = self.studio_totals.get(st, 0)
        for i, a in enumerate(self.actors):
            p_g = (self.global_counts.get(a, 0) + 0.5) / (self.n_total + 2.0)
            p_s = (self.studio_counts[st].get(a, 0) + self.m_studio * p_g) / (n_st + self.m_studio)
            p_sy = (sy_counts.get(a, 0) + self.m_year * p_s) / (sy_total + self.m_year)
            scores[i] = float(p_sy)
        return scores


# ---------------------------------------------------------------------------
# Weakly-Supervised Enrollment: EM-DD, Unbalanced Sinkhorn EM, WCCN, LDA
# ---------------------------------------------------------------------------


def _enroll_clusters_for_film(
    film: FilmRecord, X_proc: np.ndarray, min_enroll_s: float, min_intra_cos: float
) -> tuple[np.ndarray, np.ndarray]:
    mask = (film.durations_s >= min_enroll_s) & (film.intra_cos >= min_intra_cos)
    if not np.any(mask):
        return np.empty((0, X_proc.shape[1]), dtype=np.float32), np.empty(0, dtype=np.float32)
    return X_proc[mask], film.durations_s[mask]


def enroll_em_dd(
    train_films: list[FilmRecord],
    train_embs: list[np.ndarray],
    min_films: int = 3,
    min_enroll_s: float = 15.0,
    min_intra_cos: float = 0.0,
    lambda_neg: float = 0.55,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, int]]:
    """Method A: Diverse-Density / Differential-Centroid Set-Intersection Mining."""
    bags: list[tuple[np.ndarray, np.ndarray]] = []
    actor_films: dict[str, list[int]] = defaultdict(list)
    for fi, (f, X) in enumerate(zip(train_films, train_embs, strict=True)):
        Xf, df = _enroll_clusters_for_film(f, X, min_enroll_s, min_intra_cos)
        bags.append((Xf, df))
        if Xf.shape[0] > 0:
            for a in f.cast_ids:
                actor_films[a].append(fi)

    enrolled = sorted(a for a, fis in actor_films.items() if len(fis) >= min_films)
    if not enrolled:
        return {}, {}, {}

    # Stack all clusters once for C-speed vectorized negative-bag scoring via reduceat
    nonempty_f = [fi for fi, (Xf, _) in enumerate(bags) if Xf.shape[0] > 0]
    all_X = np.vstack([bags[fi][0] for fi in nonempty_f]) if nonempty_f else np.empty((0, 1))
    film_slices: list[slice] = []
    film_starts = []
    fi_to_ne: dict[int, int] = {}
    cursor = 0
    for ne_idx, fi in enumerate(nonempty_f):
        n_k = bags[fi][0].shape[0]
        film_slices.append(slice(cursor, cursor + n_k))
        film_starts.append(cursor)
        fi_to_ne[fi] = ne_idx
        cursor += n_k
    film_starts_arr = np.array(film_starts, dtype=np.int32)

    anchors: dict[str, np.ndarray] = {}
    qualities: dict[str, float] = {}
    n_enroll_map: dict[str, int] = {}

    for a in enrolled:
        pos_fis = sorted(actor_films[a])
        pos_ne = [fi_to_ne[fi] for fi in pos_fis]
        neg_mask = np.ones(len(nonempty_f), dtype=bool)
        neg_mask[pos_ne] = False
        neg_ne_indices = np.where(neg_mask)[0]
        pos_list = [bags[fi] for fi in pos_fis]

        # Build candidate restarts from positive clusters; pre-filter on positive bags first
        cands = []
        for Xf, df in pos_list:
            top_local = np.argsort(-df)[:2]
            for idx in top_local:
                cands.append(Xf[idx])
        cand_mat = np.stack(cands)
        if cand_mat.shape[0] > 12:
            pos_scores = np.zeros(cand_mat.shape[0], dtype=np.float32)
            for Xf, _ in pos_list:
                pos_scores += (cand_mat @ Xf.T).max(axis=1)
            cand_mat = cand_mat[np.argsort(-pos_scores)[:12]]

        if cand_mat.shape[0] > 5 and len(neg_ne_indices) > 0:
            pos_scores = np.zeros(cand_mat.shape[0], dtype=np.float32)
            for Xf, _ in pos_list:
                pos_scores += (cand_mat @ Xf.T).max(axis=1)
            neg_sims = np.maximum.reduceat(cand_mat @ all_X.T, film_starts_arr, axis=1)[
                :, neg_ne_indices
            ]
            k_h = min(len(neg_ne_indices), max(8, 2 * len(pos_list)))
            neg_pen = np.partition(neg_sims, -k_h, axis=1)[:, -k_h:].mean(axis=1)
            top_restarts = np.argsort(-(pos_scores / len(pos_list) - lambda_neg * neg_pen))[:5]
            cand_mat = cand_mat[top_restarts]

        # Vectorized EM-DD across all R restarts simultaneously: T has shape (R, D)
        T = cand_mat.copy()
        R = T.shape[0]
        k_hard = min(len(neg_ne_indices), max(8, 2 * len(pos_list)))

        for _ in range(10):
            pos_vecs = np.zeros_like(T)
            for Xf, df in pos_list:
                sims = Xf @ T.T  # (K_f, R)
                logits = (sims + 0.04 * np.log1p(df)[:, None]) / 0.08
                logits -= logits.max(axis=0, keepdims=True)
                w_k = np.exp(logits)
                w_k /= w_k.sum(axis=0, keepdims=True)
                pos_vecs += w_k.T @ Xf  # (R, D)
            pos_vecs /= len(pos_list)

            neg_vecs = np.zeros_like(T)
            if len(neg_ne_indices) > 0:
                all_sims = all_X @ T.T  # (N_all, R) — single SGEMM call
                film_maxs = np.maximum.reduceat(all_sims, film_starts_arr, axis=0)  # (M_ne, R)
                neg_maxs = film_maxs[neg_ne_indices, :]  # (M_neg, R)
                hard_rel = np.argpartition(neg_maxs, -k_hard, axis=0)[-k_hard:, :]  # (k_hard, R)
                for r_i in range(R):
                    idxs = hard_rel[:, r_i]
                    sims_r = all_sims[:, r_i]
                    cnt = 0
                    acc = np.zeros(T.shape[1], dtype=np.float32)
                    for rel_i in idxs:
                        if neg_maxs[rel_i, r_i] > 0.15:
                            sl = film_slices[int(neg_ne_indices[rel_i])]
                            acc += all_X[sl.start + int(np.argmax(sims_r[sl]))]
                            cnt += 1
                    if cnt > 0:
                        neg_vecs[r_i] = acc / cnt

            T_cand = l2_normalize(pos_vecs - lambda_neg * neg_vecs)
            T_next = l2_normalize(0.65 * T_cand + 0.35 * T)
            if float(np.max(np.linalg.norm(T_next - T, axis=1))) < 1e-4:
                T = T_next
                break
            T = T_next

        # Pick best restart by differential objective
        p_max_all = np.mean(np.stack([(Xf @ T.T).max(axis=0) for Xf, _ in pos_list]), axis=0)
        if len(neg_ne_indices) > 0:
            n_max_all = np.maximum.reduceat(all_X @ T.T, film_starts_arr, axis=0)[neg_ne_indices, :]
            top_n = np.partition(n_max_all, -k_hard, axis=0)[-k_hard:, :].mean(axis=0)
            objs = p_max_all - lambda_neg * top_n
            best_r = int(np.argmax(objs))
            best_t = T[best_r]
            best_qual = float(p_max_all[best_r] - np.percentile(n_max_all[:, best_r], 95))
        else:
            best_r = int(np.argmax(p_max_all))
            best_t = T[best_r]
            best_qual = float(p_max_all[best_r])

        anchors[a] = best_t
        qualities[a] = best_qual
        n_enroll_map[a] = len(pos_fis)

    return anchors, qualities, n_enroll_map


def _weighted_spherical_kmeans(
    X: np.ndarray, w: np.ndarray, k: int, n_iter: int = 12, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if n <= k:
        return l2_normalize(X), np.arange(n, dtype=np.int32)
    # K-means++ deterministic-ish initialization from highest-weight seed
    centers = [X[int(np.argmax(w))]]
    for _ in range(1, k):
        sims = X @ np.stack(centers).T
        dist = np.maximum(0.0, 1.0 - sims.max(axis=1)) * w
        probs = dist / max(float(dist.sum()), 1e-8)
        idx = int(rng.choice(n, p=probs))
        centers.append(X[idx])
    C = np.stack(centers)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        labels = np.argmax(X @ C.T, axis=1)
        new_C = []
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_C.append(l2_normalize(np.average(X[mask], axis=0, weights=w[mask])))
            else:
                new_C.append(C[j])
        C_next = np.stack(new_C)
        if np.allclose(C_next, C, atol=1e-4):
            C = C_next
            break
        C = C_next
    return C, labels


def _unbalanced_sinkhorn(
    C: np.ndarray, row_mass: np.ndarray, eps: float = 0.08, rho_col: float = 0.25, n_iters: int = 15
) -> np.ndarray:
    """Log-domain unbalanced Sinkhorn transport with unconstrained last (sink) column."""
    K, M_plus_1 = C.shape
    M = M_plus_1 - 1
    log_r = np.log(np.maximum(row_mass, 1e-8))
    target_col = np.full(M, float(row_mass.sum()) / max(1, M), dtype=np.float64)
    log_c = np.log(np.maximum(target_col, 1e-8))
    log_K = -C.astype(np.float64) / eps

    log_u = np.zeros(K, dtype=np.float64)
    log_v = np.zeros(M_plus_1, dtype=np.float64)
    tau = rho_col / (rho_col + eps)

    for _ in range(n_iters):
        log_u = log_r - logsumexp(log_K + log_v[None, :], axis=1)
        if M > 0:
            col_lse = logsumexp(log_K[:, :M] + log_u[:, None], axis=0)
            log_v[:M] = tau * (log_c - col_lse)
        log_v[-1] = 0.0  # Sink column stays unconstrained

    log_P = log_u[:, None] + log_K + log_v[None, :]
    return np.exp(log_P).astype(np.float32)


def enroll_sinkhorn_em(
    train_films: list[FilmRecord],
    train_embs: list[np.ndarray],
    init_anchors: dict[str, np.ndarray],
    min_enroll_s: float = 15.0,
    min_intra_cos: float = 0.0,
    c_sink: float = 0.65,
    max_protos: int = 2,
    n_iters: int = 4,
    use_wccn: bool = False,
) -> tuple[dict[str, np.ndarray], list[tuple[int, int, str, np.ndarray, float]], np.ndarray | None]:
    """Method B: Unbalanced Sinkhorn EM with sink class & multi-prototype actors."""
    enrolled = set(init_anchors.keys())
    protos: dict[str, np.ndarray] = {a: v[None, :] for a, v in init_anchors.items()}

    film_bags: list[tuple[int, np.ndarray, np.ndarray, list[str]]] = []
    for fi, (f, X) in enumerate(zip(train_films, train_embs, strict=True)):
        Xf, df = _enroll_clusters_for_film(f, X, min_enroll_s, min_intra_cos)
        A_f = [a for a in f.cast_ids if a in enrolled]
        if Xf.shape[0] > 0 and A_f:
            film_bags.append((fi, Xf, df, A_f))

    high_conf_assignments: list[tuple[int, int, str, np.ndarray, float]] = []

    for it in range(n_iters):
        actor_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
        actor_wts: dict[str, list[float]] = defaultdict(list)
        actor_fids: dict[str, list[int]] = defaultdict(list)
        if it == n_iters - 1:
            high_conf_assignments.clear()

        for fi, Xf, df, A_f in film_bags:
            K_f = Xf.shape[0]
            M = len(A_f)
            S = np.zeros((K_f, M), dtype=np.float32)
            for j, a in enumerate(A_f):
                S[:, j] = (Xf @ protos[a].T).max(axis=1)
            C = np.empty((K_f, M + 1), dtype=np.float32)
            C[:, :M] = 1.0 - S
            C[:, M] = c_sink

            r_k = np.maximum(0.2, df / max(float(df.mean()), 1.0))
            gamma = _unbalanced_sinkhorn(C, r_k)
            resp = gamma[:, :M] / np.maximum(r_k[:, None], 1e-8)

            for k in range(K_f):
                j_best = int(np.argmax(resp[k]))
                p_best = float(resp[k, j_best])
                if it == n_iters - 1:
                    second = float(np.partition(resp[k], -2)[-2]) if M > 1 else 0.0
                    if p_best >= 0.55 and (p_best - second) >= 0.15:
                        high_conf_assignments.append(
                            (fi, k, A_f[j_best], Xf[k], float(df[k] * p_best))
                        )
                for j, a in enumerate(A_f):
                    p_kj = float(resp[k, j])
                    if p_kj >= 0.35:
                        actor_vecs[a].append(Xf[k])
                        actor_wts[a].append(float(df[k] * p_kj))
                        actor_fids[a].append(fi)

        # M-step (preserve gentle anchor tie so unassigned noise never drifts prototypes)
        for a in enrolled:
            if a not in actor_vecs:
                continue
            Xa = np.stack(actor_vecs[a])
            wa = np.array(actor_wts[a], dtype=np.float32)
            fids = np.array(actor_fids[a], dtype=np.int32)
            emp = np.average(Xa, axis=0, weights=wa)
            mean_p = l2_normalize(0.85 * l2_normalize(emp) + 0.15 * init_anchors[a])

            if max_protos >= 2 and Xa.shape[0] >= 6 and len(set(fids.tolist())) >= 4:
                k_try = (
                    3
                    if (max_protos >= 3 and Xa.shape[0] >= 10 and len(set(fids.tolist())) >= 7)
                    else 2
                )
                centers, labels = _weighted_spherical_kmeans(Xa, wa, k=k_try)
                valid_clusters = [
                    j
                    for j in range(k_try)
                    if int((labels == j).sum()) >= 2
                    and float(wa[labels == j].sum()) >= 0.20 * float(wa.sum())
                ]
                if len(valid_clusters) >= 2:
                    sub_c = centers[valid_clusters]
                    sim_c = sub_c @ sub_c.T
                    np.fill_diagonal(sim_c, -1.0)
                    if float(sim_c.max()) < 0.85:
                        protos[a] = sub_c
                        continue
            protos[a] = mean_p[None, :]

    wccn_mat: np.ndarray | None = None
    if use_wccn and len(high_conf_assignments) >= 20:
        dim = next(iter(protos.values())).shape[1]
        by_a: dict[str, list[tuple[np.ndarray, float]]] = defaultdict(list)
        for _, _, a, vec, wt in high_conf_assignments:
            by_a[a].append((vec, wt))
        W = np.zeros((dim, dim), dtype=np.float64)
        total_w = 0.0
        for _a, items in by_a.items():
            if len(items) < 2:
                continue
            Xa = np.stack([v for v, _ in items])
            wa = np.array([wt for _, wt in items], dtype=np.float64)
            mu_a = np.average(Xa, axis=0, weights=wa)
            diff = Xa - mu_a
            W += (diff * wa[:, None]).T @ diff
            total_w += float(wa.sum())
        if total_w > 0:
            W /= total_w
            reg = 0.60 * float(np.trace(W) / dim + 1e-6)
            W_reg = W + reg * np.eye(dim)
            vals, vecs = eigh(W_reg)
            vals = np.maximum(vals, 1e-6)
            wccn_mat = (vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T).astype(np.float32)

            new_protos: dict[str, np.ndarray] = {}
            for a, P in protos.items():
                if a in by_a:
                    Xa = l2_normalize(np.stack([v for v, _ in by_a[a]]) @ wccn_mat)
                    wa = np.array([wt for _, wt in by_a[a]], dtype=np.float32)
                    if P.shape[0] > 1 and Xa.shape[0] >= 6:
                        C_w, _ = _weighted_spherical_kmeans(Xa, wa, k=P.shape[0])
                        new_protos[a] = C_w
                    else:
                        new_protos[a] = l2_normalize(np.average(Xa, axis=0, weights=wa))[None, :]
                else:
                    new_protos[a] = l2_normalize(P @ wccn_mat)
            protos = new_protos

    return protos, high_conf_assignments, wccn_mat


def fit_film_disjoint_lda(
    high_conf_assignments: list[tuple[int, int, str, np.ndarray, float]],
    init_protos: dict[str, np.ndarray],
    out_dim: int | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Method C: Film-disjoint metric learning / linear discriminant projection.

    Minimizes cross-film within-actor variance while maximizing global between-actor
    and same-film different-actor (hard negative) separation.
    """
    if len(high_conf_assignments) < 25:
        return init_protos, None

    dim = next(iter(init_protos.values())).shape[1]
    by_actor: dict[str, list[tuple[int, np.ndarray, float]]] = defaultdict(list)
    by_film: dict[int, list[tuple[str, np.ndarray, float]]] = defaultdict(list)
    for fi, _, a, vec, wt in high_conf_assignments:
        by_actor[a].append((fi, vec, wt))
        by_film[fi].append((a, vec, wt))

    # Cross-film within-actor scatter
    S_within = np.zeros((dim, dim), dtype=np.float64)
    S_between = np.zeros((dim, dim), dtype=np.float64)
    all_mu = []
    all_w = []
    w_sum = 0.0
    for _a, items in by_actor.items():
        if len({fi for fi, _, _ in items}) < 2:
            continue
        Xa = np.stack([v for _, v, _ in items])
        wa = np.array([wt for _, _, wt in items], dtype=np.float64)
        mu_a = np.average(Xa, axis=0, weights=wa)
        all_mu.append(mu_a)
        all_w.append(float(wa.sum()))
        diff = Xa - mu_a
        S_within += (diff * wa[:, None]).T @ diff
        w_sum += float(wa.sum())

    if len(all_mu) >= 2:
        M_arr = np.stack(all_mu)
        W_arr = np.array(all_w, dtype=np.float64)
        grand = np.average(M_arr, axis=0, weights=W_arr)
        dm = M_arr - grand
        S_between = (dm * W_arr[:, None]).T @ dm / max(float(W_arr.sum()), 1e-8)

    # Same-film different-actor hard-negative scatter
    S_hard = np.zeros((dim, dim), dtype=np.float64)
    h_sum = 0.0
    for _fi, items in by_film.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            ai, vi, wi = items[i]
            for j in range(i + 1, len(items)):
                aj, vj, wj = items[j]
                if ai == aj:
                    continue
                d = vi - vj
                wt = math.sqrt(wi * wj)
                S_hard += wt * np.outer(d, d)
                h_sum += wt

    if w_sum <= 0 or h_sum <= 0:
        return init_protos, None

    S_within /= w_sum
    S_hard /= h_sum
    S_sep = S_between + 0.35 * S_hard
    reg = 0.50 * float(np.trace(S_within) / dim + 1e-6)
    S_w_reg = S_within + reg * np.eye(dim)

    vals_w, vecs_w = eigh(S_w_reg)
    vals_w = np.maximum(vals_w, 1e-6)
    W_half_inv = vecs_w @ np.diag(1.0 / np.sqrt(vals_w)) @ vecs_w.T

    M_sep = W_half_inv.T @ S_sep @ W_half_inv
    _, vecs_h = eigh(M_sep)
    keep = (
        out_dim if (out_dim is not None and out_dim < dim) else max(32, min(dim, int(dim * 0.90)))
    )
    proj = (W_half_inv @ vecs_h[:, dim - keep :]).astype(np.float32)

    new_protos: dict[str, np.ndarray] = {}
    for a, P in init_protos.items():
        if a in by_actor:
            Xa = l2_normalize(np.stack([v for _, v, _ in by_actor[a]]) @ proj)
            wa = np.array([wt for _, _, wt in by_actor[a]], dtype=np.float32)
            if P.shape[0] > 1 and Xa.shape[0] >= 6:
                C_p, _ = _weighted_spherical_kmeans(Xa, wa, k=P.shape[0])
                new_protos[a] = C_p
            else:
                new_protos[a] = l2_normalize(np.average(Xa, axis=0, weights=wa))[None, :]
        else:
            new_protos[a] = l2_normalize(P @ proj)
    return new_protos, proj


# ---------------------------------------------------------------------------
# Open-set AS-Norm Scoring & QMF Calibration
# ---------------------------------------------------------------------------


@dataclass
class ScoredFilmOutput:
    scores_max: np.ndarray  # (n_actors,)
    scores_lse: np.ndarray  # (n_actors,)
    raw_at_best: np.ndarray  # (n_actors,)
    qmf_features: np.ndarray  # (n_actors, 6)


def fit_asnorm_stats(
    protos: dict[str, np.ndarray],
    actor_order: list[str],
    train_films: list[FilmRecord],
    train_embs: list[np.ndarray],
    proj_mat: np.ndarray | None,
    min_score_s: float = 8.0,
    cohort_n: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Z-norm (mu_a, std_a) vectorized across all cohort clusters."""
    c_embs = []
    c_film_ids = []
    film_actor_sets: list[set[str]] = [set(f.cast_ids) for f in train_films]
    for fi, (f, X) in enumerate(zip(train_films, train_embs, strict=True)):
        mask = f.durations_s >= min_score_s
        if not np.any(mask):
            continue
        Xm = X[mask]
        if proj_mat is not None:
            Xm = l2_normalize(Xm @ proj_mat)
        c_embs.append(Xm)
        c_film_ids.extend([fi] * Xm.shape[0])

    if not c_embs:
        n_a = len(actor_order)
        return np.zeros(n_a, dtype=np.float32), np.ones(n_a, dtype=np.float32)

    X_coh = np.vstack(c_embs)
    c_film_arr = np.array(c_film_ids, dtype=np.int32)

    # Stack all actor prototypes and compute full similarity matrix in one SGEMM
    proto_list = []
    actor_starts = []
    cursor = 0
    for a in actor_order:
        P = protos[a]
        actor_starts.append(cursor)
        proto_list.append(P)
        cursor += P.shape[0]
    P_all = np.vstack(proto_list)
    all_sims = X_coh @ P_all.T  # (N_coh, total_M)
    if len(actor_starts) > 0:
        actor_sims = np.maximum.reduceat(all_sims, np.array(actor_starts, dtype=np.int32), axis=1)
    else:
        actor_sims = np.empty((X_coh.shape[0], 0), dtype=np.float32)

    mu_a = np.zeros(len(actor_order), dtype=np.float32)
    std_a = np.ones(len(actor_order), dtype=np.float32)
    for j, a in enumerate(actor_order):
        bad_films = np.array([a in aset for aset in film_actor_sets], dtype=bool)
        imp_mask = ~bad_films[c_film_arr]
        if not np.any(imp_mask):
            continue
        sims = actor_sims[imp_mask, j]
        top = np.partition(sims, -cohort_n)[-cohort_n:] if sims.shape[0] > cohort_n else sims
        mu_a[j] = float(np.mean(top))
        std_a[j] = float(max(np.std(top), 0.04))
    return mu_a, std_a


def score_test_film(
    film: FilmRecord,
    X_proc: np.ndarray,
    protos: dict[str, np.ndarray],
    actor_order: list[str],
    mu_a: np.ndarray,
    std_a: np.ndarray,
    n_enroll_map: dict[str, int],
    proj_mat: np.ndarray | None = None,
    min_score_s: float = 8.0,
    tnorm_n: int = 80,
) -> ScoredFilmOutput:
    n_a = len(actor_order)
    mask = film.durations_s >= min_score_s
    if not np.any(mask) or n_a == 0:
        return ScoredFilmOutput(
            scores_max=np.full(n_a, -5.0, dtype=np.float32),
            scores_lse=np.full(n_a, -5.0, dtype=np.float32),
            raw_at_best=np.zeros(n_a, dtype=np.float32),
            qmf_features=np.zeros((n_a, 6), dtype=np.float32),
        )

    Xf = X_proc[mask]
    df = film.durations_s[mask]
    intras = film.intra_cos[mask]
    if proj_mat is not None:
        Xf = l2_normalize(Xf @ proj_mat)

    K_f = Xf.shape[0]
    raw = np.zeros((K_f, n_a), dtype=np.float32)
    for j, a in enumerate(actor_order):
        raw[:, j] = (Xf @ protos[a].T).max(axis=1)

    # T-norm per cluster over top-N enrolled actors
    if n_a >= 10:
        k_top = min(tnorm_n, n_a)
        top_vals = np.partition(raw, -k_top, axis=1)[:, -k_top:]
        mu_k = top_vals.mean(axis=1, keepdims=True)
        std_k = np.maximum(top_vals.std(axis=1, keepdims=True), 0.04)
        s_norm = 0.5 * ((raw - mu_a[None, :]) / std_a[None, :] + (raw - mu_k) / std_k)
    else:
        s_norm = (raw - mu_a[None, :]) / std_a[None, :]

    best_k = np.argmax(s_norm, axis=0)
    scores_max = s_norm[best_k, np.arange(n_a)]

    # Duration-weighted LSE aggregation
    tau = 0.5
    log_w = np.log(np.maximum(df, 1.0))[:, None]
    log_w -= logsumexp(log_w, axis=0)
    scores_lse = tau * logsumexp(s_norm / tau + log_w, axis=0)

    # Margin over 2nd best actor on the winning cluster k*
    if n_a >= 2:
        part = np.partition(s_norm, -2, axis=1)
        row_best = part[:, -1]
        row_second = part[:, -2]
        margins = np.array(
            [
                float(
                    s_norm[best_k[j], j]
                    - (
                        row_second[best_k[j]]
                        if s_norm[best_k[j], j] >= row_best[best_k[j]] - 1e-6
                        else row_best[best_k[j]]
                    )
                )
                for j in range(n_a)
            ],
            dtype=np.float32,
        )
    else:
        margins = np.zeros(n_a, dtype=np.float32)

    raw_best = raw[best_k, np.arange(n_a)]
    log_dur_best = np.log1p(df[best_k])
    intra_best = intras[best_k]
    log_nf = np.array([math.log1p(n_enroll_map.get(a, 1)) for a in actor_order], dtype=np.float32)
    qmf = np.column_stack([raw_best, scores_max, margins, log_dur_best, intra_best, log_nf]).astype(
        np.float32
    )

    return ScoredFilmOutput(
        scores_max=scores_max.astype(np.float32),
        scores_lse=scores_lse.astype(np.float32),
        raw_at_best=raw_best.astype(np.float32),
        qmf_features=qmf,
    )


# ---------------------------------------------------------------------------
# Metrics, Calibration, Splits, Negative Controls
# ---------------------------------------------------------------------------


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(
                float(labels[mask].mean()) - float(probs[mask].mean())
            )
    return float(ece)


def fpr_at_precision(scores: np.ndarray, labels: np.ndarray, target_prec: float) -> float:
    if len(scores) == 0 or labels.sum() == 0:
        return 1.0
    order = np.argsort(-scores)
    y = labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    n_neg = float((1 - labels).sum())
    if n_neg == 0:
        return 0.0
    valid = np.where((prec >= target_prec) & (tp >= 3))[0]
    if len(valid) == 0:
        return 1.0
    best_idx = valid[-1]
    return float(fp[best_idx] / n_neg)


def evaluate_predictions(
    film_scores: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    # each item: (scores (A,), y_true (A,), qmf_probs (A,) or None)
    n_full_cast: list[int],
) -> dict:
    aps = []
    p5s = []
    rprecs = []
    r15s = []
    all_s = []
    all_y = []
    all_p = []

    for (s, y, probs), _full_n in zip(film_scores, n_full_cast, strict=True):
        all_s.append(s)
        all_y.append(y)
        if probs is not None:
            all_p.append(probs)
        n_pos = int(y.sum())
        if n_pos == 0:
            continue
        order = np.argsort(-s)
        y_ord = y[order]
        aps.append(float(average_precision_score(y, s)))
        p5s.append(float(y_ord[: min(5, len(y_ord))].mean()))
        k_r = min(n_pos, len(y_ord))
        rprecs.append(float(y_ord[:k_r].mean()))
        r15s.append(float(y_ord[: min(15, len(y_ord))].sum() / n_pos))

    if not all_s:
        return {}
    S = np.concatenate(all_s)
    Y = np.concatenate(all_y)
    auc = float(roc_auc_score(Y, S)) if Y.sum() > 0 and (1 - Y).sum() > 0 else 0.5

    out = {
        "n_eval_films": len(aps),
        "mAP": float(np.mean(aps)) if aps else 0.0,
        "P@5": float(np.mean(p5s)) if p5s else 0.0,
        "R-Prec": float(np.mean(rprecs)) if rprecs else 0.0,
        "R@15": float(np.mean(r15s)) if r15s else 0.0,
        "ROC-AUC": auc,
        "FPR@P80": fpr_at_precision(S, Y, 0.80),
        "FPR@P90": fpr_at_precision(S, Y, 0.90),
    }

    if all_p:
        P = np.concatenate(all_p)
        out["ECE"] = compute_ece(P, Y)
        for thr in (0.85, 0.90, 0.95):
            sel = P >= thr
            cnt = int(sel.sum())
            prec = float(Y[sel].mean()) if cnt > 0 else float("nan")
            cov = float(Y[sel].sum() / max(1, int(Y.sum())))
            out[f"P@{thr:.2f}"] = prec
            out[f"Cov@{thr:.2f}"] = cov
            out[f"N@{thr:.2f}"] = cnt
    return out


def run_split_pipeline(
    train_films: list[FilmRecord],
    test_films: list[FilmRecord],
    prep_mode: str,
    method: str,
    min_films: int,
    min_enroll_s: float,
    min_score_s: float,
    min_intra_cos: float,
    nap_rank: int,
    score_agg: str = "max",
    cached_prep: tuple[Preprocessor, list[np.ndarray], list[np.ndarray]] | None = None,
    cached_anchors: tuple[dict[str, np.ndarray], dict[str, int]] | None = None,
    cached_sinkhorn: tuple[dict[str, np.ndarray], list, np.ndarray | None] | None = None,
) -> dict | None:
    if cached_prep is not None:
        prep, train_X, test_X = cached_prep
    else:
        prep = Preprocessor(mode=prep_mode, nap_rank=nap_rank, min_score_s=min_score_s).fit(
            train_films
        )
        train_X = [prep.transform_film(f) for f in train_films]
        test_X = [prep.transform_film(f) for f in test_films]

    if cached_anchors is not None:
        anchors, n_enroll_map = cached_anchors
    else:
        anchors, _, n_enroll_map = enroll_em_dd(
            train_films,
            train_X,
            min_films=min_films,
            min_enroll_s=min_enroll_s,
            min_intra_cos=min_intra_cos,
        )
    if len(anchors) < 3:
        return None
    actor_order = sorted(anchors.keys())

    prior = PriorModel().fit(train_films, actor_order)

    proj_mat: np.ndarray | None = None
    if method == "prior":
        protos = {a: v[None, :] for a, v in anchors.items()}
    elif method == "em_dd":
        protos = {a: v[None, :] for a, v in anchors.items()}
    elif method in ("sinkhorn", "sinkhorn_wccn", "metric_lda"):
        if cached_sinkhorn is not None:
            protos, high_conf, proj_mat = cached_sinkhorn
        else:
            use_wccn = method == "sinkhorn_wccn"
            protos, high_conf, proj_mat = enroll_sinkhorn_em(
                train_films,
                train_X,
                anchors,
                min_enroll_s=min_enroll_s,
                min_intra_cos=min_intra_cos,
                use_wccn=use_wccn,
            )
        if method == "metric_lda":
            protos, proj_mat = fit_film_disjoint_lda(high_conf, protos)
    else:
        raise ValueError(f"Unknown method: {method}")

    if method == "prior":
        per_film = []
        for f in test_films:
            ps = prior.score_film(f)
            fset = set(f.cast_ids)
            y = np.array([1 if a in fset else 0 for a in actor_order], dtype=np.int32)
            per_film.append((ps, y, None))
        return {
            "actor_order": actor_order,
            "per_film": per_film,
            "qmf": [],
            "protos": protos,
            "prep": prep,
            "proj_mat": None,
        }

    mu_a, std_a = fit_asnorm_stats(
        protos, actor_order, train_films, train_X, proj_mat, min_score_s=min_score_s
    )

    per_film = []
    qmf_list = []
    prior_list = []
    for f, Xt in zip(test_films, test_X, strict=True):
        out = score_test_film(
            f,
            Xt,
            protos,
            actor_order,
            mu_a,
            std_a,
            n_enroll_map,
            proj_mat=proj_mat,
            min_score_s=min_score_s,
        )
        s = out.scores_max if score_agg == "max" else out.scores_lse
        fset = set(f.cast_ids)
        y = np.array([1 if a in fset else 0 for a in actor_order], dtype=np.int32)
        per_film.append((s, y))
        qmf_list.append(out.qmf_features)
        prior_list.append(prior.score_film(f))

    return {
        "actor_order": actor_order,
        "per_film": per_film,
        "qmf": qmf_list,
        "prior_scores": prior_list,
        "protos": protos,
        "prep": prep,
        "proj_mat": proj_mat,
        "mu_a": mu_a,
        "std_a": std_a,
        "n_enroll_map": n_enroll_map,
    }


def make_cv_folds(films: list[FilmRecord], n_splits: int = 5, seed: int = 42):
    groups = np.array([f.title_id for f in films], dtype=np.int64)
    st_counts = Counter(f.studio for f in films)
    y_strat = np.array([f.studio if st_counts[f.studio] >= n_splits else "_other" for f in films])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(films)), y_strat, groups))


def evaluate_5fold_cv(
    films: list[FilmRecord],
    prep_mode: str,
    method: str,
    min_films: int,
    min_enroll_s: float,
    min_score_s: float,
    min_intra_cos: float,
    nap_rank: int,
    score_agg: str = "max",
    verify_dub: bool = False,
    seed: int = 42,
    prep_cache: dict | None = None,
    anchor_cache: dict | None = None,
    sinkhorn_cache: dict | None = None,
) -> dict:
    folds = make_cv_folds(films, n_splits=5, seed=seed)
    fold_outputs = []
    test_indices_per_fold = []

    for f_idx, (tr_idx, te_idx) in enumerate(folds):
        tr_films = [films[i] for i in tr_idx]
        te_films = [films[i] for i in te_idx]

        c_prep = None
        if prep_cache is not None:
            pk = (f_idx, prep_mode)
            if pk not in prep_cache:
                p_obj = Preprocessor(
                    mode=prep_mode, nap_rank=nap_rank, min_score_s=min_score_s
                ).fit(tr_films)
                prep_cache[pk] = (
                    p_obj,
                    [p_obj.transform_film(f) for f in tr_films],
                    [p_obj.transform_film(f) for f in te_films],
                )
            c_prep = prep_cache[pk]

        c_anc = None
        if anchor_cache is not None and c_prep is not None:
            ak = (f_idx, prep_mode, min_films)
            if ak not in anchor_cache:
                anc, _, nem = enroll_em_dd(
                    tr_films,
                    c_prep[1],
                    min_films=min_films,
                    min_enroll_s=min_enroll_s,
                    min_intra_cos=min_intra_cos,
                )
                anchor_cache[ak] = (anc, nem)
            c_anc = anchor_cache[ak]

        c_sink = None
        if (
            sinkhorn_cache is not None
            and c_prep is not None
            and c_anc is not None
            and method in ("sinkhorn", "metric_lda")
        ):
            sk = (f_idx, prep_mode, min_films)
            if sk not in sinkhorn_cache and len(c_anc[0]) >= 3:
                sinkhorn_cache[sk] = enroll_sinkhorn_em(
                    tr_films,
                    c_prep[1],
                    c_anc[0],
                    min_enroll_s=min_enroll_s,
                    min_intra_cos=min_intra_cos,
                    use_wccn=False,
                )
            c_sink = sinkhorn_cache.get(sk)

        res = run_split_pipeline(
            tr_films,
            te_films,
            prep_mode=prep_mode,
            method=method,
            min_films=min_films,
            min_enroll_s=min_enroll_s,
            min_score_s=min_score_s,
            min_intra_cos=min_intra_cos,
            nap_rank=nap_rank,
            score_agg=score_agg,
            cached_prep=c_prep,
            cached_anchors=c_anc,
            cached_sinkhorn=c_sink,
        )
        fold_outputs.append(res)
        test_indices_per_fold.append(te_idx)

    if method == "prior":
        all_pf = []
        all_fc = []
        for res, te_idx in zip(fold_outputs, test_indices_per_fold, strict=True):
            if res is None:
                continue
            for (s, y, _), fi in zip(res["per_film"], te_idx, strict=True):
                all_pf.append((s, y, None))
                all_fc.append(len(films[fi].cast_ids))
        return evaluate_predictions(all_pf, all_fc)

    valid_folds = [i for i, r in enumerate(fold_outputs) if r is not None]
    if not valid_folds:
        return {}

    fold_X = []
    fold_y = []
    for i in range(len(folds)):
        res = fold_outputs[i]
        if res is None:
            fold_X.append(np.empty((0, 6), dtype=np.float32))
            fold_y.append(np.empty(0, dtype=np.int32))
            continue
        X_f = np.vstack(res["qmf"])
        y_f = np.concatenate([y for _, y in res["per_film"]])
        fold_X.append(X_f)
        fold_y.append(y_f)

    all_pf = []
    all_fc = []
    unenrolled_probs_list = []
    verify_true_scores = []
    verify_imp_scores = []
    rng = np.random.default_rng(seed)

    studio_actor_pool: dict[str, list[str]] = defaultdict(list)
    for f in films:
        studio_actor_pool[f.studio].extend(f.cast_ids)
    studio_actor_pool = {st: sorted(set(v)) for st, v in studio_actor_pool.items()}

    for i in valid_folds:
        res = fold_outputs[i]
        assert res is not None
        te_idx = test_indices_per_fold[i]
        other_X = [fold_X[j] for j in valid_folds if j != i and len(fold_X[j]) > 0]
        other_y = [fold_y[j] for j in valid_folds if j != i and len(fold_y[j]) > 0]
        clf = None
        if other_X:
            X_cal = np.vstack(other_X)
            y_cal = np.concatenate(other_y)
            if y_cal.sum() >= 5 and (1 - y_cal).sum() >= 5:
                clf = LogisticRegression(max_iter=500)
                clf.fit(X_cal, y_cal)

        actor_order = res["actor_order"]
        a_to_idx = {a: idx for idx, a in enumerate(actor_order)}

        for (s, y), qmf, fi in zip(res["per_film"], res["qmf"], te_idx, strict=True):
            probs = clf.predict_proba(qmf)[:, 1] if clf is not None else None
            all_pf.append((s, y, probs))
            all_fc.append(len(films[fi].cast_ids))

            if y.sum() == 0 and probs is not None:
                unenrolled_probs_list.append(probs)

            if verify_dub and y.sum() >= 2:
                f = films[fi]
                true_idx = [a_to_idx[a] for a in f.cast_ids if a in a_to_idx]
                true_score = float(np.mean(s[true_idx]))
                pool = [
                    a
                    for a in studio_actor_pool.get(f.studio, [])
                    if a in a_to_idx and a not in set(f.cast_ids)
                ]
                if len(pool) < len(true_idx):
                    pool = [a for a in actor_order if a not in set(f.cast_ids)]
                if len(pool) >= len(true_idx):
                    imp_actors = rng.choice(pool, size=len(true_idx), replace=False)
                    imp_idx = [a_to_idx[a] for a in imp_actors]
                    verify_true_scores.append(true_score)
                    verify_imp_scores.append(float(np.mean(s[imp_idx])))

    metrics = evaluate_predictions(all_pf, all_fc)
    if verify_dub and verify_true_scores:
        vy = np.array([1] * len(verify_true_scores) + [0] * len(verify_imp_scores))
        vs = np.array(verify_true_scores + verify_imp_scores)
        metrics["verify_dub_AUC"] = float(roc_auc_score(vy, vs))
        metrics["verify_dub_Acc"] = float(
            np.mean(np.array(verify_true_scores) > np.array(verify_imp_scores))
        )
        metrics["verify_dub_n"] = len(verify_true_scores)
    if unenrolled_probs_list:
        up = np.concatenate(unenrolled_probs_list)
        metrics["unenrolled_films_n"] = len(unenrolled_probs_list)
        metrics["unenrolled_FPR@P90"] = float((up >= 0.90).mean())
    return metrics


def evaluate_multi_dub_control(
    films: list[FilmRecord],
    prep_mode: str = "nap",
    min_score_s: float = 8.0,
    nap_rank: int = 12,
    seed: int = 42,
) -> dict:
    """Negative control on multi-dub pairs (same title_id, different dubs).

    Checks whether shared original music/SFX causes higher cross-film cluster
    similarity or false actor transfer compared to random disjoint-cast pairs.
    """
    by_title: dict[int, list[FilmRecord]] = defaultdict(list)
    for f in films:
        by_title[f.title_id].append(f)
    pairs = []
    for _tid, flist in by_title.items():
        if len(flist) >= 2:
            for i in range(len(flist)):
                for j in range(i + 1, len(flist)):
                    pairs.append((flist[i], flist[j]))

    if not pairs:
        return {"n_pairs": 0}

    prep = Preprocessor(mode=prep_mode, nap_rank=nap_rank, min_score_s=min_score_s).fit(films)
    rng = np.random.default_rng(seed)

    pair_sims = []
    rand_sims = []
    diff_cast_pairs = 0
    for f1, f2 in pairs:
        m1 = f1.durations_s >= min_score_s
        m2 = f2.durations_s >= min_score_s
        if not np.any(m1) or not np.any(m2):
            continue
        X1 = prep.transform_film(f1)[m1]
        X2 = prep.transform_film(f2)[m2]
        overlap = len(set(f1.cast_ids) & set(f2.cast_ids))
        if overlap == 0:
            diff_cast_pairs += 1
        sim_mat = X1 @ X2.T
        pair_sims.append(float(sim_mat.max()))

        # Compare against a random disjoint-cast film
        for _ in range(20):
            fr = films[int(rng.integers(0, len(films)))]
            if fr.title_id == f1.title_id or (set(fr.cast_ids) & set(f1.cast_ids)):
                continue
            mr = fr.durations_s >= min_score_s
            if np.any(mr):
                Xr = prep.transform_film(fr)[mr]
                rand_sims.append(float((X1 @ Xr.T).max()))
                break

    return {
        "n_pairs": len(pair_sims),
        "n_disjoint_cast_pairs": diff_cast_pairs,
        "multi_dub_mean_max_cos": float(np.mean(pair_sims)) if pair_sims else 0.0,
        "random_disjoint_mean_max_cos": float(np.mean(rand_sims)) if rand_sims else 0.0,
        "leakage_delta": float(np.mean(pair_sims) - np.mean(rand_sims))
        if pair_sims and rand_sims
        else 0.0,
    }


def _fmt_row(name: str, m: dict, base: dict | None = None) -> str:
    if not m:
        return f"  {name:32s} | (insufficient enrolled actors/films)"
    dm = (m["mAP"] - base["mAP"]) if base else 0.0
    da = (m["ROC-AUC"] - base["ROC-AUC"]) if base else 0.0
    lift = f"(+{dm:.3f}/+{da:.3f})" if base else "              "
    ece_s = f"{m['ECE']:.3f}" if "ECE" in m else "  n/a"
    p85 = (
        f"{m.get('P@0.85', float('nan')):.2f}/{m.get('Cov@0.85', float('nan')):.2f}"
        if "P@0.85" in m
        else " n/a "
    )
    p90 = (
        f"{m.get('P@0.90', float('nan')):.2f}/{m.get('Cov@0.90', float('nan')):.2f}"
        if "P@0.90" in m
        else " n/a "
    )
    p95 = (
        f"{m.get('P@0.95', float('nan')):.2f}/{m.get('Cov@0.95', float('nan')):.2f}"
        if "P@0.95" in m
        else " n/a "
    )
    ufpr = f" uFPR90={m['unenrolled_FPR@P90']:.4f}" if "unenrolled_FPR@P90" in m else ""
    return (
        f"  {name:32s} | mAP={m['mAP']:.3f} P@5={m['P@5']:.3f} R-Pr={m['R-Prec']:.3f} "
        f"R@15={m['R@15']:.3f} AUC={m['ROC-AUC']:.3f} {lift} | "
        f"FPR80/90={m['FPR@P80']:.4f}/{m['FPR@P90']:.4f}{ufpr} "
        f"ECE={ece_s} P85={p85} P90={p90} P95={p95}"
    )


def run_benchmark(
    films: list[FilmRecord],
    min_enroll_s: float = 15.0,
    min_score_s: float = 8.0,
    min_intra_cos: float = 0.0,
    nap_rank: int = 12,
    verify_dub: bool = False,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    print(
        f"Dataset: {len(films)} films, {sum(len(f.embeddings) for f in films)} clusters", flush=True
    )
    results: dict = {}
    prep_cache: dict = {}
    anchor_cache: dict = {}
    sinkhorn_cache: dict = {}

    for min_f in (3, 5):
        print(f"\n=== 5-Fold Title-Grouped CV (min_enroll_films >= {min_f}) ===", flush=True)
        base = evaluate_5fold_cv(
            films,
            "raw",
            "prior",
            min_f,
            min_enroll_s,
            min_score_s,
            min_intra_cos,
            nap_rank,
            seed=seed,
            prep_cache=prep_cache,
            anchor_cache=anchor_cache,
            sinkhorn_cache=sinkhorn_cache,
        )
        print(_fmt_row("Prior (studio+year+/-3)", base), flush=True)
        configs = [
            ("EM-DD | raw", "raw", "em_dd", "max"),
            ("EM-DD | global_center", "global_center", "em_dd", "max"),
            ("EM-DD | film_center", "film_center", "em_dd", "max"),
            ("EM-DD | NAP", "nap", "em_dd", "max"),
            ("Sinkhorn-EM | global_center", "global_center", "sinkhorn", "max"),
            ("Sinkhorn-EM | NAP", "nap", "sinkhorn", "max"),
            ("Sinkhorn-EM | NAP (LSE agg)", "nap", "sinkhorn", "lse"),
            ("Sinkhorn-EM + WCCN | NAP", "nap", "sinkhorn_wccn", "max"),
            ("Film-Disjoint LDA | NAP", "nap", "metric_lda", "max"),
        ]
        cv_res = {"prior": base}
        for label, prep_m, meth, agg in configs:
            m = evaluate_5fold_cv(
                films,
                prep_m,
                meth,
                min_f,
                min_enroll_s,
                min_score_s,
                min_intra_cos,
                nap_rank,
                score_agg=agg,
                verify_dub=verify_dub,
                seed=seed,
                prep_cache=prep_cache,
                anchor_cache=anchor_cache,
                sinkhorn_cache=sinkhorn_cache,
            )
            cv_res[label] = m
            print(_fmt_row(label, m, base), flush=True)
            if verify_dub and "verify_dub_AUC" in m:
                print(
                    f"      -> Closed-set Dub Verification (n={m['verify_dub_n']}): "
                    f"ROC-AUC={m['verify_dub_AUC']:.3f}, Pairwise-Acc={m['verify_dub_Acc']:.3f}",
                    flush=True,
                )
        results[f"cv_min{min_f}"] = cv_res

    # Cross-Studio Holdout: train ONLY on jess, test on non-jess
    print("\n=== Cross-Studio Holdout (Train: jess -> Test: non-jess) ===")
    jess_tr = [f for f in films if "jess" in f.studio]
    non_jess_te = [f for f in films if "jess" not in f.studio]
    if len(jess_tr) >= 15 and len(non_jess_te) >= 10:
        for meth, prep_m, label in [
            ("prior", "raw", "Prior (studio+year+/-3)"),
            ("em_dd", "global_center", "EM-DD | global_center"),
            ("sinkhorn", "nap", "Sinkhorn-EM | NAP"),
            ("metric_lda", "nap", "Film-Disjoint LDA | NAP"),
        ]:
            res = run_split_pipeline(
                jess_tr,
                non_jess_te,
                prep_m,
                meth,
                3,
                min_enroll_s,
                min_score_s,
                min_intra_cos,
                nap_rank,
            )
            if res:
                pf = [
                    (s, y, None) if len(t) == 2 else t for t in res["per_film"] for s, y in [t[:2]]
                ]
                m = evaluate_predictions(pf, [len(f.cast_ids) for f in non_jess_te])
                if meth == "prior":
                    xs_base = m
                    print(_fmt_row(label, m))
                else:
                    print(_fmt_row(label, m, xs_base))
                results.setdefault("cross_studio", {})[label] = m
    else:
        print(f"  Skipped (jess={len(jess_tr)}, non-jess={len(non_jess_te)})")

    # Cross-Era Holdout: train >= 2000, test < 2000
    print("\n=== Cross-Era Holdout (Train: >=2000 -> Test: <2000) ===")
    era_tr = [f for f in films if f.year is not None and f.year >= 2000]
    era_te = [f for f in films if f.year is not None and f.year < 2000]
    if len(era_tr) >= 15 and len(era_te) >= 10:
        for meth, prep_m, label in [
            ("prior", "raw", "Prior (studio+year+/-3)"),
            ("em_dd", "global_center", "EM-DD | global_center"),
            ("sinkhorn", "nap", "Sinkhorn-EM | NAP"),
            ("metric_lda", "nap", "Film-Disjoint LDA | NAP"),
        ]:
            res = run_split_pipeline(
                era_tr, era_te, prep_m, meth, 3, min_enroll_s, min_score_s, min_intra_cos, nap_rank
            )
            if res:
                pf = [(t[0], t[1], None) for t in res["per_film"]]
                m = evaluate_predictions(pf, [len(f.cast_ids) for f in era_te])
                if meth == "prior":
                    xe_base = m
                    print(_fmt_row(label, m))
                else:
                    print(_fmt_row(label, m, xe_base))
                results.setdefault("cross_era", {})[label] = m
    else:
        print(f"  Skipped (>=2000: {len(era_tr)}, <2000: {len(era_te)})")

    # Multi-Dub Negative Control
    print("\n=== Multi-Dub Negative Control ===")
    md_raw = evaluate_multi_dub_control(films, "global_center", min_score_s, nap_rank, seed)
    md_nap = evaluate_multi_dub_control(films, "nap", min_score_s, nap_rank, seed)
    print(f"  global_center: {md_raw}")
    print(f"  NAP:           {md_nap}")
    results["multi_dub_control"] = {"global_center": md_raw, "nap": md_nap}
    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Weakly-supervised voice enrollment & evaluation harness"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Cluster model directory name under phase0/clusters/",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--clusters-dir", type=Path, default=DEFAULT_CLUSTERS_DIR)
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run self-test with synthetic clusters on real DB cast graph",
    )
    parser.add_argument(
        "--db", type=Path, default=DEFAULT_DB, help="Read-only catalog.db path for --synthetic-test"
    )
    parser.add_argument(
        "--verify-dub", action="store_true", help="Run closed-set dub verification AUC check"
    )
    parser.add_argument("--min-enroll-s", type=float, default=15.0)
    parser.add_argument("--min-score-s", type=float, default=8.0)
    parser.add_argument("--min-intra-cos", type=float, default=0.0)
    parser.add_argument("--nap-rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.synthetic_test:
        print(f"Generating synthetic dataset on real cast graph from {args.db} ...")
        films = generate_synthetic_dataset(args.db, seed=args.seed)
        results = run_benchmark(
            films,
            min_enroll_s=args.min_enroll_s,
            min_score_s=args.min_score_s,
            min_intra_cos=args.min_intra_cos,
            nap_rank=args.nap_rank,
            verify_dub=True,
            seed=args.seed,
        )
    else:
        if not args.model:
            parser.error("--model is required unless --synthetic-test is passed")
        films = load_manifest_and_clusters(args.manifest, args.clusters_dir, args.model)
        results = run_benchmark(
            films,
            min_enroll_s=args.min_enroll_s,
            min_score_s=args.min_score_s,
            min_intra_cos=args.min_intra_cos,
            nap_rank=args.nap_rank,
            verify_dub=args.verify_dub,
            seed=args.seed,
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
