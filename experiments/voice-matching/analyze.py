"""How well voiceprints tell characters apart within a film, and actors apart across films."""

import json
import sys
from collections import Counter, defaultdict

import numpy as np
from align import W
from scipy.cluster.hierarchy import fcluster, linkage

MODEL = sys.argv[1] if len(sys.argv) > 1 else "wespeaker"
CENTER = "center" in sys.argv
# Character (as the subtitles name them) -> Albanian voice, from the archive's roles.
from cast import ACTOR  # noqa: E402

FILMS = list(ACTOR)


def load(f):
    lines = json.load(open(W / f"{f}.lines.json"))
    emb = np.load(W / f"{f}.{MODEL}.emb.npy")
    if CENTER:
        emb = emb - emb.mean(0)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return lines, emb


def clusters(emb, t):
    z = linkage(emb, method="average", metric="cosine")
    return fcluster(z, t=t, criterion="distance")


print(f"=== model {MODEL}")
data = {f: load(f) for f in FILMS}

# 1. Within a film: leave-one-out, does a labelled line's voice pick its own character?
print("\n1. Within each film: name a labelled line from the other labelled lines' voices")
for f, (lines, emb) in data.items():
    lab = [(i, ln["who"]) for i, ln in enumerate(lines) if ln["who"] in ACTOR[f]]
    idx = np.array([i for i, _ in lab])
    who = [w for _, w in lab]
    right = right_actor = 0
    for k, (i, w) in enumerate(lab):
        others = [j for j in range(len(lab)) if j != k]
        # centroid of each character from the other labelled lines
        by = defaultdict(list)
        for j in others:
            by[who[j]].append(emb[idx[j]])
        cents = {c: np.mean(v, 0) / np.linalg.norm(np.mean(v, 0)) for c, v in by.items()}
        guess = max(cents, key=lambda c: emb[i] @ cents[c])
        right += guess == w
        right_actor += ACTOR[f][guess] == ACTOR[f][w]
    chance = max(Counter(who).values()) / len(who)
    print(f"  {f:9} {len(lab):3} lines: character right {right / len(lab):.0%}  "
          f"(always guessing the commonest: {chance:.0%})")

# 2. Within a film: group all lines into voices, then name each voice by its labelled lines.
print("\n2. Within each film: group every line into voices, name voices from the labels")
for f, (lines, emb) in data.items():
    for t in (0.5, 0.6, 0.7):
        cl = clusters(emb, t)
        sizes = Counter(cl)
        big = [c for c, n in sizes.items() if n >= 15]
        named = defaultdict(Counter)
        for ln, c in zip(lines, cl, strict=True):
            if ln["who"] in ACTOR[f]:
                named[c][ln["who"]] += 1
        pure = sum(v.most_common(1)[0][1] for v in named.values())
        total = sum(sum(v.values()) for v in named.values())
        cover = sum(sizes[c] for c in named) / len(lines)
        print(f"  {f:9} cut {t}: {len(big):2} voices with 15+ lines, labels agree within a voice "
              f"{pure / total:.0%}, lines in a named voice {cover:.0%}")

# 3. Across films: an actor's voiceprint from one film, find them in another.
print("\n3. Across films: actor voiceprints from other films, matched to this film's characters")
prints = {}
for f, (lines, emb) in data.items():
    by = defaultdict(list)
    for ln, e in zip(lines, emb, strict=True):
        if ln["who"] in ACTOR[f]:
            by[ACTOR[f][ln["who"]]].append(e)
    for a, v in by.items():
        if len(v) >= 3:
            m = np.mean(v, 0)
            prints[(f, a)] = m / np.linalg.norm(m)
for f, (lines, emb) in data.items():
    others = {a: p for (g, a), p in prints.items() if g != f}
    # several films can give one actor: average them
    acc = defaultdict(list)
    for (g, a), p in prints.items():
        if g != f:
            acc[a].append(p)
    others = {a: np.mean(v, 0) / np.linalg.norm(np.mean(v, 0)) for a, v in acc.items()}
    by = defaultdict(list)
    for ln, e in zip(lines, emb, strict=True):
        if ln["who"] in ACTOR[f]:
            by[ln["who"]].append(e)
    for ch, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        if len(v) < 3:
            continue
        m = np.mean(v, 0)
        m /= np.linalg.norm(m)
        sims = sorted(((float(m @ p), a) for a, p in others.items()), reverse=True)
        truth = ACTOR[f][ch]
        known = truth in others
        top = sims[0]
        mark = ("RIGHT" if top[1] == truth else "wrong") if known else "(actor not in other films)"
        print(f"  {f:9} {ch:13} -> {top[1]:16} {top[0]:.2f}  next {sims[1][1]:16} {sims[1][0]:.2f}"
              f"  truth {truth:16} {mark}")
print(f"\n  actors with prints: {sorted({a for _, a in prints})}")
