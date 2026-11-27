"""Within one film: can a labelled line's voice name its character? (leave-one-out)

usage: loo.py FILM EMBFILE [LINESFILE]
"""

import json
import sys
from collections import Counter, defaultdict

import numpy as np
from align import W
from cast import ACTOR

f, ef = sys.argv[1], sys.argv[2]
lines = json.load(open(W / (sys.argv[3] if len(sys.argv) > 3 else f"{f}.lines.json")))
E = np.load(W / ef)
for center in (False, True):
    emb = E - E.mean(0) if center else E.copy()
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    lab = [(i, ln["who"]) for i, ln in enumerate(lines) if ln["who"] in ACTOR[f]]
    keep = {w for w, n in Counter(w for _, w in lab).items() if n >= 3}
    lab = [(i, w) for i, w in lab if w in keep]
    right = 0
    for k, (i, w) in enumerate(lab):
        by = defaultdict(list)
        for j, (i2, w2) in enumerate(lab):
            if j != k:
                by[w2].append(emb[i2])
        cents = {c: np.mean(v, 0) for c, v in by.items()}
        right += max(cents, key=lambda c: emb[i] @ cents[c] / np.linalg.norm(cents[c])) == w
    chance = max(Counter(w for _, w in lab).values()) / len(lab)
    # same character vs different character similarity
    same, diff = [], []
    for a in range(len(lab)):
        for b in range(a + 1, len(lab)):
            s = float(emb[lab[a][0]] @ emb[lab[b][0]])
            (same if lab[a][1] == lab[b][1] else diff).append(s)
    print(f"{f} {ef} centered={center}: {len(lab)} lines, {len(keep)} characters, "
          f"right {right / len(lab):.0%} (chance {chance:.0%}); "
          f"same-character sim {np.mean(same):.2f} vs different {np.mean(diff):.2f}")
