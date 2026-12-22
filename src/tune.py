"""Choose the baselines' settings on 2012-13 to 2014-15 only. Usage: python src/tune.py

Rate players on half of a season's games, then score the ratings on the other half. The winners are copied
into settings.py by hand, so a rerun can't quietly change the model.
"""
import itertools
import numpy as np

import settings
from model import padded, shot_table
from ratings import Season, box, box_weights, ridge

LAMS = [1000, 2000, 4000, 8000, 16000, 32000]
PADS = [0, 100, 300, 1000, 3000]


def pieces(s, h):
    X, y = s.design(s.half == h), s.pts[s.half == h]
    return (X.T @ X).toarray(), X.T @ y, y @ y, len(y)


def error(b, piece):
    """Mean squared error on the other half. The scoring average and home edge are refit there, for every method alike."""
    A, c, yy, n = piece
    r = c - A[:, 2:] @ b[2:]
    a = np.linalg.solve(A[:2, :2], r[:2])
    b = np.r_[a, b[2:]]
    return (yy - 2 * b @ c + b @ A @ b) / n


def fit(piece, lam, m, prior=None):
    A, c = piece[0].copy(), piece[1]
    p = np.zeros(2 + 2 * m) if prior is None else np.r_[0, 0, prior[0], prior[1]]
    pen = np.r_[0, 0, np.full(m, lam[0]), np.full(m, lam[1])]
    A[np.diag_indices_from(A)] += pen
    return p + np.linalg.solve(A, c - piece[0] @ p)


def shooting(kind, pads=(0, 10, 25, 50, 100, 150, 200, 300, 400, 600, 1000)):
    """How much to pad a shooter's record: how far off each choice is on his next season's shots."""
    by = {y: shot_table(y).query("kind == @kind").groupby("player").good.agg(["sum", "count"]) for y in settings.TUNE}
    out = {}
    for pad in pads:
        miss = n = 0
        for y in settings.TUNE[:-1]:
            t = by[y + 1].join(padded(by[y]["sum"], by[y]["count"], pad).rename("p"), how="inner")
            miss += (t["sum"] * (1 - t.p) ** 2 + (t["count"] - t["sum"]) * t.p ** 2).sum()
            n += t["count"].sum()
        out[pad] = miss / n
    return out


if __name__ == "__main__":
    for kind in "3F":
        t = shooting(kind)
        print("shooting record padding,", {"3": "threes", "F": "free throws"}[kind], min(t, key=t.get), flush=True)
    S = [Season(y) for y in settings.TUNE]
    P = {(s.y, h): pieces(s, h) for s in S for h in (0, 1)}
    cases = [(s, h) for s in S for h in (0, 1)]
    show = lambda name, t: print(name, *[f"\n   {v:.3f}  {k}" for k, v in sorted(t.items(), key=lambda kv: kv[1])[:4]])
    none = np.mean([error(np.zeros(2 + 2 * len(s.players)), P[s.y, 1 - h]) for s, h in cases])
    gain = lambda f: none - np.mean([error(f(s, h), P[s.y, 1 - h]) for s, h in cases])
    show("RAPM penalty (offense, defense), gain over rating everyone average", {k: -gain(lambda s, h: fit(P[s.y, h], k, len(s.players))) for k in itertools.product(LAMS, LAMS)})
    W = {(s.y, p): box_weights([t for t in S if t is not s], p) for s in S for p in PADS}

    def boxed(s, h, p):
        F = s.rates((h,), p)
        return F @ W[s.y, p][0], F @ W[s.y, p][1]

    show("box padding", {p: -gain(lambda s, h: np.r_[0, 0, np.concatenate(boxed(s, h, p))]) for p in PADS})
    show("blend (padding, penalty)", {(p, k): -gain(lambda s, h: fit(P[s.y, h], k, len(s.players), boxed(s, h, p))) for p in PADS for k in itertools.product(LAMS, LAMS)})
