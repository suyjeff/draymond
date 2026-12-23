"""Score DARKO's forecasts the way we score ours. Usage: python src/darko.py   (after src/players.py)

DARKO is by Kostya Medvedovsky. DPM is its forecast of what a player adds per 100 possessions, and the leaderboard for a
past season shows each player as he stood before his team's opening game: https://www.darko.app/about
Its CSV button gives one file per season. Save each as data/raw/darko/<year the season starts>.csv from
https://www.darko.app/?season=<year it ends>.

What to keep in mind: those past ratings come from the DARKO of today, which may have been tuned on seasons we ask it to
forecast. It also knows a rookie's draft slot and height, where ours gives every newcomer the same start.
The rules for the comparison are in settings.py.
"""
import numpy as np
import pandas as pd

import settings
from fetch import RAW
from ratings import ROOT, lineup_sums
from stage3 import compare

OUT = ROOT / "data" / "forecast"


def ratings(y):
    """Offense and defense by player id. Higher is better for both."""
    t = pd.read_csv(RAW / "darko" / f"{y}.csv", encoding="utf-8-sig").set_index("NBA ID")
    return t[["ODPM", "DDPM", "DPM"]].astype(float).set_axis(["off", "def", "total"], axis=1)


def features(s, r):
    """One row per possession: home edge, five ratings against five, and how many players on each side have none."""
    r = r.reindex(s.players)
    a, b = lineup_sums(s, np.c_[r["off"].fillna(0), r["def"].fillna(0), r.total.isna()])
    return np.c_[s.home, a[:, 0], -b[:, 1], a[:, 2], -b[:, 2]]


def learn(parts, face):
    """Least squares over earlier seasons, each with its own scoring average. `face` holds DARKO's points at exactly 1."""
    A, c = sum(p[0] for p in parts), sum(p[1] for p in parts)
    if not face:
        return np.linalg.lstsq(A, c, rcond=None)[0]
    coef, free = np.array([0, 1.0, 1.0, 0, 0]), [0, 3, 4]
    coef[free] = np.linalg.lstsq(A[np.ix_(free, free)], c[free] - A[np.ix_(free, [1, 2])].sum(1), rcond=None)[0]
    return coef


def misses(season, rated, targets, face=False):
    """Points minus forecast for every possession of each target season, learned only from the seasons before it."""
    parts, out = [], {}
    for T in range(settings.DARKO[0], max(targets) + 1):
        X, y = features(season[T], rated[T]), season[T].pts
        if T in targets:
            out[T] = y - season[T - 1].pts.mean() - X @ learn(parts, face)
        Z, z = X - X.mean(0), y - y.mean()
        parts.append((Z.T @ Z, Z.T @ z))
    return out


def players():
    """Who counts as a regular, who moved and who is an outlier: the same rows our own tests used."""
    keep = ["season", "player", "team", "poss", "prev_poss", "gap", "stayed", "moved"]
    return pd.concat([pd.read_parquet(OUT / f"{f}.parquet")[keep] for f in ("players", "exam_players")])


if __name__ == "__main__":
    from players import run_all
    H, runs = run_all()
    targets = list(settings.DARKO)[1:]
    rated = {T: ratings(T) for T in settings.DARKO}
    ours = {T: runs[T]["miss"] for T in targets}
    theirs = misses(H.season, rated, targets)
    models = {"ours": ours, "DARKO": theirs, "DARKO at face value": misses(H.season, rated, targets, face=True),
              "the average of both": {T: (ours[T] + theirs[T]) / 2 for T in targets}}
    done = {name: {T: H.summarize(T, m[T]) for T in targets} for name, m in models.items()}
    base, log = players(), []
    for span, seasons in {"exam seasons": list(settings.EXAM), "2016-17 on": targets}.items():
        total = lambda name: tuple(pd.concat([done[name][T][i] for T in seasons]) for i in (0, 1))
        for name in list(models)[1:]:
            log.append(compare(total(name), total("ours"), base).assign(span=span, against=name))
            print(f"\n{span}: {name} (before) against ours (after). A positive gain means ours missed by less\n" + log[-1].drop(columns=["span", "against"]).round(3).to_string(index=False))
    pd.concat(log).to_parquet(OUT / "darko.parquet")
