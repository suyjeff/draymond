"""How fast does each box-score stat go stale? Usage: python src/fades.py

For each stat, past seasons are combined with a fade (0.3 means the season before last counts 30% as much as last season,
the one before that 9%), and the fade that best forecasts the same stat next season wins. Only seasons used while building.
Shooting is split into how often and how well, because DARKO (https://www.darko.app/about) fades the first fast and the
second slowly. This looks at each stat alone. It says nothing about points, so it informs the fades but doesn't pick them.
"""
import numpy as np
import pandas as pd

import settings
from ratings import STATS, Season

FADES = np.arange(0, 1.01, .05)
# how often: a count per 100 possessions. how well: makes per try, padded with tries at the league's rate
COUNTS = {"twos tried": ["fg2m", "fg2x"], "threes tried": ["fg3m", "fg3x"], "free throws tried": ["ftm", "ftx"], **{STATS[k]: [k] for k in ["orb", "drb", "ast", "stl", "blk", "tov", "pf"]}}
SHOTS = {"two-point %": (["fg2m"], ["fg2m", "fg2x"], 100), "three-point %": (["fg3m"], ["fg3m", "fg3x"], 250), "free-throw %": (["ftm"], ["ftm", "ftx"], 50)}
# DARKO's published half-lives, turned into the same scale: half-life h seasons fades a season-old number to 0.5 ** (1 / h)
DARKO = {"threes tried": 13 / 82, "assists": 24 / 82, "blocks": 41 / 82, "defensive rebounds": 46 / 82, "offensive rebounds": 54 / 82, "steals": 75 / 82,
         "turnovers": 1.1, "free-throw %": 1.4, "three-point %": 1.5}


def lines(years):
    """{stat: {season: (total above the league's rate, tries, padding)}}, tries being possessions for the counts."""
    out = {k: {} for k in [*COUNTS, *SHOTS]}
    for y in years:
        s = Season(y)
        tot, poss = pd.DataFrame(sum(s.box), index=s.players, columns=list(STATS)), pd.Series(sum(s.box_poss), index=s.players)
        for k, cols in COUNTS.items():
            x = tot[cols].sum(axis=1)
            out[k][y] = x - x.sum() / poss.sum() * poss, poss, settings.BOX_PAD
        for k, (made, tried, pad) in SHOTS.items():
            x, n = tot[made].sum(axis=1), tot[tried].sum(axis=1)
            out[k][y] = x - x.sum() / n.sum() * n, n, pad
    return out


def errors(L, targets):
    """Share of next season's spread left unexplained at every fade, one row per target season, with its weight."""
    out = np.zeros((len(targets), len(FADES), 3))
    for i, T in enumerate(targets):
        now, n, pad = L[T]
        for j, f in enumerate(FADES):
            x, tries = (sum(f ** (T - 1 - y) * L[y][c].reindex(now.index, fill_value=0) for y in L if y < T) for c in (0, 1))
            keep = (n > 0) & (L[T - 1][1].reindex(now.index, fill_value=0) > 0)
            a, b, w = (x / (tries + pad))[keep], (now / n)[keep], n[keep]
            out[i, j] = (w * a * b).sum(), (w * a * a).sum(), (w * b * b).sum()
    return out


def left(e):
    ab, aa, bb = np.moveaxis(e.sum(0), -1, 0)
    return 1 - ab ** 2 / (aa * bb)


if __name__ == "__main__":
    L = lines(range(settings.TUNE[0], settings.FORECAST[-1] + 1))
    targets, r, rows = range(settings.TUNE[0] + 3, settings.FORECAST[-1] + 1), np.random.default_rng(0), []
    for k in L:
        e = errors(L[k], targets)
        again = [FADES[left(e[r.integers(0, len(e), len(e))]).argmin()] for _ in range(500)]       # other draws of the seasons
        now = left(e)
        rows.append({"stat": k, "best fade": FADES[now.argmin()], "low": np.quantile(again, .1), "high": np.quantile(again, .9),
                     "DARKO's": .5 ** (1 / DARKO[k]) if k in DARKO else np.nan, "missed at best": now.min(), "missed at 0.2": now[4]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
