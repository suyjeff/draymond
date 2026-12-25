"""How wide a player's 80% range should be. Usage: python src/ranges.py
(after src/newcomers.py; saves each season's sizes, about half a minute)

A range covers how far his team lands from the forecast with him on the floor. A miss has two parts: luck from game to
game, which shrinks the more he plays, and a season-long surprise, which doesn't. Both are sized on the regulars of all earlier
seasons, for a bell curve. Three ways to size them better were tried and dropped: docs/stages.md, stage 8.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import settings
from ratings import ROOT

OUT = ROOT / "data" / "forecast"
SAVED = ROOT / "reference" / "levers" / f"{settings.TRACKED}_ranges.csv"    # the season being played: saved once, in git
WIDE = norm.ppf((1 + settings.RANGE) / 2)                        # how many standard deviations an 80% range reaches each way


@dataclass(frozen=True)
class Size:
    """The parts of a miss, as variances per 100 possessions."""
    season: float                   # what stays however much he plays
    luck: float                     # luck, for a player with one possession


def half(poss, size):
    """Half the width of an 80% range, in points per 100."""
    return WIDE * np.sqrt(size.season + size.luck / np.asarray(poss, float))


def fit(P, T):
    """Sizes for season T from the misses of the regulars in the seasons before it."""
    P = P[(P.season < T) & P.regular]
    x, n = P.miss.to_numpy() ** 2, P.poss.to_numpy(float)
    parts = lambda v: np.exp(v) * [1, 1e4]

    def loss(v):
        season, luck = parts(v)
        size = season + luck / n
        return (np.log(size) + x / size).sum()

    best = minimize(loss, np.full(2, np.log(np.average(x) / 2)), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-7))
    if not best.success:
        raise RuntimeError(f"ranges for {T}: {best.message}")
    return Size(*map(float, parts(best.x)))


def misses():
    """Every player's miss in each season forecast."""
    from players import run_all
    H, runs = run_all()
    P = []
    for T in sorted(runs):
        s, was = H.season[T], H.season[T - 1]
        p = H.summarize(T, runs[T]["miss"])[1].assign(poss=s.poss)
        P.append(p.assign(regular=(p.poss >= settings.REGULAR) & (p.player.map(pd.Series(was.poss, index=was.players)).fillna(0) >= settings.REGULAR)))
    return pd.concat(P, ignore_index=True)


def save(P):
    """The sizes for every season, and this season's in git. A saved size is never remade."""
    rows = pd.DataFrame([{"season": T, **{f"{k}_part": v for k, v in asdict(fit(P, T)).items()}} for T in range(settings.FORECAST[0] + 1, settings.TRACKED + 1)])
    now = rows[rows.season == settings.TRACKED]
    if SAVED.exists() and not np.allclose(pd.read_csv(SAVED)[list(now)], now, rtol=1e-3, atol=1e-3):
        raise SystemExit("These settings or data give other ranges than the ones saved for this season, and those are never remade. Nothing was changed.")
    if not SAVED.exists():
        now.to_csv(SAVED, index=False, float_format="%.6f")
    rows.to_parquet(OUT / "stage8_sizes.parquet")


def saved(T, file=None):
    """The sizes for season T, or None if no earlier season was forecast."""
    t = pd.read_parquet(OUT / "stage8_sizes.parquet") if file is None else pd.read_csv(file)
    t = t[t.season == T]
    return Size(*t[["season_part", "luck_part"]].iloc[0]) if len(t) else None


if __name__ == "__main__":
    P = misses()
    P.to_parquet(OUT / "range_misses.parquet")
    save(P)
    P = P[P.regular & (P.season > settings.FORECAST[0])]
    P = P.assign(half=pd.concat([pd.Series(half(t.poss, saved(T)), t.index) for T, t in P.groupby("season")]))
    print("regulars inside, by season:", {int(T): f"{(t.miss.abs() <= t.half).mean():.0%}" for T, t in P.groupby("season")}, f"together {(P.miss.abs() <= P.half).mean():.0%}")
    print("half of this season's range for a typical regular:", round(float(half(P.poss.median(), saved(settings.TRACKED))), 2))
