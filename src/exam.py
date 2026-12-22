"""The final exam: the frozen model on seasons it has never forecast. Usage: python src/exam.py [--rehearse]

The rules are in settings.py. --rehearse runs the same steps on the last three seasons used while building, with the
model as it stood before them, to check the code without touching the exam seasons. The real thing runs once.

Ranges: a player's forecast says what his team's margin should be with him on the floor, given the other nine. How far
real seasons land from that depends on luck, which shrinks the more he plays, and on everything the forecast can't know,
which doesn't. Both sizes are learned from the seasons before the exam, and 80% of a bell curve that wide is his range.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import settings
from forecast import regulars, target, with_teams
from model import History, Options
from ratings import ROOT
from stage3 import FIRST, compare, summary
from stage4 import stage3_model

WIDE = norm.ppf(.9)                                              # an 80% range reaches this many standard deviations each way
OUT = ROOT / "data" / "forecast"


def spread_of(P):
    """The two parts of a miss, as variances: what stays however much he plays, and luck per possession."""
    x, n = P.miss.to_numpy() ** 2, P.poss.to_numpy(float)
    size = lambda v: np.exp(v[0]) + np.exp(v[1]) / n * 1e4
    best = minimize(lambda v: (np.log(size(v)) + x / size(v)).sum(), np.log([x.mean() / 2, x.mean() / 2]), method="Nelder-Mead")
    return np.exp(best.x) * [1, 1e4]


def ranges(P, parts):
    """Half the width of each player's 80% range, in points per 100."""
    return WIDE * np.sqrt(parts[0] + parts[1] / P.poss)


def verdict(table, inside):
    t = table.set_index("group")
    gain = t.gain
    better = bool(gain["outliers"] > 0 and gain["all regulars"] >= 0 and gain["game margin"] >= 0)
    return {"beats the blend": better, "solid": better and bool(gain["outliers"] > t["give or take"]["outliers"]),
            "ranges hold": bool(settings.IN_RANGE[0] <= inside <= settings.IN_RANGE[1])}


def sit(seasons):
    """Forecast `seasons` with the settings chosen for the first of them. Returns everything worth keeping."""
    seasons, before = list(seasons), range(FIRST + 1, seasons[0])
    pick = stage3_model()
    frozen, blend = pick[seasons[0]], Options()
    side = {"without the on-court defense stats": replace(frozen, defense=0.0), "without matchups": replace(frozen, matchups=False),
            "with split (doesn't count)": replace(frozen, split=True)}
    side = {k: o for k, o in side.items() if o != frozen}
    with ProcessPoolExecutor(3) as ex:
        later = ex.map(partial(target, final=True), seasons)
        H = History(range(settings.TUNE[0], seasons[-1] + 1))
        todo = [(o, seasons) for o in (blend, frozen, *side.values())] + [(o, [T for T in before if pick[T] == o]) for o in {pick[T] for T in before}]
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(lambda x: H.backtest(*x, final=True), todo))
        base = with_teams(*map(pd.concat, list(zip(*later))[:2]))[1]
    runs, early = dict(zip([o for o, _ in todo], done[:2 + len(side)])), {T: r for d in done[2 + len(side):] for T, r in d.items()}
    of = lambda o, T=seasons: summary(H, runs, dict.fromkeys(T, o), T)
    was, now = of(blend), of(frozen)
    log = [compare(was, now, base).assign(step="exam")]
    log += [compare(of(blend, [T]), of(frozen, [T]), base[base.season == T]).assign(step=str(T)) for T in seasons]
    log += [compare(now, of(o), base).assign(step=name) for name, o in side.items()]

    past = pd.concat([H.summarize(T, early[T]["miss"])[1] for T in before])
    past = regulars(pd.read_parquet(OUT / "players.parquet").merge(past, on=["season", "player"]))[0]
    parts = spread_of(past)
    P, groups = regulars(base.merge(now[1], on=["season", "player"]).merge(was[1], on=["season", "player"], suffixes=("", "_blend")))
    P["half"] = ranges(P, parts)
    P["inside"] = P.miss.abs() <= P.half
    for name, g in groups.items():
        P[name] = g
    return pd.concat(log), P, parts, frozen


def show(log, P, parts, frozen):
    groups = ["all regulars", "stayed", "moved", "beat box score", "trailed box score"]
    print("frozen settings:", frozen)
    for step, t in log.groupby("step", sort=False):
        print(f"\n{step}\n" + t.drop(columns="step").round(3).to_string(index=False))
    print(f"\n80% ranges: usually {P.half.median():.1f} points per 100 each way")
    print("landed inside:", {g: f"{P[P[g]].inside.mean():.0%} of {P[g].sum()}" for g in groups}, {int(T): f"{t.inside.mean():.0%}" for T, t in P.groupby("season")})
    print("\nverdict:", verdict(log[log.step == "exam"], P.inside.mean()))


if __name__ == "__main__":
    rehearsal = "--rehearse" in sys.argv
    name = "rehearsal" if rehearsal else "exam"
    if not rehearsal and (OUT / "exam.parquet").exists():
        raise SystemExit("The final exam has been run. Its results are in data/forecast/exam.parquet and the README.")
    log, P, parts, frozen = sit(settings.FORECAST[-3:] if rehearsal else settings.EXAM)
    log.to_parquet(OUT / f"{name}.parquet")
    P.to_parquet(OUT / f"{name}_players.parquet")
    pd.DataFrame({"variance": parts}).to_parquet(OUT / f"{name}_ranges.parquet")
    show(log, P, parts, frozen)
