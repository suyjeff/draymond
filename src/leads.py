"""Follow the ratings with big leads taken out through the rest of the season. levers.py shows the reading.

    python src/leads.py --freeze      once: save both versions' forecasts, and how each did before (a few minutes). Later it
                                      only rebuilds how each did before, for when data/ was made again

The rule is in docs/stages.md, under Levers. The forecasts come in two kinds, because how much of a rating carries over is learned
on the same kind of possessions it is judged on: all of them, or those with a close score.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

import context
import newcomers
import settings
from darko import players as groups_before
from fetch import RAW
from forecast import with_teams
from levers import FORECASTS, SAVED, T, debut, lineup, misses
from model import summarize
from players import grid
from stage3 import compare

NAME, NOW, JUDGES = "big leads", "the model", ("close", "all")
FILE, WORTHS = SAVED / f"{T}_leads.csv", SAVED / f"{T}_leads_newcomers.csv"
PAST = [context.OUT / f"leads_{f}.parquet" for f in ("games", "players")]


def check(saved, worths):
    """The model's own forecast has to be the one saved for it before, and a saved forecast is never remade."""
    same = lambda a, b, keys, c: len(a) == len(b) and a[keys].reset_index(drop=True).equals(b[keys].reset_index(drop=True)) and np.allclose(a[c], b[c], atol=1e-3)
    old, ours = pd.read_csv(FORECASTS), saved[(saved.version == NOW) & (saved.judge == "all")]
    if not same(old[old.version == settings.JOINED], ours, ["player"], ["off", "def", "home"]):
        raise SystemExit("The model now gives another forecast than the one saved for it. Nothing was changed.")
    if FILE.exists() and not (same(pd.read_csv(FILE), saved, ["version", "judge", "player"], ["off", "def", "home"])
                              and same(pd.read_csv(WORTHS), worths, ["version", "judge", "end"], [c for c in worths if c not in ("version", "judge", "end")])):
        raise SystemExit("These settings or data give another forecast than the one saved, and a saved forecast is never remade. Nothing was changed.")


def freeze():
    ways = {NOW: (), NAME: ("lead",)}
    with ProcessPoolExecutor(2) as ex:
        runs = dict(zip(ways, ex.map(context.one, ways.values())))
    tag = lambda t, version, judge: t.assign(version=version, judge=judge)
    saved, worths = (pd.concat([tag(runs[v]["next"][j][i], v, j) for v in ways for j in JUDGES], ignore_index=True) for i in (0, 1))
    check(saved, worths)
    past = [pd.concat([tag(with_teams(*runs[v][j])[i], v, j) for v in ways for j in JUDGES], ignore_index=True) for i in (0, 1)]
    past[0].to_parquet(PAST[0])
    past[1].drop(columns="team").to_parquet(PAST[1])
    if FILE.exists():
        print("The saved forecasts still hold. How each version did before is rebuilt.")
        return
    saved[["version", "judge", "player", "off", "def", "home"]].to_csv(FILE, index=False, float_format="%.6f")
    worths.to_csv(WORTHS, index=False, float_format="%.6f")
    print(f"saved both versions of the {T}-{T - 1999} forecast in {FILE.parent.relative_to(context.ROOT)}. Commit them before scoring.")


def counted(s, day, judge):
    """The possessions a judge looks at, from settings.FRESH on. Players keep their places."""
    at = np.flatnonzero((day.reindex(s.game).to_numpy() >= np.datetime64(settings.FRESH)) & ((np.abs(s.lead) <= settings.CLOSE) | (judge == "all")))
    return SimpleNamespace(players=s.players, game=s.game[at], home=s.home[at], pts=s.pts[at], o=s.o[at], d=s.d[at])


def who_counts(s, day, new, who, known):
    """levers.lineup from the games in `new` only: someone hurt since then isn't a regular, and hardly weighs."""
    some = counted(s, day, "all")
    poss = np.bincount(np.c_[some.o, some.d].ravel(), minlength=len(s.players))
    return lineup(SimpleNamespace(players=s.players, poss=poss), new, who, known)


def judged(s, saved, worths, folder, judge):
    """{version: (games, players)} on the possessions in s."""
    out = {}
    for version in (NOW, NAME):
        v, w = (t[(t.version == version) & (t.judge == judge)] for t in (saved, worths))
        miss = misses(s, debut(v, folder, version=version, worths=w.set_index("end")[newcomers.FACTS]))
        out[version] = summarize(s, T, miss - miss.mean())
    return out


def passes(close, every, full):
    """The rule in docs/stages.md, under Levers. It only counts once the regular season is over."""
    close, every, full = (t.set_index("group") for t in (close, every, full))
    who, rest = "beat box score", ["all regulars", "game margin"]
    return bool(close.gain[who] > 0 and every.gain[who] > settings.BAR * every["give or take"][who] and (full.gain + full["give or take"])[rest].min() >= 0)


def follow(s, games, who, known, day, folder=RAW / str(T) / "live"):
    """This lever's tables: {judge: (from FRESH on, since 2015-16)}, and how many games it has so far. No tables before WAIT."""
    new = games[games.game.map(day) >= settings.FRESH]
    if len(new) < settings.WAIT:
        return {}, len(new)
    saved, worths, past = pd.read_csv(FILE), pd.read_csv(WORTHS), [pd.read_parquet(f) for f in PAST]
    out, everyone = {}, who_counts(s, day, new, who, known)
    for judge in JUDGES:
        some = counted(s, day, judge)
        base = everyone[everyone.player.isin(some.players[np.unique(np.c_[some.o, some.d])])]
        now = {v: (G.merge(new, on="game", validate="1:1"), P) for v, (G, P) in judged(some, saved, worths, folder, judge).items()}
        ever = {v: tuple(pd.concat([p[(p.version == v) & (p.judge == judge)], n]) for p, n in zip(past, now[v])) for v in now}
        out[judge] = compare(now[NOW], now[NAME], base), compare(ever[NOW], ever[NAME], pd.concat([groups_before(), base]))
    return out, len(new)


def show(tables, n, over):
    if not tables:
        print(f"\n{NAME.capitalize()} taken out: {n} games since {settings.FRESH}. The first reading comes after {settings.WAIT}.")
        return
    say = lambda t, g: "{:+.3f} ± {:.3f}".format(*t.set_index("group").loc[g, ["gain", "give or take"]])
    print(f"\n{NAME.capitalize()} taken out, against the model as it is now, on the {n} games since {settings.FRESH}. Above 0 is better.")
    print(grid(pd.DataFrame([{"judged on": {"close": "close score", "all": "everything"}[j], "beat their box score": say(a, "beat box score"), "the same since 2015-16": say(b, "beat box score"),
                              "regulars": say(a, "all regulars"), "games": say(a, "game margin")} for j, (a, b) in tables.items()])))
    print(("Passes" if passes(*tables["close"], tables["all"][0]) else "Doesn't pass") + (", and the season is over, so this counts." if over else " today. Only the reading at the end of the regular season counts."))


if __name__ == "__main__":
    if "--freeze" not in sys.argv:
        raise SystemExit("Run src/levers.py for the reading, or this with --freeze to save the forecasts.")
    freeze()
