"""Every player's rating as of today. Usage: python src/today.py              (fetches the latest games)
                                             python src/today.py Curry Green  (the same, then those players)
                                             python src/today.py --freeze     (once, after update.py: save its settings)

Starts from the forecast saved before the season and corrects it with every game played so far (update.py). It also shows
how the weekly corrections have done this season against leaving the forecast alone.
"""
import sys
from dataclasses import fields

import numpy as np
import pandas as pd

import levers
import live_season
import settings
import update
from fetch import RAW
from forecast import spread
from model import summarize
from players import grid
from ratings import ROOT
from stage3 import NEXT

T = settings.TRACKED
SAVED, TABLE = ROOT / "reference" / "levers" / f"{T}_update.csv", ROOT / "data" / "forecast" / "today.csv"
LIVE = RAW / str(T) / "live"


def freeze():
    if SAVED.exists():
        raise SystemExit(f"{SAVED.relative_to(ROOT)} is saved already, and it is never remade.")
    t = pd.read_parquet(update.OUT / "stage10_options.parquet").set_index("season")
    t.loc[[NEXT]].to_csv(SAVED, index=False)
    print(t.loc[[NEXT]].to_string(index=False))


def how():
    if not SAVED.exists():
        raise SystemExit("Run src/update.py, then src/today.py --freeze.")
    r = pd.read_csv(SAVED).iloc[0]
    h = update.How(**{f.name: type(f.default)(r[f.name]) for f in fields(update.How) if f.name in r})      # a setting added since stays off
    if h.settle or h.luck:
        raise SystemExit("These settings need box scores or shooting luck, which live() doesn't read.")
    return h


def live(s, v):
    """This season so far, as a Run."""
    day = update.dates(np.unique(s.game), T, LIVE)
    week = pd.Series(update.weeks(day.index.to_numpy(), T, LIVE), day.index)
    miss, none = levers.misses(s, v), [0] * (int(week.max()) + 1)        # no box scores and no shooting luck: how() makes sure
    return update.Run(s, week.reindex(s.game).to_numpy(), s.off, s.dfn, miss - miss.mean(), np.zeros(len(miss)), none, none, None, None), day


def table(run, h, v, who, names):
    """One row per player: the forecast from before the season, and the rating now. Both compared with an average player
    this season, counting everyone by his possessions."""
    b, s = list(run.states(h))[-1][1][:, 0], run.s
    v = v.set_index("player")
    t = pd.DataFrame({"player": s.players, "poss": s.poss})
    t["name"], t["team"] = t.player.map(names), t.player.map(who.sort_values("seconds").groupby("player").team.last())
    for c, change in (("off", b[:run.m]), ("def", b[run.m:2 * run.m])):
        before = v[c].reindex(s.players).fillna(v[c][0]).to_numpy()
        for name, x in ((f"{c}_before", before), (c, before + change)):
            t[name] = x - np.average(x, weights=s.poss)
    t["before"], t["now"] = t.off_before + t.def_before, t["off"] + t["def"]
    t["change"] = t.now - t.before
    return t.sort_values("now", ascending=False, ignore_index=True)


def record(run, h, games, day):
    """The typical miss on a game's margin this season, with and without the weekly corrections."""
    left = run.miss - run.ahead_of(h)[0][:, 0]
    G = [summarize(run.s, T, m)[0].rename(columns={"miss": n}) for m, n in ((run.miss, "before"), (left, "now"))]
    G = G[0].merge(G[1], on=["season", "game"]).merge(games, on="game", validate="1:1")
    G = G[pd.Series(run.week).groupby(run.s.game).first().reindex(G.game).to_numpy() > 0]     # nothing to correct with in the first week
    out = []
    for name, g in (("after the first week", G), (f"since {settings.FRESH}", G[(day.reindex(G.game) >= settings.FRESH).to_numpy()])):
        if len(g) >= 10:
            gain, sure = spread(g, "now", "before", ["home", "away"], reps=1000)
            out.append({"games": name, "n": len(g), "forecast alone": (g.before ** 2).mean() ** .5, "corrected weekly": (g.now ** 2).mean() ** .5, "gain": f"{gain:+.2f} ± {sure:.2f}"})
    return pd.DataFrame(out)


if __name__ == "__main__":
    if "--freeze" in sys.argv:
        freeze()
        raise SystemExit
    h = how()
    live_season.fetch()
    s, games, who, names, dropped = live_season.season()
    v = levers.debut(pd.read_csv(levers.FORECASTS), LIVE)
    run, day = live(s, v[v.version == settings.JOINED])
    t = table(run, h, v[v.version == settings.JOINED], who, names)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE, index=False, float_format="%.3f")
    t = t[t.poss * live_season.GAMES / len(games) >= settings.REGULAR].reset_index(drop=True)
    t["rank"] = t.index + 1
    show = lambda x: print(grid(x[["rank", "name", "poss", "off", "def", "now", "before", "change"]]))
    print(f"\nRatings after {len(games)} games, up to {day.max():%B} {day.max().day}: points per 100 possessions against an average player. {len(t)} players on pace for regular minutes.")
    show(t[:15])
    print("\nUp the most since before the season")
    show(t.sort_values("change", ascending=False)[:8])
    print("\nDown the most")
    show(t.sort_values("change")[:8])
    print("\nTypical miss on a game's margin this season, in points\n" + grid(record(run, h, games, day)))
    if dropped:
        print(f"Left out because their data is incomplete: {dropped}")
    for ask in (a for a in sys.argv[1:] if not a.startswith("-")):
        show(t[t.name.str.endswith(ask, na=False)])
