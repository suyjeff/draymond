"""Game dates, rest and big leads. leads.py uses these to follow the ratings with big leads taken out.

The test that dropped both was in this file (commit `def6f00`). Its rule is in settings.py, stage 12. That players do worse with a lead was shown by Jeremias Engelmann, says the page on BPM
2.0, which corrects teams for it by 0.35 points per 100 for each point ahead, half of it on each side:
https://www.basketball-reference.com/about/bpm2.html. The size of both effects here is our own, fitted every season.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import settings
from fetch import RAW
from ratings import ROOT

OUT = ROOT / "data" / "forecast"


def dates(games, y, folder=None):
    """The day each game was played."""
    t = pd.read_parquet((folder or RAW / str(y)) / "schedule.parquet", columns=["game_id", "game_date"])
    t = t[t.game_id.str.startswith("002")]
    day = pd.Series(pd.to_datetime(t.game_date).to_numpy(), t.game_id.astype(int)).reindex(games)
    assert day.notna().all(), f"no date for {day.index[day.isna()].tolist()}"
    return day


def tired(games, day):
    """games: game, home, away. For every game and team: did it play the day before? Seen from the season's own games."""
    t = pd.concat([games[["game", side]].rename(columns={side: "team"}) for side in ("home", "away")])
    t = t.assign(day=t.game.map(day)).sort_values("day")
    return t.assign(tired=t.groupby("team").day.diff().dt.days == 1).set_index(["game", "team"]).tired.astype(float)


def leads(pos, home):
    """Points the team with the ball is ahead before each possession. Needs every possession, in order, free throws after
    technical fouls and garbage time included."""
    side = np.where(pos.off == pos.game.map(home), 1, -1)
    margin = pd.Series(side * pos.pts.to_numpy(), pos.index)
    return ((margin.groupby(pos.game).cumsum() - margin) * side).to_numpy(float)


def by_possession(y):
    """Lead and rest for every usable possession of a season, in the order of ratings.Season."""
    folder = ROOT / "data" / "built" / str(y)
    pos = pd.read_parquet(folder / "possessions.parquet", columns=["game", "off", "def", "pts", "tech", "garbage", "heave"])
    games = pd.read_parquet(folder / "games.parquet", columns=["game", "home", "away"])
    games = games[games.game.isin(pos.game)]
    worn = tired(games, dates(games.game.to_numpy(), y))
    of = lambda side: worn.reindex(pd.MultiIndex.from_frame(pos[["game", side]])).to_numpy()
    out = pd.DataFrame({"lead": leads(pos, games.set_index("game").home), "rest": of("def") - of("off")})
    assert out.notna().all().all()
    return out[(~pos.tech & ~pos.garbage & ~pos.heave).to_numpy()].reset_index(drop=True)


def score(H, runs):
    """(games, players) as stage3.compare wants them. After a close-score test, only those possessions are counted."""
    from model import summarize
    out = []
    for T, r in runs.items():
        s, at = H.season[T], r.get("rows", slice(None))
        out.append(summarize(SimpleNamespace(game=s.game[at], home=s.home[at], o=s.o[at], d=s.d[at], players=s.players), T, r["miss"]))
    return tuple(map(pd.concat, zip(*out)))


def one(apart):
    """What leads.py needs from one version of the model: its misses by both judges, and its forecasts of the season being
    played, made from the seasons before it. `apart` is what its results are cleared of, as in model.History."""
    from levers import values, worth
    from model import History
    from players import current
    pick = current()
    H, first, late = History(range(settings.TUNE[0], settings.TRACKED), apart), settings.FORECAST, range(settings.EXAM[0], settings.TRACKED)
    pick = {T: pick[min(T, late[0])] for T in [*first, *late]}
    out, last = {"next": {}}, settings.TRACKED
    for judge, close in (("all", False), ("close", True)):
        runs = {}
        for o in set(pick.values()):
            runs.update(H.backtest(o, [T for T in pick if pick[T] == o] + [last] * (o == pick[late[-1]]), final=True, close=close))
        o, coef = pick[late[-1]], runs.pop(last)["coef"]
        out["next"][judge] = values(H, o, coef), worth(H, o, coef).rename_axis("end").reset_index()
        out[judge] = score(H, dict(sorted(runs.items())))
    return out
