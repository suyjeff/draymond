"""Do ratings get better when rest and big leads aren't put on the players? Usage: python src/context.py   (after src/newcomers.py)

The rule is in settings.py, stage 12. That players do worse with a lead was shown by Jeremias Engelmann, says the page on BPM
2.0, which corrects teams for it by 0.35 points per 100 for each point ahead, half of it on each side:
https://www.basketball-reference.com/about/bpm2.html. The size of both effects here is our own, fitted every season.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd

import settings
from fetch import RAW
from ratings import ROOT

OUT = ROOT / "data" / "forecast"
WAYS = {"neither": (), "lead": ("lead",), "rest": ("rest",), "both": ("lead", "rest")}
MAIN = ["game margin", "all regulars", "outliers"]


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


def one(way):
    """Everything needed from one version of the model: its misses by both judges, its ratings, what rest is worth, and for
    leads.py its forecasts of the season being played, made from the seasons before it."""
    from levers import values, worth
    from model import History
    from players import current, shares
    pick = current()
    H, first, late = History(range(settings.TUNE[0], settings.TRACKED), WAYS[way]), settings.FORECAST, range(settings.EXAM[0], settings.TRACKED)
    pick = {T: pick[min(T, late[0])] for T in [*first, *late]}
    out, rest, last = {"next": {}}, "rest" in WAYS[way], settings.TRACKED
    for judge, told, close in (("all", rest, False), ("close", rest, True), *([("all, not told", False, False)] if rest else [])):
        runs = {}
        for o in set(pick.values()):
            runs.update(H.backtest(replace(o, rest=told), [T for T in pick if pick[T] == o] + [last] * (o == pick[late[-1]]), final=True, close=close))
        o, coef = pick[late[-1]], runs.pop(last)["coef"]
        out["next"][judge] = values(H, o, coef), worth(H, o, coef).rename_axis("end").reset_index()
        out[judge] = score(H, dict(sorted(runs.items())))
        if judge == "all":
            out["worth"] = {T: r.get("rest") for T, r in sorted(runs.items())}
            out["ratings"] = pd.concat([pd.DataFrame({"season": T, "player": H.season[T].players, "poss": H.season[T].poss, "rating": sum(shares(H, T, pick[T], r["coef"]))}) for T, r in runs.items()])
    return out


def no_worse(tables):
    """None of the three down by more than one margin of error."""
    return all((t.set_index("group").gain + t.set_index("group")["give or take"])[MAIN].min() >= 0 for t in tables)


def clear(table, group):
    t = table.set_index("group").loc[group]
    return bool(t.gain > settings.BAR * t["give or take"])


if __name__ == "__main__":
    from stage3 import compare
    with ProcessPoolExecutor(4) as ex:
        runs = dict(zip(WAYS, ex.map(one, WAYS)))
    known = pd.concat([pd.read_parquet(OUT / f"{f}.parquet")[["season", "player", "poss", "gap", "prev_poss", "stayed", "moved", "team"]] for f in ("players", "exam_players")])
    spans, log = {"2015-16 to 2022-23": settings.FORECAST, "exam seasons": settings.EXAM}, []

    def table(old, new, judge):
        """Both spans: how much closer `new` gets than `old`."""
        a, b = runs[old].get(judge, runs[old]["all"]), runs[new][judge]
        out = []
        for span, years in spans.items():
            of = lambda x: tuple(t[t.season.isin(years)] for t in x)
            t = compare(of(a), of(b), known[known.season.isin(years)])
            print(f"\n{new} against {old}, judged on {judge}, {span}\n" + t.round(3).to_string(index=False), flush=True)
            log.append(t.assign(new=new, old=old, judge=judge, span=span))
            out.append(t)
        return out

    keep = {}
    close, full = table("neither", "lead", "close"), table("neither", "lead", "all")
    worse = full[0].set_index("group")
    keep["lead"] = clear(close[0], "all regulars") and no_worse(close) and (worse.gain + settings.BAR * worse["give or take"])[MAIN[:2]].min() >= 0
    rest = table("neither", "rest", "all")
    keep["rest"] = clear(rest[0], "game margin") and no_worse(rest)
    table("neither", "rest", "all, not told")
    for judge in ("close", "all"):
        table("neither", "both", judge)
    together = {"rest on top of lead": table("lead", "both", "all"), "lead on top of rest": table("rest", "both", "close")}
    print("\n" + ", ".join(f"{k}: {'keep' if v else 'drop'}" for k, v in keep.items()))
    print("together, no worse than either alone:", all(no_worse(t) for t in together.values()))
    print("what playing against a tired team is worth, per 100:", {T: round(v, 2) for T, v in runs["rest"]["worth"].items()})
    for way in ("lead", "rest", "both"):
        t = runs["neither"]["ratings"].merge(runs[way]["ratings"], on=["season", "player"], suffixes=("_old", "_new"))
        t = t[t.poss_old >= settings.REGULAR]
        for c in ("rating_old", "rating_new"):
            t[c] -= t.groupby("season")[c].transform("mean")
        move = (t.rating_new - t.rating_old).abs()
        print(f"{way}: a regular's rating moves by {move.mean():.2f} on average, {move.max():.2f} at most; all ratings spread {t.rating_new.std() / t.rating_old.std():.3f} times as wide")
    pd.concat(log).to_parquet(OUT / "stage12.parquet")
