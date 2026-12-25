"""Today's ratings and projections in one small file, for a website. Usage: python src/publish.py results/latest.json

.github/workflows/daily.yml runs this every day and keeps the file on the `results` branch. The file that is there is only
replaced by one that passes the checks in wrong() and says something new.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import live_season
import settings
import simulate

NOTE = "Ratings are points per 100 possessions against an average player. " + simulate.NOTE


def label(y):
    return f"{y}-{(y + 1) % 100}"


def rows(t, names):
    """A table as a list of {name: value}, from {name: column}. Numbers are cut to three decimals, and a blank is null."""
    short = lambda v: None if v != v else round(v, 3) if isinstance(v, float) else v
    return [dict(zip(names, map(short, r))) for r in t[list(names.values())].astype(object).itertuples(index=False, name=None)]


def played(x):
    """The last day with a finished game."""
    return x.games.day[~x.games.index.isin(x.rest.index)].max()


def upcoming(x):
    """The games of the next day there are any. One that was postponed keeps its old date for a while, and isn't next."""
    g = x.g[(x.g.game.map(x.dates) > played(x)).to_numpy()]
    return g[g.day == g.day.min()]


def late(s, today):
    """Signs that our source has stopped or has a hole: scores that never came, ratings and box scores that trail the scores, or games the
    ratings leave out. A few postponed or incomplete games, or the All-Star break, are fine. The limits are our choice."""
    x, out, wait = s.x, [], pd.Timedelta(days=3)
    if (n := (x.g.day < today - wait).sum()) >= 10:
        out.append(f"{n} games are days overdue")
    if played(x) - min(s.n.day, x.b.merge(x.games[["game", "day"]].drop_duplicates()).day.max()) > wait:
        out.append("the possessions or box scores are days behind the scores")
    done = x.dates.index[~x.dates.index.isin(x.rest.game) & (x.dates < today - wait)]      # also those without a box score, which x.games lacks
    if (n := len(np.setdiff1d(done, s.n.used))) >= max(10, len(done) / 50):
        out.append(f"the ratings leave out {n} games")
    return out


def results(s):
    """What the site gets, from simulate.season()."""
    x = s.x
    over = s.home is None
    teams = {"team": "team", "conference": "side", "won": "won", "lost": "lost", "wins": "wins", "low": "low", "high": "high", **({} if over else {"top_six": "top six", "playoffs": "playoffs"})}
    p = s.n.table.drop(columns=["name", "team", "now"]).merge(s.players, on="player", validate="1:1")      # everyone who has played
    players = {"id": "player", "name": "name", "team": "team", "possessions": "poss", "rating": "now", "offense": "off", "defense": "def", "before_season": "before",
               "games_left": "games left", "minutes": "minutes", "points_so_far": "so far", "points_season": "season"}
    g = upcoming(x)
    soon = [] if over else rows(g.assign(day=g.day.dt.strftime("%Y-%m-%d"), home=g.home.map(s.name), away=g.away.map(s.name), chance=s.home[g.index]), {"day": "day", "home": "home", "away": "away", "home_wins": "chance"})
    return {"season": label(settings.TRACKED), "through": f"{s.n.day:%Y-%m-%d}", "games": int(x.lead.size().sum() // 2), "over": over, "note": NOTE,
            "teams": rows(s.teams, teams), "next_games": soon, "players": rows(p.sort_values("now", ascending=False), players)}


def wrong(new, old=None):
    """What can't be right about a new file. An empty list means it can go out."""
    T, P, out = new["teams"], new["players"], []
    say = lambda bad, text: out.append(text) if bad else None
    say(sorted(t["conference"] for t in T) != ["East"] * 15 + ["West"] * 15, "there aren't 15 teams on each side")
    say(sum(t["won"] for t in T) != new["games"] or sum(t["lost"] for t in T) != new["games"], "wins and losses don't match the games played")
    say(not all(t["won"] - .01 <= t["low"] <= t["wins"] + 1 and t["wins"] - 1 <= t["high"] <= 82 for t in T), "a win total is outside its range or impossible")
    say(not new["over"] and abs(sum(t["playoffs"] for t in T) - 16) > .1, "playoff chances don't add up to 16 teams")
    say(len(P) < 150 or len({p["id"] for p in P}) != len(P), "too few players, or one twice")
    say(any(p[k] is None or abs(p[k]) > 40 for p in P for k in ("rating", "offense", "defense")), "a rating is missing or absurd")
    say(any(abs(p["offense"] + p["defense"] - p["rating"]) > .01 for p in P if None not in (p["offense"], p["defense"], p["rating"])), "offense and defense don't add up to the rating")
    say(any(not p["name"] or not p["team"] for p in P), "a player has no name or team")
    if old and old["season"] == new["season"]:
        say(new["games"] < old["games"] or new["through"] < old["through"], "it knows fewer games than the file that is out")
    return out


def saved(path):
    return json.loads(path.read_text()) if path.exists() else None


def write(new, path, now=None):
    """Put it in place, unless it is wrong or says nothing new."""
    old = saved(path)
    if bad := wrong(new, old):
        raise SystemExit("Not published: " + "; ".join(bad))
    if old and {**old, "updated": 0} == {**new, "updated": 0}:
        return False
    new = {"updated": f"{now or datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}", **new}
    text = json.dumps(new, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace('{"id"', '\n{"id"').replace('{"team"', '\n{"team"')      # a line each, so changes are easy to see
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(text + "\n")
    part.replace(path)
    return True


def run(path, now):
    """One day's work, from the files that were just fetched."""
    y, today = settings.TRACKED, pd.Timestamp(now.date())
    try:
        s = simulate.season()
    except live_season.NotYet as why:                                       # fine before and just after opening night, and a fault later
        old = saved(path)
        if today >= pd.Timestamp(y, 11, 15) or old and old["season"] == label(y):
            raise SystemExit(f"Not published: by now there should be games. {why}")
        return str(why)
    if bad := late(s, today):
        raise SystemExit("Not published: " + "; ".join(bad))
    new = results(s)
    return f"{'Published' if write(new, path, now) else 'Nothing new:'} {new['games']} games, through {new['through']}"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/publish.py results/latest.json")
    live_season.fetch()
    print(run(Path(sys.argv[1]), datetime.now(timezone.utc)))
