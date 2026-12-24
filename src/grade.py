"""Keep our forecasts and grade them. Usage: python src/grade.py results --keep   save today's forecasts (after publish.py)
                                         python src/grade.py results          grade the earlier ones
                                         python src/grade.py results --ring   fail if an alarm rang for the first time today

Adds to three files next to latest.json, on the `results` branch:
    forecasts.csv   every forecast of a game in the next two days, with the time it was made. Rows are only ever added
    wins.csv        each team's expected wins and 80% range, once a week, to be graded when the season is over
    grades.json     how the forecasts have done, and the alarms
The rules are in settings.py, stage 19. "saved" forecasts were written before the games; "replayed" ones are made again from the
ratings at the start of each week, the way past seasons were tested. The two are never mixed.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.stats import norm

import alarms
import levers
import live_season
import odds
import playing
import settings
import simulate
import today
import update

Y = settings.TRACKED
AHEAD = pd.Timedelta(days=2)
PULL = 10                                                                   # games of average play added to a team's margin so far. Our choice
ENOUGH = 30                                                                 # games before a grade says anything


# ---- keeping forecasts ----

def upcoming(s, made):
    """Forecasts of the games of the next two days, from simulate.season(). A postponed game waits until it has a new date."""
    g = s.x.g.assign(day=s.x.g.game.map(s.x.dates), chance=s.home, margin=s.lead)
    now = pd.Timestamp(made).tz_convert("America/New_York").tz_localize(None).normalize()
    g = g[(g.day >= now) & (g.day < now + AHEAD)]
    return pd.DataFrame({"made": f"{made:%Y-%m-%dT%H:%M:%SZ}", "day": g.day.dt.strftime("%Y-%m-%d"), "game": g.game, "home": g.home.map(s.name), "away": g.away.map(s.name), "chance": g.chance.round(4), "margin": g.margin.round(2)})


def add(path, rows):
    """Add rows to the end of a file. What is there is never touched."""
    if len(rows):
        rows.to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")


def keep(s, folder, made):
    add(folder / "forecasts.csv", upcoming(s, made))
    path = folder / "wins.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["season", "week"])
    week = f"{made:%G-W%V}"
    if not ((old.season == Y) & (old.week == week)).any():
        add(path, s.teams[["team", "wins", "low", "high"]].round(3).assign(season=Y, week=week, made=f"{made:%Y-%m-%dT%H:%M:%SZ}")[["season", "week", "made", "team", "wins", "low", "high"]])


# ---- what is graded ----

def results():
    """Every finished game of the season: who played, the week, the real margin."""
    t = playing.schedule(Y, today.LIVE)
    side = lambda home: t[t.home == home].set_index("game").team
    r = odds.results(Y, today.LIVE)
    r = r[r.home_pts.notna() & r.away_pts.notna()]
    return r.assign(real=r.home_pts - r.away_pts, home=r.game.map(side(True)), away=r.game.map(side(False)), week=update.weeks(r.game.to_numpy(), Y, today.LIVE)).sort_values(["day", "game"], ignore_index=True)


def saved(path, res):
    """The last forecast of every finished game made before noon in New York on its day."""
    t = pd.read_csv(path)
    t["made"] = pd.to_datetime(t.made, utc=True)
    t = t[["made", "game", "chance", "margin"]].merge(res, on="game")
    noon = (t.day + pd.Timedelta(hours=12)).dt.tz_localize("America/New_York")
    return t[t.made < noon].sort_values("made").groupby("game").tail(1).rename(columns={"margin": "forecast"}).sort_values(["day", "game"], ignore_index=True)


def weekly(s, v):
    """Everyone's rating at the start of each week of this season: what odds.Weekly is for past ones."""
    run, _ = today.live(s, v)
    v = v.set_index("player")
    before = v["off"] + v["def"]
    base = before.reindex(s.players).fillna(before[0]).to_numpy()
    rating = {0: base, **{w: base + b[:run.m, 0] + b[run.m:2 * run.m, 0] for w, b in run.states(today.how())}}
    table = np.column_stack([rating[k] for k in range(run.last + 2)])

    def rate(player, week):
        i = np.searchsorted(s.players, player).clip(max=len(s.players) - 1)
        return np.where(s.players[i] == player, table[i, week], before.reindex(player).fillna(before[0]))      # he hasn't played yet, so nothing has changed

    return SimpleNamespace(players=s.players, week=pd.Series(run.week).groupby(s.game).first(), home=float(v.home.iloc[0]), rating=rate)


def replayed(res):
    """Every finished game of the season, forecast from the ratings at the start of its week and who had been playing before its day."""
    s, games, *_ = live_season.season()
    v = levers.debut(pd.read_csv(levers.FORECASTS), today.LIVE)
    w = weekly(s, v[v.version == settings.JOINED])
    b, every = playing.boxes(Y, today.LIVE), playing.schedule(Y, today.LIVE)
    t = playing.table(b, playing.numbered(every[every.game.isin(b.game)].copy()), playing.before(Y))
    g = games[games.game.isin(w.week.index)]
    g = g.assign(forecast=playing.scored(playing.tonight(t, simulate.learned(Y)), w, g), points=g.game.map(alarms.scoring(pd.DataFrame({"game": s.game, "pts": s.pts / 100}))))
    return g.drop(columns=["home", "away"]).merge(res, on="game", validate="1:1").sort_values(["day", "game"], ignore_index=True)


def so_far(g):
    """A plain forecast to beat: each team's average margin in earlier weeks, pulled to average, plus the home edge."""
    out = np.zeros(len(g))
    for w in g.week.unique():
        old, now = g[g.week < w], (g.week == w).to_numpy()
        margin = pd.concat([pd.Series(old.real.to_numpy(), old.home), pd.Series(-old.real.to_numpy(), old.away)]).groupby(level=0).agg(["sum", "size"])
        rate = margin["sum"] / (margin["size"] + PULL)
        out[now] = g.home[now].map(rate).fillna(0) - g.away[now].map(rate).fillna(0)
    return out + g.edge


# ---- grades ----

def split(p, won):
    """The Brier score in three parts: what no forecast can avoid, what ours saves by telling games apart, and what it loses because its
    chances are the wrong size. The CORP split, as George Berry uses it: https://georgeberry.substack.com/p/lessons-from-building-a-good-wnba"""
    order = np.argsort(p, kind="stable")
    order = np.lexsort((-won, p)) if len(np.unique(p)) < len(p) else order      # ties are pooled
    fit = np.empty(len(p))
    fit[order] = isotonic_regression(won[order]).x
    fit = pd.Series(fit).groupby(p).transform("mean").to_numpy()
    best, flat = np.mean((fit - won) ** 2), won.mean() * (1 - won.mean())
    return {"unavoidable": flat, "sorting": flat - best, "wrong_size": np.mean((p - won) ** 2) - best}


def grade(t, plain):
    """How well a table of forecasts did. `plain` are the names of the forecasts next to it, as columns of chances."""
    won, p = t.won.to_numpy(float), t.chance.clip(.001, .999).to_numpy()
    out = {"games": len(t)}
    if len(t) < ENOUGH:
        return out
    t = t.assign(season=Y, chance=p)
    out |= {"margin_miss": np.sqrt(np.mean((t.forecast - t.real) ** 2)), "leans_home": np.mean(t.forecast - t.real), "brier": np.mean((p - won) ** 2), "log_loss": -np.mean(np.where(won > 0, np.log(p), np.log(1 - p))),
            "slope": odds.probit(norm.ppf(p)[:, None], won)[0], **split(p, won)}
    for name in plain:
        gain, give = odds.closer(t, "chance", name, reps=500)
        out[f"against_{name}"] = {"brier": np.mean((t[name] - won) ** 2), "gain": gain, "give_or_take": give}
    return out


def ranges(path, res):
    """How many teams ended inside each week's 80% range. Only once the season is over."""
    t = pd.read_csv(path)
    name = pd.read_parquet(today.LIVE / "schedule.parquet", columns=["home_team_id", "home_team_abbreviation"]).drop_duplicates().set_index("home_team_id").home_team_abbreviation
    wins = pd.concat([pd.Series(res.won.to_numpy(), res.home), pd.Series(1 - res.won.to_numpy(), res.away)]).groupby(level=0).sum().rename(index=name)
    t = t[t.season == Y].assign(did=lambda x: x.team.map(wins))
    return {"teams_inside_80": float(((t.did >= t.low) & (t.did <= t.high)).mean()), "wins_miss": float(((t.wins - t.did) ** 2).mean() ** .5), "weeks": int(t.week.nunique())}


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def grades(folder):
    c = pd.read_csv(levers.FORECASTS)
    sd, edge = pd.read_csv(simulate.SAVED).sd.iloc[0], 2 * float(c.home[c.version == settings.JOINED].iloc[0])
    res = results().assign(edge=edge)
    res = res.assign(home_only=norm.cdf(res.edge / sd), margin_so_far=norm.cdf(so_far(res) / sd))
    plain, path = ["home_only", "margin_so_far"], folder / "forecasts.csv"
    g = replayed(res)
    g = g.assign(chance=norm.cdf(g.forecast / sd))
    t = saved(path, res) if path.exists() else g[:0]
    bells = alarms.report(g.assign(date=g.day, miss=g.forecast - g.real, day=(g.day - g.day.min()).dt.days))
    out = {"through": f"{g.day.max():%Y-%m-%d}", "saved": grade(t, plain), "replayed": grade(g, plain), "not_replayed": len(res) - len(g), "alarms": bells}
    if odds.results(Y, today.LIVE).home_pts.notna().all() and (folder / "wins.csv").exists():
        out["ranges"] = ranges(folder / "wins.csv", res)
    return tidy(out)


def write(new, path):
    """Save the grades, with the alarms that rang for the first time."""
    old = json.loads(path.read_text()) if path.exists() else {}
    rang = lambda d: {k for k, a in d.get("alarms", {}).items() if a["rang"]} if d.get("season") == Y else set()
    new = {"season": Y, **new}
    new["new_alarms"] = sorted(rang(new) - rang(old))
    path.write_text(json.dumps(new, indent=1, allow_nan=False) + "\n")
    return new


def show(d):
    for k in ("saved", "replayed"):
        print(k, d[k])
    for k, a in d["alarms"].items():
        print(f"{k:8} {a['full']:.0%} full, {a['most']:.0%} at most" + (f", RANG on {a['rang']}: {a['means']}" if a["rang"] else "" if a["used"] else ", shown only: it failed its test"))


if __name__ == "__main__":
    folder = Path(next((a for a in sys.argv[1:] if not a.startswith("-")), "results"))
    if "--ring" in sys.argv:
        d = json.loads((folder / "grades.json").read_text()) if (folder / "grades.json").exists() else {}
        if d.get("new_alarms"):
            raise SystemExit("New alarm: " + "; ".join(f"{k}, {d['alarms'][k]['means']}" for k in d["new_alarms"]) + ". Look at the data first, then at the league. Nothing in the model has changed.")
        raise SystemExit
    try:
        if "--keep" in sys.argv:
            s = simulate.season()
            if s.home is not None:
                keep(s, folder, datetime.now(timezone.utc))
            raise SystemExit
        show(write(grades(folder), folder / "grades.json"))
    except live_season.NotYet as why:
        print(why)
