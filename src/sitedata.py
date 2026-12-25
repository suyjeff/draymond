"""Everything the website shows beyond latest.json. Usage: python src/sitedata.py results/latest.json site-data

Reads the files publish.py has just used, so the ratings are the published ones. The daily job puts what it writes on the
`site-data` branch, which only ever holds the latest version:
    players.json         one row per player: who he is, box-score totals, rates, on/off, rating by week and where it comes from
    players/{id}.json    his past seasons, every game of this one and every shot
    games.json           every game of the season with its forecast, played or not
    lineups.json         how each team's usual fives have done
    seasons/{year}.json  the same table for past seasons, named by the year they started
Tables are {"columns": [...], "rows": [[...], ...]}, which is a third of the size of a name for every number.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

import grade
import levers
import live_season
import odds
import playing
import settings
import simulate
import today
import update
from fetch import RAW, SHOTS, clock, get
from publish import label, played as played_to, saved
from ratings import ROOT

T = settings.TRACKED
CAREERS, SPLIT = ROOT / "reference" / "careers.csv", ROOT / "reference" / "levers" / f"{T}_parts.csv"
PARTS = ["off_stats", "off_court", "def_stats", "def_court"]
TOGETHER = 200                  # possessions, both ends, before a lineup is listed: about 50 minutes. Our choice, not tuned
MISSING = .02                   # the share of shots that may be missing from the shot file before we call it broken. Our choice
COUNTS = {"points": "points", "oreb": "rebounds_offensive", "dreb": "rebounds_defensive", "assists": "assists", "steals": "steals", "blocks": "blocks", "turnovers": "turnovers", "fouls": "fouls_personal",
          "fgm": "field_goals_made", "fga": "field_goals_attempted", "fg3m": "three_pointers_made", "fg3a": "three_pointers_attempted", "ftm": "free_throws_made", "fta": "free_throws_attempted", "plus_minus": "plus_minus_points"}
PER_100 = ["points", "rebounds", "assists", "steals", "blocks", "turnovers", "fg3a"]


# ---- box scores ----

def played(b):
    """One row per player and game he got into, with short names for the columns."""
    t = pd.DataFrame({"game": b.game_id, "player": b.person_id, "team": b.team_tricode, "home": b.side == "home", "name": b.first_name.fillna("") + " " + b.family_name.fillna(""),
                      "started": b.position.notna(), "minutes": clock(b.minutes), **{k: b[c].fillna(0).astype(int) for k, c in COUNTS.items()}})
    return t[t.minutes > 0].assign(name=t.name.str.strip())


def totals(b, used, players, poss):
    """Box-score totals per player. `poss` are the possessions behind his numbers per 100, garbage time included. They only
    cover the games in `used`, so the rates only count those."""
    t = played(b)
    last = t.sort_values("game").groupby("player")
    out = t.groupby("player")[["started", "minutes", *COUNTS]].sum().rename(columns={"started": "starts"})
    out.insert(0, "games", t.groupby("player").size())
    out.insert(0, "team", t.groupby(["player", "team"]).minutes.sum().sort_values().reset_index().groupby("player").team.last())      # where he played most
    out.insert(0, "name", last.name.last())
    some = t[t.game.isin(used)].groupby("player")[list(COUNTS)].sum()
    some["rebounds"] = some.oreb + some.dreb
    n = pd.Series(poss, players)
    for k in PER_100:
        out[f"{k}_100"] = some[k] / n.where(n > 0) * 100
    return out


def shares(t):
    """Shooting percentages, by their usual formulas. True shooting counts a free throw as 0.44 of a shot."""
    part = lambda a, b: a / b.where(b > 0)
    return t.assign(fg=part(t.fgm, t.fga), fg3=part(t.fg3m, t.fg3a), ft=part(t.ftm, t.fta), efg=part(t.fgm + .5 * t.fg3m, t.fga), ts=part(t.points, 2 * (t.fga + .44 * t.fta)))


# ---- on the floor ----

def on_off(s):
    """His teams' points per 100 possessions, scored and allowed, with him on the floor and without. Garbage time is out, as in
    the ratings. "Off" only counts games he got into: a game he missed says little about him, and a trade can't mix two
    teams. (Our choice.)"""
    m, (games, g) = len(s.players), np.unique(s.game, return_inverse=True)
    k, teams = len(games), np.unique(np.r_[s.off, s.dfn])
    count = lambda at, y, n: np.stack([np.bincount(at, minlength=n), np.bincount(at, y, minlength=n)]).astype(float)
    out, there = {}, np.full((m, k), -1)
    for five, side in ((s.o, s.off), (s.d, s.dfn)):
        there[five, g[:, None]] = np.searchsorted(teams, side)[:, None]
    p, at = np.nonzero(there >= 0)
    ends = {}
    for end, five, side in (("scored", s.o, s.off), ("allowed", s.d, s.dfn)):
        team = count(np.searchsorted(teams, side) * k + g, s.pts, len(teams) * k)
        on = count(five.ravel(), np.repeat(s.pts, 5), m)
        every = np.stack([np.bincount(p, x[there[p, at] * k + at], minlength=m) for x in team])
        ends[end] = on, every - on
    for i, when in enumerate(("on", "off")):
        for end, x in ends.items():
            n, pts = x[i].round(6)
            out[f"{when}_{end}"] = np.where(n > 0, pts / np.maximum(n, 1), np.nan)
    out["off_possessions"] = (ends["scored"][1][0] + ends["allowed"][1][0]).round().astype(int)
    out["on_off"] = out["on_scored"] - out["on_allowed"] - out["off_scored"] + out["off_allowed"]
    return out


def lineups(s):
    """Every five that has played at least TOGETHER possessions, without garbage time."""
    rows = [pd.DataFrame(np.sort(s.players[five], axis=1)).assign(team=side, pts=s.pts, end=end) for five, side, end in ((s.o, s.off, "scored"), (s.d, s.dfn, "allowed"))]
    t = pd.concat(rows).groupby(["team", 0, 1, 2, 3, 4, "end"]).pts.agg(["size", "mean"]).unstack()
    n = t["size"].fillna(0).sum(axis=1).astype(int)
    t = pd.DataFrame({"possessions": n, "scored": t["mean"].scored, "allowed": t["mean"].allowed})[n >= TOGETHER]
    t["net"] = t.scored - t.allowed
    t = t.reset_index()
    return t.assign(players=t[[0, 1, 2, 3, 4]].to_numpy().tolist()).drop(columns=[0, 1, 2, 3, 4]).sort_values(["team", "possessions"], ascending=[True, False], ignore_index=True)


# ---- ratings ----

def pulls(y):
    """The settings the weekly corrections of a past season use, as in odds.every_week()."""
    o = pd.read_parquet(ROOT / "data" / "forecast" / "stage10_options.parquet").set_index("season")
    o = o.loc[min(max(y, settings.FORECAST[0]), o.index.max())]            # a season after the exam keeps the exam's
    return update.How(float(o.pull_off), float(o.pull_def))


def trend(s):
    """Everyone's rating at the start of every week and now, against an average player: {end: players x weeks}. The first is
    the forecast from before the season. Also the parts of that forecast, the day of every game, and what it was all made from."""
    v = levers.debut(pd.read_csv(levers.FORECASTS), today.LIVE)
    v = v[v.version == settings.JOINED]
    run, day = today.live(s, v)
    v = v.set_index("player")
    level = lambda x: x - np.average(x, weights=s.poss, axis=0)
    start = {c: v[c].reindex(s.players).fillna(v[c][0]).to_numpy() for c in ("off", "def")}
    weeks = {c: [level(x)] for c, x in start.items()}
    for _, b in run.states(today.how()):
        weeks["off"].append(level(start["off"] + b[:run.m, 0]))
        weeks["def"].append(level(start["def"] + b[run.m:2 * run.m, 0]))
    split = pd.read_csv(SPLIT).set_index("player").reindex(s.players).fillna(0)     # a newcomer has no stats and no results behind him
    return {c: np.column_stack(x) for c, x in weeks.items()}, level(split[PARTS]), day, (run, np.r_[start["off"], start["def"]])


def last_change(run, start, how, last):
    """What each player's last game did to his rating: the rating now minus the one we would have if that game, with everyone in it,
    had never been played. Nothing is approximated: the ratings are worked out again without it. `last` is a game per player, blank
    where the ratings leave his last game out."""
    if how.recent != 1 or how.team or how.settle or how.luck or how.unsure:
        raise SystemExit("These settings need more than results, which last_change() doesn't take out.")
    m, p = run.m, 2 * run.m
    A, c, x, y, n = (sum(part) for part in zip(*run.sums))
    A, c, x, y = A.toarray()[:p, :p], c[:p, 0], x[:p], y[0]
    pull = np.r_[np.full(m, how.pull_off), np.full(m, how.pull_def)]

    def rating(rows):
        """Everyone's, without the possessions in `rows`."""
        X, Y = run.X[rows][:, :p], run.miss[rows]
        sx, k = x - np.asarray(X.sum(0)).ravel(), n - len(rows)
        G = A - (X.T @ X).toarray() - np.outer(sx, sx) / k
        G[np.diag_indices(p)] += pull
        b = start + cho_solve(cho_factor(G, lower=True, overwrite_a=True), c - X.T @ Y - sx * (y - Y.sum()) / k)
        total = b[:m] + b[m:]
        return total - np.average(total, weights=run.s.poss - np.bincount(np.r_[run.s.o[rows].ravel(), run.s.d[rows].ravel()], minlength=m))

    now, out = rating(np.arange(0)), np.full(m, np.nan)
    for game in np.unique(last[~np.isnan(last)]):
        who = last == game
        out[who] = (now - rating(np.flatnonzero(run.s.game == game)))[who]
    return out


def comes_from(t):
    """Where a rating comes from, both ends together. The parts add up to the rating."""
    stats, court = t.off_stats + t.def_stats, t.off_court + t.def_court
    return pd.DataFrame({"from_stats": stats, "from_court": court, "from_rest": t.off_before + t.def_before - stats - court, "from_season": t["off"] + t["def"] - t.off_before - t.def_before})


# ---- the files ----

def bio():
    """Who everyone is, from this season's roster and bio files, and birthdates from any roster we have."""
    r, b = pd.read_csv(today.LIVE / "roster.csv", dtype={"num": str}).drop_duplicates("player_id").set_index("player_id"), pd.read_parquet(today.LIVE / "bio.parquet").drop_duplicates("player_id").set_index("player_id")
    old = [pd.read_csv(p, usecols=["player_id", "birth_date"]) for y in range(settings.TUNE[0], T) if (p := RAW / str(y) / "roster.csv").exists()]
    born = pd.concat([r.birth_date.reset_index(), *old]).dropna().drop_duplicates("player_id").set_index("player_id").birth_date
    pick = lambda c: pd.to_numeric(b[c], errors="coerce")
    t = pd.DataFrame({"position": r.position, "number": r.num, "height": b.player_height_inches, "weight": pd.to_numeric(b.player_weight, errors="coerce"), "college": b.college, "country": b.country,
                      "draft_year": pick("draft_year"), "draft_pick": pick("draft_number"), "usage": b.usg_pct})
    return t.join(pd.to_datetime(born, format="%b %d, %Y").rename("born"), how="outer")


def plain(v):
    """A value as JSON has it: whole numbers without a point, three decimals, and null for a blank."""
    if isinstance(v, (list, np.ndarray)):
        return [plain(x) for x in v]
    if isinstance(v, pd.Timestamp):
        return f"{v:%Y-%m-%d}"
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or v is pd.NaT or isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    if isinstance(v, (float, np.floating)):
        return int(v) if float(v).is_integer() else round(float(v), 3)
    return int(v) if isinstance(v, np.integer) else v


def table(t):
    return {"columns": list(t.columns), "rows": [[plain(v) for v in r] for r in t.astype(object).itertuples(index=False, name=None)]}


def ranked(t, per_season=1.0):
    """The place of each regular by rating. `per_season` scales possessions up to a full season."""
    regular = t.possessions * per_season >= settings.REGULAR
    return t.rating.where(regular).rank(ascending=False, method="first")


def past():
    """careers.csv, with what can be worked out from it."""
    t = shares(pd.read_csv(CAREERS))
    t = pd.concat([t, comes_from(t)], axis=1).assign(rating=t["off"] + t["def"], before_season=t.off_before + t.def_before)
    t["rank"] = t.groupby("season", group_keys=False)[["rating", "possessions"]].apply(ranked)
    return t.drop(columns=[*PARTS, "off_before", "def_before"]).rename(columns={"off": "offense", "def": "defense", "player": "id"})


def logs(b):
    """Every game of every player, the oldest first."""
    t, sched = played(b), pd.read_parquet(today.LIVE / "schedule.parquet")
    sched = sched[sched.game_id.str.startswith("002")].assign(game=lambda x: x.game_id.astype(int)).set_index("game")
    side = lambda a, h: np.where(t.home, t.game.map(sched[h]), t.game.map(sched[a]))
    t = t.assign(day=t.game.map(pd.to_datetime(sched.game_date)), opponent=side("home_team_abbreviation", "away_team_abbreviation"), team_points=side("away_pts", "home_pts"), opponent_points=side("home_pts", "away_pts"))
    return t.sort_values(["day", "game"])[["player", "game", "day", "team", "opponent", "home", "team_points", "opponent_points", "started", "minutes", *COUNTS]]


def shots(games):
    """Every shot. x and y are in feet from the basket, y toward half court."""
    t = pd.read_parquet(today.LIVE / "shots.parquet")
    t = t[(t.season_type_id.astype(int) == 2)].assign(game=lambda x: x.game_id.astype(int))
    t = t[t.game.isin(games)]
    return pd.DataFrame({"player": t.person_id.astype(int), "game": t.game, "period": t.period, "x": t.x_legacy / 10, "y": t.y_legacy / 10, "distance": t.shot_distance, "value": t.shot_value, "made": t.shot_result == "Made", "type": t.sub_type})


def forecasts(season, path):
    """Every game of the regular season with our forecast, seen from the home team. kind says when the forecast was made:
    saved      before noon in New York on the day of the game, and kept (grade.py). The only kind that is proof
    replayed   made again later, from the ratings at the start of that week. For games without a saved one
    current    for a game still to come, from the ratings as they are now
    A finished game that has neither is blank. So is the day of a postponed game without a new date."""
    x = playing.schedule(T, today.LIVE)
    t = x[x.home].set_index("game")[["day", "team"]].rename(columns={"team": "home"}).assign(away=x[~x.home].set_index("game").team)
    res, sd = grade.results(), pd.read_csv(simulate.SAVED).sd.iloc[0]
    t = t.join(odds.results(T, today.LIVE).set_index("game")[["home_pts", "away_pts"]].rename(columns={"home_pts": "home_points", "away_pts": "away_points"}))
    final = t.index.isin(res.game)
    t.loc[~final, ["home_points", "away_points"]] = np.nan
    old = grade.replayed(res)
    kinds = [old.assign(chance=norm.cdf(old.forecast / sd), kind="replayed")]
    if path.exists():
        kinds.append(grade.saved(path, res).assign(kind="saved"))
    if season.home is not None:
        kinds.append(pd.DataFrame({"game": season.x.g.game, "chance": season.home, "forecast": season.lead, "kind": "current"}))
    f = pd.concat([k[["game", "chance", "forecast", "kind"]] for k in kinds]).drop_duplicates("game", keep="last").set_index("game")
    t = t.join(f.rename(columns={"forecast": "margin"}))
    t["day"] = t.day.where(final | (t.day > played_to(season.x)))              # the same line publish.py draws for the next games
    t["home"], t["away"] = t.home.map(season.name), t.away.map(season.name)
    return t.reset_index().sort_values(["day", "game"], ignore_index=True)[["game", "day", "home", "away", "home_points", "away_points", "chance", "margin", "kind"]]


def build(latest, path):
    """{file name: what goes in it}. `path` is where the saved forecasts are."""
    s, games, _, names, dropped = live_season.season()
    b = pd.read_csv(today.LIVE / "box.csv", low_memory=False)
    b = b[b.season_type_id == 2]
    weeks, split, day, made = trend(s)
    if f"{day.max():%Y-%m-%d}" != latest["through"]:
        raise SystemExit(f"Not written: latest.json goes through {latest['through']} and these files through {day.max():%Y-%m-%d}.")
    monday = day.min() - pd.Timedelta(days=day.min().weekday())
    P = pd.DataFrame(latest["players"]).set_index("id").rename(columns={"minutes": "projected_minutes"})
    t = split.set_axis(s.players).assign(off_before=weeks["off"][:, 0], def_before=weeks["def"][:, 0], off=weeks["off"][:, -1], **{"def": weeks["def"][:, -1]})
    t = pd.concat([totals(b, games.game, s.players, s.box_poss).drop(columns=["name", "team"]), pd.DataFrame(on_off(s), index=s.players), comes_from(t)], axis=1)
    t["trend"] = pd.Series(list((weeks["off"] + weeks["def"]).round(2)), s.players)
    t["trend_offense"], t["trend_defense"] = (pd.Series(list(weeks[c].round(2)), s.players) for c in ("off", "def"))
    old, log, shot = past(), logs(b), shots(set(b.game_id))
    end = log.groupby("player").tail(1).set_index("player")                 # his last game, also when the ratings leave it out
    known = end.game.where(end.game.isin(games.game)).reindex(s.players).to_numpy(float)
    t["last_game"], t["last_opponent"] = end.day, end.opponent
    t["last_change"] = pd.Series(last_change(*made, today.how(), known), s.players)
    t = shares(P.join(t).join(bio()))
    t["age"] = ((pd.Timestamp(latest["through"]) - t.born).dt.days / 365.25).round(1)
    t["rank"] = ranked(t, live_season.GAMES / latest["games"])
    t = t.drop(columns="born").rename_axis("id").reset_index()
    head = {k: latest[k] for k in ("updated", "season", "through", "games")}
    out = {"players.json": {**head, "weeks": ["before the season", *(f"{monday + pd.Timedelta(weeks=i):%Y-%m-%d}" for i in range(1, weeks["off"].shape[1] - 1)), "now"],
                            "players": table(t)}}
    g = forecasts(simulate.season(), path)
    out["games.json"] = {**head, "forecasts": table(g)}
    out["players.json"]["left_out"] = sorted(set(dropped) | set(g.game[g.home_points.notna()]) - set(games.game))      # also what has a score but no possessions yet
    five = lineups(s)
    name = b.drop_duplicates("team_id").set_index("team_id").team_tricode
    out["lineups.json"] = {**head, "at_least": TOGETHER, "lineups": table(five.assign(team=five.team.map(name)))}
    for y, x in old.groupby("season"):
        out[f"seasons/{y}.json"] = {"season": label(y), "players": table(x.drop(columns="season").sort_values(["rating", "minutes"], ascending=False))}
    part = lambda x: dict(list(x.groupby("id" if "id" in x else "player")))
    old, log, shot = part(old), part(log), part(shot)
    empty = lambda d: next(iter(d.values()))[:0]
    for p, who in zip(t.id, t.name):
        mine = old.get(p, empty(old))
        out[f"players/{p}.json"] = {"id": p, "name": who, **{k: latest[k] for k in ("season", "through")}, "seasons": table(mine.assign(season=mine.season.map(label)).drop(columns=["id", "name"])),
                                    "games": table(log.get(p, empty(log)).drop(columns="player")), "shots": table(shot.get(p, empty(shot)).drop(columns="player"))}
    return out


def wrong(files, latest):
    """What can't be right. An empty list means the files can go out."""
    out, t = [], pd.DataFrame(files["players.json"]["players"]["rows"], columns=files["players.json"]["players"]["columns"]).set_index("id")
    say = lambda bad, text: out.append(text) if bad else None
    P = pd.DataFrame(latest["players"]).set_index("id")
    say(set(t.index) != set(P.index) or not t.index.is_unique, "the players aren't the ones in latest.json")
    say(t[["games", "minutes", "trend", "off_possessions", "from_stats"]].isna().any().any(), "a player has no box score, trend or possessions")
    if out:
        return out
    ends = np.array([[x[0], x[-1]] for x in t.trend], float)
    say(np.abs(ends - P[["before_season", "rating"]].reindex(t.index)).to_numpy().max() > .02, "the weekly ratings don't end at the published ones")
    say((t[["from_stats", "from_court", "from_rest", "from_season"]].sum(axis=1) - t.rating).abs().max() > .02, "the parts of a rating don't add up")
    logs = [f for k, f in files.items() if k.startswith("players/")]
    say(sum(len(f["games"]["rows"]) for f in logs) != t.games.sum(), "the game logs don't add up to the games played")
    seen = sum(len(f["shots"]["rows"]) for f in logs)
    say(abs(seen / t.fga.sum() - 1) > MISSING, f"{seen:,} shots, where the box scores have {t.fga.sum():,}")
    g = files["games.json"]["forecasts"]
    g = pd.DataFrame(g["rows"], columns=g["columns"])
    final = g.home_points.notna()
    say(len(g) > live_season.GAMES or not g.game.is_unique or final.sum() < latest["games"], "the list of games isn't the season's")                          # about 30 have no teams until the NBA Cup's groups are done, so fewer is fine
    say(g.chance[~final].isna().any() or (g.kind[~final] != "current").any() or (g.kind[final] == "current").any(), "a game to come has no forecast, or a finished one has today's")
    lost = final & g.chance.isna() & ~g.game.isin(files["players.json"]["left_out"])      # a game the ratings leave out can't be replayed
    say(lost.sum() > max(2, MISSING * final.sum()) or not g.chance.dropna().between(0, 1).all(), "forecasts of games are missing or impossible")
    soon = g[~final & g.day.notna()].set_index(["day", "home", "away"]).chance
    say(any(abs(soon.get((x["day"], x["home"], x["away"]), 9) - x["home_wins"]) > .002 for x in latest["next_games"]), "the next games' chances aren't the published ones")
    say(not files["lineups.json"]["lineups"]["rows"] and latest["games"] > 200, "there are no lineups")
    return out


def write(files, folder):
    """Replace the folder's files. Someone who is no longer in latest.json shouldn't keep an old one."""
    for d in ("players", "seasons"):
        shutil.rmtree(folder / d, ignore_errors=True)
        (folder / d).mkdir(parents=True)
    for name, x in files.items():
        text = json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        (folder / name).write_text(text + "\n", encoding="utf-8")


def fetch():
    new = today.LIVE / "new_shots.parquet"
    new.unlink(missing_ok=True)
    get(SHOTS.format(y1=T + 1), new)
    new.replace(today.LIVE / "shots.parquet")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python src/sitedata.py results/latest.json site-data")
    latest = saved(Path(sys.argv[1]))
    if not latest or latest["season"] != label(T):                          # publish.py says when that is a fault
        print("No ratings for this season yet.")
        raise SystemExit
    fetch()
    files = build(latest, Path(sys.argv[1]).with_name("forecasts.csv"))
    if bad := wrong(files, latest):
        raise SystemExit("Not written: " + "; ".join(bad))
    write(files, Path(sys.argv[2]))
    print(f"{len(files)} files, {sum(p.stat().st_size for p in Path(sys.argv[2]).rglob('*.json')) / 1e6:.1f} MB")
