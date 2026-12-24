"""Who plays, and how much? Usage: python src/playing.py   (tests it on past seasons, after src/update.py)

For every team game: each player's chance to play and his minutes if he does, from the box scores before that day. The
rules, and what it is compared with, are in settings.py under stage 16.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

import odds
import settings
from fetch import RAW, clock
from forecast import spread
from ratings import ROOT
from stage3 import FIRST

OUT = ROOT / "data" / "forecast"
SAVED = ROOT / "reference" / "playing.csv"                                  # what the past taught, for the season being played
FACTS = ["one", "played", "few", "many", "season", "run", "hurt", "rest", "away", "minutes", "minutes played", "new", "tired", "tired minutes", "late", "late minutes"]


def reason(c):
    """Why a player in the box score didn't play. The wording changes over the years: until 2016-17 the injury itself is named."""
    c = str(c).upper()
    if "COACH" in c or c == "NAN":
        return "coach"
    if any(w in c for w in ("SUSPEN", "PERSONAL", "TRADE", "NOT WITH TEAM", "G LEAGUE")):
        return "other"
    return "rest" if "REST" in c else "hurt"


def boxes(y, folder=None):
    """Everyone listed in a regular-season box score: game, team, player, minutes played, why not."""
    b = pd.read_csv((folder or RAW / str(y)) / "box.csv", usecols=["game_id", "team_id", "person_id", "minutes", "comment", "season_type_id"], low_memory=False)
    b = b[b.season_type_id == 2]
    out = pd.DataFrame({"game": b.game_id, "team": b.team_id, "player": b.person_id, "played": clock(b.minutes)})
    out["why"] = np.where(out.played > 0, "", b.comment.map(reason))
    return out.drop_duplicates(["game", "player"])


def schedule(y, folder=None):
    """Every team's games in order, those still to come included: game, team, day, n, home, and whether it played the day before."""
    t = pd.read_parquet((folder or RAW / str(y)) / "schedule.parquet", columns=["game_id", "game_date", "home_team_id", "away_team_id"])
    t = t[t.game_id.str.startswith("002")]
    t = pd.concat([pd.DataFrame({"game": t.game_id.astype(int), "team": t[f"{side}_team_id"].astype(int), "day": pd.to_datetime(t.game_date), "home": side == "home"}) for side in ("home", "away")])
    return numbered(t)


def numbered(t):
    """A schedule in order, with each team's games counted from 0 and whether it played the day before."""
    t = t.sort_values(["team", "day", "game"], ignore_index=True)
    t["n"] = t.groupby("team").cumcount()
    t["tired"] = (t.groupby("team").day.diff().dt.days == 1).astype(float)
    return t


def as_of_now(games, left, b):
    """The schedule of a season under way, and which of its games are still to come. A finished game whose box score hasn't been posted
    is left out, or everyone would seem to have missed it. A game that should have been played by now was postponed: without a new date
    it goes right after the latest results, or its teams would be forecast from what was known on the old one."""
    keep = left | games.game.isin(b.game).to_numpy()
    games, left = games[keep].copy(), left[keep]
    latest = games.day[~left].max()
    games.loc[left & (games.day < latest).to_numpy(), "day"] = latest + pd.Timedelta(days=1)
    coming = set(games.game[left])
    games = numbered(games)
    return games, games.game.isin(coming).to_numpy()


def average(b, last, wane):
    """Each player's usual minutes after each game he played: recent games count more, and last season's average counts as USUAL games."""
    keep, out, sums = .5 ** (1 / wane), np.empty(len(b)), {}
    for i, (p, x) in enumerate(zip(b.player.to_numpy(), b.played.to_numpy())):
        s, n = sums.get(p, (0.0, 0.0))
        s, n = keep * s + x, keep * n + 1
        sums[p] = s, n
        out[i] = (s + settings.USUAL * last.get(p, settings.DEBUT)) / (n + settings.USUAL)
    return out


def table(b, games, last):
    """One row per team game and player the team could have: everyone it has had in a box score whose latest box score before that
    day was with this team. What the row knows comes from earlier days only, except `minutes_played`, which is what happened.
    `b` is boxes(), `games` is schedule() and `last` last season's average minutes. Minutes come with every half-life in WANE."""
    b = b.merge(games[["game", "team", "day", "n"]], on=["game", "team"]).sort_values(["day", "game"], ignore_index=True)
    seen = b.groupby(["team", "player"]).day.min().rename("first").reset_index()
    t = games.merge(seen, on="team")
    t = t[t.day >= t["first"]].sort_values(["day", "game"], ignore_index=True)
    listed = b[["day", "player", "team"]].rename(columns={"team": "with"}).sort_values("day")
    t = pd.merge_asof(t, listed, on="day", by="player", allow_exact_matches=False)
    t = t.merge(b[["game", "team", "player", "played", "why"]], on=["game", "team", "player"], how="left")
    t["known"] = t["with"] == t.team                                      # before the game he was one of theirs
    t = t[t.known | t.played.notna()]
    t["why"] = t.why.fillna("away")                                        # not in the box score at all: inactive, or gone
    t["minutes_played"] = t.pop("played").fillna(0.0)

    did = b[b.played > 0].copy()
    for w in settings.WANE:
        did[f"usual_{w}"] = average(did, last, w)
    names = [f"usual_{w}" for w in settings.WANE]
    t = pd.merge_asof(t.sort_values("day"), did[["day", "player", *names]].sort_values("day"), on="day", by="player", allow_exact_matches=False)
    for c in names:
        t[c] = t[c].fillna(t.player.map(last)).fillna(settings.DEBUT)

    t = t.sort_values(["team", "player", "n"], ignore_index=True)
    on, why = (t.minutes_played > 0).to_numpy(float), t.why.to_numpy()
    start = (t.team.ne(t.team.shift()) | t.player.ne(t.player.shift())).to_numpy()
    facts = {k: np.zeros(len(t)) for k in ("played", "few", "many", "season", "run", "hurt", "rest", "away", "new")}
    for i in range(len(t)):                                                # from the row before: nothing here sees its own game
        if start[i]:
            few = many = total = count = run = 0.0
        else:
            x = on[i - 1]
            few, many, total, count, run = .8 * few + .2 * x, .95 * many + .05 * x, total + x, count + 1, 0.0 if x else run + 1
            facts["played"][i], facts["few"][i], facts["many"][i] = x, few / (1 - .8 ** count), many / (1 - .95 ** count)
            facts["season"][i], facts["run"][i], facts["new"][i] = total / count, np.log1p(run), 1 / (1 + count)
            if why[i - 1] in ("hurt", "rest", "away"):
                facts[why[i - 1]][i] = 1
            elif why[i - 1] == "other":
                facts["away"][i] = 1
    return t.assign(**facts).drop(columns=["with", "first", "why"])


def columns(t, usual, tired=None, n=None):
    """The facts a chance is made from, in the order of FACTS. `tired` and `n` are of the game that is asked about."""
    tired, late = t.tired if tired is None else tired, (t.n if n is None else n) / 82
    m = usual / 48
    return np.column_stack([np.ones(len(t)), t.played, t.few, t.many, t.season, t.run, t.hurt, t.rest, t.away, m, m * t.played, t.new, tired, tired * m, late, late * m]).astype(float)


def later(t, h):
    """For each row, the row of the same player and team h - 1 games further on, or -1. Rows of one player are in order."""
    at = np.arange(len(t)) + h - 1
    ok = at < len(t)
    at = np.where(ok, at, 0)
    ok &= (t.team.to_numpy()[at] == t.team.to_numpy()) & (t.player.to_numpy()[at] == t.player.to_numpy()) & (t.n.to_numpy()[at] == t.n.to_numpy() + h - 1)
    return np.where(ok, at, -1)


def learn(tables):
    """The half-life of minutes, and the weights of the facts for each number of games in AHEAD, from whole seasons."""
    t = pd.concat(tables, ignore_index=True)
    on = t[t.minutes_played > 0]
    wane = min(settings.WANE, key=lambda w: ((on[f"usual_{w}"] - on.minutes_played) ** 2).mean())
    usual, played, weights = t[f"usual_{wane}"].to_numpy(), (t.minutes_played > 0).to_numpy(float), []
    season = np.concatenate([np.full(len(x), i) for i, x in enumerate(tables)])
    for h in settings.AHEAD:
        at = later(t, h)
        ok = (at >= 0) & t.known.to_numpy() & (season[at] == season)
        at = at[ok]
        weights.append(odds.probit(columns(t[ok], usual[ok], t.tired.to_numpy()[at], t.n.to_numpy()[at]), played[at]))
    return wane, np.array(weights)


def chances(t, usual, weights, ahead=1, tired=None, n=None):
    """The chance to play, `ahead` team games from now, on the bell curve's own scale (norm.cdf makes it a chance)."""
    z = columns(t, usual, tired, n) @ weights.T
    x = np.interp(np.log2(ahead), np.log2(settings.AHEAD), np.arange(len(settings.AHEAD)))
    low = np.minimum(np.floor(x).astype(int), len(settings.AHEAD) - 2)
    i = np.arange(len(z))
    return z[i, low] * (1 - (x - low)) + z[i, low + 1] * (x - low)


def before(y):
    """Last season's average minutes, by player."""
    if not (RAW / str(y - 1) / "box.csv").exists():
        return {}
    b = boxes(y - 1)
    return b[b.played > 0].groupby("player").played.mean().to_dict()


def season(y):
    b, games = boxes(y), schedule(y)
    return table(b, numbered(games[games.game.isin(b.game)].copy()), before(y))              # one game of 2012-13 was never played


def tonight(t, fit):
    """Expected minutes in every game: his chance times his minutes. A team's first game has nobody before it, so there, as in
    odds.blind, it is who played."""
    wane, weights = fit
    usual = t[f"usual_{wane}"].to_numpy()
    first = ~t.known.groupby([t.game, t.team]).transform("any").to_numpy()
    x = np.where(first, np.where(t.minutes_played > 0, usual, 0), np.where(t.known, norm.cdf(chances(t, usual, weights)) * usual, 0))
    return t[["game", "team", "player", "minutes_played"]].assign(expect=x)


def scored(times, w, g):
    """Our margin for every game, home minus away, with these expected minutes. `w` is an odds.Weekly, `g` games with home and away."""
    x = odds.full(times[times.game.isin(w.week.index)])
    points = x.expect / 48 * w.rating(x.player, x.game.map(w.week))
    team = points.groupby([x.game, x.team]).sum()
    side = lambda c: team.reindex(pd.MultiIndex.from_frame(g[["game", c]])).to_numpy()
    return side("home") - side("away") + 2 * w.home


def judge(t, a, b, sides, spans):
    """How much smaller a's typical miss is than b's in each span of seasons."""
    rows = []
    for name, seasons in spans:
        x = t[t.season.isin(seasons)]
        gain, sure = spread(x, a, b, sides)
        rows.append({"seasons": name, "n": len(x), b: (x[b] ** 2).mean() ** .5, a: (x[a] ** 2).mean() ** .5, "gain": gain, "give or take": sure})
    return pd.DataFrame(rows).set_index("seasons")


SPANS = [("2015-16 to 2022-23", settings.FORECAST), ("exam seasons", settings.EXAM)]

if __name__ == "__main__":
    every = range(settings.TUNE[0], settings.EXAM[-1] + 1)
    with ProcessPoolExecutor(5) as ex:
        T = dict(zip(every, ex.map(season, every)))
        fits = dict(zip(range(FIRST, settings.TRACKED + 1), ex.map(learn, [[T[y] for y in every if y < x] for x in range(FIRST, settings.TRACKED + 1)])))
    kept = pd.DataFrame([{"for": y, "wane": f[0], "ahead": h, **dict(zip(FACTS, w))} for y, f in fits.items() for h, w in zip(settings.AHEAD, f[1])])
    kept.to_parquet(OUT / "playing.parquet")
    kept[kept["for"] == settings.TRACKED].to_csv(SAVED, index=False)
    W = odds.every_week()
    G, P = [], []
    for y in range(FIRST, settings.EXAM[-1] + 1):
        new = tonight(T[y], fits[y])
        times = odds.minutes(y)
        old = odds.full(odds.blind(odds.usual(times, odds.minutes(y - 1))))
        g = pd.read_parquet(ROOT / "data" / "built" / str(y) / "games.parquet")[["game", "home", "away"]]
        g = g[g.game.isin(W[y].week.index)].merge(odds.results(y), on="game", validate="1:1").assign(season=y)
        G.append(g.assign(new=scored(new, W[y], g), blind=scored(old, W[y], g)))
        p = odds.full(new).merge(old, on=["game", "team", "player"], how="outer", suffixes=("", "_old"))
        p = p.merge(times[["game", "team", "player", "played"]], on=["game", "team", "player"], how="outer").fillna({"expect": 0, "expect_old": 0, "played": 0})
        P.append(pd.DataFrame({"season": y, "team": p.team, "new": p.expect - p.played, "blind": p.expect_old - p.played}))
    G, P = pd.concat(G, ignore_index=True), pd.concat(P, ignore_index=True)
    real = G.home_pts - G.away_pts
    pd.DataFrame({"season": G.season, "game": G.game, "date": G.day, "miss": G.new - real, "forecast": G.new, "edge": 2 * G.season.map({y: w.home for y, w in W.items()})}).to_parquet(OUT / "playing_games.parquet")
    M = G[["season", "home", "away"]].assign(new=G.new - real, blind=G.blind - real)
    print("Half-life of minutes, in games:", {y: f[0] for y, f in fits.items()})
    tables = {"minutes per player": judge(P, "new", "blind", ["team"], SPANS), "game margin": judge(M, "new", "blind", ["home", "away"], SPANS)}
    for name, x in tables.items():
        print(f"\nTypical miss: {name}\n{x.round(4).to_string()}")
    for y in odds.SEASONS:
        old, now = G[G.season < y], G.season == y
        for c in ("new", "blind"):
            G.loc[now, f"{c} chance"] = norm.cdf(G.loc[now, c] * odds.probit(old[[c]], old.won.to_numpy())[0])
    late = G[G.season.isin(odds.SEASONS)]
    print("\nBrier score")
    odds.report(late, ["new chance", "blind chance"])
    gain, sure = odds.closer(late, "new chance", "blind chance")
    print(f"gain {gain:.4f} ± {sure:.4f}")
    first, exam = ([x.loc[s] for x in tables.values()] for s, _ in SPANS)
    ok = all(r.gain > settings.BAR * r["give or take"] for r in first), all(r.gain >= 0 for r in exam), gain >= 0
    print("\nthe rule:", dict(zip(("both misses fall", "holds on the exam seasons", "Brier score no worse"), ok)), "->", "in" if all(ok) else "out")
