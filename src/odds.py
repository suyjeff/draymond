"""Our forecasts next to the closing odds. Usage: python src/odds.py   (after src/update.py)

The odds are Bet Better's (https://betbetter.world/studies), published by Edward Glush under CC BY 4.0:
https://data.mendeley.com/datasets/5mygfmbjsj/1. The site only gives files to a browser, so save
nba_2021_2026_closing_prices_vs_results.csv from that page into data/raw/odds/. Without it, only our own side is scored.
The rules are in settings.py.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import settings
import update
from fetch import RAW
from players import run_all, shares
from ratings import ROOT
from stage3 import FIRST

FILE = RAW / "odds" / "nba_2021_2026_closing_prices_vs_results.csv"
OUT = ROOT / "data" / "forecast"
SEASONS = range(2021, 2026)
OURS = {"ours": "margin", "ours, blind": "blind margin"}
NAMES = {"Los Angeles Clippers": "LA Clippers"}                          # the league's files use both


def minutes(y):
    """Everyone who got into a regular-season game: game, team, player, minutes, day."""
    b = pd.read_csv(RAW / str(y) / "box.csv", usecols=["game_id", "team_id", "person_id", "minutes", "season_type_id"], low_memory=False)
    b = b[b.season_type_id == 2]
    clock = b.minutes.fillna("0:00").astype(str).str.split(":", expand=True).astype(float)
    b = pd.DataFrame({"game": b.game_id, "team": b.team_id, "player": b.person_id, "played": clock[0] + (clock[1].fillna(0) / 60 if 1 in clock else 0)})
    b = b[b.played > 0]
    return b.assign(day=update.dates(b.game.to_numpy(), y).to_numpy())


def usual(now, before):
    """The minutes to expect of each player in each game: his average in this season's games before that day, with last
    season's average counted as a few games more."""
    last = before.groupby("player").played.mean() if before is not None else pd.Series(dtype=float)
    t = now.sort_values(["day", "game"])
    by = t.groupby("player").played
    done, total = by.cumcount(), by.cumsum() - t.played
    guess = (total + settings.USUAL * t.player.map(last).fillna(settings.DEBUT)) / (done + settings.USUAL)
    return t.assign(expect=guess)


def full(t):
    """Every team's expected minutes scaled to the 240 there are."""
    return t.assign(expect=t.expect * 240 / t.groupby(["game", "team"]).expect.transform("sum"))


def blind(t):
    """The players of each team's previous game, with the minutes expected of them then. A team's first game has none
    before it, so there we use who played."""
    g = t[["game", "team", "day"]].drop_duplicates().sort_values(["day", "game"])
    g["last"] = g.groupby("team").game.shift()
    first = t.merge(g.loc[g["last"].isna(), ["game", "team"]], on=["game", "team"])
    before = g.dropna().merge(t[["game", "team", "player", "expect"]].rename(columns={"game": "last"}), on=["last", "team"])
    return pd.concat([first, before])[["game", "team", "player", "expect"]]


class Weekly:
    """Everyone's rating at the start of each week of a season, from the games before it."""

    def __init__(self, H, run, r, T, how):
        s, m = run.s, run.m
        base = np.column_stack(shares(H, T, r["options"], r["coef"]))
        rating = {0: base.sum(1), **{w: base.sum(1) + b[:m, 0] + b[m:2 * m, 0] for w, b in run.states(how)}}
        self.players, self.week = s.players, pd.Series(run.week).groupby(s.game).first()
        self.table = np.column_stack([rating[k] for k in range(run.last + 2)])          # the last column is after every game
        self.home, self.new = r["coef"][0], r["coef"][3] + r["coef"][6]                 # the home edge, and what someone never seen is worth

    def rating(self, player, week):
        """Points per 100 possessions. Someone who hasn't been in a game we use is rated like anyone never seen."""
        i = np.searchsorted(self.players, player).clip(max=len(self.players) - 1)
        return np.where(self.players[i] == player, self.table[i, week], self.new)


def margins(T, w, times):
    """Our forecast of every game's margin, home minus away, made before the game: knowing who played, and blind."""
    g = pd.read_parquet(ROOT / "data" / "built" / str(T) / "games.parquet")[["game", "home", "away"]]
    g = g[g.game.isin(w.week.index)]
    for name, t in (("margin", times[times.expect >= settings.BENCH]), ("blind margin", blind(times))):
        t = full(t[t.game.isin(w.week.index) & t.player.isin(w.players)])
        points = t.expect / 48 * w.rating(t.player, t.game.map(w.week))
        team = points.groupby([t.game, t.team]).sum()
        side = lambda c: team.reindex(pd.MultiIndex.from_frame(g[["game", c]])).to_numpy()
        g[name] = side("home") - side("away") + 2 * w.home
    return g.assign(season=T)


def results(y):
    """Final scores and the day, by game."""
    t = pd.read_parquet(RAW / str(y) / "schedule.parquet")
    t = t[t.game_id.str.startswith("002")]
    return pd.DataFrame({"game": t.game_id.astype(int), "day": pd.to_datetime(t.game_date), "home_name": t.home_team_name.replace(NAMES), "away_name": t.away_team_name.replace(NAMES),
                         "home_pts": t.home_pts, "away_pts": t.away_pts, "won": (t.home_pts > t.away_pts).astype(float)})


def probit(X, y, w=1.0):
    """The weights that best turn the columns of X into chances through a bell curve. `w` is how often each row counts."""
    X = np.asarray(X, float)

    def loss(b):
        z = X @ b
        up, down = norm.logcdf(z), norm.logcdf(-z)
        slope = np.where(y > 0, np.exp(norm.logpdf(z) - up), -np.exp(norm.logpdf(z) - down))
        return -(w * np.where(y > 0, up, down)).sum(), -X.T @ (w * slope)

    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="BFGS").x


def match(odds, games):
    """The odds next to our games: same teams, same final score, and at most a day apart, in case a date comes without a
    time. No two games of a season share all that. Returns the matches and the games of ours that found none."""
    day = pd.to_datetime(odds.date_utc, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    o = pd.DataFrame({"listed": day, "home_name": odds.home_team.replace(NAMES), "away_name": odds.away_team.replace(NAMES), "home_pts": odds.home_score, "away_pts": odds.away_score,
                      "market": odds.home_no_vig_close_prob})
    t = games.merge(o.dropna(subset=["market"]), on=["home_name", "away_name", "home_pts", "away_pts"])
    t["apart"] = (t.listed - t.day).abs().dt.days
    t = t[t.apart <= 1].sort_values(["apart", "game"]).drop_duplicates("game").sort_values("game", ignore_index=True)
    return t.drop(columns=["listed", "apart"]), games[~games.game.isin(t.game)]


def redraws(t, reps):
    """How often each game counts when whole team-seasons are drawn again, as in forecast.spread."""
    r = np.random.default_rng(0)
    sides = [pd.MultiIndex.from_arrays([t.season, t[c]]) for c in ("home", "away")]
    every = sides[0].append(sides[1]).unique()
    code = [every.get_indexer(x) for x in sides]
    for _ in range(reps):
        n = r.multinomial(len(every), np.full(len(every), 1 / len(every)))
        yield n[code[0]] * n[code[1]]


def closer(t, a, b, reps=2000):
    """How much lower a's Brier score is than b's, and its standard error."""
    d = ((t[b] - t.won) ** 2 - (t[a] - t.won) ** 2).to_numpy()
    return d.mean(), float(np.std([np.average(d, weights=w) for w in redraws(t, reps)]))


def together(t, names, reps=400):
    """How much each forecast counts when the result is fitted on all of them at once, and the standard errors."""
    X, won = norm.ppf(t[names].clip(.001, .999)), t.won.to_numpy()
    return probit(X, won), np.std([probit(X, won, w) for w in redraws(t, reps)], axis=0)


def every_week(H=None, runs=None):
    """{season: Weekly}, from 2014-15 on. Without `runs`, for the model as it is."""
    if runs is None:
        H, runs = run_all()
        opt = runs[settings.FORECAST[0]]["options"]
        runs = {FIRST: {**H.backtest(opt, [FIRST])[FIRST], "options": opt}, **runs}
    o = pd.read_parquet(OUT / "stage10_options.parquet").set_index("season")
    how = {T: update.How(float(o.pull_off[max(T, settings.FORECAST[0])]), float(o.pull_def[max(T, settings.FORECAST[0])])) for T in runs}
    with ThreadPoolExecutor(4) as ex:
        return dict(zip(sorted(runs), ex.map(lambda T: Weekly(H, update.past(H, runs, T), runs[T], T, how[T]), sorted(runs))))


def pregame(H=None, runs=None):
    """Every season's games with our margin, made before each game, and the chance it means. Without `runs`, for the model as it is."""
    W = every_week(H, runs)
    with ThreadPoolExecutor(4) as ex:
        times = dict(zip(range(FIRST - 1, settings.EXAM[-1] + 1), ex.map(minutes, range(FIRST - 1, settings.EXAM[-1] + 1))))
    G = pd.concat([margins(T, w, usual(times[T], times[T - 1])).merge(results(T), on="game", validate="1:1") for T, w in W.items()], ignore_index=True)
    for T in SEASONS:
        old, now = G[G.season < T], G.season == T
        for name, c in OURS.items():
            G.loc[now, name] = norm.cdf(G.loc[now, c] * probit(old[[c]], old.won.to_numpy())[0])
        G.loc[now, "home only"] = old.won.mean()
    return G


def report(t, names):
    """Brier scores per season and together."""
    rows = [{"season": k, "games": len(g), **{n: ((g[n] - g.won) ** 2).mean() for n in names}} for k, g in [*t.groupby("season"), ("all", t)]]
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    G = pregame()
    G.to_parquet(OUT / "pregame.parquet")
    t = G[G.season.isin(SEASONS)]
    print("Brier score: the squared distance between the chance given to the home team and the result. Lower is better.")
    report(t, [*OURS, "home only"])
    for name in OURS:
        print(name, "over home only: {:.4f} ± {:.4f}".format(*closer(t, name, "home only")))
    if not FILE.exists():
        raise SystemExit(f"\nTo compare with the odds, save them as {FILE.relative_to(ROOT)}. Where to get them is at the top of this file.")
    found, lost = match(pd.read_csv(FILE), t)
    print(f"\n{len(found)} of {len(t)} games have odds. Without: {lost.groupby('season').size().to_dict()}")
    report(found, ["market", *OURS, "home only"])
    for name in OURS:
        print(f"\n{name}, over the market: " + "{:.4f} ± {:.4f}".format(*closer(found, name, "market")))
        b, se = together(found, ["market", name])
        print("  both at once: the market counts for {:.2f} ± {:.2f}, ours for {:.2f} ± {:.2f}".format(b[0], se[0], b[1], se[1]))
    found.to_parquet(OUT / "odds.parquet")
