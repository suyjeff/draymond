"""Are the season simulations any good? Usage: python src/season_check.py   (about 2 minutes, after src/playing.py)

Plays out every season since 2014-15 from four points in it, with what was known then, and compares with what happened. Also
picks the two settings simulate.py needs and saves them. The rules are in settings.py under stages 17 and 18.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm

import odds
import playing
import settings
import simulate
from fetch import RAW
from stage3 import FIRST

OUT = simulate.OUT
PULLS = (5, 10, 15, 20, 30, 40)                                             # games of average play added to a margin so far, to choose from
PLAY_IN = 2020                                                              # the first season with today's play-in games
LEVELS = (.5, .8, .9)


def expected(g, rating, edge, sd):
    """The chance of a home win in every game when each team is as good as `rating` says all along."""
    return norm.cdf((g.home.map(rating).fillna(0) - g.away.map(rating).fillna(0) + 2 * edge) / sd)


def crps(x, y):
    """How far a set of runs (rows) is from what happened, per column: 0 is perfect. The continuous ranked probability score,
    which punishes ranges that are too narrow and too wide alike."""
    n = len(x)
    s = np.sort(x, axis=0)
    return np.abs(x - y).mean(0) - (s * (2 * np.arange(1, n + 1) - n - 1)[:, None]).sum(0) / n ** 2


def inside(x, y, level=.8):
    """How much of each result lies in the middle `level` of the runs. A win total takes up a stretch, not a point."""
    low, high = (1 - level) / 2, (1 + level) / 2
    a, b = (x < y).mean(0), (x <= y).mean(0)
    part = np.clip(np.minimum(b, high) - np.maximum(a, low), 0, None)
    return np.where(b > a, part / np.where(b > a, b - a, 1), (a > low) & (a < high))


def went(y):
    """The sixteen teams in the playoffs of season y."""
    t = pd.read_parquet(RAW / str(y) / "schedule.parquet", columns=["game_id", "home_team_id", "away_team_id"])
    t = t[t.game_id.str.startswith("004")]
    return set(t.home_team_id) | set(t.away_team_id)


def runs(y, w, fit, sd, sims, options, pull=None):
    """Season y from each of SEASON_FROM, with every (lasting, off) in `options`. Returns a row per team, and one per player.
    With `pull`, for the one option that was chosen, also a row per game and the chances of making the playoffs."""
    out, men, games, res = [], [], [], odds.results(y).set_index("game")
    for week in settings.SEASON_FROM:
        x, r = simulate.picture(y, week=week), np.random.default_rng
        rating = lambda p: w.rating(p, np.full(len(p), min(week, w.table.shape[1] - 1)))
        won = (res.home_pts > res.away_pts).reindex(x.g.game).to_numpy()
        total = lambda chance: simulate.tally(x.g, chance[None], x.teams)[0]
        row = pd.DataFrame({"season": y, "week": week, "team": x.teams, "left": x.rest.groupby("team").size().reindex(x.teams).to_numpy(), "wins": total(won)})
        margin = {k: x.lead.sum() / (x.lead.size() + k) for k in PULLS}
        for k in PULLS:
            row[f"margin {k}"] = total(expected(x.g, margin[k], w.home, sd))
        row["last lineup"] = total(expected(x.g, simulate.last_lineup(x, rating), w.home, sd))

        later = playing.boxes(y)
        later = later[later.game.isin(x.rest.game)]
        moved = later.merge(x.t[["player", "team"]], on="player", suffixes=("", "_now")).query("team != team_now").player     # a trade isn't an absence
        his = lambda t: t.groupby(["team", "player"]).played.agg(["size", "sum"]).reindex(pd.MultiIndex.from_frame(x.t[["team", "player"]])).fillna(0).to_numpy()
        did, so_far, left = his(later[later.played > 0]), his(x.b[x.b.played > 0]), x.t.team.map(x.rest.groupby("team").size()).to_numpy()
        for lasting in dict.fromkeys(o[0] for o in options):
            S, n, minutes = simulate.strengths(x.t, x.rest, rating, fit, lasting, sims, r(week))
            men.append(pd.DataFrame({"season": y, "week": week, "team": x.t.team, "lasting": lasting, "score": crps(n.T.astype(float), did[:, 0]), "games": n.mean(1), "games_did": did[:, 0], "ours": minutes * left - did[:, 1],
                                     "minutes so far": so_far[:, 1] / x.t.team.map(x.lead.size()).to_numpy() * left - did[:, 1]})[~x.t.player.isin(moved).to_numpy()])
            for off in (o[1] for o in options if o[0] == lasting):
                o = simulate.outlook(x, S, w.home, SimpleNamespace(off_by=off, sd=sd), r(week + 100))
                k = f"{lasting} {off}"
                row[f"mean {k}"], row[f"score {k}"] = o.wins.mean(0), crps(o.wins, row.wins.to_numpy())
        if pull:
            for level in LEVELS:
                row[f"held {level}"] = inside(o.wins, row.wins.to_numpy(), level)
            row["went"] = [k in went(y) for k in x.teams]
            flat = {k: np.tile(margin[pull][k], (sims, len(S[k][0]))) for k in x.teams}
            plain = simulate.outlook(x, flat, w.home, SimpleNamespace(off_by=off, sd=sd), r(week + 200))
            for name, a, s in (("ours", o, S), ("margin", plain, flat)):
                made = simulate.playoffs(a.seed, s, x.teams, w.home, sd, r(week + 300))[1]
                row[f"playoffs {name}"] = made if y >= PLAY_IN else sum(np.bincount(e[:, :8].ravel(), minlength=len(x.teams)) for e in a.seed) / sims
            games.append(pd.DataFrame({"season": y, "week": week, "home": x.g.home, "away": x.g.away, "won": won.astype(float), "ours": o.home.mean(0), "margin": expected(x.g, margin[pull], w.home, sd)}))
        out.append(row)
    return [pd.concat(t, ignore_index=True) if t else None for t in (out, men, games)]


def sure(season, stat, reps=1000):
    """A number and its standard error, from drawing whole seasons again. stat(w) is the number when row i counts w[i] times."""
    every, code = np.unique(season, return_inverse=True)
    r = np.random.default_rng(0)
    return stat(np.ones(len(code))), float(np.std([stat(r.multinomial(len(every), np.full(len(every), 1 / len(every)))[code]) for _ in range(reps)]))


def chances(t, ours, plain, happened, sims):
    """Two questions about chances: is the Brier score better than the plain forecast's, and is their boldness right (a slope of 1)?"""
    y, a, b = t[happened].to_numpy(float), *(((t[c] * sims + .5) / (sims + 1)).to_numpy() for c in (ours, plain))      # never quite 0 or 1
    gain = sure(t.season, lambda w: np.average((b - y) ** 2 - (a - y) ** 2, weights=w))
    slope = sure(t.season, lambda w: odds.probit(norm.ppf(a)[:, None], y, w)[0], 200)
    bins = pd.DataFrame({"said": a, "happened": y, "n": 1}).groupby(pd.cut(a, np.linspace(0, 1, 11)), observed=True).agg({"said": "mean", "happened": "mean", "n": "sum"})
    print(f"Brier score {((a - y) ** 2).mean():.4f} against {((b - y) ** 2).mean():.4f}, gain {gain[0]:.4f} ± {gain[1]:.4f}; slope {slope[0]:.2f} ± {slope[1]:.2f}\n{bins.round(3).to_string()}")
    return bool(gain[0] > 0 and abs(slope[0] - 1) <= settings.BAR * slope[1])


def main():
    W, seasons = odds.every_week(), range(FIRST, settings.EXAM[-1] + 1)
    G = pd.read_parquet(OUT / "playing_games.parquet")
    sd = {y: float((G.miss[G.season < y] ** 2).mean() ** .5) if y > FIRST else settings.MARGIN for y in [*seasons, settings.TRACKED]}
    fit, every = {y: simulate.learned(y) for y in seasons}, list(product(settings.LASTING, settings.OFF_BY))
    with ProcessPoolExecutor(5) as ex:
        play = lambda which, sims, options, pull: [pd.concat([t for t in x if t is not None], ignore_index=True) if any(t is not None for t in x) else None for x in
                                                   zip(*ex.map(runs, which, [W[y] for y in which], [fit[y] for y in which], [sd[y] for y in which], [sims] * len(which), options, pull))]
        t, men, _ = play(seasons, settings.SIMS // 4, [every] * len(seasons), [None] * len(seasons))
        pick, pull = {}, {}
        for y in [*seasons[1:], settings.TRACKED]:                          # from the seasons before it only
            a, old = men[men.season < y].groupby("lasting").score.mean().idxmin(), t[t.season < y]
            pick[y] = a, min(settings.OFF_BY, key=lambda b: old[f"score {a} {b}"].mean())
            pull[y] = min(PULLS, key=lambda k: ((old[f"margin {k}"] - old.wins) ** 2).mean())
        last = [y for y in seasons if y in pick]
        now, who, games = play(last, settings.SIMS, [[pick[y]] for y in last], [pull[y] for y in last])
    y = settings.TRACKED
    pd.DataFrame([{"season": y, "lasting": pick[y][0], "off_by": pick[y][1], "sd": sd[y]}]).to_csv(simulate.SAVED, index=False)
    now = now.assign(**{"ours": [r["mean %s %s" % pick[r.season]] - r.wins for _, r in now.iterrows()], "margin so far": [r[f"margin {pull[r.season]}"] - r.wins for _, r in now.iterrows()], "same lineup": now["last lineup"] - now.wins})
    now[["season", "week", "team", "left", "wins", "ours", "margin so far", "same lineup", "went", "playoffs ours", "playoffs margin", *(f"held {k}" for k in LEVELS)]].to_parquet(OUT / "season_check.parquet")
    print("Chosen (how long absences last, how far off a team can be, pull on the margin so far):", {y: (*pick[y], pull[y]) for y in pick})
    for b in ("margin so far", "same lineup"):
        print(f"\nTypical miss on wins in the rest of the season, next to {b}\n{playing.judge(now, 'ours', b, ['team'], playing.SPANS).round(3).to_string()}")
    print("\nBy week\n" + now.groupby("week")[["ours", "margin so far", "same lineup"]].agg(lambda x: (x ** 2).mean() ** .5).assign(held=now.groupby("week")["held 0.8"].mean()).round(3).to_string())

    ok = {}
    print("\n5. Win chances")
    ok["win chances"] = chances(games, "ours", "margin", "won", settings.SIMS)
    print("\n6. Playoff chances")
    ok["playoffs"] = chances(now, "playoffs ours", "playoffs margin", "went", settings.SIMS)
    rms = lambda c, w: np.average(who[c] ** 2, weights=w) ** .5
    gain = sure(who.season, lambda w: rms("minutes so far", w) - rms("ours", w))
    print(f"\n7. Minutes per player in the rest of the season\nTypical miss {rms('ours', None):.1f} against {rms('minutes so far', None):.1f}, gain {gain[0]:.1f} ± {gain[1]:.1f}")
    print("Games per player, expected and happened:", who.groupby("week")[["games", "games_did"]].mean().round(1).to_dict("index"))
    ok["minutes"] = bool(gain[0] > settings.BAR * gain[1])
    share = {k: sure(now.season, lambda w: np.average(now[f"held {k}"], weights=w)) for k in LEVELS}
    print("\n8. Ranges held:", {f"{k:.0%}": f"{a:.1%} ± {b:.1%}" for k, (a, b) in share.items()}, "\n" + now.groupby("season")[[f"held {k}" for k in LEVELS]].mean().round(2).T.to_string())
    ok["ranges"] = bool(abs(share[.8][0] - .8) <= settings.BAR * share[.8][1])
    print("\nchecks:", ok)


if __name__ == "__main__":
    main()
