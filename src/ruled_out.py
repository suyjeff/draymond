"""Would the simulations get better if players who are out for the season were left out of them? Usage: python src/ruled_out.py
(about a minute, after src/playing.py and src/injuries.py --fetch). The rule is in settings.py under stage 22. Nothing here is used by what we publish.
"""
import re
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

import injuries
import odds
import playing
import season_check
import settings
import simulate

SEASONS = range(2018, settings.LAST + 1)                                    # those with reports
REGULAR = 20                                                                # usual minutes of a man who matters, to show the results for their teams apart


def over(reasons):
    """Does a reason on a report mean his season is over? It can name several injuries, each starting with its side."""
    def one(r):
        for part in re.split(r"[;,/-]\s*(?=(?:left|right|bilateral)\b)", r.lower()):
            torn = re.search(settings.TORN, part)
            if re.search(r"\bacl\b|anterior cruciate", part) and (torn or not re.search(settings.MILD, part)) or "achil" in part and torn:
                return True
        return False
    return np.array([one(r) for r in reasons], bool)


def ruled(listed, played):
    """Every time a report gave someone such a diagnosis after he had played this season: player and day. `listed` is from
    injuries.listed(), `played` has a player and day for every time someone played."""
    t = listed[(listed.group == "out").to_numpy() & over(listed.whole)]
    return t.loc[(t.player.map(played.groupby("player").day.min()) < t.day), ["player", "day"]]      # someone who never played is never earlier


def gone(t, played, day):
    """Who is out for the season on the morning of `day`: ruled out by then, and not seen on the floor since. `t` is from ruled()."""
    who = t[t.day <= day].groupby("player").day.max()
    last = played[played.day < day].groupby("player").day.max().reindex(who.index)
    return set(who.index[(last < who).to_numpy()])


def one(y, w, fit, sd):
    """Season y from each of SEASON_FROM: as published, without those ruled out, and without everyone who in fact never came back."""
    c, days = pd.read_csv(simulate.SAVED).iloc[0], playing.schedule(y).drop_duplicates("game").set_index("game").day
    b = playing.boxes(y)
    played = b[b.played > 0].assign(day=lambda x: x.game.map(days))
    since, last, res = ruled(injuries.listed(y)[0], played), played.groupby("player").day.max(), odds.results(y).set_index("game")
    monday, went, out, men = days.min() - pd.Timedelta(days=days.min().weekday()), season_check.went(y), [], []
    for week in settings.SEASON_FROM:
        x, r, day = simulate.picture(y, week=week), np.random.default_rng, monday + pd.Timedelta(weeks=week)
        rating = lambda p: w.rating(p, np.full(len(p), min(week, w.table.shape[1] - 1)))
        won = (res.home_pts > res.away_pts).reindex(x.g.game).to_numpy()
        ruled_by_now = x.t.player.isin(gone(since, played, day)).to_numpy()
        never = ((x.t.run > 0) & (x.t.player.map(last).fillna(pd.Timestamp.min) < day)).to_numpy() | ruled_by_now
        sets = {"now": np.zeros(len(x.t), bool), "ruled": ruled_by_now, "never": never}
        row = pd.DataFrame({"season": y, "week": week, "team": x.teams, "wins": simulate.tally(x.g, won[None].astype(float), x.teams)[0], "went": [k in went for k in x.teams]})
        for name, m in sets.items():
            t = x.t.assign(**{f"usual_{fit[0]}": x.t[f"usual_{fit[0]}"].where(~m, 0)})     # no minutes, and everyone else's luck stays the same
            S, n, _ = simulate.strengths(t, x.rest, rating, fit, c.lasting, settings.SIMS, r(week))
            o = simulate.outlook(x, S, w.home, SimpleNamespace(off_by=c.off_by, sd=sd), r(week + 100))
            made = simulate.playoffs(o.seed, S, x.teams, w.home, sd, r(week + 300))[1]
            row[name] = o.wins.mean(0)
            row[f"playoffs {name}"] = made if y >= season_check.PLAY_IN else sum(np.bincount(e[:, :8].ravel(), minlength=len(x.teams)) for e in o.seed) / settings.SIMS
            row[f"has {name}"] = np.isin(x.teams, x.t.team[m])
            row[f"regular {name}"] = np.isin(x.teams, x.t.team[m & (x.t[f"usual_{fit[0]}"] >= REGULAR).to_numpy()])
            if name == "now":
                games = n.mean(1)
        out.append(row)
        men.append(pd.DataFrame({"season": y, "week": week, "player": x.t.player, "rating": rating(x.t.player), "usual": x.t[f"usual_{fit[0]}"], "games": games, "back": (x.t.player.map(last) >= day).to_numpy(), "ruled": sets["ruled"], "never": never}))
    first = since.groupby("player").day.min()
    back = pd.DataFrame({"season": y, "player": first.index, "day": first.to_numpy(), "back": (last.reindex(first.index) >= first).to_numpy()})
    return pd.concat(out), pd.concat(men), back


def gains(t, a, teams="has"):
    """How much closer `a` is than now: wins over the teams it touches (or `regular`: that lose such a man), and playoff chances over all teams, each with its margin of error."""
    rms = lambda k, m: lambda w: np.average((t[k] - t.wins)[m] ** 2, weights=w[m]) ** .5 if w[m].sum() else np.nan
    m, y = t[f"{teams} {a}"].to_numpy(), t.went.to_numpy(float)
    draws = lambda w: rms("now", m)(w) - rms(a, m)(w)
    e = ((t["playoffs now"] - y) ** 2 - (t[f"playoffs {a}"] - y) ** 2).to_numpy()
    return SimpleNamespace(n=int(m.sum()), now=rms("now", m)(np.ones(len(t))), then=rms(a, m)(np.ones(len(t))), wins=season_check.sure(t.season, draws), brier=((t["playoffs now"] - y) ** 2).mean(), playoffs=season_check.sure(t.season, lambda w: np.average(e, weights=w)))


def main():
    W, G = odds.every_week(), pd.read_parquet(simulate.OUT / "playing_games.parquet")
    sd = {y: float((G.miss[G.season < y] ** 2).mean() ** .5) for y in SEASONS}
    with ProcessPoolExecutor(4) as ex:
        t, men, back = (pd.concat(k, ignore_index=True) for k in zip(*ex.map(one, SEASONS, [W[y] for y in SEASONS], [simulate.learned(y) for y in SEASONS], sd.values())))
    t.to_parquet(simulate.OUT / "ruled_out.parquet")
    men.to_parquet(simulate.OUT / "ruled_out_men.parquet")
    back.to_parquet(simulate.OUT / "ruled_out_back.parquet")
    print(f"{len(back)} men ruled out, {int(back.back.sum())} played again that season\n{back.groupby('season').back.agg(['size', 'sum']).T.to_string()}")
    g = {a: gains(t, a) for a in ("ruled", "never")}
    for a, name in (("ruled", "Ruled out by the reports"), ("never", "The ceiling: everyone who never came back")):
        k, v = men[men[a]], g[a]
        print(f"\n{name}: {len(k)} man-starts, given {k.games.mean():.1f} games each on average, rated {k.rating.mean():+.1f}\n  wins, {v.n} team-starts: miss {v.now:.3f} -> {v.then:.3f}, gain {v.wins[0]:.3f} ± {v.wins[1]:.3f}"
              f"\n  of them, {(u := gains(t, a, 'regular')).n} that lose a man of {REGULAR} minutes or more: gain {u.wins[0]:.3f} ± {u.wins[1]:.3f}"
              f"\n  playoff chances, all teams: Brier {v.brier:.4f}, gain {v.playoffs[0]:.5f} ± {v.playoffs[1]:.5f}")
    r = g["ruled"]
    ok = {"rarely play again": back.back.mean() <= settings.MAY_RETURN, "wins closer": r.wins[0] > settings.BAR * r.wins[1], "playoffs no worse": r.playoffs[0] >= 0}
    watch = not ok["wins closer"] and ok["rarely play again"] and ok["playoffs no worse"] and r.wins[0] > r.wins[1]
    print("\nthe rule:", {k: bool(v) for k, v in ok.items()}, "->", "passes" if all(ok.values()) else "watch another year" if watch else "dropped")


if __name__ == "__main__":
    main()
