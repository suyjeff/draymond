"""Play out the rest of the season. Usage: python src/simulate.py          (fetches the latest games, then the season being played)
                                         python src/simulate.py --test   (tests it on past seasons, after src/playing.py)

Every player's rating as of now, times how much he should play (playing.py), gives each team's strength in each game left. The
games are then played SIMS times with luck of their own. The rules are in settings.py under stage 17.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm

import odds
import playing
import settings
from fetch import RAW
from players import grid
from ratings import ROOT
from stage3 import FIRST

OUT = ROOT / "data" / "forecast"
SAVED = ROOT / "reference" / "simulate.csv"                                 # what the past taught, for the season being played
PULLS = (5, 10, 15, 20, 30, 40)                                             # games of average play added to a margin so far, to choose from
EAST = {1610612737, 1610612738, 1610612739, 1610612741, 1610612748, 1610612749, 1610612751, 1610612752, 1610612753, 1610612754, 1610612755, 1610612761, 1610612764, 1610612765, 1610612766}


def ready(b, games, last, left):
    """What is known about everyone before his team's next game. `b` is boxes() so far, `left` marks the games still to come."""
    nxt = games[left].groupby("team").n.min().rename("next")
    t = playing.table(b, games[games.n <= games.team.map(nxt)], last)
    return t[t.known & (t.n == t.team.map(nxt))].reset_index(drop=True)


def strengths(t, rest, rating, fit, lasting, sims, r):
    """Each team's strength in each game left, in points against an average team: {team: sims x games}. Also, for each row of t,
    in how many games he plays in every run, and his average minutes over the games left."""
    wane, weights = fit
    usual, rate = t[f"usual_{wane}"].to_numpy(), rating(t.player)
    out, games, minutes = {}, np.zeros((len(t), sims), dtype=np.int16), np.zeros(len(t))
    for team, g in rest.groupby("team"):
        i, k = np.flatnonzero(t.team == team), len(g)
        ahead = np.arange(1, k + 1)
        x = t.iloc[np.repeat(i, k)]
        z = playing.chances(x, np.repeat(usual[i], k), weights, np.tile(ahead, len(i)), np.tile(g.tired, len(i)), np.tile(g.n, len(i))).reshape(len(i), k)
        luck, total, points = r.standard_normal((len(i), sims), dtype=np.float32), np.empty((sims, k)), np.empty((sims, k))
        for j in range(k):                                                  # his luck carries over, so absences come in stretches
            if j:
                luck = lasting * luck + np.sqrt(1 - lasting ** 2) * r.standard_normal(luck.shape, dtype=np.float32)
            on = luck < z[:, j:j + 1]
            m = on * usual[i][:, None]
            total[:, j] = m.sum(0)
            m = m * 240 / np.maximum(total[:, j], 1)                        # a team always has 240 minutes to give
            points[:, j] = (m * rate[i][:, None]).sum(0) / 48
            games[i] += on
            minutes[i] += m.mean(1) / k
        out[team] = points
    return out, games, minutes


def play(g, S, edge, off, sd, r):
    """Home wins in every run, sims x games. `g` has home, away and each side's place in its team's games left. `off` is how
    wrong a team can be all season and `sd` how far one game strays from its forecast, everything together."""
    lead = np.column_stack([S[h][:, i] - S[a][:, j] for h, a, i, j in zip(g.home, g.away, g.i, g.j)]) + 2 * edge
    teams = sorted(S)
    wrong = r.standard_normal((len(lead), len(teams))) * off
    at = [np.searchsorted(teams, g[c]) for c in ("home", "away")]
    luck = np.sqrt(np.maximum(sd ** 2 - 2 * off ** 2 - lead.var(0), sd ** 2 / 2))       # what is left once who plays is taken out
    return lead + wrong[:, at[0]] - wrong[:, at[1]] + r.standard_normal(lead.shape) * luck > 0


def pairs(rest):
    """One row per game left: home, away, and the game's place among each side's games left."""
    x = rest.assign(k=rest.groupby("team").cumcount())
    h, a = (x[x.home == side].set_index("game") for side in (True, False))
    g = pd.DataFrame({"day": h.day, "home": h.team, "away": a.team, "i": h.k, "j": a.k})
    return g.sort_values("day", kind="stable").reset_index()


def tally(g, won, teams):
    """Wins per run and team, from home wins."""
    out = np.zeros((len(won), len(teams)))
    for c, w in (("home", won), ("away", ~won)):
        for k, team in enumerate(teams):
            out[:, k] += w[:, (g[c] == team).to_numpy()].sum(1)
    return out


def expected(g, rating, edge, sd, teams):
    """Each team's expected wins when every team is as good as `rating` says in every game."""
    chance = norm.cdf((g.home.map(rating).fillna(0) - g.away.map(rating).fillna(0) + 2 * edge) / sd)
    return [chance[g.home == k].sum() + (1 - chance[g.away == k]).sum() for k in teams]


def crps(x, y):
    """How far a set of runs (rows) is from what happened, per column: 0 is perfect. The continuous ranked probability score,
    which punishes ranges that are too narrow and too wide alike."""
    n = len(x)
    s = np.sort(x, axis=0)
    return np.abs(x - y).mean(0) - (s * (2 * np.arange(1, n + 1) - n - 1)[:, None]).sum(0) / n ** 2


def inside(x, y, low=.1, high=.9):
    """How much of each result lies in the middle 80% of the runs. A win total takes up a stretch, not a point."""
    a, b = (x < y).mean(0), (x <= y).mean(0)
    part = np.clip(np.minimum(b, high) - np.maximum(a, low), 0, None)
    return np.where(b > a, part / np.where(b > a, b - a, 1), (a > low) & (a < high))


def starts(y, week):
    """Everything known when a week of a past season begins, and how the rest went."""
    games, res = playing.schedule(y), odds.results(y).set_index("game")
    games = games[games.game.isin(res.index[res.home_pts.notna()])]
    monday = games.day - pd.to_timedelta(games.day.dt.weekday, unit="D")
    left = ((monday - monday.min()).dt.days // 7 >= week).to_numpy()
    b, rest = playing.boxes(y), games[left]
    b = b[b.game.isin(games.game[~left])]
    lead = (res.home_pts - res.away_pts).reindex(games.game).to_numpy() * np.where(games.home, 1, -1)
    return SimpleNamespace(t=ready(b, games, playing.before(y), left), rest=rest, g=pairs(rest), b=b, lead=lead, games=games, left=left,
                           margin=(res.home_pts - res.away_pts), teams=np.unique(games.team))


def runs(y, w, fit, sd, sims, options):
    """Season y from each of SEASON_FROM, with every (lasting, off) in `options`. Returns a row per team and week with what
    happened, both simple forecasts of it, and for each option the average, the score and how much of it was in the range."""
    out, men = [], []
    for week in settings.SEASON_FROM:
        s = starts(y, week)
        rating = lambda p: w.rating(p, np.full(len(p), min(week, w.table.shape[1] - 1)))
        won = (s.margin.reindex(s.g.game) > 0).to_numpy()
        row = pd.DataFrame({"season": y, "week": week, "team": s.teams, "left": s.rest.groupby("team").size().reindex(s.teams).to_numpy(), "wins": tally(s.g, won[None], s.teams)[0]})
        so_far = pd.Series(s.lead[~s.left]).groupby(s.games.team[~s.left].to_numpy())
        expect = lambda r: expected(s.g, r, w.home, sd, s.teams)
        for pull in PULLS:
            row[f"margin {pull}"] = expect(so_far.sum() / (so_far.size() + pull))
        old = s.b[s.b.played > 0].merge(s.games[["game", "n"]].drop_duplicates("game"), on="game").merge(s.games[["game", "team", "day"]], on=["game", "team"])
        lastly = old[old.day == old.groupby("team").day.transform("max")]
        lastly = lastly.assign(expect=lastly.player.map(old.groupby("player").played.mean()))
        same = (odds.full(lastly).expect / 48 * rating(lastly.player)).groupby(lastly.team).sum()
        row["last lineup"] = expect(same)

        later = playing.boxes(y)
        later = later[later.game.isin(s.rest.game)]
        did = later[later.played > 0].groupby(["team", "player"]).size().reindex(pd.MultiIndex.from_frame(s.t[["team", "player"]])).fillna(0).to_numpy()
        stayed = ~s.t.player.isin(later.merge(s.t[["player", "team"]], on="player", suffixes=("", "_now")).query("team != team_now").player).to_numpy()     # a trade isn't an absence
        for lasting in dict.fromkeys(o[0] for o in options):
            S, games, _ = strengths(s.t, s.rest, rating, fit, lasting, sims, np.random.default_rng(week))
            men.append({"season": y, "week": week, "lasting": lasting, "score": crps(games[stayed].T.astype(float), did[stayed]).mean(), "expected": games[stayed].mean(), "happened": did[stayed].mean()})
            for off in (o[1] for o in options if o[0] == lasting):
                x = tally(s.g, play(s.g, S, w.home, off, sd, np.random.default_rng(week + 100)), s.teams)
                row[f"mean {lasting} {off}"], row[f"score {lasting} {off}"], row[f"inside {lasting} {off}"] = x.mean(0), crps(x, row.wins.to_numpy()), inside(x, row.wins.to_numpy())
        out.append(row)
    return pd.concat(out, ignore_index=True), pd.DataFrame(men)


def learned(y):
    """What playing.py learned from the seasons before y: the half-life of minutes and the weights of the facts."""
    t = pd.read_csv(playing.SAVED) if y == settings.TRACKED else pd.read_parquet(OUT / "playing.parquet")
    t = t[t["for"] == y].sort_values("ahead")
    return int(t.wane.iloc[0]), t[playing.FACTS].to_numpy()


def test():
    W, seasons = odds.every_week(), range(FIRST, settings.EXAM[-1] + 1)
    G = pd.read_parquet(OUT / "playing_games.parquet")
    miss = G.new - (G.home_pts - G.away_pts)
    sd = {y: float((miss[G.season < y] ** 2).mean() ** .5) if y > FIRST else settings.MARGIN for y in [*seasons, settings.TRACKED]}
    every = [(a, b) for a in settings.LASTING for b in settings.OFF_BY]
    with ProcessPoolExecutor(5) as ex:
        tried = list(ex.map(runs, seasons, [W[y] for y in seasons], [learned(y) for y in seasons], [sd[y] for y in seasons], [settings.SIMS // 4] * len(W), [every] * len(W)))
        t, men = (pd.concat(x, ignore_index=True) for x in zip(*tried))
        pick, pull = {}, {}
        for y in [*seasons[1:], settings.TRACKED]:                          # from the seasons before it only
            a = men[men.season < y].groupby("lasting").score.mean().idxmin()
            old = t[t.season < y]
            pick[y] = a, min(settings.OFF_BY, key=lambda b: old[f"score {a} {b}"].mean())
            pull[y] = min(PULLS, key=lambda k: ((old[f"margin {k}"] - old.wins) ** 2).mean())
        last = [y for y in seasons if y in pick]
        final = pd.concat([x[0] for x in ex.map(runs, last, [W[y] for y in last], [learned(y) for y in last], [sd[y] for y in last], [settings.SIMS] * len(last), [[pick[y]] for y in last])], ignore_index=True)
    pd.DataFrame([{"season": settings.TRACKED, "lasting": pick[settings.TRACKED][0], "off_by": pick[settings.TRACKED][1], "sd": sd[settings.TRACKED]}]).to_csv(SAVED, index=False)
    final["ours"] = [r[f"mean {pick[r.season][0]} {pick[r.season][1]}"] - r.wins for _, r in final.iterrows()]
    final["inside"] = [r[f"inside {pick[r.season][0]} {pick[r.season][1]}"] for _, r in final.iterrows()]
    final["margin so far"] = [r[f"margin {pull[r.season]}"] - r.wins for _, r in final.iterrows()]
    final["same lineup"] = final["last lineup"] - final.wins
    final[["season", "week", "team", "left", "wins", "ours", "inside", "margin so far", "same lineup"]].to_parquet(OUT / "simulate.parquet")
    print("Chosen (how long absences last, how far off a team can be, pull on the margin so far):", {y: (*pick[y], pull[y]) for y in pick})
    print("Games per player left, expected and happened:", men[men.season > FIRST].groupby("week")[["expected", "happened"]].mean().round(1).to_dict("index"))
    tables = {b: playing.judge(final, "ours", b, ["team"], playing.SPANS) for b in ("margin so far", "same lineup")}
    for b, x in tables.items():
        print(f"\nTypical miss on wins in the rest of the season, next to {b}\n{x.round(3).to_string()}")
    print("\nBy week\n" + final.groupby("week")[["ours", "margin so far", "same lineup"]].agg(lambda x: (x ** 2).mean() ** .5).assign(inside=final.groupby("week").inside.mean()).round(3).to_string())
    held = {n: float(final.inside[final.season.isin(s)].mean()) for n, s in playing.SPANS}
    first, exam = (tables["margin so far"].loc[n] for n, _ in playing.SPANS)
    print("\n80% ranges held:", {n: f"{x:.1%}" for n, x in held.items()})
    print("the rule:", {"closer than the margin so far": bool(first.gain > settings.BAR * first["give or take"] and exam.gain >= 0), "ranges hold": all(.75 <= x <= .85 for x in held.values())})


def season_now():
    """The season being played: ratings as of today, everyone's chance to play, and the games left."""
    import levers
    import live_season
    import today
    how = today.how()
    live_season.fetch()
    s, _, _, names, dropped = live_season.season()
    v = levers.debut(pd.read_csv(levers.FORECASTS), today.LIVE)
    v = v[v.version == settings.JOINED].set_index("player")
    run, _ = today.live(s, v.reset_index())
    change = list(run.states(how))[-1][1][:, 0]
    rate = (v["off"] + v["def"]).reindex(np.union1d(v.index, s.players)).fillna(v["off"][0] + v["def"][0])
    rate[s.players] += change[:run.m] + change[run.m:2 * run.m]
    average = np.average(rate[s.players], weights=s.poss)
    rating = lambda p: rate.reindex(p).fillna(rate[0]).to_numpy() - average
    games = playing.schedule(settings.TRACKED, today.LIVE)
    res = pd.read_parquet(today.LIVE / "schedule.parquet")
    res = res[res.game_id.str.startswith("002")].set_index(res.game_id[res.game_id.str.startswith("002")].astype(int))
    left = games.game.isin(res.index[res.home_pts.isna()]).to_numpy()
    b = playing.boxes(settings.TRACKED, today.LIVE)
    b = b[b.game.isin(games.game[~left])]
    done = int((~left).sum()) // 2
    games, left = playing.as_of_now(games, left, b)
    lastly = b[b.played > 0].merge(games[["game", "team", "day"]], on=["game", "team"]).sort_values("day")
    five = lastly[lastly.day == lastly.groupby("team").day.transform("max")]
    level = (odds.full(five.assign(expect=five.played)).expect / 48 * rating(five.player)).groupby(five.team).sum()
    won = pd.concat([pd.Series((res.home_pts > res.away_pts).to_numpy(), res.home_team_id), pd.Series((res.home_pts < res.away_pts).to_numpy(), res.away_team_id)]).groupby(level=0).sum()
    team = pd.concat([pd.Series(res.home_team_abbreviation.to_numpy(), res.home_team_id), pd.Series(res.away_team_abbreviation.to_numpy(), res.away_team_id)]).groupby(level=0).last()
    return SimpleNamespace(t=ready(b, games, playing.before(settings.TRACKED), left), rest=games[left], rating=rating, edge=float(v.home.iloc[0]), won=won, team=team, names=names,
                           poss=pd.Series(s.poss / 2, s.players), done=done, dropped=dropped,
                           level=level, last=lastly.groupby("player").team.last())


def everyone(S, level, teams):
    """The same strengths, with a team that has no games left as strong as the men of its last game."""
    sims = len(next(iter(S.values())))
    return {k: S[k] if k in S else np.full((sims, 1), level[k]) for k in teams}


def playoffs(wins, S, teams, edge, sd, r):
    """How often each team makes the playoffs: the top six of each conference, and two from the play-in games between the next
    four. Teams with the same number of wins are ordered by lot, where the league looks at their games against each other."""
    made, top = np.zeros(len(teams)), np.zeros(len(teams))
    strength = np.column_stack([S[k][:, -1] for k in teams])
    order = wins + r.random(wins.shape) / 2
    every = np.arange(len(wins))

    def winner(home, away):
        lead = strength[every, home] - strength[every, away] + 2 * edge + r.standard_normal(len(wins)) * sd
        return np.where(lead > 0, home, away), np.where(lead > 0, away, home)

    for east in (True, False):
        side = np.flatnonzero([(k in EAST) == east for k in teams])
        seed = side[np.argsort(-order[:, side], axis=1)]
        seventh, loser = winner(seed[:, 6], seed[:, 7])
        eighth, _ = winner(loser, winner(seed[:, 8], seed[:, 9])[0])
        np.add.at(top, seed[:, :6].ravel(), 1)
        np.add.at(made, np.c_[seed[:, :6], seventh, eighth].ravel(), 1)
    return top / len(wins), made / len(wins)


def main():
    if not SAVED.exists() or not playing.SAVED.exists():
        raise SystemExit("Run src/playing.py, then src/simulate.py --test.")
    c, x, r = pd.read_csv(SAVED).iloc[0], season_now(), np.random.default_rng(0)
    if not len(x.rest):
        raise SystemExit("The regular season is over.")
    S, games, minutes = strengths(x.t, x.rest, x.rating, learned(settings.TRACKED), c.lasting, settings.SIMS, r)
    g, teams = pairs(x.rest), np.array(sorted(x.won.index))
    S = everyone(S, x.level, teams)
    home = play(g, S, x.edge, c.off_by, c.sd, r)
    wins = tally(g, home, teams) + x.won.reindex(teams).fillna(0).to_numpy()
    top, made = playoffs(wins, S, teams, x.edge, c.sd, r)
    low, high = np.quantile(wins, [.1, .9], axis=0)
    t = pd.DataFrame({"team": x.team[teams].to_numpy(), "side": np.where([k in EAST for k in teams], "East", "West"), "won": x.won.reindex(teams).fillna(0).astype(int).to_numpy(), "wins": wins.mean(0),
                      "80% range": [f"{a:.0f} to {b:.0f}" for a, b in zip(low, high)], "top six": [f"{p:.0%}" for p in top], "playoffs": [f"{p:.0%}" for p in made]})
    print(f"\nThe rest of the season, played {settings.SIMS:,} times after {x.done} games")
    for side in ("East", "West"):
        print(f"\n{side}\n" + grid(t[t.side == side].drop(columns="side").sort_values("wins", ascending=False)))
    print("The 80% ranges held 80% of the time from 2015-16 to 2022-23 but 70% in the three seasons after, so they may be too narrow. The playoff chances haven't been tested.")
    first = g[g.day == g.day.min()]
    print(f"\nNext games, {first.day.iloc[0]:%B} {first.day.iloc[0].day}\n" + grid(pd.DataFrame({"home": x.team[first.home].to_numpy(), "away": x.team[first.away].to_numpy(), "home wins": [f"{p:.0%}" for p in home[:, first.index].mean(0)]})))
    done = x.last[~x.last.index.isin(x.t.player)]                            # their teams have no games left
    who, team = np.r_[x.t.player, done.index], pd.Series(np.r_[x.t.team, done.to_numpy()])
    left, minutes = np.r_[games.mean(1), np.zeros(len(done))], np.r_[minutes, np.zeros(len(done))]
    p = pd.DataFrame({"player": who, "name": pd.Series(who).map(x.names), "team": team.map(x.team), "now": x.rating(who), "games left": left, "of": team.map(x.rest.groupby("team").size()).fillna(0).astype(int)})
    p["minutes"] = minutes * p["of"] / p["games left"].clip(lower=.01)       # a game, when he plays
    p["so far"] = x.poss.reindex(p.player).fillna(0).to_numpy() * p.now / 100
    p["to come"] = minutes * p["of"] / 48 * p.now
    p["season"] = p["so far"] + p["to come"]
    print("\nMost points added over the season, against an average player in the same minutes\n" + grid(p.sort_values("season", ascending=False).drop(columns="player")[:15]))
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_csv(OUT / "season.csv", index=False, float_format="%.3f")
    if x.dropped:
        print(f"Games left out of the ratings because their data is incomplete: {x.dropped}")


if __name__ == "__main__":
    test() if "--test" in sys.argv else main()
