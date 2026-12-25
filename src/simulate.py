"""Play out the rest of the season. Usage: python src/simulate.py   (fetches the latest games first)

Every player's rating as of now, times how much he should play (playing.py), gives each team's strength in each game left. The
games are then played RUNS times with luck of their own. season_check.py tests all this on past seasons.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import levers
import live_season
import odds
import playing
import settings
import today
from players import grid
from ratings import ROOT

OUT = ROOT / "data" / "forecast"
SAVED = ROOT / "reference" / "simulate.csv"                                 # what the past taught, for the season being played
RUNS = 10000                                                                # enough that another set moves a team by a few tenths of a win
NOTE = "On past seasons, playoff chances were about right. The 80% ranges held 77% of the time, but 70% in the last three seasons, so they may be too narrow."
EAST = {1610612737, 1610612738, 1610612739, 1610612741, 1610612748, 1610612749, 1610612751, 1610612752, 1610612753, 1610612754, 1610612755, 1610612761, 1610612764, 1610612765, 1610612766}


def picture(y, folder=None, week=None):
    """All we know about season y apart from ratings: as of now or, with `week`, as that week of a past season begins. Both go
    through here, so what was tested is what is used. Nothing in it comes from a result or box score after that moment."""
    games, res = playing.schedule(y, folder), odds.results(y, folder).set_index("game")
    ahead = games.game.map(res.home_pts - res.away_pts) * np.where(games.home, 1, -1)
    if week is not None:                                                    # a past season is the games that were in fact played
        games, monday = playing.numbered(games[ahead.notna()].copy()), lambda day: day - pd.to_timedelta(day.dt.weekday, unit="D")
        ahead = games.game.map(res.home_pts - res.away_pts) * np.where(games.home, 1, -1)
        ahead = ahead.where((monday(games.day) - monday(games.day).min()).dt.days // 7 < week)
    left, teams = ahead.isna().to_numpy(), np.unique(games.team)
    lead = ahead[~left].groupby(games.team[~left])                          # each team's margins so far
    b = playing.boxes(y, folder)
    b = b[b.game.isin(games.game[~left])]
    dates = games.drop_duplicates("game").set_index("game").day             # as_of_now() moves postponed games
    games, left = playing.as_of_now(games, left, b)
    return SimpleNamespace(dates=dates, teams=teams, games=games, rest=games[left], g=pairs(games[left]), b=b, t=ready(b, games, playing.before(y), left), lead=lead,
                           won=lead.agg(lambda x: (x > 0).sum()).reindex(teams).fillna(0).to_numpy(int))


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
    if not rest.team.isin(t.team).all():                                    # opening week: we don't know who plays for them
        raise live_season.NotYet("Not every team has a box score yet. The simulations start once they do.")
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
    """Wins per run and team, from home wins or the chances of them."""
    out = np.zeros((len(won), len(teams)))
    for c, w in (("home", won), ("away", 1 - won)):
        for k, team in enumerate(teams):
            out[:, k] += w[:, (g[c] == team).to_numpy()].sum(1)
    return out


def learned(y):
    """What playing.py learned from the seasons before y: the half-life of minutes and the weights of the facts."""
    t = pd.read_csv(playing.SAVED) if y == settings.TRACKED else pd.read_parquet(OUT / "playing.parquet")
    t = t[t["for"] == y].sort_values("ahead")
    return int(t.wane.iloc[0]), t[playing.FACTS].to_numpy()


def spreads():
    """What season_check.py learned for the season being played: `lasting`, `off_by` and `sd`."""
    c = pd.read_csv(SAVED).iloc[0]
    if c.season != settings.TRACKED:
        raise SystemExit(f"{SAVED.relative_to(ROOT)} is for {c.season:.0f}. Run src/season_check.py for {settings.TRACKED}.")
    return c


def last_lineup(x, rating):
    """Each team's strength with the men of its last game, at their usual minutes."""
    b = x.b[x.b.played > 0].merge(x.games[["game", "team", "day"]], on=["game", "team"])
    b = b.assign(expect=b.groupby("player").played.transform("mean"))[b.day == b.groupby("team").day.transform("max")]
    return (odds.full(b).expect / 48 * rating(b.player)).groupby(b.team).sum()


def seeds(wins, games, teams, r):
    """Both conferences from first to last in every run, by share of games won: [runs x 15, runs x 15], as places in `teams`.
    Ties are settled by lot, where the league looks at the games between the teams."""
    order = (wins + r.random(wins.shape) / 2) / games
    sides = [np.flatnonzero([(k in EAST) == east for k in teams]) for east in (True, False)]
    return [side[np.argsort(-order[:, side], axis=1)] for side in sides]


def playoffs(seed, S, teams, edge, sd, r):
    """How often each team is in the first six, and in the playoffs: two more come from play-in games between the next four."""
    strength = np.column_stack([S[k][:, -1] for k in teams])
    every, top, made = np.arange(len(strength)), np.zeros(len(teams)), np.zeros(len(teams))

    def winner(home, away):
        lead = strength[every, home] - strength[every, away] + 2 * edge + r.standard_normal(len(every)) * sd
        return np.where(lead > 0, home, away), np.where(lead > 0, away, home)

    for x in seed:
        seventh, loser = winner(x[:, 6], x[:, 7])
        eighth, _ = winner(loser, winner(x[:, 8], x[:, 9])[0])
        np.add.at(top, x[:, :6].ravel(), 1)
        np.add.at(made, np.c_[x[:, :6], seventh, eighth].ravel(), 1)
    return top / len(every), made / len(every)


def outlook(x, S, edge, c, r):
    """The rest of a season played out, from a picture() and everyone's strengths(). `c` has off_by and sd."""
    home = play(x.g, S, edge, c.off_by, c.sd, r)
    wins = tally(x.g, home, x.teams)
    total = x.lead.size().reindex(x.teams).to_numpy() + x.rest.groupby("team").size().reindex(x.teams).fillna(0).to_numpy()
    return SimpleNamespace(home=home, wins=wins, seed=seeds(wins + x.won, total, x.teams, r))


def now():
    """Ratings as of the latest games, by player, with today.py's table, the possessions so far and the games the ratings leave out."""
    s, _, who, names, dropped = live_season.season()
    v = levers.debut(pd.read_csv(levers.FORECASTS), today.LIVE)
    v = v[v.version == settings.JOINED].set_index("player")
    (run, day), how = today.live(s, v.reset_index()), today.how()
    change = list(run.states(how))[-1][1][:, 0]
    rate = (v["off"] + v["def"]).reindex(np.union1d(v.index, s.players)).fillna(v["off"][0] + v["def"][0])
    rate[s.players] += change[:run.m] + change[run.m:2 * run.m]
    average = np.average(rate[s.players], weights=s.poss)
    return SimpleNamespace(rating=lambda p: rate.reindex(p).fillna(rate[0]).to_numpy() - average, edge=float(v.home.iloc[0]), names=names, poss=pd.Series(s.poss / 2, s.players), dropped=dropped, used=np.unique(s.game),
                           day=day.max(), table=today.table(run, how, v.reset_index(), who, names))


def standings(x, o, S, edge, sd, r, name):
    """One row per team, East first."""
    top, made = playoffs(o.seed, S, x.teams, edge, sd, r)
    low, high = np.quantile(o.wins + x.won, [.1, .9], axis=0)
    t = pd.DataFrame({"team": name[x.teams].to_numpy(), "side": np.where([k in EAST for k in x.teams], "East", "West"), "won": x.won, "lost": x.lead.size().to_numpy() - x.won, "wins": (o.wins + x.won).mean(0), "low": low, "high": high, "top six": top, "playoffs": made})
    return t.sort_values(["side", "wins"], ascending=[True, False], ignore_index=True)


def value(x, n, games, minutes, name):
    """What each player adds over the season, in points against an average player in the same minutes."""
    last = x.b[x.b.played > 0].merge(x.games[["game", "day"]].drop_duplicates()).sort_values("day").groupby("player").team.last()
    done = last[~last.index.isin(x.t.player)]                               # their teams have no games left
    who, team, none = np.r_[x.t.player, done.index], pd.Series(np.r_[x.t.team, done]), np.zeros(len(done))
    p = pd.DataFrame({"player": who, "name": pd.Series(who).map(n.names), "team": team.map(name), "now": n.rating(who), "games left": np.r_[games.mean(1), none],
                      "of": team.map(x.rest.groupby("team").size()).fillna(0).astype(int)})
    total = np.r_[minutes, none] * p["of"]
    p["minutes"] = total / p["games left"].clip(lower=.01)                  # a game, when he plays
    p["so far"], p["to come"] = n.poss.reindex(who).fillna(0).to_numpy() * p.now / 100, total / 48 * p.now
    return p.assign(season=p["so far"] + p["to come"]).sort_values("season", ascending=False, ignore_index=True)


def season():
    """Everything there is to say about the season being played, from the files live_season.fetch() saved. Once no games are left,
    `teams` has the final wins and nothing is simulated."""
    c, n, x, r = spreads(), now(), picture(settings.TRACKED, today.LIVE), np.random.default_rng(0)
    t = pd.read_parquet(today.LIVE / "schedule.parquet")
    name = pd.Series(np.r_[t.home_team_abbreviation, t.away_team_abbreviation], np.r_[t.home_team_id, t.away_team_id]).groupby(level=0).last()
    if not len(x.rest):
        teams = pd.DataFrame({"team": name[x.teams].to_numpy(), "side": np.where([k in EAST for k in x.teams], "East", "West"), "won": x.won, "lost": x.lead.size().to_numpy() - x.won, "wins": x.won, "low": x.won, "high": x.won})
        return SimpleNamespace(n=n, x=x, name=name, home=None, teams=teams, players=value(x, n, np.zeros((0, 1)), np.zeros(0), name))
    S, games, minutes = strengths(x.t, x.rest, n.rating, learned(settings.TRACKED), c.lasting, RUNS, r)
    if len(S) < len(x.teams):                                               # a team that is done is as strong as the men of its last game
        S = {k: S[k] if k in S else np.full((RUNS, 1), v) for k, v in last_lineup(x, n.rating).items()}
    o = outlook(x, S, n.edge, c, r)
    lead = np.array([S[h][:, i].mean() - S[a][:, j].mean() for h, a, i, j in zip(x.g.home, x.g.away, x.g.i, x.g.j)]) + 2 * n.edge
    return SimpleNamespace(n=n, x=x, name=name, home=o.home.mean(0), lead=lead, teams=standings(x, o, S, n.edge, c.sd, r, name), players=value(x, n, games, minutes, name))


def main():
    live_season.fetch()
    s = season()
    x, t, p, name = s.x, s.teams, s.players, s.name
    if not len(x.rest):
        raise SystemExit("The regular season is over.")
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "standings.csv", index=False, float_format="%.3f")
    p.to_csv(OUT / "season.csv", index=False, float_format="%.3f")

    print(f"\nThe rest of the season, played {RUNS:,} times after {x.lead.size().sum() // 2} games")
    t["80% range"] = [f"{a:.0f} to {b:.0f}" for a, b in zip(t.low, t.high)]
    for k in ("top six", "playoffs"):
        t[k] = [f"{v:.0%}" for v in t[k]]
    for side in ("East", "West"):
        print(f"\n{side}\n" + grid(t.loc[t.side == side, ["team", "won", "wins", "80% range", "top six", "playoffs"]]))
    print(NOTE)
    first = x.g[x.g.day == x.g.day.min()]
    print(f"\nNext games, {first.day.iloc[0]:%B} {first.day.iloc[0].day}\n" + grid(pd.DataFrame({"home": name[first.home].to_numpy(), "away": name[first.away].to_numpy(), "home wins": [f"{v:.0%}" for v in s.home[first.index]]})))
    print("\nMost points added over the season, against an average player in the same minutes\n" + grid(p.drop(columns="player")[:15]))
    if s.n.dropped:
        print(f"Games left out of the ratings because their data is incomplete: {s.n.dropped}")


if __name__ == "__main__":
    main()
