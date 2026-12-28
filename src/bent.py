"""Does bending the chance to play help? Usage: python src/bent.py   (after src/playing.py)

The rule is in docs/stages.md, stage 23. `bent` puts the bell curve's score through a cubic learned from earlier seasons.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

import odds
import playing
import season_check
import settings
import simulate
from forecast import spread
from ratings import BUILT, OUT
from stage3 import FIRST

SEASONS = range(FIRST + 1, settings.LAST + 1)
powers = lambda z: np.stack([np.ones_like(z), z, z ** 2, z ** 3], -1)


def bend(tables, fit):
    """The cubic for each distance ahead, from whole seasons."""
    wane, W = fit
    t = pd.concat(tables, ignore_index=True)
    usual, played, season = t[f"usual_{wane}"].to_numpy(), (t.minutes_played > 0).to_numpy(float), np.concatenate([np.full(len(x), i) for i, x in enumerate(tables)])
    out = []
    for w, h in zip(W, settings.AHEAD):
        at = playing.later(t, h)
        ok = (at >= 0) & t.known.to_numpy() & (season[at] == season)
        at = at[ok]
        z = playing.columns(t[ok], usual[ok], t.tired.to_numpy()[at], t.n.to_numpy()[at]) @ w
        out.append(odds.probit(powers(z.clip(-3, 3)), played[at]))
    return wane, np.c_[W, np.array(out)]                                    # four more columns, which only chances() below reads


def chances(t, usual, weights, ahead=1, tired=None, n=None):
    """playing.chances, with every distance's score bent before going in a straight line between them."""
    z = playing.columns(t, usual, tired, n) @ weights[:, :len(playing.FACTS)].T
    if weights.shape[1] > len(playing.FACTS):
        z = np.einsum("ihk,hk->ih", powers(z.clip(-3, 3)), weights[:, len(playing.FACTS):])
    x = np.interp(np.log2(ahead), np.log2(settings.AHEAD), np.arange(len(settings.AHEAD)))
    low = np.minimum(np.floor(x).astype(int), len(settings.AHEAD) - 2)
    i = np.arange(len(z))
    return z[i, low] * (1 - (x - low)) + z[i, low + 1] * (x - low)


playing.chances = chances                                                   # the plain weights still give the plain chances


def next_game(y, t, fits, w):
    """Season y's players and games under both versions."""
    P, g = t[t.known][["team", "minutes_played"]].assign(season=y), pd.read_parquet(BUILT / str(y) / "games.parquet")[["game", "home", "away"]]
    g = g[g.game.isin(w.week.index)].merge(odds.results(y), on="game").assign(season=y)
    M, did = [], (P.minutes_played > 0).astype(float)
    for name, fit in zip(("plain", "bent"), fits):
        x = playing.tonight(t, fit)
        M.append((odds.full(x).expect - t.minutes_played).rename(name))
        g[name] = odds.scored(x, w, g) - (g.home_pts - g.away_pts)
        P[name] = norm.cdf(chances(t, t[f"usual_{fit[0]}"].to_numpy(), fit[1]))[t.known.to_numpy()] - did
    return pd.concat([t[["team"]].assign(season=y), *M], axis=1), P, g[["season", "home", "away", "plain", "bent"]]


def rest(y, w, fit, sd, option):
    t, men, _ = season_check.runs(y, w, fit, sd, settings.SIMS, [option])
    return t.assign(miss=t["mean %s %s" % option] - t.wins)[["season", "week", "team", "miss"]], men[["season", "week", "team", "ours"]]


def main():
    every = range(settings.TUNE[0], settings.LAST + 1)
    with ProcessPoolExecutor(4) as ex:
        W = ex.submit(odds.every_week)
        T = dict(zip(every, ex.map(playing.season, every)))
        plain = {y: simulate.learned(y) for y in SEASONS}
        both = {y: (plain[y], f) for y, f in zip(SEASONS, ex.map(bend, [[T[x] for x in every if x < y] for y in SEASONS], [plain[y] for y in SEASONS]))}
        W = W.result()
        for name, x in zip(("minutes per player", "chance to play", "game margin"), zip(*ex.map(next_game, SEASONS, [T[y] for y in SEASONS], [both[y] for y in SEASONS], [W[y] for y in SEASONS]))):
            x = pd.concat(x, ignore_index=True)
            print(f"\n{name}\n{playing.judge(x, 'bent', 'plain', ['home', 'away'] if 'home' in x else ['team'], playing.SPANS).round(5).to_string()}", flush=True)
        G, c = pd.read_parquet(OUT / "playing_games.parquet"), simulate.spreads()
        sd = [float((G.miss[G.season < y] ** 2).mean() ** .5) for y in SEASONS]
        S = [list(zip(*ex.map(rest, SEASONS, [W[y] for y in SEASONS], [both[y][k] for y in SEASONS], sd, [(float(c.lasting), float(c.off_by))] * len(SEASONS)))) for k in (0, 1)]
    for i, col, name in ((1, "ours", "minutes in the rest of the season"), (0, "miss", "wins in the rest of the season")):
        a, b = (pd.concat(s[i], ignore_index=True) for s in S)
        x = a.rename(columns={col: "plain"}).assign(bent=b[col])
        print(f"\n{name}\n{playing.judge(x, 'bent', 'plain', ['team'], [*playing.SPANS, ('all', SEASONS)]).round(4).to_string()}", flush=True)


if __name__ == "__main__":
    main()
