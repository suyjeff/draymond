"""Is the live model doing what the tests said it would? Usage: python src/evaluate.py [results]

Asks the nine questions of docs/stages.md, stage 23, of the season being played, and where they can answer, of past seasons cut off after
the same number of games. `results` is a copy of the `results` branch, for the forecasts saved before the games. Every run fetches the
latest games and learns every version of the model again, which takes a minute. Nothing here changes the model.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm

import context
import grade
import levers
import live_season
import odds
import playing
import ranges
import settings
import simulate
import today
import update
from careers import parts
from fetch import RAW, SHOTS, again
from flags import mark
from forecast import redraws
from model import History, padded, shot_table, summarize
from players import current, shares
from ratings import BUILT, OUT, STATS, Season, box_lines, lineup_sums
from stage3 import NEXT, compare, groups_before

T, FULL = settings.TRACKED, "the model"
PAST = [*settings.FORECAST, *range(settings.EXAM[0], T)]
VERSIONS, NEW, BOX = (OUT / f"evaluate_{k}.parquet" for k in ("versions", "newcomers", "box"))
WITHOUT = {"matchups": dict(matchups=False), "on-court defense": dict(defense=0.0), "shooting luck": dict(luck_off=0.0, luck_def=0.0), "age": dict(age=False),
           "starting points": dict(start=0.0, unsure=0.0), "seasons before the last": dict(box_fade=0.0, edge_fade=0.0), "results beyond the box score": dict(pull_off=1e9, pull_def=1e9)}
PARTS = ["off_stats", "off_court", "off_rest", "def_stats", "def_court", "def_rest"]
SEE = 2.8                                   # margins of error an effect needs to show 80% of the time


# ---- every version of the forecast, learned once ----

def newcomer(coef, opt):
    """What someone never seen adds on each end, before his draft slot, age and height."""
    return coef[3], coef[4 + 2 * opt.age]


def version(H, item):
    """One version's forecast for every player and season, and what a newcomer's draft slot, age and height are worth in it. All seasons
    use the settings of the season being played, which were chosen on 2015-16 to 2022-23. Only the seasons after those are clean."""
    name, opt = item
    runs, out = H.backtest(opt, [*PAST, T], final=True), []
    for y in [*PAST, T]:
        i, coef = np.arange(H.n) if y == T else H.stat[y]["where"], runs[y]["coef"]
        off, dfn = shares(H, y, opt, coef, i)
        t = pd.DataFrame({"player": H.players[i], "off": off, "def": dfn, "home": coef[0], "season": y, "version": name})
        if y == T:                                                          # player 0 is anyone who hasn't played yet, as in levers.py
            new = newcomer(coef, opt)
            t = pd.concat([pd.DataFrame([{"player": 0, "off": new[0], "def": new[1], "home": coef[0], "season": y, "version": name}]), t], ignore_index=True)
        if name == FULL:
            t = t.merge(parts(H, y, opt, coef, i).assign(player=H.players[i]), on="player", how="left").fillna(0.0)
            for end in ("off", "def"):
                t[f"{end}_rest"] = t[end] - t[f"{end}_stats"] - t[f"{end}_court"]
        out.append(t)
    return pd.concat(out, ignore_index=True), levers.worth(H, opt, coef).assign(version=name) if opt.start else None


def versions(y):
    """Every version's forecast for season y. In the season being played, everyone who has debuted since gets his own, as in levers.py."""
    t = pd.read_parquet(VERSIONS).query("season == @y")
    if y == T:
        for name, w in pd.read_parquet(NEW).groupby("version"):
            t = pd.concat([t[t.version != name], levers.debut(t, today.LIVE, version=name, worths=w)[lambda x: x.version == name]], ignore_index=True)
        t = t.astype({k: float for k in ("off", "def", "home", *PARTS)})
        t = t.fillna({"off_stats": 0, "off_court": 0, "def_stats": 0, "def_court": 0}).fillna({"off_rest": t["off"], "def_rest": t["def"]})
    return t


def learn():
    H, opt = History(range(settings.TUNE[0], T)), current()[NEXT]
    with ThreadPoolExecutor(4) as ex:
        t, new = (pd.concat(x) for x in zip(*ex.map(partial(version, H), [(FULL, opt), *((k, replace(opt, **v)) for k, v in WITHOUT.items())])))
    tot, poss, W = np.zeros((H.n, len(STATS))), np.zeros(H.n), H.weights(T - 1, opt)
    for y in H.years:                                                       # the box score we expect of everyone, faded as in the model
        x, n = H.rates(y)
        fade = opt.box_fade ** (T - 1 - y)
        tot[H.stat[y]["where"]] += fade * x
        poss[H.stat[y]["where"]] += fade * n
    b = pd.DataFrame(tot / (poss + opt.pad)[:, None] * 100, columns=list(STATS)).assign(player=H.players, seen=H.seen_before(T))
    w = pd.DataFrame(np.array(W)[:, :len(STATS)], columns=list(STATS)).assign(player=[-1, -2], seen=0.0)     # the worth of each stat on offense, then defense
    pd.concat([b, w]).to_parquet(BOX)
    new.to_parquet(NEW)
    t.to_parquet(VERSIONS, index=False)


# ---- one season, up to a number of games ----

def first_games(y, n):
    """A past season as it stood after its first n games."""
    s = Season(y)
    day = update.dates(np.unique(s.game), y)
    keep = set(day.sort_index().sort_values(kind="stable").index[:n])
    at = np.flatnonzero(np.isin(s.game, list(keep)))
    who, code = np.unique(np.c_[s.o, s.d][at], return_inverse=True)
    code = code.reshape(-1, 10)
    g = pd.read_parquet(BUILT / str(y) / "games.parquet")[["game", "home", "away"]]
    return SimpleNamespace(y=y, game=s.game[at], home=s.home[at], pts=s.pts[at], o=code[:, :5], d=code[:, 5:], players=s.players[who], poss=np.bincount(code.ravel())), g[g.game.isin(keep)]


def expect(s, v, columns=("off", "def")):
    """What `columns` of a version add up to for every possession: the offense's five, minus the defense's."""
    v = v.set_index("player")
    x = v[list(columns)].reindex(s.players)
    x = (x.fillna(v.loc[0, list(columns)]) if 0 in v.index else x).to_numpy(float)
    k = len(columns) // 2
    a, b = lineup_sums(s, x)
    return np.c_[a[:, :k], -b[:, k:]]


def corrected(s, folder, miss):
    """The weekly correction of every possession, and the one after the last game, on each end."""
    games = np.unique(s.game)
    week = pd.Series(update.weeks(games, s.y, folder), games).reindex(s.game).to_numpy()
    run, how = update.Run(s, week, miss - miss.mean()), today.how()
    return run.ahead(how), week, list(run.states(how))[-1][1].reshape(2, -1).T


def worths(s, games, X, y, reps=400):
    """Least squares of y on X, and the margins of error from drawing teams again."""
    g, code = np.unique(s.game, return_inverse=True)
    Z = np.c_[np.ones(len(y)), X, y]
    M = np.stack([np.bincount(code, Z[:, i] * Z[:, j], minlength=len(g)) for i in range(Z.shape[1]) for j in range(Z.shape[1])], 1).reshape(len(g), Z.shape[1], -1)
    fit = lambda w: np.linalg.lstsq((A := np.tensordot(w, M, 1))[:-1, :-1], A[:-1, -1], rcond=None)[0][1:]
    t = pd.DataFrame({"game": g}).merge(games, on="game", validate="1:1").assign(season=s.y)
    return fit(np.ones(len(g))), np.std([fit(w.astype(float)) for w in redraws(t, ["home", "away"], reps)], axis=0)


def season(y, n):
    """Questions 4, 5 and 6 for one season after n games."""
    if y == T:
        s, games, who, *_ = live_season.season()
        s.y, base, folder = y, levers.lineup(s, games, who, pd.read_csv(levers.KNOWN)), today.LIVE
    else:
        (s, games), folder = first_games(y, n), None
        base = groups_before().query("season == @y").drop(columns="poss").merge(pd.DataFrame({"player": s.players, "poss": s.poss * live_season.GAMES / len(games)}), on="player")
    V = versions(y)
    full = V[V.version == FULL]
    if y != T:
        full = full[full.player.isin(s.players)]
    plain = lambda v: s.pts - v.home.iloc[0] * s.home - expect(s, v).sum(1)
    miss = plain(full)
    ahead, week, last = corrected(s, folder, miss)
    say = lambda names, b, se: [{"season": y, "what": k, "worth": x, "sure": e} for k, x, e in zip(names, b, se)]
    X = expect(s, full, PARTS)
    size = say(["home edge", *PARTS], *worths(s, games, np.c_[s.home * full.home.iloc[0], X], s.pts))
    size += say(["all of offense", "all of defense"], *(x[1:] for x in worths(s, games, np.c_[s.home, expect(s, full)], s.pts)))
    size += say(["weekly correction"], *(x[2:] for x in worths(s, games, np.c_[s.home, expect(s, full).sum(1), ahead], s.pts)))

    two = lambda m: (lambda G, P: (G.merge(games, on="game", validate="1:1"), P))(*summarize(s, y, m - m.mean()))
    now, rows = two(miss), []
    for k in WITHOUT:
        rows.append(compare(two(plain(V[V.version == k])), now, base).assign(part=k))
    rows.append(compare(now, two(miss - ahead), base)[:1].assign(part="weekly corrections"))        # games only: weekly misses don't add up for players (stage 10)

    P = base[(base.poss >= settings.REGULAR) & (base.prev_poss >= settings.REGULAR)][["player", "team"]].merge(now[1], on="player")
    kept = ranges.saved(y, ranges.SAVED if y == T else None)
    P["poss"] = P.player.map(pd.Series(s.poss, s.players))
    P["half"] = ranges.half(P.poss, kept) if kept else np.nan
    at = np.searchsorted(s.players, P.player)
    P["change"] = last[at].sum(1) - np.average(last.sum(1), weights=s.poss)
    return pd.DataFrame(size), pd.concat(rows).assign(season=y), P


# ---- games ----

def plain_scores(t):
    """Brier score of a season's forecasts so far, and its gain on the two plain ones."""
    out = {"games": len(t), "typical miss": ((t.forecast - t.real) ** 2).mean() ** .5, "Brier": ((t.chance - t.won) ** 2).mean(), "slope": odds.probit(norm.ppf(t.chance.clip(.001, .999))[:, None], t.won.to_numpy())[0]}
    for k in ("home_only", "margin_so_far"):
        out[k], out[f"{k} ±"] = odds.closer(t, "chance", k, reps=500)
    return out


def past_games(y, n):
    """A past season's forecasts as playing.py made them, first n games."""
    G = pd.read_parquet(OUT / "playing_games.parquet")
    sd = ((G.miss[G.season < y] ** 2).mean()) ** .5
    t = G[G.season == y].merge(odds.results(y), on="game").sort_values(["day", "game"], ignore_index=True)[:n]
    g = pd.read_parquet(BUILT / str(y) / "games.parquet")[["game", "home", "away"]]
    t = t.merge(g, on="game", validate="1:1").assign(real=lambda x: x.home_pts - x.away_pts, week=lambda x: update.weeks(x.game.to_numpy(), y))
    return t.assign(chance=norm.cdf(t.forecast / sd), home_only=norm.cdf(t.edge / sd), margin_so_far=norm.cdf(grade.so_far(t) / sd))


def who_plays(y, n, games=None):
    """Question 9: one row per man and game with his chance to play, expected minutes and real ones, over `games` or the first n."""
    folder = today.LIVE if y == T else None
    t, (wane, weights) = playing.season(y, folder), simulate.learned(y)
    keep = t.drop_duplicates("game").sort_values(["day", "game"]).game[:n] if games is None else games
    t = t[t.game.isin(keep)]
    x = odds.full(playing.tonight(t, (wane, weights)))
    return t[["game", "team", "player", "known", "minutes_played"]].assign(season=y, chance=norm.cdf(playing.chances(t, t[f"usual_{wane}"].to_numpy(), weights)), expect=x.expect)


def answers(t):
    """The table of right and wrong calls for one season, and how far minutes were off. Someone new to his team counts as not expected.
    A team's first game is left out, since nobody is known before it."""
    k = t[t.known.groupby([t.game, t.team]).transform("any")]
    said, did = k.known & (k.chance >= .5), k.minutes_played > 0
    return {"said yes, played": (said & did).sum(), "said yes, didn't": (said & ~did).sum(), "said no, played": (~said & did).sum(), "said no, didn't": (~said & ~did).sum(),
            "right when yes": did[said].mean(), "found of those who played": said[did].mean(), "said": k.chance[k.known].mean(), "happened": did[k.known].mean(), "minutes": ((t.expect - t.minutes_played) ** 2).mean() ** .5}


# ---- shooting luck this season ----

def makes(y, folder=None):
    """Threes and free throws, made and tried, by player."""
    b = pd.read_csv((folder or RAW / str(y)) / "box.csv", low_memory=False)
    b = b[b.season_type_id == 2]
    c = {"3": ("three_pointers_made", "three_pointers_attempted"), "F": ("free_throws_made", "free_throws_attempted")}
    return pd.concat({k: b.groupby("person_id")[list(v)].sum().set_axis(["made", "tried"], axis=1) for k, v in c.items()}, axis=1)


def luck(s):
    """Points per 100 that threes and free throws would add to each possession at the shooters' usual rates. A three is matched to its
    shooter by the clock. The source doesn't say who shot a free throw, so there it is the five on the floor by how often they go to the line."""
    p = pd.read_parquet(today.LIVE / "possessions.parquet")
    p = p[p.game_id.astype(str).str.zfill(10).str.startswith("002")].assign(game=lambda x: x.game_id.astype(int)).sort_values(["game", "possession_number"], ignore_index=True)
    now = makes(T, today.LIVE)
    rec = sum(x.reindex(now.index).fillna(0) for x in [*(makes(y) for y in range(settings.TUNE[0], T)), now])
    usual = {k: padded(rec[k].made, rec[k].tried, settings.SHOT_PAD[k]) for k in "3F"}
    last = shot_table(T - 1)
    value = 3 - last.later[(last.kind == "3") & ~last.good].mean()

    five = p[[f"off_player_{i}" for i in range(1, 6)]].to_numpy()
    played = pd.Series(five.ravel()).value_counts()                         # possessions on offense, so that games missed don't make him look like he rarely gets there
    often = padded(now["F"].tried.reindex(played.index).fillna(0), played, settings.BOX_PAD)
    rate = often.reindex(five.ravel()).fillna(often.mean()).to_numpy().reshape(five.shape)
    at_line = (usual["F"].reindex(five.ravel()).fillna(usual["F"].mean()).to_numpy().reshape(five.shape) * rate).sum(1) / rate.sum(1)
    x = pd.read_parquet(today.LIVE / "shots.parquet")
    x = x[(x.shot_value == 3) & (x.season_type_id.astype(int) == 2)].assign(game=lambda t: t.game_id.astype(int))
    c = x.clock.str.extract(r"PT(\d+)M([\d.]+)S").astype(float)
    x["left"] = c[0] * 60 + c[1]
    x["shift"] = x.person_id.map(usual["3"]).fillna(usual["3"].mean()) - (x.shot_result == "Made")
    key = p.assign(off_team=p.offense_team_id.astype(int), start=p.start_seconds_remaining)[["game", "period", "off_team", "start"]]
    key = key.assign(row=np.arange(len(p))).sort_values("start")
    m = pd.merge_asof(x.assign(off_team=x.team_id.astype(int), start=x.left).sort_values("start")[["game", "period", "off_team", "start", "shift"]].astype({"period": key.period.dtype, "start": float}),
                      key.astype({"start": float}), on="start", by=["game", "period", "off_team"], direction="forward", tolerance=60)
    out = np.zeros(len(p))
    found = m.dropna(subset=["row"])
    right = (np.bincount(found.row.astype(int), minlength=len(p)) == p.fg3a.to_numpy()).mean()
    np.add.at(out, found.row.astype(int).to_numpy(), found["shift"].to_numpy() * value)
    out += np.where(p.fta > 0, at_line * p.fta - p.ftm, 0)
    p["luck"] = out * 100
    return p, len(found) / len(x), right


def used(s, p):
    """The rows of the raw possessions that live_season.season() kept, in its order."""
    side = pd.read_csv(today.LIVE / "box.csv", low_memory=False)
    side = side[side.season_type_id == 2]
    q = p.rename(columns={"offense_team_id": "off", "defense_team_id": "def", "points": "pts", "start_seconds_remaining": "start", **{f"{a}_player_{i}": f"{b}{i}" for a, b in (("off", "o"), ("def", "d")) for i in range(1, 6)}})
    q = q[q.game.isin(np.unique(s.game))].copy()
    q[[f"{b}{i}" for b in "od" for i in range(1, 6)]] = q[[f"{b}{i}" for b in "od" for i in range(1, 6)]].astype(int)
    m = mark(q.reset_index(drop=True), set(zip(side.game_id[side.position.notna()], side.person_id[side.position.notna()])))
    m = m[m.count_as_possession & ~m.garbage & ~m.heave]
    assert len(m) == len(s.pts) and np.allclose(m.pts.to_numpy(float) * 100, s.pts), "these aren't the same possessions"
    return m


# ---- labels ----

def surprises(P, s, p, m, names):
    """Question 7: every regular with what he did, and a label for those outside their range."""
    full = versions(T).query("version == @FULL")
    miss = s.pts - full.home.iloc[0] * s.home - expect(s, full).sum(1)
    calm = summarize(s, T, miss + m.luck.to_numpy())[1].set_index("player").miss
    P = P.assign(name=P.player.map(names), calm=P.player.map(calm))
    b = pd.read_csv(today.LIVE / "box.csv", low_memory=False)
    b = b[(b.season_type_id == 2) & b.game_id.isin(np.unique(s.game))]
    p = p[p.game.isin(np.unique(s.game))]
    took = (p.start_seconds_remaining - p.groupby(["game", "period"]).start_seconds_remaining.shift(-1).fillna(0)).clip(lower=0).to_numpy()     # to the start of the next one: the source's own end is something else
    floor = pd.Series(np.repeat(took, 10), p[[f"{a}_player_{i}" for a in ("off", "def") for i in range(1, 6)]].to_numpy().ravel()).groupby(level=0).sum() / 60
    P["clock"] = P.player.map(floor) / P.player.map(b.assign(m=playing.clock(b.minutes)).groupby("person_id").m.sum()) - 1

    shape = lambda K: P.poss / (P.poss + K)                                 # how much of a miss usually stays with him
    K = min(np.geomspace(500, 200000, 200), key=lambda K: ((P.change - shape(K) * P.miss) ** 2).sum())
    P["share"] = P.change / (shape(K) * P.miss)

    e = pd.read_parquet(BOX).set_index("player")
    W, e = e.loc[[-1, -2], list(STATS)].to_numpy(), e.drop([-1, -2])
    tot = box_lines(b).groupby(b.person_id).sum().reindex(s.players, fill_value=0)
    now = (tot - np.outer(s.box_poss, tot.sum() / s.box_poss.sum())).div(s.box_poss + settings.BOX_PAD, axis=0) * 100
    P["box"], P["box_before"] = (P.player.map(pd.Series((t[list(STATS)].to_numpy() @ W.T).sum(1), t.index)).fillna(0) for t in (now, e))
    P["box_change"] = P.box - P.box_before
    P["seen"] = P.player.map(e.seen).fillna(0)
    usual = P.box_change.std()
    P["usual_box_change"] = usual
    out = P.miss.abs() > P.half
    label = np.select([P.clock.abs() > .05, P.calm.abs() <= P.half, P.share < .25, (P.box_change * np.sign(P.miss)) > usual, P.moved | (P.seen < settings.REGULAR)],
                      ["data", "shooting luck", "teammates", "playing differently", "new situation"], "unexplained")
    return P.assign(z=P.miss / P.half * norm.ppf(.9), label=np.where(out, label, "")).sort_values("z", key=np.abs, ascending=False, ignore_index=True)


def games_apart(g, w, t, p, games):
    """Question 8: how much of each game's miss goes once the real minutes, or usual shooting, are known."""
    real = odds.scored(t[["game", "team", "player"]].assign(expect=t.minutes_played), w, g)
    home = np.where(p.offense_team_id == p.game.map(games.set_index("game").home), 1, -1)
    shift = (p.luck * home / 100).groupby(p.game).sum().reindex(g.game).to_numpy()         # garbage time too: it is in the final margin
    g = g.assign(miss=g.real - g.forecast, with_minutes=g.real - real, with_luck=g.real + shift - g.forecast, with_both=g.real + shift - real)
    less = lambda c: g[c].abs() <= .75 * g.miss.abs()
    return g.assign(minutes=less("with_minutes"), shooting=less("with_luck"), label=np.select([less("with_minutes"), less("with_luck")], ["who played", "shooting luck"], "other"))


def off(t, target=1.0):
    """Which readings of this season are off, by the rule: over two margins from `target` and outside what past seasons showed."""
    now, was = t[t.season == T].set_index("what"), t[t.season != T].groupby("what").worth.agg(["min", "median", "max"])
    now = now.join(was)
    return now.assign(off=((now.worth - target).abs() > 2 * now.sure) & ((now.worth < now["min"]) | (now.worth > now["max"])), sees=SEE * now.sure)


def main(folder):
    live_season.fetch()
    learn()
    again(SHOTS.format(y1=T + 1), today.LIVE / "shots.parquet")
    s, games, who, names, dropped = live_season.season()
    n, pd.options.display.width, pd.options.display.max_columns = len(games), 220, 40
    show = lambda title, t, d=3: print(f"\n{title}\n" + t.round(d).to_string(), flush=True)

    res = grade.results()
    v = pd.read_csv(levers.FORECASTS)
    edge = 2 * float(v.home[v.version == settings.JOINED].iloc[0])
    sd = simulate.spreads().sd
    g = grade.replayed(res.assign(edge=edge))
    g = g.assign(season=T, chance=norm.cdf(g.forecast / sd), home_only=norm.cdf(g.edge / sd), margin_so_far=norm.cdf(grade.so_far(g) / sd))
    mine = versions(T).query("version == @FULL").set_index("player")
    old = v[v.version == settings.JOINED].set_index("player")
    same = np.abs(mine.loc[old.index, ["off", "def", "home"]] - old[["off", "def", "home"]]).max().max()
    print(f"{n} games.\n\n1. The forecast made again differs from the saved one by at most {same:.6f}. Games left out: {dropped or 'none'}. Finished games not replayed: {len(res) - len(g)}")
    if folder and (folder / "forecasts.csv").exists():
        k = grade.saved(folder / "forecasts.csv", res)
        due = res[res.day >= "2026-12-24"]
        kept, k = due.game.isin(k.game).sum(), k.merge(g[["game", "forecast"]], on="game", suffixes=("", "_again"))
        print(f"   Saved in time: {kept} of {len(due)} games since December 24. Typical gap between saved and replayed margins {((k.forecast - k.forecast_again) ** 2).mean() ** .5:.2f}, largest {(k.forecast - k.forecast_again).abs().max():.2f}")

    with ProcessPoolExecutor(4) as ex:
        one, G, Q = ex.map(partial(season, n=n), [T, *PAST]), ex.map(partial(past_games, n=n), PAST), ex.map(who_plays, [T, *settings.EXAM], [n] * (1 + len(settings.EXAM)), [games.game, *[None] * len(settings.EXAM)])
        size, worth, P = (pd.concat(x, ignore_index=True) for x in zip(*one))
        G, Q = list(G), list(Q)
    show("3. Forecasts of games, this season first", pd.DataFrame([plain_scores(t) for t in (g, *G)], index=[T, *PAST]), 4)
    show("4. How much each part of the forecast counts. 1 is the right size", off(size)[["worth", "sure", "min", "median", "max", "off", "sees"]])
    w = worth[worth.group.isin(["game margin", "all regulars"])]
    late = w[w.season.isin(range(settings.EXAM[0], T))].groupby(["group", "part"]).gain.mean().rename("since 2023-24")
    a = w[w.season == T].set_index(["group", "part"])[["gain", "give or take"]].join(late).join(w[w.season != T].groupby(["group", "part"]).gain.agg(["min", "median", "max", lambda x: (x > 0).sum()]).set_axis(["min", "median", "max", "seasons it helped"], axis=1))
    show("5. What each part is worth: how much smaller the miss is with it", a.assign(harmful=a.gain < -2 * a["give or take"], sees=SEE * a["give or take"]))
    inside = P[P.half.notna()].assign(inside=lambda x: x.miss.abs() <= x.half).groupby("season").inside.agg(["size", "mean"])
    show("6. Regulars inside their 80% range by now", inside.T)

    p, found, right = luck(s)
    m = used(s, p)
    now = P[P.season == T].merge(levers.lineup(s, games, who, pd.read_csv(levers.KNOWN))[["player", "moved"]], on="player")
    S = surprises(now, s, p, m, names)
    S.to_csv(OUT / "evaluate_players.csv", index=False, float_format="%.3f")
    print(f"\n7. {found:.1%} of threes matched to a possession, and {right:.1%} of possessions have the number of threes the source says")
    show("Labels", S[S.label != ""].groupby("label").size().sort_values(ascending=False))
    less = (S.calm ** 2).mean() ** .5 / (S.miss ** 2).mean() ** .5
    print(f"\nThree-point and free-throw luck taken out, a typical miss is {less:.0%} as large. With ranges that much narrower, {((S.calm.abs() > S.half * less) & (S.label != '')).sum()} of them would still be outside, and {((S.calm.abs() > S.half * less) & (S.label == '')).sum()} others")
    show("Players outside their range", S.loc[S.label != "", ["name", "poss", "miss", "half", "calm", "change", "share", "box_before", "box", "clock", "moved", "label"]], 2)

    t = Q[0]
    A = games_apart(g, grade.weekly(s, today.forecast()), t, p, games)
    A.to_csv(OUT / "evaluate_games.csv", index=False, float_format="%.3f")
    worst = A.loc[A.miss.abs().sort_values(ascending=False).index[:40]]
    show("8. The 40 largest misses, and all games", pd.DataFrame({"worst": worst.label.value_counts(), "all": A.label.value_counts(normalize=True) * 40}), 1)
    show("Typical miss", (A[["miss", "with_minutes", "with_luck", "with_both"]] ** 2).mean() ** .5, 2)

    show("9. Who plays", pd.DataFrame([answers(x) for x in Q], index=[T, *settings.EXAM]).T, 3)
    k = t[t.known]
    show("Chances, this season", k.assign(did=k.minutes_played > 0).groupby(pd.cut(k.chance, np.linspace(0, 1, 11)), observed=True).agg(n=("did", "size"), said=("chance", "mean"), happened=("did", "mean")))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
