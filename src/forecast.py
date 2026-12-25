"""How well does each rating forecast the next season? Usage: python src/forecast.py

For each target season, everything is learned from earlier seasons only: the box-score weights, and how much of
a rating carries over to the next year. Then the forecast is given the lineups that actually played and asked for
the scoring margin.

  game    miss on a game's margin, in points
  player  miss on the margin with him on the floor, per 100 possessions, given the other nine. It covers regulars
          in both seasons, all of them and then by group. Luck is part of every miss, so only differences matter.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

import settings
from model import summarize
from ratings import BUILT, OUT, Season, blend, box, box_weights, lineup_sums, rapm

METHODS = ["average", "rapm", "box", "blend"]


def rate(s, method, W):
    if method == "average":
        return np.zeros(len(s.players)), np.zeros(len(s.players))
    if method == "rapm":
        return rapm(s, settings.RAPM)[2:]
    if method == "box":
        return box(s, W, settings.BOX_PAD)
    return blend(s, W, settings.BOX_PAD, settings.BLEND)


def features(prev, nxt, r):
    """What last season's ratings say about each possession of the next one. New players get their own column."""
    at = pd.Series(range(len(prev.players)), index=prev.players).reindex(nxt.players)
    new = at.isna().to_numpy(float)
    i = at.fillna(0).astype(int).to_numpy()
    o, d = (np.where(new, 0, x[i]) for x in r)
    a, b = lineup_sums(nxt, np.c_[o, d, new])
    return np.c_[np.ones(len(nxt.pts)), nxt.home, a[:, 0], -b[:, 1], a[:, 2], -b[:, 2]]


def solve(parts):
    """Least squares over several seasons, each with its own scoring average."""
    A, c = np.zeros((5, 5)), np.zeros(5)
    for X, y in parts:
        Z, z = X[:, 1:] - X[:, 1:].mean(0), y - y.mean()
        A += Z.T @ Z
        c += Z.T @ z
    return np.linalg.lstsq(A, c, rcond=None)[0]


def teams(y):
    """The teams each player appeared for."""
    p = pd.read_parquet(BUILT / str(y) / "players.parquet")
    return p[p.seconds > 0].groupby("player").team.agg(set)


def target(T, final=False):
    """`final` unlocks the exam seasons. Only exam.py uses it."""
    if T in settings.EXAM and not final:
        raise SystemExit("That season is for the final exam.")
    S = {y: Season(y) for y in range(settings.TUNE[0], T + 1)}
    past = [S[y] for y in S if y < T]
    W = box_weights(past, settings.BOX_PAD)
    prev, nxt = S[T - 1], S[T]
    G, P, carry = pd.DataFrame({"season": T, "game": np.unique(nxt.game)}), pd.DataFrame({"season": T, "player": nxt.players, "poss": nxt.poss}), {}
    for method in METHODS:
        r = {s.y: rate(s, method, W) for s in past}
        coef = solve([(features(S[y - 1], S[y], r[y - 1]), S[y].pts) for y in S if settings.TUNE[0] < y < T])
        X = features(prev, nxt, r[T - 1])
        # the league's scoring average is last season's; the rest was learned from earlier pairs
        guess = prev.pts.mean() + X[:, 1:] @ coef
        G[method], P[method] = (t.miss for t in summarize(nxt, T, nxt.pts - guess))
        carry[method] = coef[1:3]
        if method == "box":
            low = r[T - 1]
        if method == "blend":
            gap = pd.Series(sum(r[T - 1]) - sum(low), index=prev.players)
    was, now = teams(T - 1), teams(T)
    P["gap"] = P.player.map(gap)
    P["prev_poss"] = P.player.map(pd.Series(prev.poss, index=prev.players)).fillna(0)
    P["stayed"] = [p in was.index and was[p] == now[p] and len(now[p]) == 1 for p in P.player]
    P["moved"] = [p in was.index and not (was[p] & now[p]) for p in P.player]
    return G, P, carry


def regulars(P):
    """Players with regular minutes in both seasons, and the groups we care about."""
    P = P[(P.poss >= settings.REGULAR) & (P.prev_poss >= settings.REGULAR)].copy()
    rank = P.groupby("season").gap.rank(pct=True)
    groups = {"all regulars": P.poss > 0, "stayed": P.stayed, "moved": P.moved,
              "beat box score": rank > 1 - settings.OUTLIERS, "trailed box score": rank <= settings.OUTLIERS}
    return P, groups


def report(G, P):
    P, groups = regulars(P)
    rms = lambda t, c, w=None: np.sqrt(np.average(t[c] ** 2, weights=w))
    out = [{"group": "game margin", "n": len(G), **{c: rms(G, c) for c in METHODS}}]
    out += [{"group": k, "n": int(v.sum()), **{c: rms(P[v], c, P[v].poss) for c in METHODS}} for k, v in groups.items()]
    lean = [{"group": k, "n": int(v.sum()), **{c: np.average(P[v][c], weights=P[v].poss) for c in METHODS}} for k, v in groups.items()]
    return pd.DataFrame(out), pd.DataFrame(lean)


def with_teams(G, P):
    """Attach the teams involved, so margins of error can treat a team's whole season as one piece of evidence."""
    g, p = [], []
    for T in sorted(G.season.unique()):
        folder = BUILT / str(T)
        g.append(pd.read_parquet(folder / "games.parquet")[["game", "home", "away"]])
        t = pd.read_parquet(folder / "players.parquet").groupby(["player", "team"]).seconds.sum().reset_index()
        p.append(t.sort_values("seconds").groupby("player").team.last().rename("team").reset_index().assign(season=T))
    return G.merge(pd.concat(g), on="game", validate="1:1"), P.merge(pd.concat(p), on=["season", "player"], validate="1:1")


def redraws(t, teams, reps):
    """How often each row counts when whole team-seasons are drawn again. `teams` are the columns that name its teams."""
    r = np.random.default_rng(0)
    keys = [pd.MultiIndex.from_arrays([t.season, t[c]]) for c in teams]
    every = keys[0].append(keys[1:]).unique()
    code = [every.get_indexer(k) for k in keys]
    for _ in range(reps):
        drawn = r.multinomial(len(every), np.full(len(every), 1 / len(every)))
        yield np.prod([drawn[c] for c in code], axis=0)


def spread(t, a, b, teams, weight=None, reps=2000):
    """How much smaller is a's miss than b's, and how sure are we? Returns (gain, margin of error), the margin being one
    standard error: about one idea in six that does nothing would still gain more than that.

    If a team is misjudged, all its games and all its players miss together. So each rerun draws whole
    team-seasons, and a row counts as often as every team in it was drawn.
    """
    w = np.ones(len(t)) if weight is None else weight.to_numpy(float)
    x, y = t[a].to_numpy() ** 2, t[b].to_numpy() ** 2
    gain = lambda w: np.sqrt(np.average(y, weights=w)) - np.sqrt(np.average(x, weights=w))
    return gain(w), float(np.std([gain(w * n) for n in redraws(t, teams, reps)]))


def versus(G, P, groups):
    """The old forecast against the new one: a line for games and one for every group of players, with both misses and the gain."""
    out = []
    for name, t, teams, w in [("game margin", G, ["home", "away"], None)] + [(k, P[v], ["team"], P[v].poss) for k, v in groups.items()]:
        before, after = (np.sqrt(np.average(t[c] ** 2, weights=w)) for c in ("miss_old", "miss_new"))
        gain, sure = spread(t, "miss_new", "miss_old", teams, w, reps=1000)
        out.append({"group": name, "n": len(t), "before": before, "after": after, "gain": gain, "give or take": sure})
    return pd.DataFrame(out)


def gains(G, P):
    """The blend against each of its two ingredients, for games and for each group of players."""
    P, groups = regulars(P)
    out = []
    for name, t, teams, weight in [("game margin", G, ["home", "away"], None)] + [(k, P[v], ["team"], P[v].poss) for k, v in groups.items()]:
        row = {"group": name}
        for other in ("rapm", "box"):
            row[f"blend over {other}"] = "%.3f +/- %.3f" % spread(t, "blend", other, teams, weight)
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(target, settings.FORECAST))
    G, P = with_teams(pd.concat([r[0] for r in res]), pd.concat([r[1] for r in res]))
    OUT.mkdir(exist_ok=True)
    G.to_parquet(OUT / "games.parquet")
    P.to_parquet(OUT / "players.parquet")
    miss, lean = report(G, P)
    print("Typical miss (smaller is better)\n" + miss.round(3).to_string(index=False))
    print("\nAverage lean: how far players beat their forecast\n" + lean.round(2).to_string(index=False))
    print("\nHow much smaller the blend's miss is\n" + gains(G, P).to_string(index=False))
    print("\nHow much carries over (offense, defense)")
    for T, r in zip(settings.FORECAST, res):
        print(T, {k: v.round(2).tolist() for k, v in r[2].items() if k != "average"})
