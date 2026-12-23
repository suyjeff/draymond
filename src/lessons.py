"""Ideas from COOPER, George Berry's WNBA model and DataDunk, tried on ours. Usage:

    python src/lessons.py            round one, and the made-up facts (about 10 minutes)
    python src/lessons.py unsure     the idea for updating during the season (about 5 minutes)
    python src/lessons.py two        round two: who guarded whom, taken apart (about 5 minutes)
    python src/lessons.py three      round three: playing time (about 6 minutes)

The sources, what was dropped before testing and the rule are in settings.py, stage 14. None of the three gives formulas we
could copy, so how each idea is built here is our own.
"""
import itertools
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import splu
from scipy.stats import norm

import context
import settings
import update
from fetch import RAW
from model import History, padded
from ratings import ROOT, STATS
from stage3 import FIRST, NEXT, compare

OUT = ROOT / "data" / "forecast"
SEASONS = [*settings.FORECAST, *settings.EXAM]
SPANS = {"2015-16 to 2022-23": settings.FORECAST, "exam seasons": settings.EXAM}
MAIN = ["game margin", "all regulars", "outliers"]
KINDS = ["two", "a2", "a3", "fta", "tov"]                                # points on twos, tries of each kind, turnovers


# ---- who guarded whom ----

def matchups(y, order):
    """One row per game, scorer and defender. `calm` is his points with threes at the rate he usually makes them that season."""
    names = {"game_id": "game", "person_id": "scorer", "matchups_person_id": "defender", "partial_possessions": "poss", "player_points": "points", "matchup_field_goals_made": "fgm", "matchup_field_goals_attempted": "fga",
             "matchup_three_pointers_made": "m3", "matchup_three_pointers_attempted": "a3", "matchup_free_throws_attempted": "fta", "matchup_turnovers": "tov"}
    path = RAW / str(y) / "matchups" / "matchups.parquet"
    if not path.exists():
        return None
    t = pd.read_parquet(path, columns=list(names)).rename(columns=names)
    t = t[t.game.isin(order)]
    return t.assign(half=t.game.map(order) % 2, two=2 * (t.fgm - t.m3), a2=t.fga - t.a3)


def calmer(t):
    by = t.groupby("scorer")[["m3", "a3"]].sum()
    return t.assign(calm=t.points - 3 * (t.m3 - t.a3 * t.scorer.map(padded(by.m3, by.a3, settings.SHOT_PAD["3"]))))


def saved(t, players, what):
    """model.guarding for any column: how much of it his men usually get, and how much less they got, per 100 possessions."""
    by = t.groupby("scorer")[[what, "poss"]].sum()
    t = t.assign(expect=t.scorer.map(padded(by[what], by.poss, settings.BOX_PAD)) * t.poss)
    d = t.groupby("defender")[["expect", what, "poss"]].sum()
    n = d.poss + settings.BOX_PAD
    return pd.DataFrame({"tough": (d.expect - d.expect.sum() / d.poss.sum() * d.poss) / n, "saved": (d.expect - d[what]) / n}).reindex(players, fill_value=0).to_numpy() * 100


def each_other(t, players, past=()):
    """Scorers and defenders rated at once, both pulled to the league: how good the men he guarded are, what he saved, and
    how good the defenders are who guarded him. `past`: earlier seasons to rate them on as well, as (table, how much it counts)."""
    every = pd.concat([x.assign(gap=(x.points - x.points.sum() / x.poss.sum() * x.poss) * count, poss=x.poss * count) for x, count in ((t, 1.0), *past)])
    a, i = np.unique(every.scorer, return_inverse=True)
    d, j = np.unique(every.defender, return_inverse=True)
    w, pad, gap = every.poss.to_numpy(), settings.BOX_PAD, every.gap.to_numpy()
    M = sparse.csr_matrix((w, (i, j)), shape=(len(a), len(d)))
    na, nd = np.bincount(i, w), np.bincount(j, w)
    x = splu(sparse.bmat([[sparse.diags(na + pad), M], [M.T, sparse.diags(nd + pad)]], format="csc")).solve(np.r_[np.bincount(i, gap), np.bincount(j, gap)]) * 100
    scorer, stopper = x[:len(a)], x[len(a):]
    if past:                                                             # whom he met is this season's alone
        i, j, w = i[:len(t)], j[:len(t)], w[:len(t)]
        M = sparse.csr_matrix((w, (i, j)), shape=M.shape)
        na, nd = np.bincount(i, w, len(a)), np.bincount(j, w, len(d))
    # Against the league's average, and closer to it the less he played, as in model.guarding. Otherwise they show playing time.
    beside = lambda total, n: (total - total.sum() / n.sum() * n) / (n + pad)
    cols = [pd.Series(beside(M.T @ scorer, nd), d), pd.Series(-(stopper - nd @ stopper / nd.sum() * nd / (nd + pad)), d), pd.Series(-beside(M @ stopper, na), a)]
    return np.column_stack([c.reindex(players, fill_value=0) for c in cols])


GUARD = {"calm": lambda t, p: saved(calmer(t), p, "calm"), "pairs": each_other,
         "faced": lambda t, p: np.c_[saved(t, p, "points"), each_other(t, p)[:, 2]], "better": lambda t, p: each_other(t, p)[:, :2],
         "kinds": lambda t, p: np.c_[saved(t, p, "points")[:, :1], np.column_stack([saved(t, p, k)[:, 1] for k in KINDS])]}


def playing_time(s, half, what):
    """Possessions per game he played in ("trusted", pulled to the average like every other fact), or per game his team
    could have played him in ("played"). Against the average, counting everyone by his possessions."""
    r = slice(None) if half is None else s.half == half
    games, g = np.unique(s.game[r], return_inverse=True)
    m, who = len(s.players), np.c_[s.o[r], s.d[r]]
    poss = np.bincount(who.ravel(), minlength=m)
    if what == "played":
        x = poss / (2 * len(games) / 30)
        return x - np.average(x, weights=poss)
    seen = np.zeros((len(games), m), bool)
    seen[np.repeat(g, 10), who.ravel()] = True
    x = poss / np.maximum(seen.sum(0), 1)
    return (x - np.average(x, weights=poss)) * poss / (poss + settings.BOX_PAD)


# ---- the model with one thing changed ----

def decided(y):
    """The leader's chance to win at the start of every usable possession, by lead and time left alone."""
    p = pd.read_parquet(ROOT / "data" / "built" / str(y) / "possessions.parquet", columns=["period", "start", "tech", "garbage", "heave"])
    p = p[~p.tech & ~p.garbage & ~p.heave]
    left = np.maximum(np.where(p.period <= 4, (4 - p.period) * 12, 0) + p.start / 60, .1)
    return norm.cdf(context.by_possession(y).lead.abs().to_numpy() / (settings.MARGIN * np.sqrt(left / 48)))


class Lab(History):
    """The model, keeping what it needs to change one thing at a time without reading everything again."""

    def __init__(self, years):
        self.Y, self.table, self.now = {}, {}, {}
        super().__init__(years)
        self.base = {(y, h): (p[h]["A"], p[h]["c"]) for y, p in self.stat.items() for h in (0, 1, None)}
        self.plain = {(y, h): p[h]["guarding"] for y, p in self.stat.items() for h in (0, 1, None)}

    def _sums(self, s, h, Y, beside):
        self.Y[s.y, h] = Y
        if s.y not in self.table:
            self.table[s.y] = matchups(s.y, {g: i for i, g in enumerate(np.unique(s.game))})
        return super()._sums(s, h, Y, beside)

    def change(self, **now):
        """Switch to the model with these changes only. Nothing given: the model as it is."""
        old, self.now = self.now, now
        for k in [k for k in self.kept if not (isinstance(k, tuple) and k[0] in ("faded", "bio", "around", "credit", "time"))]:
            del self.kept[k]
        rows = ("credit", "team", "lopsided", "shuffle")
        if [old.get(k) for k in rows] != [now.get(k) for k in rows]:
            for (y, h), (A, c) in self.base.items():
                self.stat[y][h]["A"], self.stat[y][h]["c"] = self._again(self.season[y], h) if any(now.get(k) for k in rows[:3]) else (A, c)
        for (y, h), g in self.plain.items():
            if now.get("guard") and self.table[y] is not None:
                t = self.table[y]
                t, old = t if h is None else t[t.half == h], g
                if now["guard"] == "years":
                    g = each_other(t, self.season[y].players, [(x, .5 ** (y - z)) for z, x in self.table.items() if z < y and x is not None])
                else:
                    g = GUARD[now["guard"]](t, self.season[y].players)
                if now.get("shuffle"):                                   # the facts we use now stay, the new ones go to the wrong players
                    g = np.c_[old, g[np.random.default_rng([now["shuffle"], y]).permutation(len(g))]]
            elif now.get("guard"):
                g = np.zeros((len(g), {"calm": 2, "better": 2, "kinds": 1 + len(KINDS)}.get(now["guard"], 3) + 2 * bool(now.get("shuffle"))))
            self.stat[y][h]["guarding"] = g
        return self

    def _again(self, s, h):
        """The sums of model._sums with a share of the credit for each defender, a team's common share, or a weight per possession."""
        r, m, now = slice(None) if h is None else s.half == h, len(s.players), self.now
        D, Y = s.design(r), self.Y[s.y, h]
        Z, L, hold = D[:, :2].toarray(), D[:, 2:], np.zeros(2)
        n = L.shape[0]
        if now.get("credit"):
            w = 1 + now["credit"] * (self.credit(s.y)[r] - 1)
            if now.get("shuffle"):
                w = np.random.default_rng([now["shuffle"], s.y]).permuted(w, axis=1)
            at = np.repeat(np.arange(n), 5)
            L = sparse.csr_matrix((np.r_[np.ones(5 * n), -w.ravel()], (np.r_[at, at], np.r_[s.o[r].ravel(), s.d[r].ravel() + m])), shape=(n, 2 * m))
        if now.get("team"):
            off, dfn = (self.floor[s.y][k][r] for k in ("off", "def"))
            if now.get("shuffle"):                                       # which two teams played is mixed up from game to game
                games, g = np.unique(s.game[r], return_inverse=True)
                mixed = np.random.default_rng([now["shuffle"], s.y]).permutation(len(games))
                pair = pd.DataFrame({"g": g, "a": np.minimum(off, dfn), "b": np.maximum(off, dfn)}).groupby("g").first().to_numpy()[mixed]
                first = off < dfn
                off, dfn = np.where(first, pair[g, 0], pair[g, 1]), np.where(first, pair[g, 1], pair[g, 0])
            teams = np.unique(np.r_[off, dfn])
            Z = np.c_[Z, (off[:, None] == teams).astype(float), -(dfn[:, None] == teams).astype(float)]
            hold = np.r_[hold, np.full(2 * len(teams), float(now["team"]))]
        if now.get("lopsided"):
            chance = self._keep(("around", "chance", s.y), lambda: decided(s.y))[r]
            w = (chance <= .99).astype(float) if now["lopsided"] == "cut" else np.maximum(4 * chance * (1 - chance), .1)
            if now.get("shuffle"):
                w = np.random.default_rng([now["shuffle"], s.y]).permutation(w)
            w = np.sqrt(w)[:, None]
            Z, L, Y = Z * w, sparse.diags(w[:, 0]) @ L, Y * w
        inv, LZ = np.linalg.inv(Z.T @ Z + np.diag(hold)), L.T @ Z
        return (L.T @ L).toarray() - LZ @ inv @ LZ.T, L.T @ Y - LZ @ inv @ (Z.T @ Y)

    def credit(self, y):
        """For every usable possession, each defender's share of the offense he had to stop, 1 on average. A scorer's load is his
        shots, free throws and turnovers per possession that season, and it goes to his defenders in that game by who guarded him."""
        def make():
            s, t = self.season[y], self.table[y]
            if t is None:
                return np.ones(s.d.shape)
            tot, poss = sum(s.box), sum(s.box_poss)
            col = [list(STATS).index(k) for k in ("fg2m", "fg2x", "fg3m", "fg3x", "tov")]
            load = tot[:, col].sum(1) + .44 * tot[:, [list(STATS).index(k) for k in ("ftm", "ftx")]].sum(1)
            load = (load + settings.BOX_PAD * load.sum() / poss.sum()) / (poss + settings.BOX_PAD)
            games, m = np.unique(s.game), len(s.players)
            place = pd.Index(s.players)
            a, d = place.get_indexer(t.scorer), place.get_indexer(t.defender)
            ok = (a >= 0) & (d >= 0)
            key = lambda g, a, d: (np.searchsorted(games, g).astype(np.int64) * m + a) * m + d
            by = pd.Series(t.poss.to_numpy()[ok], key(t.game.to_numpy()[ok], a[ok], d[ok])).groupby(level=0).sum()
            want = key(s.game[:, None, None], s.o[:, :, None], s.d[:, None, :])
            at = np.minimum(np.searchsorted(by.index, want), len(by) - 1)
            held = np.where(by.index.to_numpy()[at] == want, by.to_numpy()[at], 0) + 1e-9
            w = (held / held.sum(2, keepdims=True) * load[s.o][:, :, None]).sum(1)
            return w / w.mean(1, keepdims=True)
        return self._keep(("credit", y), make)

    def evidence(self, t, half, opt):
        F = super().evidence(t, half, opt)
        if self.now.get("skip"):
            F = F.copy()
            F[:, list(self.now["skip"])] = 0
        if self.now.get("time"):
            x = self._keep(("time", t, half, self.now["time"]), lambda: playing_time(self.season[t], half, self.now["time"]))
            if self.now.get("shuffle"):
                x = x[np.random.default_rng([self.now["shuffle"], t]).permutation(len(x))]
            F = np.c_[F, x]
        if self.now.get("fake"):
            F = np.c_[F, np.random.default_rng(self.now["fake"]).normal(size=self.n)[self.stat[t]["where"]]]
        return F

    def _weights(self, asof, opt):
        if not self.now.get("joint"):
            return super()._weights(asof, opt)
        # What the facts miss about each player is a number of its own, held to zero as in the ratings. Leaving it out of the
        # fit, as we do, counts a player's thousand possessions as a thousand separate pieces of evidence about the facts.
        A, c = 0, 0
        for t in self.years:
            if t > asof:
                break
            for h in (0, 1):
                F, p = self.evidence(t, 1 - h, opt), self.stat[t][h]
                m, k = F.shape
                B = np.zeros((2 * m, 2 * k))
                B[:m, :k], B[m:, k:] = F, F
                held = p["A"] + np.diag(np.r_[np.full(m, opt.pull_off), np.full(m, opt.pull_def)])
                x = solve(held, np.c_[p["A"] @ B, p["c"][:, :2]], assume_a="pos")
                A, c = A + B.T @ p["A"] @ (B - x[:, :2 * k]), c + B.T @ (p["c"][:, :2] - p["A"] @ x[:, 2 * k:])
        w = np.linalg.solve(A + np.eye(2 * k), c @ np.array([[1, 1], [opt.luck_off, opt.luck_def]]))
        return w[:k, 0], w[k:, 1]

    def _parts(self, asof, opt):
        box, edge, known = super()._parts(asof, opt)
        if self.now.get("credit") and not self.now.get("shuffle"):       # back to an average possession of his: ratings are used without shares
            top, n = np.full(self.n, 1000.), np.full(self.n, 1000.)
            for t in (t for t in self.years if t <= asof):
                s, w = self.season[t], 1 + self.now["credit"] * (self.credit(t) - 1)
                fade = opt.edge_fade ** (asof - t)
                top[self.stat[t]["where"]] += fade * np.bincount(s.d.ravel(), w.ravel(), len(s.players))
                n[self.stat[t]["where"]] += fade * np.bincount(s.d.ravel(), minlength=len(s.players))
            box, edge = (np.c_[x[:, 0], x[:, 1] * top / n] for x in (box, edge))
        return box, edge, known


# ---- running and judging ----

def options():
    from players import current
    return current()[NEXT]


def go(lab, opt, seasons=SEASONS, **now):
    """(games, players, {season: error})"""
    runs = lab.change(**now).backtest(opt, list(seasons), final=True)
    G, P = zip(*[lab.summarize(T, runs[T]["miss"]) for T in seasons])
    return pd.concat(G), pd.concat(P), {T: runs[T]["error"] for T in seasons}


def judge(old, new, known, name):
    """Both spans in one table, and whether parts 1 and 2 of the rule hold."""
    of = lambda x, ys: tuple(t[t.season.isin(ys)] for t in x[:2])
    out = [compare(of(old, ys), of(new, ys), known[known.season.isin(ys)]).assign(idea=name, span=span) for span, ys in SPANS.items()]
    return pd.concat(out).assign(passed=passes(*out))


def passes(early, exam):
    early, exam = early.set_index("group"), exam.set_index("group")
    return bool(early.gain["all regulars"] > settings.BAR * early["give or take"]["all regulars"] and (early.gain + early["give or take"])[MAIN].min() >= 0 and exam.gain[MAIN].min() >= 0)


def players():
    return pd.concat([pd.read_parquet(OUT / f"{f}.parquet")[["season", "player", "poss", "gap", "prev_poss", "stayed", "moved", "team"]] for f in ("players", "exam_players")])


def without_useless(lab, opt):
    """For every season, without each fact that made the misses larger over the seasons before it, one at a time."""
    early = range(FIRST, SEASONS[-1])
    full, k = go(lab, opt, early)[2], lab.evidence(FIRST, None, opt).shape[1]
    worse = {j: go(lab, opt, early, skip=(j,))[2] for j in range(k)}
    drop = {T: tuple(j for j in range(k) if sum(worse[j][t] - full[t] for t in range(FIRST, min(T, NEXT))) < 0) for T in SEASONS}
    out = [go(lab, opt, [T for T in SEASONS if drop[T] == d], skip=d) for d in set(drop.values())]
    print("facts left out:", {T: len(d) for T, d in drop.items()}, flush=True)
    return pd.concat([o[0] for o in out]), pd.concat([o[1] for o in out]), {}


IDEAS = {"joint": dict(joint=True), "fewer, no on-court defense": "defense", "fewer, chosen": "chosen",
         "pairs": dict(guard="pairs"), "calm": dict(guard="calm"), "kinds": dict(guard="kinds"), "credit, full": dict(credit=1.), "credit, half": dict(credit=.5),
         "team, 20000": dict(team=20000), "team, 4000": dict(team=4000), "lopsided, cut": dict(lopsided="cut"), "lopsided, less": dict(lopsided="less")}


ROUND_TWO = {"pairs": dict(guard="pairs"), "faced": dict(guard="faced"), "better": dict(guard="better"), "pairs, years": dict(guard="years")}


def round_two(shuffles=20):
    """Which part of `pairs` matters, whether shuffled players do as well, and what it adds next to the closing odds."""
    lab, opt, known = Lab(range(settings.TUNE[0], settings.EXAM[-1] + 1)), options(), players()
    base, spans = go(lab, opt), {**SPANS, "since 2018-19": [T for T in SEASONS if T > 2017]}
    row = lambda t: " ".join(f"{g.split()[-1]} {t.gain[g]:+.3f} ± {t['give or take'][g]:.3f}" for g in MAIN)
    table = lambda new, ys: compare(*(tuple(t[t.season.isin(ys)] for t in x[:2]) for x in (base, new)), known[known.season.isin(ys)]).set_index("group")
    out, log = {}, []
    for name, how in ROUND_TWO.items():
        new = go(lab, opt, **how)
        t = {span: table(new, ys) for span, ys in spans.items()}
        out[name] = t["since 2018-19"]
        log += [x.reset_index().assign(idea=name, span=span) for span, x in t.items()]
        print(f"{name:14s}", " | ".join(row(x) for x in t.values()), " PASSES" if passes(*(t[s].reset_index() for s in SPANS)) else "", flush=True)
        print(" " * 14, "regulars by season:", {T: round(float(table(new, [T]).gain["all regulars"]), 2) for T in spans["since 2018-19"]}, flush=True)
    best = max(out, key=lambda k: out[k].gain["all regulars"])
    fake = [table(go(lab, opt, **ROUND_TWO[best], shuffle=i), spans["since 2018-19"]).gain["all regulars"] for i in range(1, shuffles + 1)]
    print(f"best: {best}, {out[best].gain['all regulars']:+.3f}. With players shuffled: {np.mean(fake):+.3f} on average, {max(fake):+.3f} at best of {shuffles}", flush=True)
    odds = beside_odds(lab, opt, ROUND_TWO[best])
    enough = out[best].gain["all regulars"] > settings.BAR * out[best]["give or take"]["all regulars"]
    print(f"to be followed as a lever it needs all three: more than {settings.BAR} margins of error: {enough}, better than every shuffle: {out[best].gain['all regulars'] > max(fake)}, no worse next to the odds: {min(odds) >= 0}")
    pd.concat(log).to_parquet(OUT / "stage14_two.parquet")


def round_three(shuffles=20):
    """Is playing time worth a fact of its own? Judged as in round one, then against shuffled players and next to the odds."""
    lab, opt, known, log = Lab(range(settings.TUNE[0], settings.EXAM[-1] + 1)), options(), players(), []
    base = go(lab, opt)
    for name in ("trusted", "played"):
        t = judge(base, go(lab, opt, time=name), known, name)
        fake = [judge(base, go(lab, opt, time=name, shuffle=i), known, name).set_index(["span", "group"]).gain for i in range(1, shuffles + 1)]
        log.append(t)
        for span in SPANS:
            x = t[t.span == span].set_index("group")
            beaten = [f[span, "all regulars"] for f in fake]
            print(f"{name:10s}{span:20s}", " ".join(f"{g} {x.gain[g]:+.3f} ± {x['give or take'][g]:.3f}  " for g in x.index), f"| shuffled, regulars: {np.mean(beaten):+.3f} on average, {max(beaten):+.3f} at best", flush=True)
        print(" " * 10, "parts 1 and 2 of the rule:", "pass" if t.passed.iloc[0] else "fail", flush=True)
        beside_odds(lab, opt, dict(time=name))
    pd.concat(log).to_parquet(OUT / "stage14_three.parquet")


def beside_odds(lab, opt, how):
    """The model with and without one change, as chances to win before each game, scored where we have closing odds."""
    import odds
    G = []
    for now in ({}, how):
        runs = lab.change(**now).backtest(opt, list(range(FIRST, settings.EXAM[-1] + 1)), final=True)
        G.append(odds.pregame(lab, {T: {**r, "options": opt} for T, r in runs.items()}))
    t = G[0][["game", "season", "won", "home", "away", *odds.OURS]].merge(G[1][["game", *odds.OURS]], on="game", suffixes=("", ", changed"), validate="1:1")
    t = t[t.game.isin(pd.read_parquet(OUT / "odds.parquet").game)]
    gains = []
    for name in odds.OURS:
        gain, sure = odds.closer(t, f"{name}, changed", name)
        print(f"next to the odds, {name}: Brier {((t[name] - t.won) ** 2).mean():.4f} now, {((t[name + ', changed'] - t.won) ** 2).mean():.4f} changed, gain {gain:.5f} ± {sure:.5f} over {len(t)} games", flush=True)
        gains.append(gain)
    return gains


def work(names):
    """Some of the ideas, against the model as it is. A number stands for a made-up fact."""
    lab, opt, known, out = Lab(range(settings.TUNE[0], settings.EXAM[-1] + 1)), options(), players(), []
    base = go(lab, opt)
    for name in names:
        how = dict(fake=name) if isinstance(name, int) else IDEAS[name]
        new = go(lab, replace(opt, defense=0.0)) if how == "defense" else without_useless(lab, opt) if how == "chosen" else go(lab, opt, **how)
        out.append(judge(base, new, known, name if not isinstance(name, int) else f"fake {name}"))
        t = out[-1].set_index(["span", "group"])
        if not isinstance(name, int):
            print(f"{name:28s}" + " | ".join(" ".join(f"{g.split()[-1]} {t.gain[s, g]:+.3f} ± {t['give or take'][s, g]:.3f}" for g in MAIN) for s in SPANS) + ("  PASSES" if t.passed.iloc[0] else ""), flush=True)
    return pd.concat(out)


def unsure():
    """The in-season correction with a looser pull on players we have seen less of, against the one we use, judged as in stage 10."""
    from players import run_all
    H, runs = run_all()
    opt = runs[SEASONS[0]]["options"]
    t = update.Test((H, {FIRST: {**H.backtest(opt, [FIRST])[FIRST], "options": opt}, **runs}))
    o, known = pd.read_parquet(OUT / "stage10_options.parquet").set_index("season"), players()
    old = {T: update.How(float(o.pull_off[T]), float(o.pull_def[T])) for T in SEASONS}
    tried = {T: [replace(old[T], unsure=u) for u in settings.UNSURE] for T in SEASONS}
    t.try_out([*old.values(), *itertools.chain(*tried.values())])
    new = {T: min(tried[T], key=lambda h: sum(t.error(h, y) for y in range(FIRST, min(T, NEXT)))) for T in SEASONS}
    tables = [t.compare(old, new, ys, known[known.season.isin(ys)]) for ys in SPANS.values()]
    print("UNSURE:", "passes" if update.passes(*tables) else "fails", "  chosen:", [new[T].unsure for T in SEASONS])
    for span, table in zip(SPANS, tables):
        print(span + "\n" + table.round(3).to_string(index=False), flush=True)
    return pd.concat(x.assign(idea="unsure", span=s, passed=update.passes(*tables)) for s, x in zip(SPANS, tables))


if __name__ == "__main__":
    if sys.argv[1:] == ["unsure"]:
        unsure().to_parquet(OUT / "stage14_unsure.parquet")
        sys.exit()
    if sys.argv[1:] == ["two"]:
        round_two()
        sys.exit()
    if sys.argv[1:] == ["three"]:
        round_three()
        sys.exit()
    clock = time.time()
    print("Gain in game margins, regulars, outliers: 2015-16 to 2022-23 | exam seasons", flush=True)
    t = work([*IDEAS, *range(1, settings.FAKES + 1)])                    # one after the other: copies side by side fight over the same hardware
    t.to_parquet(OUT / "stage14.parquet")
    f = t[t.idea.str.startswith("fake") & (t.group == "all regulars") & (t.span == list(SPANS)[0])]
    print(f"\nmade-up facts that pass: {int(f.passed.sum())} of {len(f)}. Their gains on regulars: {f.gain.mean():+.4f} on average, {f.gain.min():+.3f} to {f.gain.max():+.3f} ({time.time() - clock:.0f}s)")
