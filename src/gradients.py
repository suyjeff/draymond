"""Ideas from how DARKO forgets, tried on our model. Usage:

    python src/gradients.py            the straight-line ideas: speed, acceleration, memory in days, age, stars (about 3 minutes)
    python src/gradients.py trees      boosted trees (about 2 minutes)
    python src/gradients.py stats      does speed help forecast the stats themselves? (under a minute)

The source is https://www.darko.app/research/how-darko-forgets, by Kostya Medvedovsky. What was dropped before testing and the
rule are in settings.py, stage 15. The page names the ideas but gives few numbers, so how each is built here is our own.

"Speed" is how fast a stat is changing, and "acceleration" how fast the speed is changing: the first two derivatives.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import settings
import update
from context import dates
from fetch import RAW
from lessons import MAIN, OUT, SEASONS, SPANS, Lab, beside_odds, go, judge, options, players
from ratings import DEF, OFF, ROOT, STATS, box_lines, lineup_sums
from stage3 import FIRST, NEXT

K = len(STATS)
YEAR = 365 * np.log(.5) / np.log(.2)                                     # the half-life in days of the fade we use now, 0.2 a year
QUICK = {"fg2m", "fg2x", "fg3m", "fg3x", "ftm", "ftx", "ast"}            # 120 days in `days, two rates`, the rest 240


# ---- box scores by the week ----

def weekly(s):
    """Box-score totals and possessions per week, one row per player of the season, and the day each week starts."""
    games = np.unique(s.game)
    week, day = pd.Series(update.weeks(games, s.y), games), dates(games, s.y)
    pos = pd.read_parquet(ROOT / "data" / "built" / str(s.y) / "possessions.parquet", columns=["game", "tech", *OFF, *DEF])
    b = pd.read_csv(RAW / str(s.y) / "box.csv", low_memory=False)
    b = b[(b.season_type_id == 2) & b.game_id.isin(games)]
    box, poss = update.by_week(box_lines(b).assign(game=b.game_id, player=b.person_id), pos[~pos.tech], week, s.players)
    monday = (day.min() - pd.Timedelta(days=day.min().weekday())).to_datetime64().astype("datetime64[D]").astype(int)
    return np.array(box), np.array(poss), monday + 7 * np.arange(len(box))


def by_day(box, poss, start, half):
    """A season's totals with every week counting for less the longer ago it was, against the league weighted the same way.
    `half`: the half-life of each stat in days. An average player's possessions add up to what they were."""
    fade = .5 ** ((start[-1] - start)[:, None] / half)                   # week, stat
    p = np.einsum("wk,wp->pk", fade, poss)
    x = np.einsum("wk,wpk->pk", fade, box)
    scale = poss.sum() / p.sum(0)
    rate = (x - x.sum(0) / p.sum(0) * p) / np.maximum(p, 1e-9)
    same = (p * scale).mean(1)
    return rate * same[:, None], same


def change(now, then, n):
    """How much a rate changed, closer to 0 the fewer possessions `n` it rests on: a change can't hide playing time that way."""
    return (now - then) * (n / (n + settings.BOX_PAD))[:, None] * 100


def even(x, w):
    """Every column against the league's average and with a spread of 1, counting everyone by his possessions."""
    x = x - np.average(x, axis=0, weights=w)
    return x / np.maximum(np.sqrt(np.average(x ** 2, axis=0, weights=w)), 1e-9)


class Daily(Lab):
    """The test bench of stage 14 with box scores by the week."""

    def __init__(self, years):
        super().__init__(years)
        self.week = {y: weekly(self.season[y]) for y in self.years}
        self.memory = {}

    def wide(self, y, x):
        """A table about season y's players as one about everyone."""
        out = np.zeros((self.n, *x.shape[1:]))
        out[self.stat[y]["where"]] = x
        return out

    def rates(self, t, halves=None):
        # _parts asks for the whole season without naming the halves. What stats are worth is still learned from the halves.
        if halves is None and self.now.get("days"):
            half = np.array([120. if k in QUICK else 240. for k in STATS]) if self.now["days"] == "two" else np.full(K, YEAR)
            return by_day(*self.week[t], half)
        return super().rates(t, halves or (0, 1))

    def levels(self, T):
        """Every player's stats as remembered on the last day of season T-1, per possession against the league, for each half-life
        in settings.MEMORY, and the possessions they rest on. His clock runs at most GAP_DAYS between two games."""
        def make():
            n, half = self.n, np.array(settings.MEMORY, float)
            x, p, gap, last = np.zeros((len(half), n, K)), np.zeros((len(half), n)), np.full(n, np.inf), None
            for y in (y for y in self.years if y < T):
                box, poss, start = self.week[y]
                league = box.sum((0, 1)) / poss.sum()
                for w in range(len(box)):
                    step = 0 if last is None else start[w] - last
                    last = start[w]
                    runs = np.where(np.isinf(gap), 0, np.minimum(gap + step, settings.GAP_DAYS) - np.minimum(gap, settings.GAP_DAYS))
                    fade = .5 ** (runs / half[:, None])
                    now = self.wide(y, poss[w])
                    x = x * fade[:, :, None] + self.wide(y, box[w] - league * poss[w][:, None])
                    p = p * fade + now
                    gap = np.where(now > 0, 0, gap + step)
            return x / np.maximum(p, 1e-9)[:, :, None], p
        if ("levels", T) not in self.memory:
            self.memory["levels", T] = make()
        return self.memory["levels", T]

    def seasons(self, T):
        """The last three seasons before T: each one's stats per possession against its league, and possessions."""
        out = []
        for y in (T - 1, T - 2, T - 3):
            if y in self.years:
                tot, poss = Lab.rates(self, y, (0, 1))
                out.append((self.wide(y, tot / np.maximum(poss, 1)[:, None]), self.wide(y, poss)))
            else:
                out.append((np.zeros((self.n, K)), np.zeros(self.n)))
        return out

    def speeds(self, T, by):
        """(speed, acceleration) of all 13 stats for everyone, from what was known before season T."""
        if (by, T) not in self.memory:
            if by == "seasons":
                (a, n1), (b, n2), (c, n3) = self.seasons(T)
                together = lambda *n: np.where(np.min(n, axis=0) > 0, 1 / sum(1 / np.maximum(k, 1e-9) for k in n), 0)
                self.memory[by, T] = change(a, b, together(n1, n2)), change(a - b, b - c, together(n1, n2, n3))
            else:
                x, p = self.levels(T)
                self.memory[by, T] = change(x[1], x[2], p[1]), change(x[0] - x[1], x[1] - x[2], p[0])
        return self.memory[by, T]

    def about(self, T, opt, i=None):
        out = super().about(T, opt, i)
        i = self.stat[T]["where"] if i is None else i
        if self.now.get("speed"):
            by, both = self.now["speed"]
            F = np.c_[self.speeds(T, by)[:1 + both]]
            F = even(F.transpose(1, 0, 2).reshape(self.n, -1) if F.ndim == 3 else F, self.wide(T - 1, self.season[T - 1].poss) + 1e-9)[i]
            if self.now.get("shuffle"):
                F = F[np.random.default_rng([self.now["shuffle"], T]).permutation(len(F))]
            out.append((F, F, self.now["pull"]))
        if self.now.get("young"):
            x = np.where(out[1][0][:, 0] > 0, 0, np.maximum(22 - self.age(T)[i], 0))[:, None]
            if self.now.get("shuffle"):
                x = x[np.random.default_rng([self.now["shuffle"], T]).permutation(len(x))]
            out.append((x, x, 0.0))
        return out

    def features(self, T, opt):
        X, pull = super().features(T, opt)
        if self.now.get("stars"):
            s, (off, dfn, _) = self.season[T], self.about(T, opt)[0]
            a, b = np.sort(off[:, 0][s.o], axis=1), np.sort(dfn[:, 0][s.d], axis=1)
            X, pull = np.c_[X, a[:, [4, 3, 0]], -b[:, [4, 3, 0]]], np.r_[pull, np.zeros(6)]
        return X, pull


# ---- running ----

IDEAS = {"speed, seasons": dict(speed=("seasons", 0)), "both, seasons": dict(speed=("seasons", 1)), "speed, days": dict(speed=("days", 0)), "both, days": dict(speed=("days", 1)),
         "days": dict(days="one"), "days, two rates": dict(days="two"), "young": dict(young=True), "stars": dict(stars=True)}


def best_of(lab, opt, tried):
    """One result with the setting chosen for every season from the seasons before it. `tried`: {setting: (games, players, errors)}."""
    pick = {T: min(tried, key=lambda k: sum(tried[k][2][t] for t in range(FIRST, min(T, NEXT)))) for T in SEASONS}
    G, P = (pd.concat([tried[pick[T]][i][lambda t: t.season == T] for T in SEASONS]) for i in (0, 1))
    return (G, P), pick


def one(lab, opt, how):
    every = range(FIRST, SEASONS[-1] + 1)
    if "speed" not in how:
        return go(lab, opt, every, **how), None
    return best_of(lab, opt, {p: go(lab, opt, every, **how, pull=p) for p in settings.SPEED_PULL})


def tell(name, t, note=""):
    t = t.set_index(["span", "group"])
    print(f"{name:18s}" + " | ".join(" ".join(f"{g.split()[-1]} {t.gain[s, g]:+.3f} ± {t['give or take'][s, g]:.3f}" for g in MAIN) for s in SPANS) + ("  PASSES 1 AND 2" if t.passed.iloc[0] else "") + note, flush=True)


def lines():
    lab, opt, known, out = Daily(range(settings.TUNE[0], settings.EXAM[-1] + 1)), options(), players(), []
    base = go(lab, opt)
    for name, how in IDEAS.items():
        new, pick = one(lab, opt, how)
        out.append(judge(base, new, known, name))
        tell(name, out[-1], f"  pull {sorted(set(pick.values()))}" if pick else "")
        if out[-1].passed.iloc[0]:
            last = {**how, "pull": pick[NEXT]} if pick else how
            if "days" not in how and "stars" not in how:
                fake = [judge(base, go(lab, opt, **last, shuffle=i), known, name).set_index(["span", "group"]).gain[list(SPANS)[0], "all regulars"] for i in range(1, 21)]
                print(f"    with players shuffled: {np.mean(fake):+.3f} on average, {max(fake):+.3f} at best of 20", flush=True)
            else:
                print("    NOT CHECKED: part 4, shuffled players. It isn't a pass yet", flush=True)
            if "stars" not in how:                                       # odds.py forecasts one player at a time
                beside_odds(lab, opt, last)
            else:
                print("    NOT CHECKED: part 3, the closing odds. It isn't a pass yet", flush=True)
    pd.concat(out).to_parquet(OUT / "stage15.parquet")


# ---- boosted trees ----

class Tree:
    """One small tree. Every split asks whether one fact is above a value; every leaf holds a number of points per 100."""

    def __init__(self, B, bins, g, h):
        """B: each fact as a bin number. g: what is still missed, added up over a player's possessions. h: his possessions."""
        n, F = B.shape
        self.split, leaf, at = [], np.zeros(n, int), np.arange(F) * bins
        self.gain = np.zeros(F)
        score = lambda g, h: g ** 2 / (h + settings.TREE_PULL)
        for depth in range(settings.TREE_DEPTH):
            k = 2 ** depth
            code = (leaf[:, None] * F * bins + at + B).ravel()
            G, H = (np.bincount(code, np.repeat(v, F), k * F * bins).reshape(k, F, bins).cumsum(2) for v in (g, h))
            g_all, h_all = G[:, :, -1:], H[:, :, -1:]
            won = np.where((H >= settings.TREE_LEAF) & (h_all - H >= settings.TREE_LEAF), score(G, H) + score(g_all - G, h_all - H) - score(g_all, h_all), 0).reshape(k, -1)
            best = won.argmax(1)
            fact, cut = np.where(won.max(1) > 0, best // bins, 0), np.where(won.max(1) > 0, best % bins, bins)   # a cut nobody is above: no split
            np.add.at(self.gain, fact, won.max(1))
            self.split.append((fact, cut))
            leaf = 2 * leaf + (B[np.arange(n), fact[leaf]] > cut[leaf])
        k = 2 ** settings.TREE_DEPTH
        self.value = np.bincount(leaf, g, k) / (np.bincount(leaf, h, k) + settings.TREE_PULL)

    def __call__(self, B):
        leaf = np.zeros(len(B), int)
        for fact, cut in self.split:
            leaf = 2 * leaf + (B[np.arange(len(B)), fact[leaf]] > cut[leaf])
        return self.value[leaf]


def boost(train, X, rounds, bins=32):
    """Trees learned one after the other, each from what the ones before still miss. train: one (facts, A, c) per season, where
    A and c are the season's lineups and misses as in model._sums. Returns the forecast for the players in X after each number
    of trees in `rounds`, offense then defense, and how much each fact helped."""
    F = np.concatenate([t[0] for t in train])
    cuts = [np.unique(np.quantile(f, np.linspace(0, 1, bins + 1)[1:-1])) for f in F.T]
    binned = lambda X: np.column_stack([np.searchsorted(c, x, side="left") for c, x in zip(cuts, X.T)])
    B, new = binned(F), binned(X)
    ends = np.cumsum([0, *(len(t[0]) for t in train)])
    f, out, here, gain = np.zeros((len(F), 2)), {}, np.zeros((len(X), 2)), np.zeros(F.shape[1])
    h = np.concatenate([np.diag(t[1]).reshape(2, -1).T for t in train])
    for r in range(1, max(rounds) + 1):
        g = np.concatenate([(c - A @ f[a:b].T.ravel()).reshape(2, -1).T for (_, A, c), a, b in zip(train, ends, ends[1:])])
        for side in (0, 1):                                              # offense and defense have trees of their own
            tree = Tree(B, bins, g[:, side], h[:, side])
            f[:, side] += settings.TREE_STEP * tree(B)
            here[:, side] += settings.TREE_STEP * tree(new)
            gain += tree.gain
        if r in rounds:
            out[r] = here.copy()
    return out, gain


def newcomer_to_team(lab, T):
    """1 for everyone whose first team this season isn't one he played for in the last season we have him in."""
    s, floor = lab.season[T], lab.floor[T]
    day = dates(np.unique(s.game), T).reindex(s.game).to_numpy()
    order = np.argsort(day, kind="stable")
    t = pd.concat([pd.DataFrame({"player": x[order].ravel(), "team": np.repeat(floor[k][order], 5), "at": np.repeat(np.arange(len(order)), 5)}) for x, k in ((s.o, "off"), (s.d, "def"))])
    first = t.sort_values("at", kind="stable").drop_duplicates("player").set_index("player").team.reindex(range(len(s.players))).to_numpy()
    was = {}
    for y in lab.years:
        if y < T:
            share = lab.floor[y]["share"]
            was.update({p: set(share.columns[row > 0]) for p, row in zip(share.index, share.to_numpy())})
    return np.array([float(p in was and team not in was[p]) for p, team in zip(s.players, first)])


def facts(lab, T, opt, coef):
    """{group: table} about the players of season T, all known before it. The names of the columns come with it."""
    from players import shares
    i, stats = lab.stat[T]["where"], list(STATS)
    seen = lab.seen_before(T)[i]
    last = lab.wide(T - 1, lab.season[T - 1].poss)[i]
    x, p = lab.levels(T)
    level = lambda k: (x[k] * (p[k] / (p[k] + settings.BOX_PAD))[:, None] * 100)[i]
    out = {"rating": (np.column_stack(shares(lab, T, opt, coef)), ["our offense", "our defense"]),
           "who": (np.c_[lab.age(T)[i], lab._bio(T)[i][:, [0, 2]], np.log1p(seen), last, newcomer_to_team(lab, T)], ["age", "draft slot", "height", "experience", "playing time last season", "new team"]),
           "level": (level(1), stats)}
    for by in ("seasons", "days"):
        for word, v in zip(("speed", "acceleration"), lab.speeds(T, by)):
            out[f"{word}, {by}"] = v[i], [f"{word} of {k} by {by}" for k in stats]
    return out


def ready(lab, opt):
    """For every season: the facts, and its lineups with what our forecast missed, and with the points themselves."""
    runs, out = lab.change().backtest(opt, list(range(FIRST, SEASONS[-1] + 1)), final=True), {}
    for T, r in runs.items():
        s, D = lab.season[T], lab.season[T].design()
        Z = D[:, :2].toarray()
        clear = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]    # without the scoring average and the home edge
        out[T] = {"facts": facts(lab, T, opt, r["coef"]), "A": lab.stat[T][None]["A"], "missed": D[:, 2:].T @ clear(r["miss"]), "points": D[:, 2:].T @ clear(s.pts)}
    return runs, out


TREES = {"trees": ("rating", "who", "level", "speed, seasons", "acceleration, seasons", "speed, days", "acceleration, days"), "trees, levels": ("rating", "who", "level")}
TREES["trees, chosen"], TREES["trees, alone"] = TREES["trees"], TREES["trees"][1:]
DATA = {}


def start(data):
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    DATA.update(data)


def grow(name, T, shuffle=0):
    """One season's forecast from trees grown on the seasons before it."""
    table = lambda t: np.concatenate([DATA[t]["facts"][g][0] for g in TREES[name]], axis=1)
    mixed = lambda t, k: table(t)[np.random.default_rng([k, t]).permutation(len(table(t)))]
    names = [c for g in TREES[name] for c in DATA[T]["facts"][g][1]]
    of, goal = (lambda t: mixed(t, shuffle)) if shuffle else table, "points" if name == "trees, alone" else "missed"
    past = [t for t in sorted(DATA) if t < T]
    train = lambda f: [(f(t), DATA[t]["A"], DATA[t][goal]) for t in past]
    keep = np.arange(len(names))
    if name == "trees, chosen":
        _, gain = boost(train(lambda t: np.c_[of(t), mixed(t, 1000)]), np.zeros((1, 2 * len(names))), [100])
        keep = np.flatnonzero(gain[:len(names)] > gain[len(names):].max())
        if not len(keep):
            return T, {r: np.zeros((len(table(T)), 2)) for r in settings.TREES}, {}
    out, gain = boost(train(lambda t: of(t)[:, keep]), of(T)[:, keep], settings.TREES)
    return T, out, dict(zip(np.array(names)[keep], gain / max(gain.sum(), 1e-9)))


def score(lab, runs, name, grown):
    """The same misses as go(), with the trees' forecast added to ours, or in place of it."""
    tried = {}
    for r in settings.TREES:
        G, P, error = [], [], {}
        for T, out, _ in grown:
            s, f = lab.season[T], out[r]
            a, b = lineup_sums(s, f)
            miss = (runs[T]["miss"] if name != "trees, alone" else s.pts - lab.season[T - 1].pts.mean() - runs[T]["coef"][0] * s.home) - a[:, 0] + b[:, 1]
            g, p = lab.summarize(T, miss)
            G, P, error[T] = [*G, g], [*P, p], float(np.var(miss))
        tried[r] = pd.concat(G), pd.concat(P), error
    # the first season has only one season to learn from before it, and none to choose the number of trees on
    pick = {T: min(tried, key=lambda k: sum(tried[k][2][t] for t in range(FIRST + 1, min(T, NEXT)))) if T > FIRST + 1 else 50 for T in SEASONS}
    return tuple(pd.concat([tried[pick[T]][i][lambda t: t.season == T] for T in SEASONS]) for i in (0, 1)), pick


def trees():
    clock, lab, opt, known, log = time.time(), Daily(range(settings.TUNE[0], settings.EXAM[-1] + 1)), options(), players(), []
    runs, data = ready(lab, opt)
    base = go(lab, opt)
    with ProcessPoolExecutor(4, initializer=start, initargs=(data,)) as ex:
        jobs = {name: [ex.submit(grow, name, T) for T in reversed(SEASONS)] for name in TREES}
        for name in TREES:
            grown = sorted((j.result() for j in jobs[name]), key=lambda x: x[0])
            new, pick = score(lab, runs, name, grown)
            log.append(judge(base, new, known, name))
            tell(name, log[-1], f"  trees {pick[NEXT]}")
            top = sorted(grown[SEASONS.index(NEXT)][2].items(), key=lambda x: -x[1])
            print(f"    facts used for {NEXT}: {len(top)}. Most used: " + ", ".join(f"{k} {v:.0%}" for k, v in top[:8]), flush=True)
            if log[-1].passed.iloc[0]:
                fake = [ex.submit(grow, name, T, i) for i in range(1, 11) for T in SEASONS]
                fake = [score(lab, runs, name, [j.result() for j in fake[k:k + len(SEASONS)]])[0] for k in range(0, len(fake), len(SEASONS))]
                fake = [judge(base, f, known, name).set_index(["span", "group"]).gain[list(SPANS)[0], "all regulars"] for f in fake]
                print(f"    with players shuffled: {np.mean(fake):+.3f} on average, {max(fake):+.3f} at best of {len(fake)}", flush=True)
                print("    NOT CHECKED: part 3, the closing odds. It isn't a pass yet", flush=True)
    pd.concat(log).to_parquet(OUT / "stage15_trees.parquet")
    print(f"({time.time() - clock:.0f}s)")


# ---- the stats themselves ----

def stats():
    """What DARKO uses speed for: forecasting a stat, here for the next week and for the next season. Each stat is fitted on its
    level (120 days), then with its speed (120 minus 480) and acceleration as well, on earlier seasons only. This explains the
    result above and decides nothing. A week needs 80 possessions, a season 1,500, and 1,000 before either."""
    lab, half = Daily(range(settings.TUNE[0], settings.FORECAST[-1] + 1)), np.array(settings.MEMORY, float)
    rows, x, p, last = {"next week": {}, "next season": {}}, np.zeros((3, lab.n, K)), np.zeros((3, lab.n)), None

    def add(where, y, got, n, enough, league):
        now = (n >= enough) & (p[2] >= 1000)
        a, b, c = (x[h][now] / (p[h][now] + settings.BOX_PAD)[:, None] * 100 for h in range(3))
        rows[where].setdefault(y, []).append((np.stack([a * 0 + 1, b, b - c, (a - b) - (b - c)], 2), (got[now] / n[now][:, None] - league) * 100, n[now]))

    for y in lab.years:
        box, poss, start = lab.week[y]
        league = box.sum((0, 1)) / poss.sum()
        if last is not None:
            add("next season", y, lab.wide(y, box.sum(0)), lab.wide(y, poss.sum(0)), 1500, league)
        for w in range(len(box)):
            b, n = lab.wide(y, box[w]), lab.wide(y, poss[w])
            add("next week", y, b, n, 80, league)
            fade = .5 ** ((min(start[w] - last, settings.GAP_DAYS) if last is not None else 0) / half)
            x, p, last = x * fade[:, None, None] + b - league * n[:, None], p * fade[:, None] + n, start[w]
    for where, R in rows.items():
        left, slope = np.zeros((K, 4)), np.zeros(K)
        for T in range(settings.FORECAST[0] + 1, settings.FORECAST[-1] + 1):
            (F, Y, W), (f, y, w) = ([np.concatenate([a[i] for t in ts for a in R[t]]) for i in range(3)] for ts in ([t for t in R if t < T], [T]))
            for k in range(K):
                for j in (2, 3, 4):
                    A = F[:, k, :j]
                    c = np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (Y[:, k] * W))
                    left[k, j - 2] += w @ (y[:, k] - f[:, k, :j] @ c) ** 2
                    slope[k] += c[2] / 7 if j == 3 else 0
                left[k, 3] += w @ (y[:, k] - np.average(y[:, k], weights=w)) ** 2
        t = pd.DataFrame(1 - left[:, :3] / left[:, 3:], index=list(STATS.values()), columns=["level", "and speed", "and acceleration"]).assign(**{"worth of speed": slope})
        print(f"{where}: share of the differences between players explained\n{pd.concat([t, t.mean().to_frame('average').T]).round(4).to_string()}\n", flush=True)


if __name__ == "__main__":
    {"trees": trees, "stats": stats}.get("".join(sys.argv[1:]), lines)()
