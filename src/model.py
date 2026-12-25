"""The forecasting model: the stage 2 blend, plus improvements that can each be switched on or off.

A player's rating is his box-score rating plus how much his team's results beat it. Then:

fading   Older seasons count, but less each year. `box_fade` is for box-score stats, `edge_fade` for the part the box
         score misses. 0 means last season only, which is exactly the stage 2 blend. 1 means every season counts fully.
age      How much players improve or decline from one season to the next, learned from earlier seasons.
luck     Threes and free throws move from what happened toward what those shooters usually make. `luck_def` is used when
         rating defenses, `luck_off` when rating offenses. 0 keeps the real result, 1 uses only the expectation.
defense  Adds what opponents do when a player is on the floor (shots at the rim, threes, free throws, turnovers,
         offensive rebounds) to the evidence behind his box-score rating.
matchups Adds who he guards: how much those men usually score, and how many points he saves against that. The league
         has published matchups since 2017-18, so earlier seasons count as average.
split    Lets the part the box score misses carry over to next season at its own rate.
shape    Lets each box-score stat be worth more or less by position and role. See positions.py.
tracking Corrects the forecast with last season's player tracking and hustle stats. See tracking.py.
fades    Gives the seven stats that aren't shooting their own fades, from settings.py. DARKO (https://www.darko.app/about)
         also gives each stat its own. Shooting still fades at `box_fade`.
start    Gives a player we've never seen a starting point from his draft slot, age and height. `unsure` lets it fade as
         he plays instead of vanishing after his first possession. See newcomers.py.

Where the ideas come from. The details and settings here are our own, chosen by backtest.
  fading, age  Neil Paine's projections weight the last three seasons, newest most, and adjust each for age:
               https://neilpaine.substack.com/p/simple-estimated-raptor-projections
  luck         Kevin Dewandeler moves threes and free throws halfway to the shooter's career average before RAPM:
               https://kevindewandeler.substack.com/p/introducing-rapm-eu
"""
from dataclasses import dataclass, replace
from threading import Lock
import numpy as np
import pandas as pd
from scipy.linalg import solve

import newcomers
import positions
import context
import settings
import tracking
from fetch import RAW
from ratings import BUILT, STATS, Season, lineup_sums

ALLOWED = ["R", "3", "F", "T", "O"]       # what opponents did: rim shots, threes, free throws, turnovers, offensive rebounds


@dataclass(frozen=True)
class Options:
    box_fade: float = 0.0
    edge_fade: float = 0.0
    age: bool = False
    luck_def: float = 0.0
    luck_off: float = 0.0
    defense: float = 0.0                  # penalty for the on-court defensive evidence; 0 leaves it out
    matchups: bool = False
    split: bool = False
    shape: float = 0.0                    # penalty on what position and role change; 0 leaves them out
    start: float = 0.0                    # penalty on what a newcomer's draft slot, age and height are worth; 0 leaves them out
    unsure: float = 0.0                   # possessions after which half of a starting point is left; 0 drops it at once
    fades: str = ""                       # "other": the seven stats that aren't shooting fade at their own rate
    tracking: float = 0.0                 # penalty on what tracking changes; 0 leaves it out
    pull_off: float = settings.BLEND[0]   # how hard ratings are pulled toward the stats rating, on offense and on defense
    pull_def: float = settings.BLEND[1]
    pad: float = settings.BOX_PAD         # possessions of average play added to every box-score line


def shot_table(y):
    """One row per shot or free throw, with the points that followed it in the same possession."""
    p = pd.read_parquet(BUILT / str(y) / "plays.parquet")
    p["worth"] = p.kind.map({"3": 3, "R": 2, "M": 2, "F": 1}).fillna(0) * p.good
    p["later"] = p.worth[::-1].groupby(p.possession[::-1]).cumsum()[::-1] - p.worth
    return p


def matchup_table(y, order):
    """Who guarded whom, split into the same two halves of the season as the box scores."""
    path = RAW / str(y) / "matchups" / "matchups.parquet"
    if not path.exists():
        if y >= 2017:
            raise FileNotFoundError(f"{path}: run src/fetch.py {y}")
        return None
    t = pd.read_parquet(path, columns=["game_id", "person_id", "matchups_person_id", "partial_possessions", "player_points"])
    t.columns = ["game", "scorer", "defender", "poss", "points"]
    t = t[t.game.isin(order)]
    return t.assign(half=t.game.map(order) % 2)


def guarding(t, players):
    """Two facts per defender, per 100 possessions against the league: how much his men usually score, and points saved."""
    by = t.groupby("scorer")[["points", "poss"]].sum()
    usual = padded(by.points, by.poss, settings.BOX_PAD) * 100
    t = t.assign(expect=t.scorer.map(usual) * t.poss / 100)
    d = t.groupby("defender")[["expect", "points", "poss"]].sum()
    level = d.expect.sum() / d.poss.sum()
    tough = (d.expect - level * d.poss) / (d.poss + settings.BOX_PAD) * 100
    saved = (d.expect - d.points) / (d.poss + settings.BOX_PAD) * 100
    return pd.DataFrame({"tough": tough, "saved": saved}).reindex(players, fill_value=0).to_numpy()


def padded(made, tried, pad):
    """A shooter's usual accuracy: his record plus `pad` attempts at the league's rate."""
    return (made + pad * made.sum() / tried.sum()) / (tried + pad)


def shooting(shots):
    """Makes and attempts for every shooter, for threes and free throws."""
    return {k: shots[shots.kind == k].groupby("player").good.agg(["sum", "count"]) for k in "3F"}


def summarize(s, T, miss):
    """Two misses: each game's margin, and the margin with each player on the floor."""
    games, g = np.unique(s.game, return_inverse=True)
    level = miss - miss.mean()                                           # how much the whole league scored isn't about any player
    m = len(s.players)
    on = [np.bincount(x.ravel(), np.repeat(level, 5), minlength=m) / np.maximum(np.bincount(x.ravel(), minlength=m), 1) for x in (s.o, s.d)]
    return (pd.DataFrame({"season": T, "game": games, "miss": np.bincount(g, miss * s.home) / 100}),
            pd.DataFrame({"season": T, "player": s.players, "miss": on[0] - on[1]}))


class History:
    """Everything the model needs from each season, prepared once. Nothing here mixes seasons except shooting records,
    which only ever look back. `apart` names what a season's results are cleared of besides the home edge: "lead"."""

    def __init__(self, years, apart=()):
        self.years, self.apart = list(years), list(apart)
        self.season = {y: Season(y) for y in self.years}
        self.players = np.unique(np.concatenate([s.players for s in self.season.values()]))
        self.n = len(self.players)
        self.born = self._births()
        self.floor = {y: self._teams(y) for y in self.years}
        self.listed = positions.listed(self.years)
        self.stat, self.kept, self.locks, self.gate, before = {}, {}, {}, Lock(), None
        for y in self.years:
            shots = shot_table(y)
            self.stat[y] = self._season(self.season[y], shots, before)
            now = shooting(shots)
            before = now if before is None else {k: before[k].add(now[k], fill_value=0) for k in now}

    def _keep(self, key, make):
        """Reuse a result that many options share. If two threads want the same one, the second waits for the first."""
        with self.gate:
            lock = self.locks.setdefault(key, Lock())
        with lock:
            if key not in self.kept:
                self.kept[key] = make()
        return self.kept[key]

    def around(self, y):
        """The lead before every usable possession of season y. Only read when something asks for it."""
        return self._keep(("around", y), lambda: context.by_possession(y))

    def _births(self):
        t = pd.concat([pd.read_csv(RAW / str(y) / "roster.csv", usecols=["player_id", "birth_date"]) for y in self.years])
        t = t.drop_duplicates("player_id").set_index("player_id").birth_date
        return pd.to_datetime(t, format="%b %d, %Y").reindex(self.players).to_numpy()

    def _teams(self, y):
        """The two teams in each usable possession, and the share of the season each player spent with each team."""
        folder = BUILT / str(y)
        pos = pd.read_parquet(folder / "possessions.parquet", columns=["off", "def", "tech", "garbage", "heave"])
        pos = pos[~pos.tech & ~pos.garbage & ~pos.heave]
        t = pd.read_parquet(folder / "players.parquet").query("seconds > 0 and player in @self.players")
        t = t.pivot_table(index="player", columns="team", values="seconds", aggfunc="sum", fill_value=0)
        share = t.div(t.sum(1), axis=0)
        return {"off": pos.off.to_numpy(), "def": pos["def"].to_numpy(), "share": share}

    def age(self, y):
        """Age on February 1, the middle of the season. Unknown birthdates count as 27."""
        days = (np.datetime64(f"{y + 1}-02-01") - self.born) / np.timedelta64(1, "D")
        return np.where(np.isnan(days), 27, days / 365.25)

    def _luck(self, shots, before, rows):
        """How far shooting luck moved each possession's points. `shots` must be the only shots of this season used:
        when half a season is being explained by the other half, the two may not share any."""
        luck = np.zeros(len(rows))
        for k, now in shooting(shots).items():
            record = now if before is None else before[k].add(now, fill_value=0)
            usual = padded(record["sum"], record["count"], settings.SHOT_PAD[k])
            t = shots[shots.kind == k]
            # a made three is worth 3, a missed one is still worth its rebounds
            value = 3 - t.later[~t.good].mean() if k == "3" else 1
            shift = (t.player.map(usual).astype(float) - t.good) * value
            luck += shift.groupby(t.possession).sum().reindex(rows, fill_value=0).to_numpy() * 100
        return luck

    def _sums(self, s, h, Y, beside):
        """What the ratings need from the season's possessions (or half h of them): who was on the floor together, and what came of it."""
        X = s.design(slice(None) if h is None else s.half == h)
        Z, L = np.c_[X[:, :2].toarray(), beside], X[:, 2:]
        inv = np.linalg.inv(Z.T @ Z)
        LZ = L.T @ Z                                                     # take out the season's scoring average, home edge and `apart`
        return {"A": (L.T @ L).toarray() - LZ @ inv @ LZ.T, "c": L.T @ Y - LZ @ inv @ (Z.T @ Y)}

    def _season(self, s, shots, before):
        where = np.searchsorted(self.players, s.players)
        pos = pd.read_parquet(BUILT / str(s.y) / "possessions.parquet", columns=["game", "tech", "garbage", "heave"])
        order = {g: i for i, g in enumerate(np.unique(s.game))}
        shot_half = shots.possession.map(pos.game).map(order) % 2
        rows = pos.index[~pos.tech & ~pos.garbage & ~pos.heave]
        what = shots[shots.kind.isin(ALLOWED)]
        allowed = what.groupby(["possession", "kind"]).size().unstack(fill_value=0).reindex(rows, fill_value=0)[ALLOWED].to_numpy(float) * 100

        out, beside = {"where": where}, self.around(s.y)[self.apart].clip(-settings.MOST, settings.MOST).to_numpy() if self.apart else np.empty((len(s.pts), 0))
        for h in (0, 1, None):
            r = slice(None) if h is None else s.half == h
            mine = shots if h is None else shots[shot_half == h]
            luck = self._luck(mine, before, rows)
            out[h] = self._sums(s, h, np.c_[s.pts, luck, allowed][r], beside[r])
        table = matchup_table(s.y, order)
        for h, part in ((0, [0]), (1, [1]), (None, [0, 1])):
            out[h]["guarding"] = np.zeros((len(where), 2)) if table is None else guarding(table[table.half.isin(part)], s.players)
        out["box"] = [s.box[h] for h in (0, 1)]
        out["poss"] = [s.box_poss[h] for h in (0, 1)]
        return out

    # ---- pieces of the rating ----

    def rates(self, t, halves=(0, 1)):
        """Per-100 box-score stats against that season's league, before padding: totals and possessions."""
        st = self.stat[t]
        tot, poss = sum(st["box"][h] for h in halves), sum(st["poss"][h] for h in halves)
        return tot - tot.sum(0) / poss.sum() * poss[:, None], poss

    def on_court(self, t, half, penalty):
        """What opponents did with each player on the floor, adjusted for the other nine: one column per kind of play."""
        def make():
            p = self.stat[t][half]
            A = p["A"].copy()
            A[np.diag_indices_from(A)] += penalty if half is None else penalty / 2   # half the games, half the pull
            return solve(A, p["c"][:, 2:], assume_a="pos")[len(self.stat[t]["where"]):]
        return self._keep(("on court", t, half, penalty), make)

    def evidence(self, t, half, opt):
        """The table of facts about each player that the box-score rating is built from."""
        halves = (0, 1) if half is None else (half,)
        tot, poss = self.rates(t, halves)
        F = tot / (poss + opt.pad)[:, None] * 100
        if opt.defense:
            F = np.c_[F, self.on_court(t, half, opt.defense)]
        if opt.matchups:
            F = np.c_[F, self.stat[t][half]["guarding"]]
        if opt.shape:
            F = np.c_[F, positions.shape(F, self.listed[t].reindex(self.season[t].players).fillna(0).to_numpy())]
        return F

    def weights(self, asof, opt):
        """What each fact is worth, learned from every season up to `asof`: half the games explain the other half."""
        return self._keep(("weights", asof, opt.luck_off, opt.luck_def, opt.defense, opt.matchups, opt.shape, opt.pad), lambda: self._weights(asof, opt))

    def _weights(self, asof, opt):
        A, c = 0, 0
        for t in self.years:
            if t > asof:
                break
            for h in (0, 1):
                F = self.evidence(t, 1 - h, opt)
                p, m, k = self.stat[t][h], len(F), F.shape[1]
                B = np.zeros((2 * m, 2 * k))
                B[:m, :k], B[m:, k:] = F, F
                A = A + B.T @ p["A"] @ B
                c = c + B.T @ p["c"][:, :2]
        pull = np.ones(k)
        if opt.shape:
            pull[-2 * (len(STATS) + 1):] = opt.shape
        A[np.diag_indices_from(A)] += np.r_[pull, pull]
        w = np.linalg.solve(A, c @ np.array([[1, 1], [opt.luck_off, opt.luck_def]]))
        k = len(w) // 2
        return w[:k, 0], w[k:, 1]                                        # offense from one target, defense from the other

    def rate(self, asof, opt):
        """Ratings at the end of season `asof`: offense, defense, and which players we know anything about."""
        box, edge, known = self.parts(asof, opt)
        return box[:, 0] + edge[:, 0], box[:, 1] + edge[:, 1], known

    def parts(self, asof, opt):
        """The same ratings in two parts: what the box score and other evidence say, and what they miss."""
        return self._keep(("parts", asof, replace(opt, age=False, split=False, tracking=0.0, start=0.0, unsure=0.0)), lambda: self._parts(asof, opt))

    def _parts(self, asof, opt):
        n, W = self.n, self.weights(asof, opt)
        A, c = np.zeros((2 * n, 2 * n)), np.zeros((2 * n, 2))
        tot, poss, extra, seen = 0, np.zeros(n), 0, np.zeros(n)
        k = len(STATS)
        for t in self.years:
            back = asof - t
            if back < 0:
                break
            st, w = self.stat[t], np.r_[self.stat[t]["where"], self.stat[t]["where"] + n]
            edge, fade = opt.edge_fade ** back, opt.box_fade ** back
            E = self.evidence(t, None, opt)
            if edge:
                prior = np.r_[E @ W[0], E @ W[1]]
                y = st[None]["c"][:, :2] @ np.array([[1, 1], [opt.luck_off, opt.luck_def]])
                A[np.ix_(w, w)] += edge * st[None]["A"]
                c[w] += edge * (y - (st[None]["A"] @ prior)[:, None])
            if fade:
                a, b = self.rates(t)
                T, C = np.zeros((n, k)), np.zeros((n, E.shape[1] - k))
                T[st["where"]], poss[st["where"]] = a, poss[st["where"]] + fade * b
                tot = tot + fade * T
                C[st["where"]] = E[:, k:] * b[:, None]
                extra = extra + fade * C
            seen[st["where"]] += max(edge, fade)
        pull = np.r_[np.full(n, opt.pull_off), np.full(n, opt.pull_def)].astype(float)
        i = np.flatnonzero(np.r_[seen, seen] > 0)                               # anyone unseen has no evidence and stays at 0
        A, c, pull, u = A[np.ix_(i, i)], c[i], pull[i], np.zeros((2 * n, 2))
        u[i] = solve(A + np.diag(pull), c, assume_a="pos")
        box = tot / (poss + opt.pad)[:, None] * 100
        if opt.fades:
            box = np.where([k in settings.FADES for k in STATS], self._keep(("faded", asof), lambda: self.faded(asof)), box)
        now = np.c_[box, extra / np.maximum(poss, 1)[:, None]]
        return np.c_[now @ W[0], now @ W[1]], np.c_[u[:n, 0], u[n:, 1]], seen > 0

    def faded(self, asof):
        """The box score as it stands after season `asof`, per 100 possessions against that season's league, with a fade for
        each stat in settings.FADES. The others are left at 0."""
        fade, tot, poss = np.array([settings.FADES.get(k, 0) for k in STATS]), np.zeros((self.n, len(STATS))), np.zeros((self.n, len(STATS)))
        for t in (t for t in self.years if t <= asof):
            (x, n), at = self.rates(t), self.stat[t]["where"]
            tot[at] += fade ** (asof - t) * x
            poss[at] += fade ** (asof - t) * n[:, None]
        return np.where(fade > 0, tot / (poss + settings.BOX_PAD), 0) * 100

    # ---- forecasting the next season ----

    def about(self, T, opt, i=None):
        """What we know about each player before season T, as blocks of columns: (offense, defense, pull toward 0). A
        possession's forecast adds up five players' offense and subtracts five players' defense, each column with a worth of
        its own. `i` is whom to describe, by place in self.players. Without it, everyone who played in season T."""
        i = self.stat[T]["where"] if i is None else i
        box, edge, known = self.parts(T - 1, opt)
        rating, edge, new = np.where(known[:, None], box + edge, 0)[i], np.where(known[:, None], edge, 0)[i], ~known[i]
        cols = [new.astype(float)]
        if opt.age:
            a = self.age(T)[i]
            cols += [np.where(new, 0, np.maximum(27 - a, 0)), np.where(new, 0, np.maximum(a - 27, 0))]
        out = [(rating[:, :1], rating[:, 1:], 0.0), (np.c_[tuple(cols)], np.c_[tuple(cols)], 0.0)]
        if opt.split:
            out.append((edge[:, :1], edge[:, 1:], 0.0))
        if opt.start:
            out.append((*self._starts(T, opt, i, new), opt.start))
        if opt.tracking:
            off, dfn = self._keep(("tracked", T - 1), lambda: self._tracked(T - 1))
            out.append((off[i], dfn[i], opt.tracking))
        return out

    def seen_before(self, T):
        """Possessions each player has played before season T, in the seasons we have."""
        n = np.zeros(self.n)
        for t in self.years:
            if t < T:
                n[self.stat[t]["where"]] += self.season[t].poss
        return n

    def _starts(self, T, opt, i, new):
        F = self._keep(("bio", T), lambda: self._bio(T))[i]
        left = new.astype(float)                                         # how much of the starting point is left
        if opt.unsure:
            left = opt.unsure / (opt.unsure + self.seen_before(T)[i])
            F = np.c_[F, ~new]                                           # newcomers have a column like this already
        return F * left[:, None], F * left[:, None]

    def _bio(self, T):
        """The three facts about everyone, as known in season T."""
        t = newcomers.first_listed({y: newcomers.table(y) for y in self.years if y <= T}, T).reindex(self.players)
        exact = (np.datetime64(f"{T + 1}-02-01") - self.born) / np.timedelta64(1, "D") / 365.25
        return newcomers.facts(t, exact)

    def features(self, T, opt):
        """(one row per possession of season T, using only what was known before it; the pull on each column)"""
        s, blocks = self.season[T], self.about(T, opt)
        a, b = lineup_sums(s, np.c_[tuple(x for block in blocks for x in block[:2])])
        X, pull, at = [s.home], [0.0], 0
        for off, dfn, hold in blocks:
            mid, end = at + off.shape[1], at + off.shape[1] + dfn.shape[1]
            X += [a[:, at:mid], -b[:, mid:end]]
            pull += [hold] * (end - at)
            at = end
        return np.c_[tuple(X)], np.array(pull)

    def _tracked(self, t):
        """Season t's tracking measures for everyone we know, 0 for players who weren't in it."""
        s, out = self.season[t], []
        for F in tracking.facts(t, s.players, sum(s.box_poss)):
            full = np.zeros((self.n, F.shape[1]))
            full[self.stat[t]["where"]] = F
            out.append(full)
        return out

    def backtest(self, opt, targets, final=False, close=False):
        """Forecast each target season. What carries over is learned from the seasons before it. `final` unlocks the
        exam seasons, for exam.py and for what came after the exam. For the season after the last one we have, there is
        nothing to miss yet, so only what carries over comes back. `close` learns from and scores close-score possessions
        only; their places in the season come back as "rows"."""
        if set(targets) & set(settings.EXAM) and not final:
            raise SystemExit("That season is for the final exam.")
        first = self.years[0] + 1
        parts, out, pull = {}, {}, 0.0
        for T in range(first, max(targets) + 1):
            if T in targets and T > first:
                A, c = sum(p[0] for p in parts.values()), sum(p[1] for p in parts.values())
                coef = np.linalg.lstsq(A + np.diag(pull), c, rcond=None)[0]
            if T not in self.season:
                out[T] = {"coef": coef}
                break
            (X, pull), y = self.features(T, opt), self.season[T].pts
            rows = {t: np.flatnonzero(self.around(t).lead.abs() <= settings.CLOSE) if close else slice(None) for t in (T - 1, T)}
            X, y = X[rows[T]], y[rows[T]]
            if T in targets and T > first:
                miss = y - self.season[T - 1].pts[rows[T - 1]].mean() - X @ coef
                out[T] = {"miss": miss, "error": float(np.var(miss)), "coef": coef}
                if close:
                    out[T]["rows"] = rows[T]
            Z, z = X - X.mean(0), y - y.mean()
            parts[T] = (Z.T @ Z, Z.T @ z)
        return out

    def summarize(self, T, miss):
        return summarize(self.season[T], T, miss)
