"""Correct the forecast during the season with the games played so far. Usage: python src/update.py   (tests it on past seasons)

Every week starts from the forecast made before the season and asks what the games before that week say has changed. The
steps and the rule for keeping them are in settings.py. The idea is the usual one for ratings that learn as they go (DARKO
updates daily, https://www.darko.app/about): an old belief moves toward new evidence, further the more of it there is.
"""
import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

import settings
from context import dates
from fetch import RAW
from forecast import regulars, spread
from model import padded, shooting, shot_table
from players import run_all, shares
from ratings import DEF, OFF, ROOT, STATS, Season, box_lines
from stage3 import FIRST, NEXT, compare

OUT = ROOT / "data" / "forecast"


@dataclass(frozen=True)
class How:
    pull_off: float = 0.0         # 0 leaves the forecast as it was before the season
    pull_def: float = 0.0
    settle: float = 0.0           # possessions after which this season's box scores count for half; 0 leaves them out
    team: float = 0.0             # 0 leaves whole teams out
    luck: bool = False
    recent: float = 1.0
    unsure: float = 0.0           # how much looser the pull is on a player never seen before; 0 pulls everyone alike


def weeks(games, y, folder=None):
    """The week each game was played in, by date, weeks starting on Monday. The first week is 0."""
    day = dates(games, y, folder)
    monday = day - pd.to_timedelta(day.dt.weekday, unit="D")
    return ((monday - monday.min()).dt.days // 7).to_numpy()


def expected(H, T, opt, coef):
    """What the forecast implies about each player's box-score rating, by place in H.players: offense, defense. The rating
    also holds things the thirteen stats don't show. Those are taken out, or every season would seem to disprove them."""
    plain = replace(opt, defense=0.0, matchups=False)
    whole, stats = (H.parts(T - 1, o) for o in (opt, plain))
    hidden = np.where(whole[2][:, None], whole[0] + whole[1] - stats[0], 0)
    return np.column_stack(shares(H, T, opt, coef, np.arange(H.n))) - hidden * coef[1:3], H.weights(T - 1, plain)


def records(y, first=settings.TUNE[0]):
    """Every shooter's threes and free throws before season y, and what a made three was worth the season before."""
    out = {}
    for t in range(first, y):
        shots = shot_table(t)
        now = shooting(shots)
        out = now if not out else {k: out[k].add(now[k], fill_value=0) for k in now}
    return out, 3 - shots.later[(shots.kind == "3") & ~shots.good].mean()


def lucky(lines, tries, before, worth):
    """Points each possession gained from shooting better than the men who shot usually do, times 100. Who took a shot isn't
    in the live feed, so each team's shooters in that game share one usual accuracy, weighted by their tries.
    lines: the box score, one row per player and game. tries: game, off, and makes and tries per possession."""
    out = np.zeros(len(tries))
    for k, made, missed, value in (("3", "fg3m", "fg3x", worth), ("F", "ftm", "ftx", 1.0)):
        record = before[k]
        usual, league = padded(record["sum"], record["count"], settings.SHOT_PAD[k]), record["sum"].sum() / record["count"].sum()
        n = lines[made] + lines[missed]
        by = pd.DataFrame({"game": lines.game, "off": lines.team, "n": n, "hits": n * lines.player.map(usual).fillna(league)}).groupby(["game", "off"])[["n", "hits"]].sum()
        rate = (by.hits / by.n.where(by.n > 0)).reindex(pd.MultiIndex.from_frame(tries[["game", "off"]])).fillna(league).to_numpy()
        out += (tries[f"{k}_made"] - tries[f"{k}_tried"] * rate).to_numpy() * value * 100
    return out


class Run:
    """One season, week by week. Needs, per possession: who was on the floor, both teams, points minus what was forecast,
    and shooting luck. Per player and week: box-score totals and possessions."""

    def __init__(self, s, week, off, dfn, miss, luck, box, poss, ahead, worths, before=None):
        self.s, self.week, self.miss, self.box, self.poss, self.ahead, self.worths = s, week, miss, box, poss, ahead, worths
        self.n, m = len(miss), len(s.players)
        self.before = before                                              # possessions in earlier seasons, for `unsure`
        self.m, self.last = m, int(week.max())
        teams = np.unique(np.r_[off, dfn])
        k, at = len(teams), np.arange(self.n)
        T = sparse.csr_matrix((np.r_[np.ones(self.n), -np.ones(self.n)], (np.r_[at, at], np.r_[np.searchsorted(teams, off), np.searchsorted(teams, dfn) + k])), shape=(self.n, 2 * k))
        self.X = sparse.hstack([Season.design(s)[:, 2:], T], format="csr")      # everyone's offense and minus defense, then the teams'
        self.k, self.teams = k, teams
        targets = np.c_[miss, miss - luck, miss - luck / 2]
        self.rows = [np.flatnonzero(week == w) for w in range(self.last + 1)]
        self.sums = []
        for r in self.rows:
            X, Y = self.X[r], targets[r]
            self.sums.append(((X.T @ X).tocsr(), X.T @ Y, np.asarray(X.sum(0)).ravel(), Y.sum(0), len(r)))

    def news(self, how, tot, poss):
        """How far his box scores so far have moved each player from what was expected: offense, defense."""
        league = tot.sum(0) / max(poss.sum(), 1)
        now = np.c_[tuple((tot - league * poss[:, None]) @ w for w in self.worths)] * 100
        ahead = self.ahead - np.average(self.ahead, axis=0, weights=poss)
        return (now - ahead * poss[:, None]) / (poss + how.settle)[:, None]

    def states(self, how):
        """For every week after the first, what to add to each column given the games before it. Three numbers per column:
        from results, and from box-score news on offense and on defense, before it is known how much of such news lasts."""
        m, k = self.m, self.k
        p = 2 * m + (2 * k if how.team else 0)
        offense = np.r_[np.ones(m), np.zeros(m), np.ones(k), np.zeros(k)][:p] > 0
        pull = np.r_[np.full(m, how.pull_off), np.full(m, how.pull_def), np.full(p - 2 * m, how.team)]
        if how.unsure:
            pull[:2 * m] /= 1 + how.unsure * np.tile(settings.UNSEEN / (settings.UNSEEN + self.before), 2)
        A, C, x, y, n, tot, poss = 0, 0, 0, 0, 0, 0, 0
        for w in range(1, self.last + 2):                                 # the last one is after every game we have
            a, c, sx, sy, sn = self.sums[w - 1]
            A, C, x, y, n = how.recent * A + a.toarray(), how.recent * C + c, how.recent * x + sx, how.recent * y + sy, how.recent * n + sn
            tot, poss = how.recent * tot + self.box[w - 1], how.recent * poss + self.poss[w - 1]
            G = (A - np.outer(x, x) / n)[:p, :p]                          # the season's scoring level is not news about anyone
            c = (C - np.outer(x, y) / n)[:p]
            right, news = c[:, [2, 1] if how.luck else [0, 0]], np.zeros((p, 2))      # offense and defense have their own target
            if how.settle:
                d = self.news(how, tot, poss)
                news[:m, 0], news[m:2 * m, 1] = d[:, 0], d[:, 1]
            L = G.copy()
            L[np.diag_indices(p)] += pull
            u = cho_solve(cho_factor(L, lower=True, overwrite_a=True), np.c_[right, G @ news])
            yield w, np.c_[np.where(offense, u[:, 0], u[:, 1]), news - u[:, 2:]]

    def checks(self):
        """The first week with at least a quarter, half and three quarters of the season's games behind it."""
        done = np.cumsum([len(np.unique(self.s.game[r])) for r in self.rows])
        return [int(np.searchsorted(done, share * done[-1])) + 1 for share in settings.CHECKS]

    def ahead_of(self, how):
        """What the correction says about each possession, made before its week began: three columns, as in states(). And
        for each week in checks(), how the rest of the season went with each player on the floor, frozen that week: against the
        forecast from before the season, then what each of the three columns takes off that."""
        out, rest, stops = np.zeros((self.n, 3)), [], self.checks()
        for w, b in self.states(how):
            if w <= self.last and len(self.rows[w]):
                out[self.rows[w]] = self.X[self.rows[w]][:, :len(b)] @ b
            if w in stops:
                r = np.flatnonzero(self.week >= w)
                rest.append(self.on_court(r, np.c_[self.miss[r], self.X[r][:, :len(b)] @ b]))
        return out, rest

    def on_court(self, r, Y):
        """Averages per 100 possessions with each player on offense minus those with him on defense, over the rows r. The last
        column is his number of possessions."""
        Y, m = Y - Y.mean(0), self.m
        five = [sparse.csr_matrix((np.ones(5 * len(r)), (x[r].ravel(), np.repeat(np.arange(len(r)), 5))), shape=(m, len(r))) for x in (self.s.o, self.s.d)]
        n = [np.asarray(f.sum(1)) for f in five]
        off, dfn = (f @ Y / np.maximum(k, 1) for f, k in zip(five, n))
        return np.c_[off - dfn, n[0] + n[1]]


def past(H, runs, T):
    """A Run for a season we have in full. `runs` is {season: {"miss", "coef", "options"}}."""
    s, r, st = H.season[T], runs[T], H.stat[T]
    folder = ROOT / "data" / "built" / str(T)
    pos = pd.read_parquet(folder / "possessions.parquet", columns=["game", "off", "def", "tech", "garbage", "heave", *OFF, *DEF])
    games = np.unique(s.game)
    week = pd.Series(weeks(games, T), games)
    keep = pos[~pos.tech & ~pos.garbage & ~pos.heave]
    b = pd.read_csv(RAW / str(T) / "box.csv", low_memory=False)
    b = b[(b.season_type_id == 2) & b.game_id.isin(games)]
    lines = box_lines(b).assign(game=b.game_id, team=b.team_id, player=b.person_id)
    shots = pd.read_parquet(folder / "plays.parquet", columns=["possession", "kind", "good"])
    tries = keep[["game", "off"]].copy()
    for k in "3F":
        by = shots[shots.kind == k].groupby("possession").good.agg(["sum", "size"]).reindex(keep.index, fill_value=0)
        tries[f"{k}_made"], tries[f"{k}_tried"] = by["sum"], by["size"]
    full = pos[~pos.tech]
    box, poss = by_week(lines, full, week, s.players)
    ahead, worths = expected(H, T, r["options"], r["coef"])
    return Run(s, week.reindex(s.game).to_numpy(), keep.off.to_numpy(), keep["def"].to_numpy(), r["miss"] - r["miss"].mean(),
               lucky(lines, tries, *records(T)), box, poss, ahead[st["where"]], worths, H.seen_before(T)[st["where"]])


def by_week(lines, full, week, players):
    """Box-score totals and possessions, garbage time included, one table per week."""
    w, last = lines.game.map(week).to_numpy(), int(week.max())
    long = pd.DataFrame({"player": full[OFF + DEF].to_numpy().ravel(), "week": np.repeat(full.game.map(week).to_numpy(), 10)})
    box = [lines[w == i].groupby("player")[list(STATS)].sum().reindex(players, fill_value=0).to_numpy(float) for i in range(last + 1)]
    return box, [long.player[long.week == i].value_counts().reindex(players, fill_value=0).to_numpy(float) / 2 for i in range(last + 1)]


class Test:
    """Tries steps on past seasons, in the order of settings.UPDATE."""

    def __init__(self, seasons):
        self.H, self.runs = seasons
        with ThreadPoolExecutor(4) as ex:
            self.season = dict(zip(self.runs, ex.map(lambda T: past(self.H, self.runs, T), self.runs)))
        self.made, self.lasts, self.rest = {}, {}, {}

    def try_out(self, hows):
        """Correct every season under each setting, and learn from earlier seasons how much box-score news lasts."""
        todo = [h for h in dict.fromkeys(hows) if h not in self.made]
        with ThreadPoolExecutor(4) as ex:
            jobs = {(h, T): ex.submit(self.season[T].ahead_of, h) for h in todo for T in self.season}
        for h in todo:
            A, c, self.made[h], self.lasts[h], self.rest[h] = 0, 0, {}, {}, {}
            for T in sorted(self.season):
                (f, rest), miss = jobs[h, T].result(), self.season[T].miss
                last = np.zeros(2) if not h.settle else np.ones(2) if T == FIRST else np.linalg.solve(A, c)
                left = miss - f[:, 0]
                self.made[h][T], self.lasts[h][T] = left - f[:, 1:] @ last, last
                self.rest[h][T] = pd.concat([pd.DataFrame({"season": T, "player": self.season[T].s.players, "check": i, "miss": r[:, 0] - r[:, 1] - r[:, 2:4] @ last, "left": r[:, 4]})
                                             for i, r in enumerate(rest)])
                A, c = A + f[:, 1:].T @ f[:, 1:], c + f[:, 1:].T @ left
            self.lasts[h]["next"] = np.linalg.solve(A, c) if h.settle else np.zeros(2)

    def error(self, h, T):
        return float((self.made[h][T] ** 2).mean())

    def compare(self, old, new, seasons, known):
        """How much closer `new` gets than `old`: on every game, and on the rest of the season for each kind of player."""
        of = lambda pick: tuple(map(pd.concat, zip(*[self.H.summarize(T, self.made[pick[T]][T]) for T in seasons])))
        out = [compare(of(old), of(new), known)[:1]]                     # only its line for games: see settings.py
        P = [pd.concat([self.rest[pick[T]][T] for T in seasons]) for pick in (old, new)]
        P, groups = regulars(known.merge(P[0], on=["season", "player"]).merge(P[1].drop(columns="left"), on=["season", "player", "check"], suffixes=("_old", "_new")))
        groups["outliers"] = groups["beat box score"] | groups["trailed box score"]
        for name, g in {**groups, **{f"after {share:.0%}": P.check == i for i, share in enumerate(settings.CHECKS)}}.items():
            t = P[g & (P.left > 0)]
            rms = [np.sqrt(np.average(t[c] ** 2, weights=t.left)) for c in ("miss_old", "miss_new")]
            gain, sure = spread(t, "miss_new", "miss_old", ["team"], t.left, reps=1000)
            out.append(pd.DataFrame([{"group": name, "n": len(t), "before": rms[0], "after": rms[1], "gain": gain, "give or take": sure}]))
        return pd.concat(out, ignore_index=True)


def passes(early, exam):
    early, exam, main = early.set_index("group"), exam.set_index("group"), ["game margin", "all regulars", "outliers"]
    return bool(early.gain["all regulars"] > settings.BAR * early["give or take"]["all regulars"] and (early.gain[main] >= 0).all() and (exam.gain[main] >= 0).all())


def climb(t, steps=settings.UPDATE):
    clock, plain = time.time(), How(1e12, 1e12)
    known = pd.concat([pd.read_parquet(OUT / f"{f}.parquet")[["season", "player", "poss", "gap", "prev_poss", "stayed", "moved", "team"]] for f in ("players", "exam_players")])
    pick, log = dict.fromkeys([*settings.FORECAST, *settings.EXAM], plain), []
    t.try_out([plain])
    for name, grid in steps.items():
        tried = {T: [replace(h, **dict(zip(grid, v))) for v in itertools.product(*grid.values())] for T, h in pick.items()}
        t.try_out(h for v in tried.values() for h in v)
        new = {T: min(tried[T], key=lambda h: sum(t.error(h, y) for y in range(FIRST, min(T, NEXT)))) for T in pick}
        tables = [t.compare(pick, new, y, known[known.season.isin(y)]) for y in (settings.FORECAST, settings.EXAM)]
        keep = passes(*tables)
        print(f"\n{name.upper()}: {'keep' if keep else 'drop'}   ({time.time() - clock:.0f}s)   chosen: {[tuple(getattr(h, k) for k in grid) for h in new.values()]}")
        for span, table in zip(("2015-16 to 2022-23", "exam seasons"), tables):
            print(span + "\n" + table.round(3).to_string(index=False), flush=True)
            log.append(table.assign(step=name, span=span, keep=keep))
        if grid.keys() & {"settle"}:
            print("how much of the box-score news lasts:", {T: t.lasts[h][T].round(2).tolist() for T, h in new.items()})
        if keep:
            pick = new
    return pick, pd.concat(log)


if __name__ == "__main__":
    H, runs = run_all()
    opt = runs[settings.FORECAST[0]]["options"]                          # FIRST is only used for choosing, never scored
    runs = {FIRST: {**H.backtest(opt, [FIRST])[FIRST], "options": opt}, **runs}
    test = Test((H, runs))
    pick, log = climb(test)
    log.to_parquet(OUT / "stage10.parquet")
    pd.DataFrame([{"season": T, **asdict(h), "last_off": test.lasts[h][T][0], "last_def": test.lasts[h][T][1]} for T, h in pick.items()]).to_parquet(OUT / "stage10_options.parquet")
