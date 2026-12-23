"""How wide a player's 80% range should be. Usage: python src/ranges.py   (after src/newcomers.py; tests three steps and saves
each season's sizes, about half a minute)

A range covers how far his team lands from the forecast with him on the floor. A miss has two parts: luck from game to
game, which shrinks the more he plays, and a season-long surprise, which doesn't. Both are sized on earlier seasons only.
The rule for each step is in settings.py. The exam's own ranges stay as they were in exam.py.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import settings
from ratings import ROOT

OUT = ROOT / "data" / "forecast"
SAVED = ROOT / "reference" / "levers" / f"{settings.TRACKED}_ranges.csv"    # the season being played: saved once, in git
WIDE = norm.ppf((1 + settings.RANGE) / 2)                        # how many standard deviations an 80% range reaches each way
START = settings.FORECAST[0] + 2                                 # the first season with two before it to learn from


@dataclass(frozen=True)
class How:
    luck: bool = False              # measure luck from game to game
    recent: float = 0.0             # how much less a season counts for each season older
    unknown: bool = False           # a wider range for players we have seen little of


@dataclass(frozen=True)
class Size:
    """The parts of a miss, as variances per 100 possessions."""
    season: float                   # what stays however much he plays
    luck: float                     # luck, for a player with one possession
    unknown: float = 0.0            # added to the season-long part for someone never seen before


def jumps(s, miss):
    """The luck in each player's miss, as a variance: how much his result jumps around from game to game."""
    games, g = np.unique(s.game, return_inverse=True)
    m, k, level = len(s.players), len(games), miss - miss.mean()
    push = np.zeros((m, k))
    played = np.zeros((m, k), bool)
    for x, sign in ((s.o, 1), (s.d, -1)):
        at = (x * k + g[:, None]).ravel()
        total = np.bincount(at, np.repeat(level, 5), minlength=m * k).reshape(m, k)
        count = np.bincount(at, minlength=m * k).reshape(m, k)
        n = np.maximum(count.sum(1, keepdims=True), 1)
        push += sign * (total - count * (total.sum(1, keepdims=True) / n)) / n
        played |= count > 0
    n = played.sum(1)
    return (push ** 2).sum(1) * n / np.maximum(n - 1, 1)


def left(seen, unsure):
    """How much of not knowing a player is left after the possessions we have seen: 1 for a newcomer, falling to 0."""
    return unsure / (unsure + np.asarray(seen, float))


def half(poss, size, seen=np.inf, unsure=1.0):
    """Half the width of an 80% range, in points per 100. The last two only matter if `size.unknown` isn't 0."""
    return WIDE * np.sqrt(size.season + size.unknown * left(seen, unsure) + size.luck / np.asarray(poss, float))


def fit(P, T, how, unsure):
    """Sizes for season T from the misses of the seasons before it."""
    P = P[P.season < T]
    P = P[P.poss >= settings.NEWCOMER] if how.unknown else P[P.regular]
    x, w = P.miss.to_numpy() ** 2, (1 - how.recent) ** (T - 1 - P.season.to_numpy(float))
    n, u = P.poss.to_numpy(float), left(P.seen, unsure)
    if how.luck:
        known = P.season.map({y: luck_of(t) for y, t in P.groupby("season")}).to_numpy()
        last = P[P.season == P.season.max()]
    parts = lambda v: (np.exp(v[0]), known if how.luck else np.exp(v[-1]) * 1e4, np.exp(v[1]) if how.unknown else 0.0)

    def loss(v):
        a, c, b = parts(v)
        size = a + b * u + c / n
        return (w * (np.log(size) + x / size)).sum()

    start = np.log(np.average(x, weights=w) / 2)
    best = minimize(loss, np.full(1 + how.unknown + (not how.luck), start), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-7))
    if not best.success:
        raise RuntimeError(f"ranges for {T}: {best.message}")
    a, c, b = parts(best.x)
    return Size(float(a), float(luck_of(last) if how.luck else c), float(b))


def luck_of(P):
    """The league's luck for one possession: every player's own measurement, counted by how much he played."""
    return np.average(P.luck * P.poss, weights=P.poss)


def points(miss, half):
    """The range score of Gneiting and Raftery (credited at https://en.wikipedia.org/wiki/Scoring_rule): the width, plus a
    fine for landing outside."""
    return 2 * half + 2 / (1 - settings.RANGE) * np.maximum(np.abs(miss) - half, 0)


def gain(P, a, b, reps=1000):
    """How much lower is a's score than b's? Returns (gain, margin of error), drawing whole team-seasons again."""
    r = np.random.default_rng(0)
    t = (P[b] - P[a]).groupby([P.season, P.team]).agg(["sum", "size"]).to_numpy(float)
    d = r.multinomial(len(t), np.full(len(t), 1 / len(t)), reps) @ t
    return t[:, 0].sum() / t[:, 1].sum(), float((d[:, 0] / d[:, 1]).std())


def misses():
    """Every player's miss and luck in each season forecast, with what we knew about him before it."""
    from forecast import with_teams
    from players import run_all
    H, runs = run_all()
    G, P = [], []
    for T in sorted(runs):
        s, m, was = H.season[T], runs[T]["miss"], H.season[T - 1]
        g, p = H.summarize(T, m)
        p["poss"], p["seen"], p["luck"] = s.poss, H.seen_before(T)[H.stat[T]["where"]], jumps(s, m)
        p["regular"] = (p.poss >= settings.REGULAR) & (p.player.map(pd.Series(was.poss, index=was.players)).fillna(0) >= settings.REGULAR)
        G.append(g)
        P.append(p[p.poss > 0].assign(unsure=runs[T]["options"].unsure))
    return with_teams(pd.concat(G), pd.concat(P, ignore_index=True))[1]


def sized(P, how):
    """Every season's half widths, each sized on the seasons before it. `how` is {season: How}."""
    out = pd.Series(np.nan, index=P.index)
    for T, h in how.items():
        t = P[P.season == T]
        if t.empty:                                              # the season being played
            continue
        u = t.unsure.iloc[0]
        out[t.index] = half(t.poss, fit(P, T, h, u), t.seen, u)
    return out


def choose(P, tried):
    """For each season, the way of sizing that scored best on the seasons before it. Ties go to the first one tried."""
    first, R = settings.FORECAST[0] + 1, P[P.regular]
    score = pd.DataFrame({i: points(R.miss, sized(R, h)).groupby(R.season).sum() for i, h in enumerate(tried)})
    return {T: tried[int(np.argmin(score.loc[first:T - 1].sum().to_numpy())) if T > first else 0][T] for T in tried[0]}


def report(P, old, new, name):
    """Both spans, for regulars and for players we had seen little of. Returns the table and whether the rule keeps it."""
    P = P.assign(old=sized(P, old), new=sized(P, new)).dropna(subset=["old", "new"])
    P["was"], P["now"] = points(P.miss, P.old), points(P.miss, P.new)
    rows = []
    for span, seasons in (("2017-18 to 2022-23", range(START, settings.EXAM[0])), ("exam seasons", settings.EXAM)):
        t = P[P.season.isin(seasons)]
        for group, g in (("regulars", t[t.regular]), ("little known", t[(t.seen < settings.REGULAR) & (t.poss >= settings.NEWCOMER)])):
            better, sure = gain(g, "now", "was")
            inside = [(g.miss.abs() <= g[c]).mean() for c in ("old", "new")]
            rows.append({"step": name, "span": span, "group": group, "n": len(g), "half before": g.old.median(), "half after": g.new.median(),
                         "inside before": inside[0], "inside after": inside[1], "gain": better, "give or take": sure})
    return pd.DataFrame(rows)


def passes(table, group):
    """The rule in settings.py."""
    early, late = (table[table.span == s].set_index("group") for s in table.span.unique())
    return bool(early.gain[group] > early["give or take"][group] and early.gain["regulars"] >= 0
                and late.gain[group] >= 0 and late.gain["regulars"] >= 0)


def save(P, pick):
    """The sizes for every season, and this season's in git. A saved size is never remade. It belongs to the model as it was
    when this season's forecast was saved, so with a lever switched on it is left alone."""
    unsure = P[P.season == P.season.max()].unsure.iloc[0]
    rows = pd.DataFrame([{"season": T, **{f"{k}_part": v for k, v in asdict(fit(P, T, h, P[P.season == T].unsure.iloc[0] if T in set(P.season) else unsure)).items()}} for T, h in pick.items()])
    now = rows[rows.season == settings.TRACKED]
    if not settings.SWITCHED_ON and SAVED.exists() and not np.allclose(pd.read_csv(SAVED), now, rtol=1e-3, atol=1e-3):
        raise SystemExit("These settings or data give other ranges than the ones saved for this season, and those are never remade. Nothing was changed.")
    if not settings.SWITCHED_ON and not SAVED.exists():
        now.to_csv(SAVED, index=False, float_format="%.6f")
    rows.to_parquet(OUT / "stage8_sizes.parquet")


def saved(T, file=None):
    """The sizes for season T, or None if no earlier season was forecast."""
    t = pd.read_parquet(OUT / "stage8_sizes.parquet") if file is None else pd.read_csv(file)
    t = t[t.season == T]
    return Size(*t[["season_part", "luck_part", "unknown_part"]].iloc[0]) if len(t) else None


def climb(P):
    """The three steps, in order. Returns the log and how each season's ranges are sized."""
    seasons, log = range(settings.FORECAST[0] + 1, settings.TRACKED + 1), []
    pick = dict.fromkeys(seasons, How())
    each = lambda change: {T: replace(h, **change) for T, h in pick.items()}
    for name, group in (("luck", "regulars"), ("recent", "regulars"), ("unknown", "little known")):
        new = choose(P, [each({"recent": r}) for r in settings.RECENT]) if name == "recent" else each({name: True})
        table = report(P, pick, new, name)
        keep = passes(table, group)
        if name == "recent":
            print("\nrecent: chosen", {T: h.recent for T, h in new.items()})
        print(f"\n{name}: {'keep' if keep else 'drop'}\n" + table.drop(columns="step").round(3).to_string(index=False), flush=True)
        log.append(table.assign(keep=keep))
        pick = new if keep else pick
    return pd.concat(log), pick


if __name__ == "__main__":
    P = misses()
    P.to_parquet(OUT / "range_misses.parquet")
    log, pick = climb(P)
    save(P, pick)
    log.to_parquet(OUT / "stage8.parquet")
    P = P.assign(half=sized(P, pick))
    P = P[P.regular & P.half.notna()]
    print("\nregulars inside, by season:", {int(T): f"{(t.miss.abs() <= t.half).mean():.0%}" for T, t in P.groupby("season")}, f"together {(P.miss.abs() <= P.half).mean():.0%}")
    print("half of this season's range for a typical regular:", round(float(half(P.poss.median(), saved(settings.TRACKED))), 2))
