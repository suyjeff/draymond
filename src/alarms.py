"""Alarms for when the game or our data drifts away from what the model learned. Usage: python src/alarms.py   (after src/playing.py)

Sets each alarm's limit on past seasons, plants faults to see whether they are found, and saves the limits. grade.py checks the season
being played against them every day. The rules are in docs/stages.md, stage 19. The method is E. S. Page's CUSUM chart
(https://en.wikipedia.org/wiki/CUSUM). The four sums, their slack and their tests are ours.
"""
import numpy as np
import pandas as pd

import settings
from ratings import ROOT, Season
from stage3 import FIRST

SAVED = ROOT / "reference" / "alarms.csv"
QUIET = settings.FORECAST                                                   # the seasons that set the limits
NO_FANS = ("2020-03-15", "2021-07-31")
SAYS = {"misses": "misses are getting bigger", "home": "the home edge is off", "bold": "forecasts are too bold or too timid", "scoring": "scoring has changed"}
KNOWN = {("home", 2020), ("scoring", 2023)}                                 # changes everyone knows about


def cusum(x, slack):
    """How far misses have leaned up and down so far, along the last axis: (up, down)."""
    up, down, U, D = np.zeros(x.shape[:-1]), np.zeros(x.shape[:-1]), np.empty(x.shape), np.empty(x.shape)
    for i in range(x.shape[-1]):
        up, down = np.maximum(up + x[..., i] - slack, 0), np.maximum(down - x[..., i] - slack, 0)
        U[..., i], D[..., i] = up, down
    return U, D


def sums(r, u, p):
    """The four sums after every game, from r, the forecast without its home edge over its usual size, and scoring against what was
    expected. Each is the larger of its two directions, except misses, which only counts growth."""
    out = {}
    for k, x in (("misses", r ** 2 - 1), ("home", r), ("bold", r * u), ("scoring", p)):
        up, down = cusum(x, settings.SLACK[k])
        out[k] = up if k == "misses" else np.maximum(up, down)
    return out


def scoring(possessions):
    """Points per 100 possessions in every game, both teams together. `possessions` has game and pts."""
    return possessions.groupby("game").pts.mean() * 100


def against(p, day, climb, spread):
    """Scoring next to the season's first weeks and the usual climb since. Those first weeks are the yardstick, so they say nothing."""
    day = np.asarray(day)
    early = day < settings.SETTLE
    x = (p - p[early].mean() - climb * (day - settings.SETTLE / 2)) / spread if early.any() else p * 0
    return np.where(early, 0, x)


def past():
    """Every game since 2014-15 as it was forecast by playing.py: season, day (0 is opening night), date, real, forecast, edge and scoring."""
    G = pd.read_parquet(ROOT / "data" / "forecast" / "playing_games.parquet")
    if "forecast" not in G:
        raise SystemExit("Run src/playing.py again: its table has no forecasts in it yet.")
    out = []
    for y, g in G.groupby("season"):
        s = Season(y)
        g = g.assign(points=g.game.map(scoring(pd.DataFrame({"game": s.game, "pts": s.pts / 100}))), day=(g.date - g.date.min()).dt.days)
        out.append(g.sort_values(["date", "game"]))
    return pd.concat(out, ignore_index=True)


def usual_miss(G, y):
    """The typical miss in the last few seasons before y."""
    return float((G.miss[(G.season < y) & (G.season >= y - settings.YARDSTICK)] ** 2).mean() ** .5)


def learn(G):
    """What the season being played is measured with, from the seasons in QUIET: the usual miss, the usual size of a forecast, and how
    scoring climbs and strays."""
    q = G[G.season.isin(QUIET)]
    late = lambda g: g[g.day >= settings.SETTLE]
    slope = lambda g: (late(g).points.mean() - g.points[g.day < settings.SETTLE].mean()) / (late(g).day.mean() - settings.SETTLE / 2)
    return {"miss": usual_miss(G, settings.TRACKED), "size": float(((q.forecast - q.edge) ** 2).mean() ** .5),
            "climb": float(np.mean([slope(g) for _, g in q.groupby("season")])), "spread": float(np.mean([g.points.std() for _, g in q.groupby("season")]))}


def ordinary(G, how):
    """How much seasons differ without anything being wrong, once luck is taken out: the size of misses, the home edge, how bold the
    forecasts are, and how fast scoring climbs."""
    rows = []
    for y, g in G[G.season.isin(QUIET)].groupby("season"):
        u, r, fans = (g.forecast - g.edge) / how["size"], -g.miss / g.usual, ~g.date.between(*NO_FANS)
        early, late = g.points[g.day < settings.SETTLE], g[g.day >= settings.SETTLE]
        days = late.day.mean() - settings.SETTLE / 2
        rows.append({"misses": (r ** 2).mean() ** .5 - 1, "home": r[fans].mean(), "bold": np.polyfit(u, r, 1)[0], "scoring": ((late.points.mean() - early.mean()) / days - how["climb"]) / how["spread"],
                     "luck misses": 1 / (2 * len(g)), "luck home": 1 / fans.sum() if fans.any() else np.nan, "luck bold": 1 / len(g) / u.var(), "luck scoring": (1 / len(early) + 1 / len(late)) / days ** 2})
    t = pd.DataFrame(rows)
    return {k: float(max((t[k] ** 2).mean() - t[f"luck {k}"].mean(), 0) ** .5) for k in SAYS}


def quiet(G, how):
    """The seasons that set the limits with their own drift taken out: r for each alarm, ready to draw weeks from."""
    out = []
    for y, g in G[G.season.isin(QUIET)].groupby("season"):
        u, r, p = (g.forecast - g.edge) / how["size"], -g.miss / g.usual, g.points
        calm = r - np.polyval(np.polyfit(u, r, 1), u)
        calm = calm / calm.std()
        fans = ~g.date.between(*NO_FANS)
        home = (r - r[fans].mean()).where(fans)
        out.append(pd.DataFrame({"block": y * 100 + g.day // 7, "u": u, "r": calm, "home": home / home.std(), "p": (p - np.polyval(np.polyfit(g.day, p, 1), g.day)) / how["spread"]}))
    return pd.concat(out, ignore_index=True)


def fakes(q, n, games, r, apart):
    """n seasons made of whole weeks drawn from the quiet ones, each different from the others in the ways seasons are (`apart`, from
    ordinary()): {column: n x games}, and the week each game is in."""
    blocks = [g.index.to_numpy() for _, g in q.groupby("block")]
    small = min(map(len, blocks))
    out, week = np.empty((n, games), int), np.empty((n, games), int)
    for i in range(n):
        drawn = r.integers(len(blocks), size=games // small + 1)
        rows = np.concatenate([blocks[k] for k in drawn])[:games]
        out[i], week[i] = rows, np.repeat(np.arange(len(drawn)), [len(blocks[k]) for k in drawn])[:games]
    F = {c: q[c].to_numpy()[out] for c in ("u", "r", "home", "p")}
    own = {k: r.standard_normal((n, 1)) * v for k, v in apart.items()}
    shift = own["bold"] * F["u"]
    F["r"], F["home"] = F["r"] * (1 + own["misses"]) + shift + own["home"], F["home"] * (1 + own["misses"]) + shift + own["home"]
    F["p"] = F["p"] + own["scoring"] * np.maximum(week * 7 + 3 - settings.SETTLE / 2, 0)
    return F, week


def watch(F, week, usual, how, fault=None):
    """The four sums in made-up seasons, with a fault planted from a quarter of the way in."""
    r, home, u, p = (F[c].copy() for c in ("r", "home", "u", "p"))
    home = np.where(np.isnan(home), r, home)
    late = np.arange(r.shape[1]) >= r.shape[1] // 4
    if fault == "misses":
        r, home = np.where(late, r * settings.PLANTED[fault], r), np.where(late, home * settings.PLANTED[fault], home)
    elif fault == "home":
        r, home = (x + late * settings.PLANTED[fault] / usual for x in (r, home))
    elif fault == "bold":
        r, home = (x + late * (settings.PLANTED[fault] - 1) * u * how["size"] / usual for x in (r, home))
    elif fault == "scoring":
        p = p + late * settings.PLANTED[fault] / how["spread"]
    elif fault == "wrong games":                                            # each game gets the forecast of another
        other = np.roll(u, 7, axis=1)
        r, home = (x + late * (u - other) * how["size"] / usual for x in (r, home))
        u = np.where(late, other, u)
    first = week < settings.SETTLE // 7
    base = np.where(first, p, 0).sum(1) / first.sum(1)
    out = sums(r, u, np.where(first, 0, p - base[:, None]))
    return {**out, "home": sums(home, u, p)["home"]}


def limits(past, q=1 - 1 / 40):
    return {k: float(np.quantile(x.max(1), q)) for k, x in past.items()}


def ring(sums, limit):
    """The first game at which each alarm rang, or -1."""
    return {k: np.where((x > limit[k]).any(-1), (x > limit[k]).argmax(-1), -1) for k, x in sums.items()}


def first(rang, which):
    """The first game at which any of these alarms rang, or -1."""
    x = np.column_stack([np.where(rang[k] < 0, 9999, rang[k]) for k in which]).min(1)
    return np.where(x == 9999, -1, x)


def one(g, how, usual):
    """The four sums through a real season, in the order it was played."""
    p = against(g.points.to_numpy(), g.day.to_numpy(), how["climb"], how["spread"])
    return sums(-g.miss.to_numpy() / usual, ((g.forecast - g.edge) / how["size"]).to_numpy(), np.nan_to_num(p))


def report(g):
    """How each alarm stands in the season being played: {name: how full, 1 is ringing; the day it first rang; what it means}. One that
    failed its test is shown too, with `used` false, and never rings."""
    a = pd.read_csv(SAVED).set_index("alarm")
    how = a.iloc[0][["miss", "size", "climb", "spread"]].to_dict()
    S = one(g, how, how["miss"])
    rang = ring(S, a.limit)
    return {k: {"full": float(S[k][-1] / a.limit[k]), "most": float(S[k].max() / a.limit[k]), "used": bool(a.used[k]),
                "rang": None if rang[k] < 0 or not a.used[k] else f"{g.date.iloc[int(rang[k])]:%Y-%m-%d}", "means": SAYS[k]} for k in a.index}


def main():
    G = past()
    before = {y: usual_miss(G, y) for y in G.season.unique() if y > FIRST}
    G = G.assign(usual=G.season.map(before))
    how, r = learn(G), np.random.default_rng(0)
    apart = ordinary(G, how)
    print("How much seasons differ, luck aside:", {k: round(v, 4) for k, v in apart.items()})
    q, usual = quiet(G, how), np.mean([before[y] for y in QUIET])
    F, week = fakes(q, settings.FAKE_SEASONS, 1230, r, apart)
    calm = watch(F, week, usual, how)
    limit = limits(calm)
    print("What it measures with:", {k: round(v, 3) for k, v in how.items()}, "\nLimits:", {k: round(v, 1) for k, v in limit.items()})
    F, week = fakes(q, settings.FAKE_SEASONS, 1230, r, apart)                      # fresh ones, so the limits aren't judged on what set them
    rows, start = [], 1230 // 4
    after = lambda fault: ring(watch(F, week, usual, how, fault), limit)
    used = [k for k in SAYS if np.mean(after(k)[k] >= start) >= .8]
    for fault in (None, *settings.PLANTED, "wrong games"):
        x = after(fault)
        x["any"], x["any used"] = first(x, SAYS), first(x, used)
        own = x[fault if fault in x else "any"]
        true = own[own >= start] - start
        rows.append({"planted": fault or "nothing", **{k: np.mean(v >= (start if fault else 0)) for k, v in x.items()}, "games until found": np.median(true) if fault and len(true) else np.nan})
    found = pd.DataFrame(rows).set_index("planted")
    print("\nShare of made-up seasons in which each alarm rang\n" + found.round(3).to_string())
    real = pd.DataFrame({y: {k: (f"{g.date.iloc[int(v)]:%b %d}" if v >= 0 else "") for k, v in ring(one(g, how, before[y]), limit).items()} for y, g in G[G.season > FIRST].groupby("season")}).T
    print("\nReal seasons, and the day each alarm rang\n" + real.to_string())
    surprise = [y for y in real.index if any(real.loc[y, k] and (k, y) not in KNOWN for k in used)]
    print("\nUsed:", used, "\nSeasons with an alarm we can't explain:", surprise, "- the rule allows 2\nKnown changes that rang:", {f"{k} {y}": bool(real.loc[y, k]) for k, y in KNOWN})
    pd.DataFrame([{"alarm": k, "limit": limit[k], "used": k in used, **how} for k in SAYS]).to_csv(SAVED, index=False)


if __name__ == "__main__":
    main()
