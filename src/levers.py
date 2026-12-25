"""Follow the switched-off ideas through the season being played.

    python src/levers.py --freeze     once, before the first score: save every version's forecast, and how each did before.
                                      Later it only rebuilds how each did before, for when data/ was made again, and
                                      adds a version that isn't saved yet
    python src/levers.py              fetch the latest games and score every version on them
    python src/levers.py Green Curry  the same, then those players under every version

The rule for turning one on is in docs/stages.md, under Levers. To use one, add its name to SWITCHED_ON in settings.py.
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

import live_season
import newcomers
import ranges
import settings
from context import dates
from darko import players as groups_before
from fetch import RAW
from forecast import rate, spread, teams, with_teams
from model import History, summarize
from players import current, grid, shares
from ratings import ROOT, box_weights, lineup_sums
from stage3 import NEXT, Climb, compare, stage3_model, summary

T, MAIN = settings.TRACKED, "the model"
SAVED, OUT = ROOT / "reference" / "levers", ROOT / "data" / "forecast"
TRIED = {"shape": [3e4, 3e5, 3e6], "tracking": [1e5, 1e6, 1e7]}          # what stage 6 chose from. The other levers have one setting
FORECASTS, KNOWN, WORTH, LOG = (SAVED / f"{T}_{f}.csv" for f in ("forecasts", "players", "newcomers", "log"))


# ---- once, before the season is scored ----

def values(H, opt, coef):
    """What each player adds on offense and takes away on defense. Player 0 is anyone who has never played before. With
    starting points he is a typical undrafted one, and debut() works out the others."""
    off, dfn = shares(H, T, opt, coef, np.arange(H.n))
    return pd.DataFrame({"player": np.r_[0, H.players], "off": np.r_[coef[3], off], "def": np.r_[coef[6], dfn], "home": coef[0]})


def worth(H, opt, coef):
    """What a newcomer's draft slot, age and height are worth on each end."""
    at, wide = 1, len(newcomers.FACTS) + bool(opt.unsure)               # newcomers have 0 in the extra column
    for a, b, _ in H.about(T, opt, np.arange(1))[:2 + opt.split]:       # the starting points come after these blocks
        at += a.shape[1] + b.shape[1]
    return pd.DataFrame([coef[k:k + len(newcomers.FACTS)] for k in (at, at + wide)], index=["off", "def"], columns=newcomers.FACTS)


def check(new, worths=None):
    """A saved forecast is never remade. Making it again has to give the same numbers, or the past misses don't fit it."""
    old = pd.read_csv(FORECASTS)
    if settings.JOINED not in set(old.version):                         # it joined later, so there may be nothing to compare yet
        new = new[new.version != settings.JOINED]
    elif not np.allclose(pd.read_csv(WORTH, index_col=0), worths, atol=1e-3):
        new = new[:0]
    same = old.version.tolist() == new.version.tolist() and old.player.tolist() == new.player.tolist()
    if not same or not np.allclose(old[["off", "def", "home"]], new[["off", "def", "home"]], atol=1e-3):
        raise SystemExit("These settings or data give another forecast than the one saved, and a saved forecast is never remade. Nothing was changed.")


def freeze():
    H = History(range(settings.TUNE[0], T))
    climb = Climb(H, stage3_model())                                     # the model when the season's first forecasts were saved
    pick, games, people, saved = {MAIN: climb.pick}, [], [], []
    recent = range(settings.EXAM[0], T)                                  # every finished season not used while building
    for name, change in settings.LEVERS.items():
        # for the seasons used while building, a lever's setting comes from earlier seasons, as in stage 6
        climb.step(name, {k: TRIED.get(k, [v]) for k, v in change.items()}, lambda table: False, forced=True)
        pick[name] = climb.last
        assert climb.last[NEXT] == replace(climb.pick[NEXT], **change), f"{name}: settings.py has another setting than the one chosen"
    pick[settings.JOINED] = current()                                      # with any lever that has been switched on
    climb.run((o, y) for y, o in pick[settings.JOINED].items())
    for name, p in pick.items():                                         # the one with starting points comes last
        late = H.backtest(p[NEXT], [*recent, T], final=True)
        early, last = summary(H, climb.runs, p), [H.summarize(y, late[y]["miss"]) for y in recent]
        G, P = (pd.concat([early[i], *(x[i] for x in last)]) for i in (0, 1))
        G, P = with_teams(G, P)
        games.append(G.assign(version=name))
        people.append(P.drop(columns="team").assign(version=name))
        saved.append(values(H, p[NEXT], late[T]["coef"]).assign(version=name))
    saved, worths = pd.concat(saved, ignore_index=True)[["version", "player", "off", "def", "home"]], worth(H, p[NEXT], late[T]["coef"])
    if FORECASTS.exists():
        check(saved, worths)
    pd.concat(games).to_parquet(OUT / "lever_games.parquet")
    pd.concat(people).to_parquet(OUT / "lever_players.parquet")
    if FORECASTS.exists():
        old = pd.read_csv(FORECASTS)
        if settings.JOINED not in set(old.version):
            worths.to_csv(WORTH, float_format="%.6f")
            pd.concat([old, saved[saved.version == settings.JOINED]]).to_csv(FORECASTS, index=False, float_format="%.6f")
            print(f"\nadded: {settings.JOINED}")
        print("\nThe saved forecasts still hold. How each version did before is rebuilt.")
        return
    # who counts as an outlier: how far the stage 2 blend and box score disagreed about last season, as in forecast.py
    prev, W = H.season[T - 1], box_weights(list(H.season.values()), settings.BOX_PAD)
    gap = sum(rate(prev, "blend", W)) - sum(rate(prev, "box", W))
    SAVED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"player": prev.players, "prev_poss": prev.poss, "gap": gap}).to_csv(KNOWN, index=False, float_format="%.4f")
    worths.to_csv(WORTH, float_format="%.6f")
    saved.to_csv(FORECASTS, index=False, float_format="%.6f")
    print(f"\nsaved {len(pick)} versions of the {T}-{T - 1999} forecast in {SAVED.relative_to(ROOT)}. Commit them before scoring.")


# ---- any time ----

def debut(saved, folder, earlier=range(settings.TUNE[0], T), version=settings.JOINED, worths=None):
    """Add everyone who has played his first game this season, from the saved worth of his draft slot, age and height."""
    v, w = saved[saved.version == version].set_index("player"), pd.read_csv(WORTH, index_col=0) if worths is None else worths
    F = newcomers.debuts(T, folder, earlier)
    F = F[~F.index.isin(v.index)]
    rows = {c: v[c][0] + F[newcomers.FACTS] @ w.loc[c, newcomers.FACTS] for c in ("off", "def")}
    return pd.concat([saved, pd.DataFrame({"version": version, "player": F.index, "home": v.home[0], **{c: x.to_numpy() for c, x in rows.items()}})], ignore_index=True)


def misses(s, v):
    """Points minus what one version expected, for every possession, up to a constant."""
    v = v.set_index("player")
    off, dfn = (v[c].reindex(s.players).fillna(v[c][0]).to_numpy() for c in ("off", "def"))
    a, b = lineup_sums(s, np.c_[off, dfn])
    return s.pts - v.home.iloc[0] * s.home - a[:, 0] + b[:, 1]


def lineup(s, games, who, known):
    """This season's rows for `compare`: who counts as a regular, an outlier or moved. Possessions are scaled up to a
    full season, so a regular is someone on pace for regular minutes."""
    known = known.set_index("player")
    was, now = teams(T - 1), who.groupby("player").team.agg(set).to_dict()
    P = pd.DataFrame({"season": T, "player": s.players, "poss": s.poss * live_season.GAMES / len(games)})
    P["team"] = P.player.map(who.sort_values("seconds").groupby("player").team.last())
    P["prev_poss"], P["gap"] = P.player.map(known.prev_poss).fillna(0), P.player.map(known.gap)
    P["stayed"] = [p in was.index and was[p] == now.get(p) and len(was[p]) == 1 for p in P.player]
    P["moved"] = [p in was.index and p in now and not (was[p] & now[p]) for p in P.player]
    return P


def verdict(this, every):
    """The rule in docs/stages.md, under Levers: "yes" switches a lever on, "another year" follows it further. It only counts once the regular season is over."""
    this, every = this.set_index("group"), every.set_index("group")
    gain, sure = every.gain["all regulars"], every["give or take"]["all regulars"]
    if not (this.gain["all regulars"] > 0 and this.gain["outliers"] >= 0 and this.gain["game margin"] >= 0 and gain > sure):
        return "no"
    return "yes" if gain > settings.BAR * sure else "another year"


def score(s, games, base, saved):
    """{lever: (this season's table, every season's table)}, each against the model as it stands."""
    past_G, past_P = (pd.read_parquet(OUT / f"lever_{f}.parquet") for f in ("games", "players"))
    now = {}
    for name, v in saved.groupby("version", sort=False):
        G, P = summarize(s, T, misses(s, v))
        now[name] = G.merge(games, on="game", validate="1:1"), P
    ever = {n: (pd.concat([past_G[past_G.version == n], G]), pd.concat([past_P[past_P.version == n], P])) for n, (G, P) in now.items()}
    both = pd.concat([groups_before(), base])
    return {n: (compare(now[MAIN], now[n], base), compare(ever[MAIN], ever[n], both)) for n in now if n != MAIN}


def first_years(s, base, saved, name):
    """The same comparison for this season's newcomers: nobody in the model's saved forecast."""
    old, new = (summarize(s, T, misses(s, saved[saved.version == v]))[1] for v in (MAIN, name))
    t = base.merge(old, on=["season", "player"]).merge(new, on=["season", "player"], suffixes=("_old", "_new"))
    t = t[(t.poss >= settings.NEWCOMER) & ~t.player.isin(saved[saved.version == MAIN].player)]
    return len(t), *spread(t, "miss_new", "miss_old", ["team"], t.poss, reps=1000)


def inside(s, base, saved, size):
    """How many of this season's regulars are inside their 80% range so far, under the model with starting points. Each range
    goes by the possessions really played: it starts wide and narrows."""
    t = summarize(s, T, misses(s, saved[saved.version == settings.JOINED]))[1]
    t["half"] = ranges.half(np.maximum(s.poss, 1), size)
    t = base[(base.poss >= settings.REGULAR) & (base.prev_poss >= settings.REGULAR)].merge(t, on=["season", "player"])
    return len(t), (t.miss.abs() <= t.half).mean(), t.half.median()


def ratings(saved, known, played):
    """Every version's forecast per player, compared with an average player, for those who were regulars last season."""
    t = saved[saved.player.isin(played)].merge(known[known.prev_poss >= settings.REGULAR], on="player")
    for c in ("off", "def"):
        t[c] -= t.version.map(t.groupby("version")[[c, "prev_poss"]].apply(lambda g: np.average(g[c], weights=g.prev_poss)))
    t["total"] = t["off"] + t["def"]
    t["rank"] = t.groupby("version").total.rank(ascending=False).astype(int)
    t["change"] = t.total - t.player.map(t[t.version == MAIN].set_index("player").total)
    return t


def show(tables, moved, names, n, over):
    say = lambda t, g: "{:+.3f} ± {:.3f}".format(*t.set_index("group").loc[g, ["gain", "give or take"]])
    print(f"\nHow much closer each lever gets than the model does, after {n} of {live_season.GAMES} games. Above 0 is better.")
    print(grid(pd.DataFrame([{"lever": k, "regulars": say(a, "all regulars"), "outliers": say(a, "outliers"), "games": say(a, "game margin"), "regulars since 2015-16": say(b, "all regulars"),
                              "passes" if over else "would pass today": verdict(a, b)} for k, (a, b) in tables.items()])))
    print("The season is over, so this reading counts." if over else "Only the reading at the end of the regular season counts.")
    rows = []
    for k in tables:
        t = moved[moved.version == k].sort_values("change")
        tell = lambda x: ", ".join(f"{names.get(p, p)} {c:+.1f}" for p, c in zip(x.player, x.change))
        rows.append({"lever": k, "typical change": t.change.abs().median(), "raises most": tell(t[::-1][:3]), "lowers most": tell(t[:3])})
    print("\nWhat each lever does to the forecasts, in points per 100 possessions\n" + grid(pd.DataFrame(rows).round(2)))


if __name__ == "__main__":
    if "--freeze" in sys.argv:
        freeze()
        raise SystemExit
    if not FORECASTS.exists() or not (OUT / "lever_games.parquet").exists():
        raise SystemExit("Run src/levers.py --freeze first.")
    live_season.fetch()
    s, games, who, names, dropped = live_season.season()
    saved, known, over = pd.read_csv(FORECASTS), pd.read_csv(KNOWN), len(games) + len(dropped) >= live_season.GAMES
    if settings.JOINED in set(saved.version):
        saved = debut(saved, RAW / str(T) / "live")
    tables = score(s, games, lineup(s, games, who, known), saved)
    joined = first_years(s, lineup(s, games, who, known), saved, settings.JOINED) if settings.JOINED in tables else None
    moved = ratings(saved, known, s.players)
    show(tables, moved, names, len(games), over)
    if joined:
        print("\n{} is in the model already. On this season's {} newcomers with real minutes: {:+.3f} ± {:.3f}".format(settings.JOINED.capitalize(), *joined))
    if joined and ranges.SAVED.exists():
        print("80% ranges: {1:.0%} of {0} regulars are inside so far, usually {2:.1f} points per 100 each way. At the end of the season it should be {3:.0%} to {4:.0%}.".format(
            *inside(s, lineup(s, games, who, known), saved, ranges.saved(T, ranges.SAVED)), *settings.IN_RANGE))
    import leads
    if leads.FILE.exists() and all(f.exists() for f in leads.PAST):
        more, n = leads.follow(s, games, who, known, dates(games.game.to_numpy(), T, RAW / str(T) / "live"))
        leads.show(more, n, over)
    else:
        more = {}
        print("\nBig leads taken out: run src/leads.py --freeze to follow it.")
    if dropped:
        print(f"Left out because their data is incomplete: {dropped}")
    log = pd.concat([t.assign(lever=k, span=span, games=len(games)) for k, two in tables.items() for span, t in zip(("this season", "since 2015-16"), two)]
                    + [t.assign(lever=f"{leads.NAME}, {judge}", span=span, games=len(games)) for judge, two in more.items() for span, t in zip((f"since {settings.FRESH}", "since 2015-16"), two)])
    old = pd.read_csv(LOG) if LOG.exists() else log[:0]
    pd.concat([old[old.games != len(games)], log.round(4)])[["games", "lever", "span", "group", "n", "before", "after", "gain", "give or take"]].to_csv(LOG, index=False)
    for ask in (a for a in sys.argv[1:] if not a.startswith("-")):
        for p in [p for p in moved.player.unique() if str(names.get(p, "")).endswith(ask)]:
            print(f"\n{names[p]}\n" + grid(moved[moved.player == p][["version", "off", "def", "total", "rank", "change"]]))
