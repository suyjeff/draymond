"""Every player's own forecast, season by season. Usage: python src/players.py Curry Green   (after src/ranges.py)

off, def  what the model expected him to add per 100 possessions on each end, compared with an average player that season
miss      how much better his team did with him on the floor than all ten forecasts together said. His teammates'
          surprises count too, so it is a loose check on him alone
half      his 80% range on that miss, each way, sized on the seasons before it (ranges.py). Blank for the first season
darko     the same three numbers from DARKO before that season's first game, if its files are there. See darko.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd

import darko
import settings
from exam import OUT
from fetch import RAW
from model import History
from ranges import half, saved
from ratings import ROOT
from stage4 import saved_options


def shares(H, T, opt, coef, i=None):
    """What each player's forecast adds to a possession on offense and takes away on defense, before centering. `i` is
    whom to forecast, by place in H.players. Without it, everyone who played in season T."""
    total, at = [0.0, 0.0], 1                                            # the first number is the home edge
    for off, dfn, _ in H.about(T, opt, i):
        mid, end = at + off.shape[1], at + off.shape[1] + dfn.shape[1]
        total, at = [total[0] + off @ coef[at:mid], total[1] + dfn @ coef[mid:end]], end
    assert at == len(coef), "a part of the forecast is missing here"
    return total


def current():
    """The model as it stands: stage 3 plus the starting points of stage 7, and any lever that has been switched on."""
    kept = ROOT / "data" / "forecast" / "stage7_options.parquet"
    if not kept.exists():
        raise SystemExit("Run src/newcomers.py first.")
    on = {k: v for name in settings.SWITCHED_ON for k, v in settings.LEVERS[name].items()}
    return {T: replace(o, **on) for T, o in saved_options("stage7").items()}


def with_darko(t):
    """Add DARKO's numbers next to ours. Blank where it had no rating for him."""
    theirs = [darko.ratings(T).add_prefix("darko_").rename_axis("player").reset_index().assign(season=T)
              for T in t.season.unique() if (RAW / "darko" / f"{T}.csv").exists()]
    return t.merge(pd.concat(theirs), on=["season", "player"], how="left") if theirs else t


def run_all(last=settings.EXAM[-1]):
    """Every season's forecast up to `last`, with the settings it was first forecast with. Returns the seasons and {season: result}."""
    pick = current()
    late = range(settings.EXAM[0], last + 1)
    pick.update({T: pick[settings.EXAM[0]] for T in late})
    H, seasons = History(range(settings.TUNE[0], last + 1)), [*settings.FORECAST, *late]
    options = list({pick[T] for T in seasons})
    with ThreadPoolExecutor(4) as pool:
        runs = pool.map(lambda o: H.backtest(o, [T for T in seasons if pick[T] == o], final=True), options)
    return H, {T: {**v, "options": pick[T]} for d in runs for T, v in d.items()}


def forecasts():
    """One row per player and season with real minutes."""
    (H, runs), out = run_all(), []
    for T in sorted(runs):
        off, dfn = shares(H, T, runs[T]["options"], runs[T]["coef"])
        poss = H.season[T].poss
        t = pd.DataFrame({"season": T, "player": H.season[T].players, "poss": poss, "off": off - np.average(off, weights=poss), "def": dfn - np.average(dfn, weights=poss)})
        out.append(t.merge(H.summarize(T, runs[T]["miss"])[1], on=["season", "player"])[t.poss >= settings.REGULAR])
    return pd.concat(out)


def grid(t):
    """The table with lines around every cell, for the terminal."""
    show = lambda v: "" if v != v else f"{v:.1f}" if isinstance(v, float) else str(v)
    rows = [list(t.columns), *([show(v) for v in r] for r in t.itertuples(index=False, name=None))]
    wide = [max(map(len, c)) for c in zip(*rows)]
    rule = lambda left, mid, right: left + mid.join("─" * (w + 2) for w in wide) + right
    lines = ["│" + "│".join(f" {v:>{w}} " for v, w in zip(r, wide)) + "│" for r in rows]
    return "\n".join([rule("┌", "┬", "┐"), f"\n{rule('├', '┼', '┤')}\n".join(lines), rule("└", "┴", "┘")])


if __name__ == "__main__":
    if not (OUT / "stage8_sizes.parquet").exists():
        raise SystemExit("Run src/ranges.py first.")
    t = forecasts()
    names = pd.concat([pd.read_csv(RAW / str(T) / "box.csv", usecols=["person_id", "first_name", "family_name"]).drop_duplicates() for T in t.season.unique()])
    names = names.drop_duplicates("person_id", keep="last").set_index("person_id")
    t["name"] = t.player.map(names.first_name + " " + names.family_name)
    size = {T: saved(T) for T in t.season.unique()}
    t["total"], t["half"] = t["off"] + t["def"], [half(n, size[T]) if size[T] else np.nan for T, n in zip(t.season, t.poss)]
    by = t.groupby("season")
    t["rank"], t["def_rank"], t["of"] = by.total.rank(ascending=False).astype(int), by["def"].rank(ascending=False).astype(int), by.player.transform("size")
    t.to_parquet(OUT / "forecasts.parquet")
    show = with_darko(t)
    columns = ["season", "off", "def", "total", "rank", "def_rank", "of", "miss", "half", *(c for c in show if c.startswith("darko_"))]
    for who in sys.argv[1:]:
        for name, v in show[show.name.str.endswith(who)].groupby("name"):
            print(f"\n{name}\n" + grid(v[columns]))
