"""Every player's own forecast, season by season. Usage: python src/players.py Curry Green   (after src/exam.py)

off, def  what the model expected him to add per 100 possessions on each end, compared with an average player that season
miss      how much better his team did with him on the floor than all ten forecasts together said. His teammates'
          surprises count too, so it is a loose check on him alone
half      his 80% range on that miss, each way
"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

import settings
from exam import OUT, ranges
from fetch import RAW
from model import History
from stage4 import stage3_model


def shares(H, T, opt, coef):
    """What each player's forecast adds to a possession on offense and takes away on defense, before centering."""
    box, edge, known = H.parts(T - 1, opt)
    i = H.stat[T]["where"]
    new, age = ~known[i], H.age(T)[i]
    cols = np.c_[new, np.where(new, 0, np.maximum(27 - age, 0)), np.where(new, 0, np.maximum(age - 27, 0))]
    rating = np.where(known[:, None], box + edge, 0)[i]
    return coef[1] * rating[:, 0] + cols @ coef[3:6], coef[2] * rating[:, 1] + cols @ coef[6:9]


def forecasts():
    """One row per player and season with real minutes. Settings are the ones each season was forecast with."""
    pick = stage3_model()
    pick.update({T: pick[settings.EXAM[0]] for T in settings.EXAM})
    H, seasons = History(range(settings.TUNE[0], settings.EXAM[-1] + 1)), [*settings.FORECAST, *settings.EXAM]
    options = list({pick[T] for T in seasons})
    with ThreadPoolExecutor(4) as pool:
        runs = pool.map(lambda o: H.backtest(o, [T for T in seasons if pick[T] == o], final=True), options)
    runs, out = {T: v for d in runs for T, v in d.items()}, []
    for T in seasons:
        off, dfn = shares(H, T, pick[T], runs[T]["coef"])
        poss = H.season[T].poss
        t = pd.DataFrame({"season": T, "player": H.season[T].players, "poss": poss, "off": off - np.average(off, weights=poss), "def": dfn - np.average(dfn, weights=poss)})
        out.append(t.merge(H.summarize(T, runs[T]["miss"])[1], on=["season", "player"])[t.poss >= settings.REGULAR])
    return pd.concat(out)


if __name__ == "__main__":
    if not (OUT / "exam_ranges.parquet").exists():
        raise SystemExit("Run src/exam.py first.")
    t = forecasts()
    names = pd.concat([pd.read_csv(RAW / str(T) / "box.csv", usecols=["person_id", "first_name", "family_name"]).drop_duplicates() for T in t.season.unique()])
    names = names.drop_duplicates("person_id", keep="last").set_index("person_id")
    t["name"] = t.player.map(names.first_name + " " + names.family_name)
    t["total"], t["half"] = t["off"] + t["def"], ranges(t, pd.read_parquet(OUT / "exam_ranges.parquet").variance.to_numpy())
    by = t.groupby("season")
    t["rank"], t["def_rank"], t["of"] = by.total.rank(ascending=False).astype(int), by["def"].rank(ascending=False).astype(int), by.player.transform("size")
    t.to_parquet(OUT / "forecasts.parquet")
    for who in sys.argv[1:]:
        for name, v in t[t.name.str.endswith(who)].groupby("name"):
            print(f"\n{name}\n" + v[["season", "off", "def", "total", "rank", "def_rank", "of", "miss", "half"]].round(1).to_string(index=False))
