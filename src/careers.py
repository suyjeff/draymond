"""Every player's past seasons, for the website. Usage: python src/careers.py   (once a year, after levers.py --freeze; about 3 minutes)

Saves two files that don't change during a season, because rebuilding the past needs far more data than the daily job downloads:
    reference/careers.csv                 one row per player and season: his box-score totals, how his teams did with him on
                                          and off the floor, and from 2015-16 on his rating before the season and at its end
    reference/levers/{season}_parts.csv   where the forecast for the season being played comes from

The ratings are what the model of today would have said back then, from earlier seasons only. They were not published at the
time. A forecast has three parts:
    stats   what his box scores, on-court defense and matchups are worth
    court   how much his teams beat that with him on the floor
    rest    age, and for newcomers draft slot and height. Not saved, since it is what is left of the forecast
"""
import numpy as np
import pandas as pd

import levers
import settings
import sitedata
import update
from fetch import RAW
from model import History
from players import run_all, shares
from ratings import ROOT
from stage3 import NEXT
from stage4 import saved_options

SAVED, PARTS = ROOT / "reference" / "careers.csv", ROOT / "reference" / "levers" / f"{settings.TRACKED}_parts.csv"


def parts(H, T, opt, coef, i=None):
    """Two parts of a forecast on each end, before centering. `i` is whom to describe, as in players.shares()."""
    assert not opt.split and not opt.tracking, "another part of the forecast uses what the stats miss"
    i = H.stat[T]["where"] if i is None else i
    box, edge, known = H.parts(T - 1, opt)
    off, dfn, _ = H.about(T, opt, i)[0]                                 # his rating comes first, so its worths are right after the home edge
    assert off.shape[1] == dfn.shape[1] == 1
    both = np.c_[box[:, 0], edge[:, 0], box[:, 1], edge[:, 1]][i] * known[i, None]
    return pd.DataFrame(both * coef[[1, 1, 2, 2]], columns=sitedata.PARTS)


def floor(H, T):
    """Season T's possessions, in the shape sitedata.on_off() wants."""
    s = H.season[T]
    s.off, s.dfn = H.floor[T]["off"], H.floor[T]["def"]
    return s


def forecasts(H, runs, T, week):
    """Each player's rating before season T and after its last game, on each end, and the parts of the first."""
    s, r = H.season[T], runs[T]
    level = lambda x: x - np.average(x, weights=s.poss, axis=0)
    before = np.column_stack(shares(H, T, r["options"], r["coef"]))
    change = list(week.states(sitedata.pulls(T)))[-1][1][:, 0]
    t = pd.DataFrame(np.c_[level(before), level(before + np.c_[change[:week.m], change[week.m:2 * week.m]])], columns=["off_before", "def_before", "off", "def"])
    return pd.concat([t, level(parts(H, T, r["options"], r["coef"]))], axis=1).assign(player=s.players)


def starts(T):
    """Games started, from our own rebuild: before 2017-18 the box scores list a position for the bench too."""
    t = pd.read_parquet(ROOT / "data" / "built" / str(T) / "players.parquet", columns=["game", "player", "team", "started"])
    t = t[t.started]
    assert (t.groupby(["game", "team"]).size() == 5).all(), f"{T}: a team didn't start five"
    return t.groupby("player").size()


def seasons(H, runs):
    out = []
    for T in H.years:
        s = floor(H, T)
        b = pd.read_csv(RAW / str(T) / "box.csv", low_memory=False)
        t = sitedata.totals(b[b.season_type_id == 2], np.unique(s.game), s.players, sum(s.box_poss))
        t["starts"] = starts(T).reindex(t.index).fillna(0).astype(int)
        t = t.join(pd.DataFrame(sitedata.on_off(s), index=s.players)).join(pd.Series(s.poss, s.players, name="possessions"))
        if T in runs:
            t = t.join(forecasts(H, runs, T, update.past(H, runs, T)).set_index("player"))
        out.append(t.rename_axis("player").reset_index().assign(season=T))
    return pd.concat(out, ignore_index=True)


def coming():
    """The parts of the saved forecast for the season being played. Making that forecast again has to give the same numbers."""
    T, H = settings.TRACKED, History(range(settings.TUNE[0], settings.TRACKED))
    opt = saved_options("stage7")[NEXT]
    coef, everyone = H.backtest(opt, [T], final=True)[T]["coef"], np.arange(H.n)
    v = pd.read_csv(levers.FORECASTS)
    v = v[v.version == settings.JOINED].set_index("player").loc[H.players, ["off", "def"]]
    if not np.allclose(np.column_stack(shares(H, T, opt, coef, everyone)), v, atol=1e-3):
        raise SystemExit("These settings or data give another forecast than the one saved.")
    return parts(H, T, opt, coef, everyone).assign(player=H.players)


if __name__ == "__main__":
    H, runs = run_all(settings.TRACKED - 1)
    t = seasons(H, runs)
    t = t[["season", "player", *(c for c in t if c not in ("season", "player"))]]
    t.to_csv(SAVED, index=False, float_format="%.3f")
    print(f"{len(t):,} seasons of {t.player.nunique():,} players")
    p = coming()
    p[["player", *sitedata.PARTS]].to_csv(PARTS, index=False, float_format="%.6f")
    print(f"{len(p):,} forecasts taken apart")
