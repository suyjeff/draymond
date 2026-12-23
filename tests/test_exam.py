"""The exam's own machinery, on made-up data and on seasons already used. Nothing here forecasts an exam season."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import darko
import exam
import players
import settings
from model import History, Options


def made_up(n, seed):
    r = np.random.default_rng(seed)
    poss = r.uniform(4000, 13000, n)
    return pd.DataFrame({"poss": poss, "miss": r.normal(0, np.sqrt(5 + 55000 / poss))})


def test_ranges_hold_on_new_players_at_every_playing_time():
    parts = exam.spread_of(made_up(4000, 0))
    assert 3.5 < parts[0] < 6.5 and 42000 < parts[1] < 68000
    new = made_up(20000, 1)
    inside = new.miss.abs() <= exam.ranges(new, parts)
    assert abs(inside.mean() - .8) < .015
    assert (abs(inside.groupby(pd.qcut(new.poss, 4), observed=True).mean() - .8) < .025).all()


def test_verdict_follows_the_written_rule():
    def t(out, reg, game, sure=.05):
        return pd.DataFrame({"group": ["outliers", "all regulars", "game margin"], "gain": [out, reg, game], "give or take": sure})
    assert exam.verdict(t(.1, .1, .1), .8) == {"beats the blend": True, "solid": True, "ranges hold": True}
    assert exam.verdict(t(.04, 0, 0), .8)["beats the blend"] and not exam.verdict(t(.04, 0, 0), .8)["solid"]
    for bad in (t(-.01, .1, .1), t(.1, -.01, .1), t(.1, .1, -.01)):
        assert not exam.verdict(bad, .8)["beats the blend"] and not exam.verdict(bad, .8)["solid"]
    assert not exam.verdict(t(.1, .1, .1), .74)["ranges hold"] and not exam.verdict(t(.1, .1, .1), .86)["ranges hold"]


@pytest.mark.skipif(not (exam.OUT / "rehearsal.parquet").exists(), reason="needs python src/exam.py --rehearse")
def test_rehearsal_matches_the_numbers_from_building():
    """The exam's groups and its blend have to be the ones used all along. The blend may differ by a hair: stage 2 rates
    past seasons with its newest box-score weights, the later stages with the weights known at the time."""
    log = pd.read_parquet(exam.OUT / "rehearsal.parquet").query("step == 'exam'").set_index("group")
    G, P = (pd.read_parquet(exam.OUT / f"{f}.parquet") for f in ("games", "players"))
    G, P = (t[t.season.isin(settings.FORECAST[-3:])] for t in (G, P))
    P, groups = exam.regulars(P)
    assert abs(log.before["game margin"] - np.sqrt((G.blend ** 2).mean())) < .03
    for g, keep in groups.items():
        assert log.n[g] == keep.sum() and abs(log.before[g] - np.sqrt(np.average(P[keep].blend ** 2, weights=P[keep].poss))) < .03


@pytest.mark.skipif(not (ROOT / "data" / "built" / "2015" / "plays.parquet").exists(), reason="needs the seasons built")
def test_players_forecasts_add_up_to_the_possession_forecast():
    H, opt = History(range(2012, 2016)), Options(.2, .8, True)
    run, s = H.backtest(opt, [2015])[2015], H.season[2015]
    off, dfn = players.shares(H, 2015, opt, run["coef"])
    want = s.pts - run["miss"]
    got = H.season[2014].pts.mean() + run["coef"][0] * s.home + off[s.o].sum(1) - dfn[s.d].sum(1)
    assert np.allclose(got, want)


def test_terminal_table_lines_up():
    lines = players.grid(pd.DataFrame({"season": [2024, 2025], "miss": [-2.84, 13.9]})).split("\n")
    assert len({len(x) for x in lines}) == 1 and len(lines) == 7
    assert players.grid(pd.DataFrame({"darko": [None, 1.5]}, dtype=float)).split("\n")[3] == "│       │"
    assert lines[3] == "│   2024 │ -2.8 │" and lines[5] == "│   2025 │ 13.9 │"


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "darko" / "2015.csv").exists(), reason="needs DARKO's files")
def test_each_darko_file_is_the_season_it_says():
    for y in settings.DARKO:
        t = pd.read_csv(ROOT / "data" / "raw" / "darko" / f"{y}.csv", encoding="utf-8-sig")
        dates = t["Market as of"][t["Market as of"].str.len() == 10]
        assert dates.min() >= f"{y}-10" and dates.max() < f"{y + 1}" and t["NBA ID"].is_unique
        assert (darko.ratings(y).eval("off + `def` - total").abs() < .11).all()


@pytest.mark.skipif(not (ROOT / "data" / "built" / "2016" / "plays.parquet").exists(), reason="needs the seasons built")
def test_darko_is_scored_the_way_ours_is(monkeypatch):
    """Our own ratings, sent through DARKO's path, have to come back with our own misses."""
    monkeypatch.setattr(settings, "DARKO", range(2015, 2017))
    H, opt = History(range(2012, 2017)), Options(.2, .8, True)
    runs = H.backtest(opt, [2015, 2016])
    ours = {}
    for T, run in runs.items():
        off, dfn = players.shares(H, T, opt, run["coef"])
        ours[T] = pd.DataFrame({"off": off, "def": dfn, "total": off + dfn}, index=H.season[T].players)
    back = darko.misses(H.season, ours, [2016], face=True)
    for a, b in zip(H.summarize(2016, back[2016]), H.summarize(2016, runs[2016]["miss"])):
        assert (a.miss - b.miss).abs().max() < .5
