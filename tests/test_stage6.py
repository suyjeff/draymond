"""Position, role and tracking data: do they vanish when pulled to nothing, and do they only ever look back?"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import positions
import stage6
import tracking
from model import History, Options
from ratings import STATS

real = pytest.mark.skipif(not (ROOT / "data" / "raw" / "2018" / "tracking" / "hustle.parquet").exists(), reason="needs the tracking files")
BASE = Options(.2, .8, True, 1, .5)


@pytest.fixture(scope="module")
def H():
    return History(range(2015, 2019))


@real
@pytest.mark.parametrize("extra", [dict(shape=1e13), dict(tracking=1e14)])
def test_an_endless_pull_gives_the_old_model_back(H, extra):
    old, new = (H.backtest(o, [2018])[2018]["miss"] for o in (BASE, replace(BASE, **extra)))
    assert np.abs(old - new).max() < 1e-3
    assert np.abs(old - H.backtest(replace(BASE, **{k: 1e5 for k in extra}), [2018])[2018]["miss"]).max() > .1


@real
def test_later_seasons_change_nothing(H):
    on = replace(BASE, shape=1e5, tracking=1e5)
    a, b = H.backtest(on, [2017])[2017]["miss"], History(range(2015, 2018)).backtest(on, [2017])[2017]["miss"]
    assert np.abs(a - b).max() < 1e-6


@real
def test_measures_we_lack_count_as_average(H):
    s = H.season[2015]
    off, dfn = tracking.facts(2015, s.players, sum(s.box_poss))
    hustle = lambda which: [name == "hustle" for name, _ in which.values()]
    assert not off[:, hustle(tracking.OFFENSE)].any() and not dfn[:, hustle(tracking.DEFENSE)].any()     # that file is a copy
    s = H.season[2018]
    both = np.c_[tuple(tracking.facts(2018, s.players, sum(s.box_poss)))]
    assert np.isfinite(both).all() and both.any(0).all()
    assert not np.c_[tuple(tracking.facts(2012, s.players, sum(s.box_poss)))].any()


def test_role_runs_from_finisher_to_creator():
    box = np.zeros((3, len(STATS)))
    box[0, list(STATS).index("ast")], box[1, list(STATS).index("fg2m")] = 40, -40
    out = positions.shape(box, np.array([-1., 1., 0.]))
    assert out[:, 1].tolist() == [1, -1, 0] and out.shape[1] == 2 * (len(STATS) + 1)
    assert not out[2].any()


def test_the_rule_needs_a_clear_gain_and_nobody_worse():
    t = lambda regulars, outliers, games: pd.DataFrame({"group": ["all regulars", "outliers", "game margin"], "gain": [regulars, outliers, games], "give or take": [.02] * 3})
    assert stage6.passes(t(.03, 0, 0))
    assert not stage6.passes(t(.02, .1, .1)) and not stage6.passes(t(.03, -.01, .1)) and not stage6.passes(t(.03, .1, -.01))
