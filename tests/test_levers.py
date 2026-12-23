"""The levers: do saved forecasts say what the model says, and is the rule for using one what we wrote down?"""
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import levers
import settings
from model import History, Options
from players import shares
from ratings import STATS

real = pytest.mark.skipif(not (ROOT / "data" / "raw" / "2018" / "tracking" / "hustle.parquet").exists(), reason="needs the seasons and tracking files")
BASE = Options(.2, .8, True, 1, .5, 32000, True)
CHANGES = {"none": {}, **settings.LEVERS, "every rate": dict(fades="all"), "two at once": dict(split=True, tracking=1e7)}


@pytest.fixture(scope="module")
def H():
    return History(range(2015, 2019))


@real
@pytest.mark.parametrize("name", CHANGES)
def test_a_saved_forecast_is_the_models_own(H, name):
    opt = replace(BASE, **CHANGES[name])
    full = H.backtest(opt, [2018])[2018]
    # the season hasn't been played: same history, one season shorter
    short = History(range(2015, 2018))
    short.born = H.born[np.searchsorted(H.players, short.players)]       # three birthdates only turn up in the 2018-19 roster
    coef = short.backtest(opt, [2018])[2018]["coef"]
    assert np.allclose(coef, full["coef"], rtol=1e-6)
    off, dfn = shares(short, 2018, opt, coef, np.arange(short.n))
    v = pd.DataFrame({"player": np.r_[0, short.players], "off": np.r_[coef[3], off], "def": np.r_[coef[6], dfn], "home": coef[0]})
    gap = levers.misses(H.season[2018], v) - full["miss"]
    assert np.ptp(gap) < 1e-6                                           # the same up to the league's scoring average


@real
def test_only_the_stats_named_get_their_own_fade(H):
    k = len(STATS)
    shooting = [j for j, s in enumerate(STATS) if s not in settings.FADES]
    one = History(range(2018, 2019))                                    # with one season there is nothing to fade
    plain, poss = one.rates(2018)
    plain = plain / (poss + settings.BOX_PAD)[:, None] * 100
    others = [j for j in range(k) if j not in shooting]
    assert np.allclose(one.faded(2018)[:, others], plain[:, others])
    old, new = H.rate(2018, BASE), H.rate(2018, replace(BASE, fades="other"))
    assert 0 < np.abs(old[0] - new[0]).max() < 3


def table(regulars, outliers, games, sure=.02):
    return pd.DataFrame({"group": ["all regulars", "outliers", "game margin"], "gain": [regulars, outliers, games], "give or take": [sure] * 3})


def test_the_rule_needs_this_season_and_every_season():
    good = table(.03, .01, .01)
    assert levers.passes(table(.001, 0, 0), good)
    assert not levers.passes(table(0, .1, .1), good)
    assert not levers.passes(table(.1, -.01, .1), good) and not levers.passes(table(.1, .1, -.01), good)
    assert not levers.passes(good, table(.02, .1, .1))


def test_newcomers_get_the_newcomer_forecast():
    s = SimpleNamespace(players=np.array([5, 9]), o=np.array([[0] * 5]), d=np.array([[1] * 5]), home=np.array([1.0]), pts=np.array([200.0]))
    v = pd.DataFrame({"player": [0, 5], "off": [-2.0, 3.0], "def": [-1.0, 1.0], "home": [1.5, 1.5]})
    assert levers.misses(s, v).tolist() == [200 - 1.5 - 15 - 5]          # five 5s score, five unknown players concede


def test_a_saved_forecast_is_never_remade(monkeypatch, tmp_path):
    saved = levers.ROOT / "README.md"
    monkeypatch.setattr(levers, "FORECASTS", saved)
    with pytest.raises(SystemExit, match="never remade"):
        levers.freeze()
