"""The forecasting model: does it reduce to the blend, and does it only ever look back?"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
import settings
from model import History, Options, guarding, padded, shot_table
from ratings import blend, box_weights
from stage3 import FIRST, choose, passes

real = pytest.mark.skipif(not (ROOT / "data" / "built" / "2018" / "plays.parquet").exists(), reason="needs the seasons built")
ALL_ON = Options(.4, .8, True, 1, .5, 8000, True)


@pytest.fixture(scope="module")
def short():
    return History(range(2012, 2015))


@real
def test_everything_off_is_the_stage_2_blend(short):
    S = [short.season[y] for y in short.years]
    want = blend(S[-1], box_weights(S, settings.BOX_PAD), settings.BOX_PAD, settings.BLEND)
    o, d, known = short.rate(2014, Options())
    i = short.stat[2014]["where"]
    assert np.allclose(o[i], want[0]) and np.allclose(d[i], want[1])
    assert known.sum() == len(i)


@real
def test_later_seasons_change_nothing():
    """Matchups exist from 2017-18, so compare histories that end just after and well after a rating is made."""
    a, b = History(range(2015, 2019)), History(range(2015, 2020))
    x, y = (dict(zip(h.players, np.c_[h.rate(2018, ALL_ON)[:2]])) for h in (a, b))
    assert max(np.abs(x[p] - y[p]).max() for p in x) < 1e-8
    e, f = (h.backtest(ALL_ON, [2018])[2018] for h in (a, b))
    assert np.allclose(e["miss"], f["miss"]) and np.allclose(e["coef"], f["coef"])


@real
def test_a_forecast_never_sees_its_own_season():
    """Scramble the target season's scoring: the forecast itself must not move."""
    h = History(range(2012, 2016))
    before = h.season[2015].pts - h.backtest(ALL_ON, [2015])[2015]["miss"]
    r = np.random.default_rng(0)
    h.season[2015].pts = r.permutation(h.season[2015].pts)
    for part in (0, 1, None):
        h.stat[2015][part]["c"] = r.normal(size=h.stat[2015][part]["c"].shape)
    h.kept.clear()                                                      # nothing worked out before the change may be used again
    after = h.season[2015].pts - h.backtest(ALL_ON, [2015])[2015]["miss"]
    assert np.allclose(before, after)


@real
def test_season_halves_share_no_shots(short):
    """Half a season explains the other half, so one half's shooting must not reach the other half's luck adjustment."""
    s = short.season[2012]
    game = pd.read_parquet(ROOT / "data" / "built" / "2012" / "possessions.parquet", columns=["game"]).game
    order = {g: i for i, g in enumerate(np.unique(s.game))}
    shots = shot_table(2012)
    other = (shots.possession.map(game).map(order) % 2 == 1) & shots.kind.isin(["3", "F"])
    shots.loc[other, "good"] = ~shots.good[other]
    changed = short._season(s, shots, None)
    assert np.allclose(changed[0]["c"], short.stat[2012][0]["c"])
    assert not np.allclose(changed[1]["c"], short.stat[2012][1]["c"])


@real
def test_final_exam_seasons_are_off_limits(short):
    with pytest.raises(SystemExit):
        short.backtest(Options(), [settings.EXAM[0]])


def test_settings_are_chosen_from_earlier_seasons():
    a, b = Options(), Options(age=True)
    runs = {a: {FIRST: {"error": 1}, FIRST + 1: {"error": 9}}, b: {FIRST: {"error": 2}, FIRST + 1: {"error": 0}}}
    assert choose(runs, [a, b], FIRST + 1) == a                         # b's great season is the one being forecast
    assert choose(runs, [a, b], FIRST + 2) == b
    assert choose({a: {FIRST: {"error": 1}}, b: {FIRST: {"error": 1 - 1e-12}}}, [a, b], FIRST + 1) == a      # a tie, but for rounding noise


def test_rule_for_keeping():
    t = lambda game, all_: pd.DataFrame({"group": ["game margin", "all regulars"], "gain": [game, all_]})
    assert passes(t(.01, 0)) and not passes(t(0, .1)) and not passes(t(.1, -.01))


def test_guarding_star_scorers_counts_as_tougher():
    t = pd.DataFrame({"scorer": [1, 1, 2, 2], "defender": [8, 9, 8, 9], "poss": [3000.0, 1000, 1000, 3000], "points": [900.0, 300, 100, 300]})
    (tough8, saved8), (tough9, saved9), nobody = guarding(t, np.array([8, 9, 77]))
    assert tough8 > 0 > tough9 and abs(tough8 + tough9) < 1e-9
    assert abs(saved8) < 1.5 and abs(saved9) < 1.5                      # both held their men to the usual
    assert (nobody == 0).all()


def test_padding_pulls_small_samples_to_the_league():
    p = padded(pd.Series([10.0, 390]), pd.Series([10.0, 990]), 300)
    assert abs(p[0] - (10 + 300 * .4) / 310) < 1e-12 and abs(p[1] - .4) < .01
