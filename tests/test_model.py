"""The forecasting model: does it reduce to the blend, and does it only ever look back?"""
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import settings
from model import History, Options, guarding, padded, shot_table
from ratings import blend, box_weights
from stage3 import FIRST, choose, passes
import stage4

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


def test_outlier_rule_loosens_only_with_evidence():
    """Four players on offense: nothing known, a big gap with lots of evidence, the same gap with little, a small gap with lots."""
    noise, pull = 12000.0, np.full(4, 8000.0)
    seen = np.array([0.0, 40000, 1000, 40000])
    gap = np.array([0.0, 8, 8, 0.2])
    A, c, side = np.diag(seen), np.c_[seen * gap, seen * gap], np.zeros(4, int)
    plain = c[:, 0] / (seen + pull)
    kept = History._loosen(A, c, pull, side, noise, 2)[:, 0]
    assert kept[0] == 0
    assert kept[1] > plain[1] * 1.1                                     # strong evidence wins
    assert abs(kept[2] - plain[2]) < abs(kept[1] - plain[1]) / 4        # weak evidence barely moves
    assert kept[3] < plain[3]                                           # a small gap is pulled a bit harder
    assert np.allclose(History._loosen(A, c, pull, side, noise, 1e9)[:, 0], plain)      # a huge tail is the ordinary pull


@real
def test_outlier_rule_settles(short):
    """The answer must be where the slow, plain version ends up."""
    opt = replace(ALL_ON, tail=2.0)
    got = short._parts(2014, opt)[1]

    def slow(A, c, pull, side, noise, tail):
        now = pull
        for _ in range(150):
            inv = np.linalg.inv(A + np.diag(now))
            u = inv @ c
            new = pull * (tail + 1) / (tail + (u[np.arange(len(u)), side] ** 2 + noise * np.diag(inv)) * pull / noise)
            if np.abs(np.log(new / now)).max() < 1e-4:
                break
            now = new
        return u
    fast, History._loosen = History.__dict__["_loosen"], staticmethod(slow)
    try:
        want = short._parts(2014, opt)[1]
    finally:
        History._loosen = fast
    assert np.abs(got - want).max() < .02


def test_outlier_rule_beats_the_ordinary_pull_when_talent_has_outliers():
    r = np.random.default_rng(0)
    seen, noise = r.uniform(2000, 30000, 4000), 12000.0
    truth = r.standard_t(3, 4000) * np.sqrt(noise / 8000)
    c = seen * truth + r.normal(0, np.sqrt(noise * seen))
    pull = np.full(4000, 8000.0)
    loose = History._loosen(np.diag(seen), np.c_[c, c], pull, np.zeros(4000, int), noise, 3)[:, 0]
    assert ((loose - truth) ** 2).mean() < .95 * ((c / (seen + pull) - truth) ** 2).mean()


@real
def test_time_spent_on_another_team():
    h = History(range(2015, 2017))
    off, dfn = h.away(2016)
    share = h.floor[2015]["share"]
    s = h.season[2016]
    row, spot = 1234, 2
    who, team = s.players[s.o[row, spot]], h.floor[2016]["off"][row]
    want = 1 - share[team].get(who, 0) if who in share.index else 1
    assert abs(off[row, spot] - want) < 1e-12
    durant = np.searchsorted(s.players, 201142)                         # changed teams that summer
    assert (off[s.o == durant] == 1).all() and (dfn[s.d == durant] == 1).all()
    assert .6 < (off == 0).mean() < .9                                  # most minutes go to players who stayed


def test_gravity_finds_the_player_who_opens_up_teammates():
    r = np.random.default_rng(1)
    n, m = 40000, 40
    ten = np.argsort(r.random((n, m)), axis=1)[:, :10]
    s = SimpleNamespace(players=np.arange(m), o=ten[:, :5], d=ten[:, 5:])
    shooter = ten[np.arange(n), r.integers(0, 5, n)]
    helped = (s.o == 7).any(1) & (shooter != 7)                         # player 7 turns teammates' long twos into layups
    kind = np.where(r.random(n) < np.where(helped, .6, .4), "R", "M")
    good = r.random(n) < np.where(kind == "R", .6, .4)
    shots = pd.DataFrame({"possession": np.arange(n), "kind": kind, "player": shooter, "good": good, "worth": 2 * good})
    shots.loc[shots.index[:50], "kind"] = "3"
    p = History._pull(None, s, shots, np.arange(n))
    lift = np.linalg.solve(p["A"] + 1000 * np.eye(2 * m), p["c"])[:m, 0]
    assert lift.argmax() == 7 and lift[7] > 3 * np.sort(lift)[-2]


def test_stage_4_rule_is_stricter():
    t = lambda gain, sure, reg=0.0, game=0.0: pd.DataFrame({"group": ["outliers", "all regulars", "game margin"], "gain": [gain, reg, game], "give or take": [sure, 0, 0]})
    ok = stage4.passes("outliers")
    assert ok(t(.03, .02)) and not ok(t(.02, .03)) and not ok(t(.03, .02, reg=-.001)) and not ok(t(.03, .02, game=-.001))
