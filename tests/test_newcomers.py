"""Starting points: do they reach the right players, fade as they should, and only ever look back?"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import levers
import newcomers
import settings
from model import History, Options
from players import shares

real = pytest.mark.skipif(not (ROOT / "data" / "raw" / "2018" / "bio.parquet").exists(), reason="needs the seasons and bio tables")
BASE = Options(.2, .8, True, 1, .5)
ON = replace(BASE, start=3e4, unsure=500)


@pytest.fixture(scope="module")
def H():
    return History(range(2015, 2019))


def test_slot_falls_from_the_first_pick_to_undrafted():
    s = newcomers.slot(np.array([1, 2, 14, 60, 0, np.nan, 75]))
    assert s[0] == 1 and (np.diff(s[:4]) < 0).all() and s[3] > 0 and not s[4:].any()


def test_an_unknown_fact_counts_as_typical():
    bio = pd.DataFrame({"slot": [1.0, np.nan, 0.0], "height": [86.0, np.nan, 79.0], "age": [19.0, np.nan, 40.0]})
    F = newcomers.facts(bio, np.array([np.nan, np.nan, 24.0]))
    assert F[0].tolist() == [1, -1.5, 2] and not F[1].any() and F[2].tolist() == [0, 1, 0]


@real
def test_facts_only_touch_newcomers_until_they_fade(H):
    i = H.stat[2018]["where"]
    before, new = H.seen_before(2018)[i], ~H.parts(2017, BASE)[2][i]
    assert ((before == 0) == new).all()                                 # two ways of asking who is new agree
    block = H._starts(2018, replace(BASE, start=1.0), i, new)[0]
    assert not block[~new].any() and block[new].any(1).mean() > .9
    faded = H._starts(2018, ON, i, new)[0]
    assert np.allclose(faded[new, :3], block[new]) and not faded[new, 3].any()
    assert np.allclose(faded[~new, 3], 500 / (500 + before[~new]))


@real
def test_an_endless_pull_gives_the_old_model_back(H):
    old, new = (H.backtest(o, [2018])[2018]["miss"] for o in (BASE, replace(ON, start=1e13)))
    assert np.abs(old - new).max() < 1e-3


@real
def test_later_seasons_change_nothing(H):
    short = History(range(2015, 2018))
    short.born = H.born[np.searchsorted(H.players, short.players)]       # three birthdates only turn up in the 2018-19 roster
    a, b = (h.backtest(ON, [2017])[2017]["miss"] for h in (H, short))
    assert np.abs(a - b).max() < 1e-6


@real
def test_saved_values_match_the_model_for_newcomers_too(H, monkeypatch, tmp_path):
    """Save a forecast for 2018-19 without having seen the season, then compare it with the model's own."""
    monkeypatch.setattr(levers, "T", 2018)
    monkeypatch.setattr(levers, "WORTH", tmp_path / "worth.csv")
    short, full = History(range(2015, 2018)), H.backtest(ON, [2018])[2018]
    short.born = H.born[np.searchsorted(H.players, short.players)]
    coef = short.backtest(ON, [2018])[2018]["coef"]
    levers.worth(short, ON, coef).to_csv(tmp_path / "worth.csv")
    v = levers.debut(levers.values(short, ON, coef).assign(version=settings.JOINED), ROOT / "data" / "raw" / "2018", range(2015, 2018))
    assert v.player.is_unique and len(v) > short.n + 60
    gap = levers.misses(H.season[2018], v) - full["miss"]
    assert np.ptp(gap) < 1e-6                                           # the same up to the league's scoring average


def test_saved_starting_points_are_guarded_too(monkeypatch, tmp_path):
    v = pd.DataFrame({"version": ["the model", settings.JOINED], "player": [0, 0], "off": [-2.0, -2.1], "def": [-1.0, 1.0], "home": [1.5, 1.5]})
    w = pd.DataFrame([[1.0, .5, 0], [.7, .4, 1.1]], index=["off", "def"], columns=newcomers.FACTS)
    monkeypatch.setattr(levers, "FORECASTS", tmp_path / "saved.csv")
    monkeypatch.setattr(levers, "WORTH", tmp_path / "worth.csv")
    v[:1].to_csv(tmp_path / "saved.csv", index=False)
    levers.check(v, w)                                                  # before it joined, there is nothing to compare
    v.to_csv(tmp_path / "saved.csv", index=False)
    w.to_csv(tmp_path / "worth.csv")
    levers.check(v, w)
    for a, b in ((v.assign(off=[-2.0, -2.5]), w), (v, w + .1)):
        with pytest.raises(SystemExit, match="never remade"):
            levers.check(a, b)


def test_the_rule():
    t = lambda new, regulars, games: pd.DataFrame({"group": ["newcomers", "all regulars", "game margin"], "gain": [new, regulars, games], "give or take": [.05] * 3})
    assert newcomers.passes(t(.06, 0, 0), "newcomers") and newcomers.passes(t(.01, 0, 0), "newcomers", clear=False)
    assert not newcomers.passes(t(.05, .1, .1), "newcomers") and not newcomers.passes(t(-.01, .1, .1), "newcomers", clear=False)
    assert not newcomers.passes(t(.1, -.01, .1), "newcomers") and not newcomers.passes(t(.1, .1, -.01), "newcomers")
