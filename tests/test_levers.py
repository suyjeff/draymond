"""The levers: do saved forecasts say what the model says, and is the rule for using one what we wrote down?"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
import levers
import live_season
import settings
from model import History, Options
from players import current, shares
from ratings import STATS
from stage3 import NEXT

real = pytest.mark.skipif(not (ROOT / "data" / "raw" / "2018" / "tracking" / "hustle.parquet").exists(), reason="needs the seasons and tracking files")
BASE = Options(.2, .8, True, 1, .5, 32000, True)
CHANGES = {"none": {}, **settings.LEVERS, "every rate": dict(fades="all"), "two at once": dict(split=True, tracking=1e7)}


@real
def test_the_model_still_says_what_it_said(H):
    """The model is frozen until the fall. This is 2018-19 with the published settings: whatever moves these numbers changed the model."""
    r = H.backtest(replace(BASE, start=30000.0, unsure=500.0), [2018])[2018]
    was = [1.3499, 0.7923, 0.7449, -1.8028, 0.0373, -0.0507, -0.6835, -0.121, -0.0091, 0.3649, 0.2612, -0.0637, -0.786, 0.7355, -0.0917, 0.4636, -0.1953]
    assert r["coef"] == pytest.approx(was, abs=2e-4) and r["error"] == pytest.approx(13669.5317, abs=1e-2)


chosen = pytest.mark.skipif(not (ROOT / "data" / "forecast" / "stage7_options.parquet").exists(), reason="needs python src/newcomers.py")


@chosen
def test_the_settings_that_were_chosen_are_the_ones_used(monkeypatch):
    monkeypatch.setattr(settings, "SWITCHED_ON", ())
    now = current()[NEXT]
    assert now == replace(BASE, start=30000.0, unsure=500.0)                # as in the test above: the model of 2026-27
    monkeypatch.setattr(settings, "SWITCHED_ON", ("tracking data",))
    assert current()[NEXT] == replace(now, tracking=1e7)


@real
@pytest.mark.parametrize("name", CHANGES)
def test_a_saved_forecast_is_the_models_own(H, before, name):
    opt = replace(BASE, **CHANGES[name])
    full = H.backtest(opt, [2018])[2018]
    coef = before.backtest(opt, [2018])[2018]["coef"]
    assert np.allclose(coef, full["coef"], rtol=1e-6)
    off, dfn = shares(before, 2018, opt, coef, np.arange(before.n))
    v = pd.DataFrame({"player": np.r_[0, before.players], "off": np.r_[coef[3], off], "def": np.r_[coef[6], dfn], "home": coef[0]})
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
    assert levers.verdict(table(.001, 0, 0), table(.041, -.1, -.1)) == "yes"
    assert levers.verdict(table(.001, 0, 0), good) == levers.verdict(good, table(.04, 0, 0)) == "another year"     # between one and two margins of error
    for this in (table(0, .1, .1), table(.1, -.01, .1), table(.1, .1, -.01)):
        assert levers.verdict(this, table(.1, .1, .1)) == "no"
    assert levers.verdict(good, table(.02, .1, .1)) == "no"


def test_newcomers_get_the_newcomer_forecast():
    s = SimpleNamespace(players=np.array([5, 9]), o=np.array([[0] * 5]), d=np.array([[1] * 5]), home=np.array([1.0]), pts=np.array([200.0]))
    v = pd.DataFrame({"player": [0, 5], "off": [-2.0, 3.0], "def": [-1.0, 1.0], "home": [1.5, 1.5]})
    assert levers.misses(s, v).tolist() == [200 - 1.5 - 15 - 5]          # five 5s score, five unknown players concede


def test_a_saved_forecast_is_never_remade(monkeypatch, tmp_path):
    v = pd.DataFrame({"version": ["the model"] * 2, "player": [0, 5], "off": [-2.0, 3.0], "def": [-1.0, 1.0], "home": [1.5, 1.5]})
    monkeypatch.setattr(levers, "FORECASTS", tmp_path / "saved.csv")
    v.to_csv(tmp_path / "saved.csv", index=False)
    levers.check(v)
    for other in (v.assign(off=[-2.0, 3.1]), v[:1], v.assign(version="tracking data")):
        with pytest.raises(SystemExit, match="never remade"):
            levers.check(other)


def test_a_player_without_playing_time_doesnt_stop_it(monkeypatch):
    monkeypatch.setattr(levers, "teams", lambda y: pd.Series({5: {1}, 6: {1}, 7: {1}}))
    s = SimpleNamespace(players=np.array([5, 6, 7, 8]), poss=np.array([10, 10, 1, 1]))
    who = pd.DataFrame({"player": [5, 6], "team": [1, 2], "seconds": [60.0, 60.0]})
    P = levers.lineup(s, pd.DataFrame({"game": [1]}), who, pd.DataFrame({"player": [5], "prev_poss": [100], "gap": [1.0]}))
    assert P.stayed.tolist() == [True, False, False, False] and P.moved.tolist() == [False, True, False, False]


live = pytest.mark.skipif(not (ROOT / "data" / "raw" / "2026" / "live" / "possessions.parquet").exists(), reason="needs this season's games")


@live
def test_a_game_with_a_gap_is_left_out_and_the_rest_stay(tmp_path):
    folder = ROOT / "data" / "raw" / "2026" / "live"
    p, b = pd.read_parquet(folder / "possessions.parquet"), pd.read_csv(folder / "box.csv", low_memory=False)
    some = sorted(p.game_id.unique())[:3]
    p, b = p[p.game_id.isin(some)].copy(), b[b.game_id.isin([int(g) for g in some])]
    p.loc[p.index[p.game_id == some[0]][7], "off_player_5"] = None      # one player missing once
    p.loc[p.index[p.game_id == some[1]][7], "points"] += 1              # a score that doesn't add up
    p.to_parquet(tmp_path / "possessions.parquet")
    b.to_csv(tmp_path / "box.csv", index=False)
    s, games, _, _, dropped = live_season.season(folder=tmp_path)
    assert dropped == [int(g) for g in some[:2]] and set(s.game) == set(games.game) == {int(some[2])}
