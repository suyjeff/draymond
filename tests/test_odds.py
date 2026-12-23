"""Next to the odds: are our pregame forecasts really made before the game, and are games matched to the right odds?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import odds
import settings


def played(rows):
    return pd.DataFrame(rows, columns=["game", "team", "player", "played", "day"])


def test_usual_minutes_only_look_back():
    # game 9 comes before game 2: the calendar counts, not the number
    now = played([(9, 1, 5, 30.0, 1), (2, 1, 5, 10.0, 2), (3, 1, 5, 48.0, 3), (3, 1, 6, 12.0, 3)])
    before = played([(1, 1, 5, 20.0, 0), (4, 1, 5, 24.0, 0)])
    t = odds.usual(now, before).set_index(["game", "player"]).expect
    k = settings.USUAL
    assert t[9, 5] == 22 and t[2, 5] == pytest.approx((30 + 22 * k) / (1 + k)) and t[3, 5] == pytest.approx((40 + 22 * k) / (2 + k))
    assert t[3, 6] == settings.DEBUT


def test_blind_uses_the_team_s_last_game():
    t = played([(1, 1, 5, 30.0, 1), (1, 1, 6, 30.0, 1), (2, 1, 5, 30.0, 2), (2, 1, 7, 30.0, 2)]).assign(expect=[30.0, 20.0, 31.0, 9.0])
    b = odds.blind(t).set_index(["game", "player"]).expect
    assert b.to_dict() == {(1, 5): 30, (1, 6): 20, (2, 5): 30, (2, 6): 20}           # nobody knows yet that 7 replaces 6
    assert odds.full(odds.blind(t)).groupby("game").expect.sum().tolist() == [240, 240]


def test_games_match_on_teams_day_and_score():
    games = pd.DataFrame({"game": [1, 2, 3], "season": 2021, "day": pd.to_datetime(["2022-01-05", "2022-01-06", "2022-01-07"]), "home_name": ["LA Clippers", "Utah Jazz", "Utah Jazz"],
                          "away_name": ["Utah Jazz", "LA Clippers", "Boston Celtics"], "home_pts": [100, 90, 80], "away_pts": [90, 95, 99]})
    raw = pd.DataFrame({"date_utc": ["2022-01-06T03:30:00Z", "2022-01-07T02:00:00Z", "2022-01-08T02:00:00Z"], "home_team": ["Los Angeles Clippers", "Utah Jazz", "Utah Jazz"],
                        "away_team": ["Utah Jazz", "Los Angeles Clippers", "Boston Celtics"], "home_score": [100, 90, 81], "away_score": [90, 95, 99], "home_no_vig_close_prob": [.6, .4, .3]})
    again = raw.assign(date_utc=["2022-01-05", "2022-01-06", "2022-01-08"])                          # the same without a time
    assert odds.match(again, games)[0].market.tolist() == [.6, .4]
    old = raw.assign(date_utc="2022-02-20T01:00:00Z")                                                 # same teams and score, another day
    assert not len(odds.match(old, games)[0]) and len(odds.match(old, games)[1]) == 3
    found, lost = odds.match(raw, games)
    assert found.set_index("game").market.to_dict() == {1: .6, 2: .4} and lost.game.tolist() == [3]    # game 3's score differs


def test_the_bell_curve_and_the_comparison_find_known_answers():
    r = np.random.default_rng(0)
    from scipy.stats import norm
    x = r.normal(0, 7, 20000)
    won = (r.random(20000) < norm.cdf(x / 13)).astype(float)
    b = odds.probit(np.c_[x, r.normal(0, 7, 20000)], won)
    assert np.allclose(b, [1 / 13, 0], atol=.005)
    twice = np.where(np.arange(20000) < 5000, 2, 0)                      # a row that counts twice is a row that is there twice
    assert np.allclose(odds.probit(x[:, None], won, twice), odds.probit(x[:5000, None], won[:5000]), atol=1e-4)
    t = pd.DataFrame({"season": 2021, "home": r.integers(0, 15, 20000), "away": r.integers(15, 30, 20000), "won": won, "good": norm.cdf(x / 13), "flat": .5})
    gain, sure = odds.closer(t, "good", "flat", reps=200)
    t["guess"] = r.uniform(.3, .7, 20000)
    b, se = odds.together(t, ["good", "guess"], reps=40)
    assert abs(b[0] - 1) < 3 * se[0] < .3 and abs(b[1]) < 3 * se[1]
    assert gain > 5 * sure > 0 and gain == pytest.approx(.25 - ((t.good - t.won) ** 2).mean())
