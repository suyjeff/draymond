"""The yearly and mid-season check of the live model (src/evaluate.py)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import evaluate
import levers
from model import Options


@pytest.fixture(scope="module")
def season():
    """A made-up season: ten teams of nine, each player with two parts on each end."""
    r, rows = np.random.default_rng(1), []
    for game in range(400):
        home, away = r.choice(10, 2, replace=False)
        for k in range(200):
            a, b = (home, away) if k % 2 else (away, home)
            rows.append([game, 1.0 if a == home else -1.0, *(a * 9 + r.choice(9, 5, replace=False)), *(b * 9 + r.choice(9, 5, replace=False)), home, away])
    x = np.array(rows)
    s = SimpleNamespace(y=2015, game=x[:, 0].astype(int), home=x[:, 1], o=x[:, 2:7].astype(int), d=x[:, 7:12].astype(int), players=np.arange(90))
    games = pd.DataFrame(x[:, [0, 12, 13]].astype(int), columns=["game", "home", "away"]).drop_duplicates("game")
    v = pd.DataFrame(r.normal(0, 3, (90, 4)), columns=["off_a", "off_b", "def_a", "def_b"]).assign(player=s.players, home=1.5)
    return s, games, v.assign(**{"off": v.off_a + v.off_b, "def": v.def_a + v.def_b})


def test_a_part_of_the_wrong_size_is_found(season):
    """Offense's second part is planted at half its size. The others are right."""
    s, games, v = season
    X = evaluate.expect(s, v, ["off_a", "off_b", "def_a", "def_b"])
    pts = X @ [1, .5, 1, 1] + 1.5 * s.home + np.random.default_rng(2).normal(110, 40, len(X))
    b, sure = evaluate.worths(s, games, np.c_[s.home * 1.5, X], pts)
    right = np.array([1, 1, .5, 1, 1])
    assert (np.abs(b - right) < 4 * sure).all() and abs(b[2] - 1) > 4 * sure[2]


def test_expect_adds_up_like_the_levers(season):
    s, _, v = season
    s.pts = np.zeros(len(s.home))
    zero = pd.DataFrame([{"player": 999, "off": 0, "def": 0, "home": 1.5}])                # levers.misses wants a first row for newcomers
    assert np.allclose(-1.5 * s.home - evaluate.expect(s, v).sum(1), levers.misses(s, pd.concat([zero, v])))


@pytest.mark.parametrize("age", [True, False])
def test_newcomers_worth_is_read_from_the_right_place(H, age):
    """The columns after home are two ratings, then `new` and the years on offense, then the same on defense."""
    opt = Options(age=age)
    blocks = H.about(2018, opt)
    wide = blocks[1][0].shape[1]
    coef = np.zeros(1 + 2 + 2 * wide)
    coef[[3, 3 + wide]] = 7, 9
    assert evaluate.newcomer(coef, opt) == (7, 9)


def test_off_needs_both_margins_and_past_seasons():
    t = pd.DataFrame([(evaluate.T, k, w, .1) for k, w in (("fine", 1.1), ("ordinary", .5), ("off", .3))] + [(y, k, w, .1) for k in ("fine", "ordinary", "off") for y, w in ((2015, .4), (2016, 1.2))], columns=["season", "what", "worth", "sure"])
    assert evaluate.off(t).off.to_dict() == {"fine": False, "ordinary": False, "off": True}
