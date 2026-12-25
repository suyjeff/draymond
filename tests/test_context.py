"""Big leads: read correctly, and taken out exactly."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
import context
import settings
from model import History, Options, shooting, shot_table

needs_data = pytest.mark.skipif(not (ROOT / "data" / "built" / "2014" / "possessions.parquet").exists(), reason="no data")


def test_leads_are_from_before_the_possession_and_seen_by_the_team_with_the_ball():
    pos = pd.DataFrame({"game": [1, 1, 1, 1, 2, 2], "off": [10, 20, 10, 20, 20, 10], "pts": [2, 3, 0, 2, 1, 0]}, index=[5, 6, 7, 8, 9, 10])
    assert context.leads(pos, pd.Series({1: 10, 2: 10})).tolist() == [0, -2, -1, 1, 0, -1]


@pytest.fixture(scope="module")
def pair():
    years = range(2012, 2015)
    return History(years), History(years, ("lead",))


@needs_data
def test_taking_them_out_is_the_same_as_fitting_them_next_to_the_ratings(pair):
    plain, clean = pair
    s, st, table = clean.season[2013], clean.stat[2013][None], clean.around(2013)
    assert len(table) == len(s.pts) and np.allclose(plain.season[2013].pts, s.pts)
    X = np.c_[np.ones(len(s.pts)), s.home, table.lead.clip(-settings.MOST, settings.MOST)]
    m, D = len(s.players), s.design()
    L = D[:, 2:]
    A = np.block([[X.T @ X, (L.T @ X).T], [L.T @ X, (L.T @ L).toarray()]])
    A[np.diag_indices_from(A)] += np.r_[np.zeros(3), np.full(2 * m, 4000.)]
    joint = solve(A, np.r_[X.T @ s.pts, L.T @ s.pts])
    assert np.allclose(joint[3:], solve(st["A"] + 4000 * np.eye(2 * m), st["c"][:, 0]), atol=1e-6)
    assert -.4 < joint[2] < -.1                                                                       # teams do ease off


@needs_data
def test_a_planted_effect_leaves_the_ratings_alone(pair):
    plain, clean = pair
    s, table = clean.season[2013], clean.around(2013)
    lead = table.lead.clip(-settings.MOST, settings.MOST).to_numpy()
    old, planted = s.pts, s.pts - 5 * lead
    try:
        s.pts = planted
        again, before = [h._season(s, shot_table(2013), shooting(shot_table(2012)))[None]["c"][:, 0] for h in (clean, plain)]
    finally:
        s.pts = old
    assert np.allclose(again, clean.stat[2013][None]["c"][:, 0], atol=1e-3)
    assert np.abs(before - plain.stat[2013][None]["c"][:, 0]).max() > 1000


@needs_data
def test_the_close_judge_sees_only_close_games(pair):
    H, opt = pair[0], Options(.2, .8, True)
    close = H.backtest(opt, [2014], close=True)[2014]
    assert H.around(2014).lead.abs().to_numpy()[close["rows"]].max() == settings.CLOSE
    assert len(close["miss"]) == len(close["rows"]) == (H.around(2014).lead.abs() <= settings.CLOSE).sum()
    assert len(context.score(H, {2014: close})[1]) == len(H.season[2014].players)
