from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
from check import check
from flags import mark
from live import ball_back, free_throw
from rebuild import game, shot_kind

H, A = 1610612744, 1610612760  # two teams
HP, AP = [1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]


def ev(kind, p1, sec, act=1, text="", p2=0, counted=True):
    return N(GAME_ID=9, EVENTNUM=0, EVENTMSGTYPE=kind, EVENTMSGACTIONTYPE=act, PERIOD=1, PLAYER1_ID=p1,
             PLAYER1_TEAM_ID=0, PLAYER2_ID=p2, PLAYER3_ID=0, sec=sec, text=text, counted=counted)


def play(events, seconds):
    rows = [{"person_id": p, "team_id": t, "side": s, "seconds": seconds.get(p, 720)}
            for ps, t, s in ((HP, H, "home"), (AP, A, "away")) for p in ps]
    warm = [ev(4, p, 720) for p in HP[:5] + AP[:5]]  # everyone touches the ball once, so starters are known
    poss, plays, ply, g = game(9, warm + events + [ev(13, 0, 0)], pd.DataFrame(rows))
    play.plays = plays
    return poss, ply, g


BENCH = {6: 0, 16: 0}


def test_and_one_is_one_possession_worth_three():
    poss, _, g = play([ev(1, 1, 700), ev(6, 11, 700, 2, p2=1), ev(3, 1, 700, 10, "Free Throw 1 of 1")], BENCH)
    assert [p[6] for p in poss] == [3] and g[3] == 3


def test_offensive_rebound_keeps_the_possession():
    poss, _, _ = play([ev(2, 1, 700, text="MISS"), ev(4, 2, 698), ev(1, 2, 695)], BENCH)
    assert len(poss) == 1 and poss[0][6] == 2


def test_defensive_rebound_ends_it():
    poss, _, _ = play([ev(2, 1, 700, text="MISS"), ev(4, 11, 698), ev(1, 11, 690)], BENCH)
    assert [(p[4], p[6]) for p in poss] == [(H, 0), (A, 2)]


def test_free_throws_belong_to_the_lineup_at_the_foul():
    events = [ev(6, 11, 600, 2), ev(3, 1, 600, 11, "Free Throw 1 of 2"), ev(8, 2, 600, p2=6),
              ev(3, 1, 600, 12, "Free Throw 2 of 2")]
    poss, ply, _ = play(events, {2: 120, 6: 600, 16: 0})
    pm = {x[1]: x[4] for x in ply}
    assert pm[2] == 2 and pm[6] == 0
    assert 2 in poss[0][7:12] and 6 not in poss[0][7:12]


def test_wiped_out_basket_does_not_count():
    _, _, g = play([ev(1, 1, 700, counted=False)], BENCH)
    assert g[3] == 0


def test_a_starter_nobody_logged_is_found_by_his_minutes():
    rows = [{"person_id": p, "team_id": t, "side": s, "seconds": 0 if p in (5, 16) else 720} for ps, t, s in ((HP, H, "home"), (AP, A, "away")) for p in ps]
    events = [ev(4, p, 720) for p in HP[:4] + AP[:5]] + [ev(1, 1, 700)]
    poss, _, ply, g = game(9, events, pd.DataFrame(rows))
    assert g[6] == 1 and poss[0][7:12] == (1, 2, 3, 4, 6) and [x[1] for x in ply if x[5]] == [1, 2, 3, 4, 6, 11, 12, 13, 14, 15]


def test_shots_are_tied_to_their_possession():
    play([ev(2, 1, 700, text="MISS A 26' 3PT Jump Shot"), ev(4, 2, 698), ev(1, 2, 695, text="B 2' Layup"), ev(5, 11, 680)], BENCH)
    assert play.plays == [(9, 0, "3", 1, False), (9, 0, "O", 2, True), (9, 0, "R", 2, True), (9, 1, "T", 11, True)]


def test_shot_kinds():
    texts = ["A 26' 3PT Jump Shot", "A  Dunk (2 PTS)", "MISS A 9' Driving Layup", "A 3' Hook Shot", "A 14' Jump Shot", "MISS A Jump Shot"]
    assert [shot_kind(t) for t in texts] == ["3", "R", "R", "R", "M", "M"]


def test_free_throw_that_returns_the_ball_is_one_possession():
    poss, _, _ = play([ev(6, 11, 600, 6), ev(3, 1, 600, 18, "Free Throw 1 of 1"), ev(1, 2, 590)], BENCH)
    assert [p[6] for p in poss] == [3]


def test_ball_does_not_come_back_when_the_basket_counted():
    cols = ["GAME_ID", "PERIOD", "sec", "PLAYER1_TEAM_ID", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE"]
    e = pd.DataFrame([(1, 1, 600, H, 3, 10), (1, 1, 500, H, 1, 1), (1, 1, 500, H, 3, 10)], columns=cols)
    assert ball_back(e, pd.Series([True, False, True])).EVENTMSGACTIONTYPE.tolist() == [18, 1, 10]


def test_live_feed_free_throw_types():
    assert [free_throw("1 of 1", None), free_throw("1 of 2", None), free_throw("2 of 2", None)] == [10, 11, 12]
    assert [free_throw("1 of 1", "technical"), free_throw("2 of 2", "flagrant")] == [16, 18]


def rows(*spec):
    """(period, start, points) for the home team, five starters against five reserves unless told otherwise."""
    cols = ["game", "period", "start", "off", "pts"] + [f"{s}{i}" for s in "od" for i in range(1, 6)]
    return pd.DataFrame([(9, p, s, H, x, *range(1, 11)) for p, s, x in spec], columns=cols)


def test_garbage_time_needs_a_big_lead_and_few_starters():
    game_ = rows((1, 700, 30), (4, 700, 0), (4, 100, 0))
    assert mark(game_, set()).garbage.tolist() == [False, True, True]
    assert not mark(game_, {(9, 1), (9, 2), (9, 6)}).garbage.any()      # three starters still out there


def test_a_comeback_cancels_garbage_time():
    game_ = rows((1, 700, 30), (4, 700, -25), (4, 300, 10), (4, 100, 0))
    assert mark(game_, set()).garbage.tolist() == [False, False, False, True]


def test_heaves_only_count_in_the_first_three_quarters():
    assert mark(rows((3, 4, 0), (3, 5, 0), (4, 2, 0)), set()).heave.tolist() == [True, False, False]


BUILT = sorted(int(p.name) for p in (ROOT / "data" / "built").glob("*") if p.is_dir())


@pytest.mark.parametrize("y", BUILT)
def test_season_matches_the_official_record(y):
    g, m, pos = check(y)
    assert g.poss_ok.all()
    assert g.score_ok.mean() > .999
    assert (m.dsec.abs() <= 3).mean() > .999
    assert (m.dpm == 0).mean() > .97
    plays = pd.read_parquet(ROOT / "data" / "built" / str(y) / "plays.parquet")
    worth = plays.kind.map({"3": 3, "R": 2, "M": 2, "F": 1}).fillna(0) * plays.good
    assert (worth.groupby(plays.possession).sum().reindex(pos.index[~pos.tech], fill_value=0) == pos.pts[~pos.tech]).all()   # the shots explain every point
    assert (np.diff(np.sort(pos[[f"{s}{i}" for s in "od" for i in range(1, 6)]].to_numpy()), axis=1) > 0).all()     # ten different players
