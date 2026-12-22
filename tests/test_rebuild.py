import sys
from pathlib import Path
from types import SimpleNamespace as N

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from check import check
from rebuild import game

H, A = 1610612744, 1610612760  # two teams
HP, AP = [1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]


def ev(kind, p1, sec, act=1, text="", p2=0, counted=True):
    return N(GAME_ID=9, EVENTNUM=0, EVENTMSGTYPE=kind, EVENTMSGACTIONTYPE=act, PERIOD=1, PLAYER1_ID=p1,
             PLAYER1_TEAM_ID=0, PLAYER2_ID=p2, PLAYER3_ID=0, sec=sec, text=text, counted=counted)


def play(events, seconds):
    rows = [{"person_id": p, "team_id": t, "side": s, "seconds": seconds.get(p, 720)}
            for ps, t, s in ((HP, H, "home"), (AP, A, "away")) for p in ps]
    warm = [ev(4, p, 720) for p in HP[:5] + AP[:5]]  # everyone touches the ball once, so starters are known
    return game(9, warm + events + [ev(13, 0, 0)], pd.DataFrame(rows))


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
    pm = {p: d for _, p, _, _, d in ply}
    assert pm[2] == 2 and pm[6] == 0
    assert 2 in poss[0][7:12] and 6 not in poss[0][7:12]


def test_wiped_out_basket_does_not_count():
    _, _, g = play([ev(1, 1, 700, counted=False)], BENCH)
    assert g[3] == 0


BUILT = sorted(int(p.name) for p in (ROOT / "data" / "built").glob("*") if p.is_dir())


@pytest.mark.parametrize("y", BUILT)
def test_season_matches_the_official_record(y):
    g, m, pos = check(y)
    assert g.poss_ok.all()
    assert g.score_ok.mean() > .999
    assert (m.dsec.abs() <= 3).mean() > .999
    assert (m.dpm == 0).mean() > .97
    assert (pos[[f"{s}{i}" for s in "od" for i in range(1, 6)]].nunique(axis=1) == 10).all()
