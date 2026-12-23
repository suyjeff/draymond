"""The ranges' own machinery, on made-up players with known luck and surprises."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ranges
import settings
from ranges import How, Size


def made_up(seed, truth=Size(6, 50000, 9), n=1500, seasons=range(2015, 2020), grow=0.0):
    r, rows = np.random.default_rng(seed), []
    for T in seasons:
        poss, seen = r.uniform(2000, 12000, n), np.where(r.random(n) < .3, r.uniform(0, 800, n), r.uniform(4000, 40000, n))
        size = (truth.season + truth.unknown * ranges.left(seen, 500)) * (1 + grow * (T - seasons[0])) + truth.luck / poss
        rows.append(pd.DataFrame({"season": T, "player": np.arange(n), "poss": poss, "seen": seen, "miss": r.normal(0, np.sqrt(size)), "luck": truth.luck / poss,
                                  "team": np.arange(n) % 30, "unsure": 500, "regular": (seen >= 4000) & (poss >= 4000)}))
    return pd.concat(rows, ignore_index=True)


def test_the_true_range_scores_best():
    """This is what makes the score fair: neither too wide nor too narrow can win. It also pins the size of the fine."""
    miss = np.random.default_rng(0).normal(0, 3, 400000)
    tries = 3 * ranges.WIDE * np.array([.8, .9, 1, 1.1, 1.2])
    assert np.argmin([ranges.points(miss, h).mean() for h in tries]) == 2
    assert ranges.points(np.array([7.0]), np.array([5.0]))[0] == pytest.approx(10 + 10 * 2)


def test_sizes_come_back_and_hold_for_everyone():
    for how in (How(True, 0, True), How(False, 0, True)):
        got = ranges.fit(made_up(1, n=8000), 2020, how, 500)
        assert 5 < got.season < 7 and 45000 < got.luck < 56000 and 6 < got.unknown < 12
        new = made_up(2)
        inside = new.miss.abs() <= ranges.half(new.poss, got, new.seen, 500)
        assert abs(inside[new.seen < 4000].mean() - .8) < .025 and abs(inside[new.seen >= 4000].mean() - .8) < .02


def test_sizes_never_look_ahead():
    P = made_up(3)
    later = P.assign(miss=np.where(P.season >= 2018, 50.0, P.miss), luck=np.where(P.season >= 2018, 9.0, P.luck))
    for how in (How(), How(True, .3), How(True, 0, True)):
        assert ranges.fit(P, 2018, how, 500) == ranges.fit(later, 2018, how, 500)
    tried = [{T: How(recent=r) for T in range(2016, 2020)} for r in (0, .5)]
    assert {T: h for T, h in ranges.choose(P, tried).items() if T <= 2018} == {T: h for T, h in ranges.choose(later, tried).items() if T <= 2018}


def test_recent_seasons_count_more():
    P = made_up(4, grow=.5)
    assert ranges.fit(P, 2020, How(True, .5), 500).season > ranges.fit(P, 2020, How(True), 500).season + 1


def test_jumps_find_the_luck_in_a_made_up_season():
    """Ten players, many games, every game with its own luck: the measured luck has to match how much totals really vary."""
    r, got, real = np.random.default_rng(5), [], []
    for _ in range(300):
        game = np.repeat(np.arange(40), 60)
        lineup = np.array([r.permutation(20) for _ in range(40 * 6)]).repeat(10, axis=0)
        s = SimpleNamespace(game=game, o=lineup[:, :5], d=lineup[:, 5:10], players=np.arange(20))
        miss = r.normal(0, 100, len(game)) + r.normal(0, 40, (40, 20))[game[:, None], s.o].sum(1)
        level = miss - miss.mean()
        on = [np.bincount(x.ravel(), np.repeat(level, 5), minlength=20) / np.bincount(x.ravel(), minlength=20) for x in (s.o, s.d)]
        real.append(on[0] - on[1])
        got.append(ranges.jumps(s, miss))
    assert abs(np.mean(got) / np.var(real) - 1) < .1


def test_a_saved_size_is_never_remade_but_a_lever_can_still_change_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ranges, "OUT", tmp_path)
    monkeypatch.setattr(ranges, "SAVED", tmp_path / "saved.csv")
    pick, P = {T: How() for T in (2019, settings.TRACKED)}, made_up(6)
    ranges.save(P, pick)
    first = ranges.saved(settings.TRACKED, ranges.SAVED)
    assert first.season == pytest.approx(ranges.saved(settings.TRACKED).season, rel=1e-4)
    with pytest.raises(SystemExit):
        ranges.save(P.assign(miss=2 * P.miss), pick)
    assert ranges.saved(settings.TRACKED).season == pytest.approx(first.season, rel=1e-4)
    monkeypatch.setattr(settings, "SWITCHED_ON", ("tracking data",))
    ranges.save(P.assign(miss=2 * P.miss), pick)
    assert ranges.saved(settings.TRACKED).season > 2 * first.season and ranges.saved(settings.TRACKED, ranges.SAVED) == first


@pytest.mark.skipif(bool(settings.SWITCHED_ON) or not (ranges.OUT / "range_misses.parquet").exists(), reason="needs python src/ranges.py, and no lever on")
def test_this_seasons_saved_ranges_still_hold():
    P = pd.read_parquet(ranges.OUT / "range_misses.parquet")
    now, git = ranges.saved(settings.TRACKED), ranges.saved(settings.TRACKED, ranges.SAVED)
    assert now.season == pytest.approx(git.season, rel=1e-3) and now.luck == pytest.approx(git.luck, rel=1e-3) and now.unknown == git.unknown == 0
    assert set(P.season) == {*settings.FORECAST, *settings.EXAM} and ranges.saved(settings.FORECAST[0]) is None
    regular = P[P.regular].groupby("season").size()
    assert regular.loc[settings.EXAM[0]:].sum() == 586                    # the exam's regulars
