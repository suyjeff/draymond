"""The ranges' own machinery, on made-up players with known luck and surprises."""
import numpy as np
import pandas as pd
import pytest

import ranges
import settings
from ranges import Size


def made_up(seed, truth=Size(6, 50000), n=1500, seasons=range(2015, 2020)):
    r = np.random.default_rng(seed)
    poss = r.uniform(2000, 12000, (len(seasons), n))
    return pd.DataFrame({"season": np.repeat(seasons, n), "poss": poss.ravel(), "miss": r.normal(0, np.sqrt(truth.season + truth.luck / poss)).ravel(), "regular": poss.ravel() >= 4000})


def test_sizes_come_back_and_hold():
    got, new = ranges.fit(made_up(1, n=8000), 2020), made_up(2)
    assert 5 < got.season < 7 and 45000 < got.luck < 56000
    assert abs((new.miss.abs() <= ranges.half(new.poss, got)).mean() - .8) < .02


def test_sizes_never_look_ahead():
    P = made_up(3)
    assert ranges.fit(P, 2018) == ranges.fit(P.assign(miss=np.where(P.season >= 2018, 50.0, P.miss)), 2018)


def test_a_saved_size_is_never_remade(tmp_path, monkeypatch):
    monkeypatch.setattr(ranges, "OUT", tmp_path)
    monkeypatch.setattr(ranges, "SAVED", tmp_path / "saved.csv")
    P = made_up(6)
    ranges.save(P)
    first = ranges.saved(settings.TRACKED, ranges.SAVED)
    assert first.season == pytest.approx(ranges.saved(settings.TRACKED).season, rel=1e-4)
    with pytest.raises(SystemExit):
        ranges.save(P.assign(miss=2 * P.miss))
    assert ranges.saved(settings.TRACKED).season == pytest.approx(first.season, rel=1e-4)
    assert ranges.saved(settings.TRACKED, ranges.SAVED) == first
    ranges.save(P)                                                          # the same again is fine


@pytest.mark.skipif(bool(settings.SWITCHED_ON) or not (ranges.OUT / "range_misses.parquet").exists(), reason="needs python src/ranges.py, and no lever on")
def test_this_seasons_saved_ranges_still_hold():
    P = pd.read_parquet(ranges.OUT / "range_misses.parquet")
    now, git = ranges.saved(settings.TRACKED), ranges.saved(settings.TRACKED, ranges.SAVED)
    assert now.season == pytest.approx(git.season, rel=1e-3) and now.luck == pytest.approx(git.luck, rel=1e-3)
    assert set(P.season) == {*settings.FORECAST, *settings.EXAM} and ranges.saved(settings.FORECAST[0]) is None
    assert P[P.regular].groupby("season").size().loc[settings.EXAM[0]:].sum() == 586                    # the exam's regulars
