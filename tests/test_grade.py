"""Grading: are only forecasts made before a game counted, is what was saved left alone, and do the alarms ring when they should?"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import alarms
import grade
import settings


def utc(*x):
    return datetime(*x, tzinfo=timezone.utc)


def finished(*days):
    n = len(days)
    return pd.DataFrame({"game": range(n), "day": pd.to_datetime(list(days)), "home_pts": 100.0, "away_pts": 90.0, "won": 1.0, "real": 10.0})


def test_only_the_last_forecast_before_noon_counts(tmp_path):
    path = tmp_path / "forecasts.csv"
    row = lambda made, game, chance: {"made": made, "day": "2027-01-10", "game": game, "home": "A", "away": "B", "chance": chance, "margin": 1.0}
    grade.add(path, pd.DataFrame([row("2027-01-09T16:17:00Z", 0, .4), row("2027-01-10T16:17:00Z", 0, .5), row("2027-01-10T20:17:00Z", 0, .9), row("2027-01-10T20:17:00Z", 1, .9)]))
    t = grade.saved(path, finished("2027-01-10", "2027-01-10"))
    assert t.game.tolist() == [0] and t.chance.tolist() == [.5]             # 3:17 pm is too late, and game 1 had nothing else
    summer = pd.DataFrame([{**row("2027-03-20T16:17:00Z", 2, .7), "day": "2027-03-20"}])
    grade.add(path, summer)                                                 # in summer time 16:17 UTC is past noon
    assert 2 not in grade.saved(path, finished("2027-01-10", "2027-01-10", "2027-03-20")).game.tolist()


def test_what_was_saved_is_never_changed(tmp_path):
    s = SimpleNamespace(x=SimpleNamespace(g=pd.DataFrame({"game": [1, 2, 3, 4], "day": pd.Timestamp("2027-01-10"), "home": 1, "away": 2}), dates=pd.Series(pd.to_datetime(["2027-01-10", "2027-01-11", "2027-01-12", "2027-01-02"]), [1, 2, 3, 4])), home=np.full(4, .6), lead=np.full(4, 3.0), name=pd.Series({1: "A", 2: "B"}),
                        teams=pd.DataFrame({"team": ["A", "B"], "wins": [40.0, 42.0], "low": [35.0, 36.0], "high": [45.0, 47.0]}))
    # game 4 was postponed and has no new date
    grade.keep(s, tmp_path, utc(2027, 1, 10, 16, 17))
    first = {f.name: f.read_text() for f in tmp_path.iterdir()}
    t = pd.read_csv(tmp_path / "forecasts.csv")
    assert t[["day", "game", "home", "away", "chance", "margin"]].to_numpy().tolist() == [["2027-01-10", 1, "A", "B", .6, 3], ["2027-01-11", 2, "A", "B", .6, 3]]
    assert grade.upcoming(s, utc(2027, 1, 11, 3, 17)).game.tolist() == [1, 2]                # still the 10th in New York
    grade.keep(s, tmp_path, utc(2027, 1, 10, 20, 17))
    assert (tmp_path / "forecasts.csv").read_text().startswith(first["forecasts.csv"]) and len(pd.read_csv(tmp_path / "forecasts.csv")) == 4
    assert (tmp_path / "wins.csv").read_text() == first["wins.csv"]         # once a week
    grade.keep(s, tmp_path, utc(2027, 1, 11, 16, 17))
    assert len(pd.read_csv(tmp_path / "wins.csv")) == 4


def test_the_brier_score_splits_into_its_parts():
    r = np.random.default_rng(0)
    p = r.uniform(.1, .9, 4000).round(2)
    won = (r.random(4000) < p).astype(float)
    x = grade.split(p, won)
    assert np.isclose(x["unavoidable"] - x["sorting"] + x["wrong_size"], np.mean((p - won) ** 2))
    assert x["wrong_size"] < .003 and x["sorting"] > .04
    bold = np.clip(.5 + (p - .5) * 1.8, .01, .99)                           # the same order, but too bold
    y = grade.split(bold, won)
    assert y["wrong_size"] > .01 and abs(y["sorting"] - x["sorting"]) < .001


def test_few_games_get_no_grade():
    assert grade.grade(pd.DataFrame({"won": [1.0], "chance": [.6]}), []) == {"games": 1}


def test_grades_give_known_answers():
    """100 games the home team wins by 10 or loses by 2, called +8 and 80%, and a coin flip next to it."""
    real = np.tile([10.0, 10.0, 10.0, 10.0, -2.0], 20)
    x = grade.grade(pd.DataFrame({"game": range(100), "day": pd.Timestamp("2027-01-10"), "home": np.arange(100) % 30, "away": np.arange(100) % 29 + 30, "won": (real > 0) * 1.0, "real": real, "forecast": 8.0, "chance": np.where(np.arange(100) % 10, .8, .8001), "coin": .5}), ["coin"])
    assert x["games"] == 100 and x["leans_home"] == pytest.approx(8 - 7.6) and x["margin_miss"] == pytest.approx(np.sqrt(.8 * 4 + .2 * 100))
    assert x["brier"] == pytest.approx(.16, abs=1e-3) and x["log_loss"] == pytest.approx(-(.8 * np.log(.8) + .2 * np.log(.2)), abs=1e-3)
    assert x["against_coin"]["brier"] == .25 and x["against_coin"]["gain"] == pytest.approx(.09, abs=1e-3) and 0 < x["against_coin"]["give_or_take"] < .06


def test_the_plain_forecast_only_knows_earlier_weeks():
    g = pd.DataFrame({"week": [0, 0, 1, 1], "home": [1, 3, 1, 2], "away": [2, 4, 3, 4], "real": [10.0, -4.0, 50.0, 50.0], "edge": 2.0})
    a = grade.so_far(g)
    assert a[:2].tolist() == [2, 2] and np.isclose(a[2], 2 + 10 / 11 + 4 / 11)
    assert np.array_equal(a, grade.so_far(g.assign(real=[10.0, -4.0, 0.0, 0.0])))


def test_a_cusum_adds_up_what_leans_one_way():
    up, down = alarms.cusum(np.array([1.0, 1.0, -3.0, -1.0]), .5)
    assert up.tolist() == [.5, 1.0, 0, 0] and down.tolist() == [0, 0, 2.5, 3.0]


@pytest.fixture
def season():
    """A season in which nothing is wrong."""
    r, n = np.random.default_rng(1), 1230
    day = np.arange(n) // 8
    forecast = 2.5 + r.normal(0, 6.5, n)
    how = pd.read_csv(alarms.SAVED).iloc[0]
    return pd.DataFrame({"day": day, "date": pd.Timestamp("2026-10-20") + pd.to_timedelta(day, unit="D"), "forecast": forecast, "edge": 2.5, "miss": r.normal(0, how.miss, n), "points": 115 + how.climb * day + r.normal(0, 8.8, n)})


def test_alarms_are_silent_until_something_breaks(season):
    calm = alarms.report(season)
    assert not any(a["rang"] for a in calm.values())
    late = season.day > 40
    home = alarms.report(season.assign(miss=season.miss + late * 5))
    assert home["home"]["rang"] > "2026-11-29" and not home["scoring"]["rang"]
    points = alarms.report(season.assign(points=season.points - late * 6))
    assert points["scoring"]["rang"] > "2026-11-29" and not points["home"]["rang"]


def test_an_alarm_that_failed_its_test_never_rings(season):
    a = alarms.report(season.assign(miss=season.miss * 3))
    assert not a["misses"]["used"] and a["misses"]["most"] > 1 and a["misses"]["rang"] is None


def test_an_alarm_is_new_only_once(tmp_path):
    path, d = tmp_path / "grades.json", {"alarms": {"home": {"rang": "2027-01-05"}, "scoring": {"rang": None}}}
    assert grade.write(d, path)["new_alarms"] == ["home"]
    assert grade.write(d, path)["new_alarms"] == []
    path.write_text(json.dumps({**json.loads(path.read_text()), "season": settings.TRACKED - 1}))
    assert grade.write(d, path)["new_alarms"] == ["home"]                   # last season's alarms don't count


def test_every_saved_forecast_of_a_finished_game_is_graded(tmp_path, monkeypatch):
    """Also one the replay has to leave out, because its possessions are incomplete."""
    n = 40
    res = pd.DataFrame({"game": range(n), "day": pd.Timestamp("2027-01-10"), "week": 1, "home": np.arange(n) % 30, "away": (7 * np.arange(n) + 1) % 30, "real": np.where(np.arange(n) % 3, 5.0, -5.0), "won": (np.arange(n) % 3 > 0).astype(float)})
    grade.add(tmp_path / "forecasts.csv", pd.DataFrame({"made": "2027-01-09T16:17:00Z", "day": "2027-01-10", "game": range(n), "home": "A", "away": "B", "chance": np.linspace(.3, .7, n), "margin": 1.0}))
    monkeypatch.setattr(grade, "results", lambda: res)
    monkeypatch.setattr(grade, "replayed", lambda r: r[1:].assign(forecast=1.0, points=115.0))
    monkeypatch.setattr(grade.odds, "results", lambda *a: pd.DataFrame({"home_pts": [np.nan]}))
    d = grade.grades(tmp_path)
    assert d["saved"]["games"] == n and d["replayed"]["games"] == n - 1 and d["not_replayed"] == 1


def test_old_copies_of_the_inputs_are_cleared():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".github"))
    import old_inputs
    days = pd.date_range("2026-12-24", "2027-04-12")
    files = [{"name": f"{d:%Y-%m-%d}T161700Z.tar.gz", "createdAt": f"{d:%Y-%m-%d}T16:20:00Z"} for d in days]
    files += [{"name": "failed-7.tar.gz", "createdAt": "2027-01-05T16:20:00Z"}, {"name": "failed-8.tar.gz", "createdAt": "2027-04-11T16:20:00Z"}, {"name": "notes.txt", "createdAt": "2026-12-25T00:00:00Z"}]
    files += [{"name": "failed-5.tar.gz", "createdAt": "2026-11-05T16:20:00Z"}, {"name": "2027-01-01T000000Z.tar.gz", "createdAt": "2027-01-01T00:01:00Z", "state": "starter", "size": 0}]
    left = lambda now: sorted({f["name"] for f in files} - set(old_inputs.old(files, now)))
    good = lambda d: f"{d}T161700Z.tar.gz"
    firsts = ["failed-5.tar.gz", *map(good, ["2026-12-24", "2027-01-01", "2027-02-01", "2027-03-01"])]
    now = datetime(2027, 4, 12, 17, tzinfo=timezone.utc)
    assert left(now) == sorted({*firsts, *(good(f"{d:%Y-%m-%d}") for d in pd.date_range("2027-03-30", "2027-04-12")), "failed-8.tar.gz", "notes.txt"})
    assert left(now.replace(month=10)) == sorted([*firsts, good("2027-04-01"), good("2027-04-12"), "notes.txt"])
