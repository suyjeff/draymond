"""The file for the website: does it stay in place when something is off, and change only when there is news?"""
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import live_season
import publish
import simulate


def good(games=300, through="2026-12-01"):
    """A file that is fine: 30 teams with 20 games each, and 150 players."""
    team = lambda i: {"team": f"T{i}", "conference": "East" if i < 15 else "West", "won": 10, "lost": 10, "wins": 41.0, "low": 35.0, "high": 47.0, "top_six": .4, "playoffs": 16 / 30}
    player = lambda i: {"id": i, "name": f"P{i}", "team": "T1", "rating": 1.0, "offense": .5, "defense": .5, "points_season": 10.0}
    return {"season": "2026-27", "through": through, "games": games, "over": False, "teams": [team(i) for i in range(30)], "next_games": [], "players": [player(i) for i in range(150)]}


def test_only_news_replaces_the_file(tmp_path):
    path = tmp_path / "results" / "latest.json"
    assert publish.write(good(), path)
    first = path.read_text()
    assert json.loads(first)["updated"] and not publish.write(good(), path) and path.read_text() == first
    assert publish.write({**good(), "through": "2026-12-02"}, path) and path.read_text() != first
    assert [f.name for f in path.parent.iterdir()] == ["latest.json"]


@pytest.mark.parametrize("spoil", [
    lambda d: d["teams"].pop(),
    lambda d: d["teams"][3].update(won=11),
    lambda d: d["teams"][3].update(low=5.0),
    lambda d: d["teams"][3].update(playoffs=1.0),
    lambda d: d["players"].append(d["players"][0]),
    lambda d: d["players"][5].update(rating=None),
    lambda d: d["players"][5].update(offense=400.0),
    lambda d: d["players"][5].update(rating=1.5),
    lambda d: d["players"][5].update(name=None),
    lambda d: d.update(through="2026-11-30"),
])
def test_a_wrong_file_never_goes_out(tmp_path, spoil):
    path, bad = tmp_path / "latest.json", good()
    publish.write(good(), path)
    before = path.read_text()
    spoil(bad)
    with pytest.raises(SystemExit, match="Not published"):
        publish.write(bad, path)
    assert path.read_text() == before


def test_a_new_season_may_start_over(tmp_path):
    path = tmp_path / "latest.json"
    publish.write(good(), path)
    fresh = {**good(through="2027-10-25"), "season": "2027-28"}
    assert publish.write(fresh, path)


def test_blanks_are_null_and_numbers_are_plain():
    t = pd.DataFrame({"a": [1.23456, np.nan], "b": np.array([3, 4]), "c": ["x", None]})
    assert json.loads(json.dumps(publish.rows(t, {"A": "a", "B": "b", "C": "c"}))) == [{"A": 1.235, "B": 3, "C": "x"}, {"A": None, "B": 4, "C": None}]


def calendar(done, left, ratings=None, boxes=None, used=None):
    """A season with one game a day: `done` are finished, `left` aren't, and the ratings know the ones in `used`."""
    day = lambda k: pd.Timestamp("2027-01-01") + pd.Timedelta(days=k)
    games = pd.DataFrame({"game": [*done, *left], "day": [day(k) for k in (*done, *left)]})
    rest = games[len(done):]
    x = SimpleNamespace(games=games, dates=games.set_index("game").day, rest=rest, g=rest.reset_index(drop=True), b=pd.DataFrame({"game": range(1 + (max(done) if boxes is None else boxes))}))
    return SimpleNamespace(x=x, n=SimpleNamespace(day=day(max(done) if ratings is None else ratings), used=np.array([*(done if used is None else used)])))


def test_a_postponed_game_is_not_the_next_one():
    s = calendar([0, 1, 2, 4], [3, 6, 7])
    assert publish.upcoming(s.x).game.tolist() == [6]
    s.x.g.loc[s.x.g.game == 3, "day"] = pd.Timestamp("2027-01-06")         # where playing.as_of_now() puts it
    assert publish.upcoming(s.x).game.tolist() == [6]
    assert not publish.late(s, pd.Timestamp("2027-01-06"))


def test_a_source_that_stopped_is_noticed():
    day = lambda k: pd.Timestamp("2027-01-01") + pd.Timedelta(days=k)
    assert not publish.late(calendar(range(20), range(28, 60)), day(27))                       # the All-Star break
    assert publish.late(calendar(range(20), range(20, 60)), day(33)) == ["10 games are days overdue"]
    for trails in ({"ratings": 14}, {"boxes": 14}):
        assert "behind" in publish.late(calendar(range(20), range(20, 60), **trails), day(20))[0]
    hole = lambda n, today: publish.late(calendar(range(20), range(20, 60), used=[0, *range(n + 1, 20)]), day(today))
    assert not hole(9, 20) and hole(10, 20) == ["the ratings leave out 10 games"] and not hole(10, 13)       # the last three days can still come


def test_no_games_is_only_fine_in_opening_week(tmp_path, monkeypatch):
    def nothing():
        raise live_season.NotYet("No finished games.")
    monkeypatch.setattr(simulate, "season", nothing)
    path, opening, winter = tmp_path / "latest.json", datetime(2026, 10, 21, 16, tzinfo=timezone.utc), datetime(2027, 1, 15, 16, tzinfo=timezone.utc)
    assert publish.run(path, opening) == "No finished games." and not path.exists()
    publish.write({**good(), "season": "2025-26"}, path)                    # last season's file is still up
    assert publish.run(path, opening) == "No finished games."
    with pytest.raises(SystemExit, match="there should be games"):
        publish.run(path, winter)
    path.unlink()
    publish.write(good(), path)
    with pytest.raises(SystemExit, match="there should be games"):
        publish.run(path, opening)
