"""The website's files: do the sums match a slow count, and does a broken file stay home? None of this needs data/."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import sitedata


@pytest.fixture(scope="module")
def s():
    """Four games of three teams with eight players each. Player 100 is traded from the first team to the second after two games."""
    r = np.random.default_rng(0)
    men = {1: [100, *range(101, 108)], 2: [*range(200, 208)], 3: [*range(300, 308)]}
    rows = []
    for game, (a, b) in enumerate([(1, 2), (1, 3), (2, 3), (1, 2)]):
        if game == 2:
            men = {1: men[1][1:], 2: [100, *men[2]], 3: men[3]}
        for i in range(400):
            off, dfn = (a, b) if i % 2 else (b, a)
            rows.append((game, off, dfn, r.integers(0, 4) * 100.0, *r.choice(men[off], 5, replace=False), *r.choice(men[dfn], 5, replace=False)))
    t = np.array(rows)
    players, code = np.unique(t[:, 4:].astype(int), return_inverse=True)
    code = code.reshape(-1, 10)
    return SimpleNamespace(game=t[:, 0].astype(int), off=t[:, 1].astype(int), dfn=t[:, 2].astype(int), pts=t[:, 3], players=players, o=code[:, :5], d=code[:, 5:])


def test_on_off_matches_a_slow_count(s):
    fast = pd.DataFrame(sitedata.on_off(s), index=s.players)
    team = {1: {0: 1, 1: 1, 2: 2, 3: 2}}                                   # player 100's team in each game
    for p in (100, 101, 203, 305):
        of = team[1] if p == 100 else {g: p // 100 for g in range(4)}
        i, got = np.searchsorted(s.players, p), {k: [] for k in ("on_scored", "on_allowed", "off_scored", "off_allowed")}
        there = {g for g, *who in zip(s.game, *s.o.T, *s.d.T) if i in who}
        for g, a, b, pts, five, against in zip(s.game, s.off, s.dfn, s.pts, s.o, s.d):
            if g in there and of[g] == a:
                got["on_scored" if i in five else "off_scored"].append(pts)
            if g in there and of[g] == b:
                got["on_allowed" if i in against else "off_allowed"].append(pts)
        for k, v in got.items():
            assert fast.loc[p, k] == pytest.approx(np.mean(v))
        assert fast.loc[p, "off_possessions"] == len(got["off_scored"]) + len(got["off_allowed"])
        assert fast.loc[p, "on_off"] == pytest.approx(np.mean(got["on_scored"]) - np.mean(got["on_allowed"]) - np.mean(got["off_scored"]) + np.mean(got["off_allowed"]))


def test_someone_who_never_sat_has_no_off(s):
    keep = (s.o == 0).any(1) | (s.d == 0).any(1)
    t = SimpleNamespace(**{k: v if k == "players" else v[keep] for k, v in vars(s).items()})
    x = sitedata.on_off(t)
    assert x["off_possessions"][0] == 0 and np.isnan(x["on_off"][0]) and np.isfinite(x["on_scored"][0])


def test_lineups_match_a_slow_count(s, monkeypatch):
    monkeypatch.setattr(sitedata, "TOGETHER", 8)
    t = sitedata.lineups(s)
    assert len(t) and (t.possessions >= 8).all()
    for r in t[:5].itertuples():
        same = lambda five: np.array([sorted(s.players[f]) == r.players for f in five])
        a, b = same(s.o) & (s.off == r.team), same(s.d) & (s.dfn == r.team)
        assert r.possessions == a.sum() + b.sum() and r.scored == pytest.approx(s.pts[a].mean()) and r.net == pytest.approx(s.pts[a].mean() - s.pts[b].mean())


def test_rates_leave_out_games_without_possessions():
    line = lambda game, minutes, points: {"game_id": game, "person_id": 7, "team_tricode": "AAA", "side": "home", "first_name": "A", "family_name": "B", "position": None, "minutes": minutes,
                                          **{c: 1 for c in sitedata.COUNTS.values()}, "points": points}
    t = sitedata.totals(pd.DataFrame([line(1, "20:00", 10), line(2, "30:30", 40), line(3, None, 0)]), [1], [7], [50.0]).loc[7]
    assert (t.games, t.minutes, t.points, t.points_100, t.rebounds_100) == (2, 50.5, 50, 20, 4)


def test_the_parts_add_up():
    t = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 8)), columns=[*sitedata.PARTS, "off_before", "def_before", "off", "def"])
    assert np.allclose(sitedata.comes_from(t).sum(axis=1), t["off"] + t["def"])


def test_what_json_cannot_hold():
    assert sitedata.plain([1.0, np.float64(1.23456), np.nan, np.int64(3), np.bool_(True), pd.NaT, pd.Timestamp("2026-12-01")]) == [1, 1.235, None, 3, True, None, "2026-12-01"]


def good():
    latest = {"games": 300, "players": [{"id": 1, "before_season": 1.0, "rating": 2.0}]}
    row = {"id": 1, "rating": 2.0, "games": 1, "minutes": 20, "trend": [1.0, 1.4, 2.0], "off_possessions": 5, "from_stats": 1.0, "from_court": .5, "from_rest": -.5, "from_season": 1.0, "fga": 2}
    log = {"games": {"rows": [[1]]}, "shots": {"rows": [[1], [2]]}}
    return {"players.json": {"players": {"columns": list(row), "rows": [list(row.values())]}}, "lineups.json": {"lineups": {"rows": [[1]]}}, "players/1.json": log}, latest


def test_a_broken_file_is_caught():
    def spoiled(column, value):
        files, latest = good()
        t = files["players.json"]["players"]
        t["rows"][0][t["columns"].index(column)] = value
        return sitedata.wrong(files, latest)
    assert sitedata.wrong(*good()) == []
    for column, value in (("id", 2), ("trend", [1.0, 2.5]), ("trend", None), ("from_season", 3.0), ("games", 2), ("fga", 10)):
        assert spoiled(column, value), column


def test_it_waits_quietly_for_the_season(tmp_path):
    import subprocess, sys
    (tmp_path / "latest.json").write_text('{"season": "2011-12"}')
    for name in ("latest.json", "none.json"):
        r = subprocess.run([sys.executable, "src/sitedata.py", str(tmp_path / name), str(tmp_path / "out")], capture_output=True, text=True)
        assert r.returncode == 0 and "yet" in r.stdout and not (tmp_path / "out").exists()


def test_old_players_go(tmp_path):
    sitedata.write({"players.json": {}, "players/1.json": {}, "seasons/2015.json": {}}, tmp_path)
    sitedata.write({"players.json": {"a": [None]}, "players/2.json": {}, "seasons/2015.json": {}}, tmp_path)
    assert [p.name for p in (tmp_path / "players").iterdir()] == ["2.json"] and json.loads((tmp_path / "players.json").read_text()) == {"a": [None]}
