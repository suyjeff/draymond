"""Injury reports: are they read right, and does a forecast only see the ones that were out in time?"""
import gzip
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import injuries
import playing
import settings

BY = {"MIN": (1, "Minnesota Timberwolves"), "PHI": (2, "Philadelphia 76ers"), "LAL": (3, "Los Angeles Lakers"), "LAC": (4, "LA Clippers")}
OLD = """                             Injury Report: 01/15/19 08:30 PM

Game Date    Game Time    Matchup   Team            Player Name          Category         Reason                  Current Status   Previous Status
01/15/2019   07:00 (ET)   MIN@PHI   Minnesota       Covington, Robert    Injury/Illness   Right Knee, Bruise      Out              -
                                    Timberwolves
                                                    Rose, Derrick        Injury/Illness   Sprained Right Ankle    Available        Questionable
01/16/2019   10:30 (ET)   LAL@LAC   LA Clippers     Bradley, Avery       G League Team    -                       Out              Available
                                    Los Angeles Lakers                                    NOT YET SUBMITTED
"""
NEW = """                             Injury Report: 01/15/24 10:30 AM

                                                                                     Injury/Illness - Left Lower Leg; Injury
01/15/2024   01:00 (ET)   MIN@PHI   Minnesota Timberwolves   Eason, Tari       Out
                                                                                     Management
                                                             Hinton, Nate      Out          G League - Two-Way
\f                                    Philadelphia 76ers       Embiid, Joel      Questionable   Injury/Illness - Left Knee; Out of sorts
             10:30 (ET)   LAL@LAC   LA Clippers                                  NOT YET SUBMITTED
"""


def test_both_layouts_are_read():
    rows, lost = injuries.read(OLD, BY)
    a, b = pd.Timestamp("2019-01-15"), pd.Timestamp("2019-01-16")
    assert not lost and [(x[0], *x[2:5]) for x in rows] == [(a, 1, "Covington, Robert", "Out"), (a, 1, "Rose, Derrick", "Available"), (b, 4, "Bradley, Avery", "Out"), (b, 3, "", "waiting"), (a, 2, "", "")]
    assert injuries.group(*rows[2][4:6]) == "g league" and injuries.group(*rows[0][4:6]) == "out"
    rows, lost = injuries.read(NEW, BY)
    assert not lost and [x[2:5] for x in rows] == [(1, "Eason, Tari", "Out"), (1, "Hinton, Nate", "Out"), (2, "Embiid, Joel", "Questionable"), (4, "", "waiting"), (3, "", "")]
    assert [injuries.group(*x[4:6]) for x in rows[:3]] == ["out", "g league", "questionable"]


def test_a_date_without_a_time_is_still_a_date():
    rows, _ = injuries.read("""12/22/2024   07:00 (ET)   MIN@PHI   Minnesota Timberwolves   Eason, Tari   Out   Rest
12/23/2024                LAL@LAC   LA Clippers   NOT YET SUBMITTED
""", BY)
    assert [(x[0].day, x[2], x[4]) for x in rows] == [(22, 1, "Out"), (23, 4, "waiting"), (22, 2, ""), (23, 3, "")]


def test_a_report_that_came_out_too_late_doesnt_count(monkeypatch):
    day = pd.Timestamp("2024-01-15")
    at = lambda h, m=0, d=day: d + pd.Timedelta(hours=h, minutes=m)
    ny = lambda t: t.tz_localize(injuries.NEW_YORK)
    assert injuries.in_time(day, at(11), ny(at(11, 1))) and not injuries.in_time(day, at(11, 15), ny(at(11, 15))) and not injuries.in_time(day, at(10), ny(at(12)))
    asked, there = [], {"2024-01-15_11AM": at(11, 30), "2024-01-15_10AM": at(10, 30), "2024-01-14_08PM": at(-4, 30)}

    def download(name):
        asked.append(name)
        t = there.get(name)
        return None if t is None else (f"Injury Report: {t:%m/%d/%y %I:%M %p}".encode(), ny(t))

    monkeypatch.setattr(injuries, "download", download)
    monkeypatch.setattr(injuries.subprocess, "run", lambda *a, input, **k: type("R", (), {"stdout": input}))
    assert injuries.report(day)["printed"] == "2024-01-15 10:30:00" and asked == ["2024-01-15_11AM", "2024-01-15_10AM"]
    del there["2024-01-15_10AM"]
    assert injuries.report(day)["printed"] == "2024-01-14 20:30:00"


def test_names_go_back_from_eleven_and_change_with_the_league():
    old, new, turn = (list(injuries.names(pd.Timestamp(d))) for d in ("2024-01-15", "2026-01-15", "2025-12-22"))
    assert old[0] == "2024-01-15_11AM" and old[-1] == "2024-01-14_05PM" and len(old) == 19
    assert new[:2] == ["2026-01-15_11_00AM", "2026-01-15_10_45AM"] and new[-1] == "2026-01-14_05_00PM"
    assert turn[0] == "2025-12-22_11_00AM" and turn[-1] == "2025-12-21_05PM" and len(set(turn)) == len(turn)


def test_only_todays_games_and_teams_that_submitted_are_used(tmp_path, monkeypatch):
    monkeypatch.setattr(injuries, "RAW", tmp_path)
    monkeypatch.setattr(injuries, "teams", lambda y: BY)
    on = pd.DataFrame({"day": pd.to_datetime(["2019-01-15"] * 2 + ["2019-01-16"] * 2), "game": [1, 1, 2, 2], "team": [1, 2, 3, 4]})
    monkeypatch.setattr(injuries.playing, "schedule", lambda y, folder: on)
    monkeypatch.setattr(injuries, "people", lambda y: pd.DataFrame([(1, 10, "covington", "robert"), (1, 11, "rose", "derrick"), (4, 40, "bradley", "avery")], columns=["team", "player", "last", "first"]))
    (tmp_path / "2018").mkdir()
    write = lambda **k: (tmp_path / "2018" / "reports.json.gz").write_bytes(gzip.compress(json.dumps(k["r"]).encode()))
    one = {"printed": "2019-01-14 20:30:00", "published": "2019-01-14 20:30:09-05:00", "text": OLD}
    write(r={"2019-01-15": one})
    who, sent, missing, lost = injuries.listed(2018)
    assert who.drop(columns="whole").values.tolist() == [[pd.Timestamp("2019-01-15"), 1, 10, "out"], [pd.Timestamp("2019-01-15"), 1, 11, "available"]]
    assert sorted(sent.team) == [1, 2] and not sent.morning.any() and missing.empty and not lost       # nobody listed for team 2, so all are healthy
    dead = "01/15/2019   07:00 (ET)   MIN@LAL   Minnesota Timberwolves   NOT YET SUBMITTED\n"           # postponed, but still printed
    write(r={"2019-01-15": {**one, "text": OLD + dead}})
    assert sorted(injuries.listed(2018)[1].team) == [1, 2]
    write(r={"2019-01-15": {**one, "published": "2019-01-15 12:00:00-05:00"}})
    with pytest.raises(AssertionError):
        injuries.listed(2018)


def test_names_match_without_accents_or_jr():
    assert injuries.plain("Dončić") == "doncic" and injuries.plain("Porter Jr.") == "porter" and injuries.plain("O'Neale") == "oneale" and injuries.plain("Ivey") == "ivey"


def test_groups_get_the_chances_they_showed_and_the_rest_stays():
    r = np.random.default_rng(0)
    n = 6000
    t = pd.DataFrame({"game": np.arange(n) // 10, "team": 1, "player": np.arange(n) % 10, "n": 0, "known": True, "morning": True, "usual_20": 20.0})
    t = t.assign(**{c: 0.0 for c in ("played", "few", "many", "season", "run", "hurt", "rest", "away", "new", "tired")})
    t["group"] = np.resize(["out", "questionable", "not listed", "", "doubtful"], n)
    t.loc[(t.group == "doubtful") & (t.index > 5 * (settings.SEEN - 2)), "group"] = ""                          # too few to say anything
    true = t.group.map({"out": .02, "questionable": .5, "not listed": .9}).fillna(.7)
    t["minutes_played"] = np.where(r.random(n) < true, np.where(t.group == "questionable", 15.0, 20.0), 0.0)
    w = np.zeros((len(settings.AHEAD), len(playing.FACTS)))
    w[:, 0] = norm.ppf(.7)
    x = injuries.tonight(t, (20, w), injuries.learn([t], (20, w)))
    mean = x.groupby("group")[["listed", "limits", "stage16"]].mean()
    assert np.allclose(mean.stage16, 14) and np.allclose(mean.listed[["", "doubtful"]], 14) and np.allclose(mean.limits[["", "doubtful"]], 14)
    assert mean.listed["out"] < 1 and abs(mean.listed["questionable"] - 10) < .8 and abs(mean.listed["not listed"] - 18) < .5
    assert mean.limits["questionable"] == pytest.approx(.75 * mean.listed["questionable"])


def test_being_turned_away_isnt_saved_as_no_report(tmp_path, monkeypatch):
    monkeypatch.setattr(injuries, "RAW", tmp_path)
    (tmp_path / "2023").mkdir()
    g = pd.DataFrame({"game": range(6), "team": 1, "day": pd.date_range("2024-01-01", periods=6)})
    monkeypatch.setattr(injuries.playing, "schedule", lambda y, folder: g)
    monkeypatch.setattr(injuries.playing, "boxes", lambda y, folder: g)
    path = tmp_path / "2023" / "reports.json.gz"
    old = gzip.compress(json.dumps({"2024-01-01": {"text": "x"}}).encode())
    path.write_bytes(old)
    monkeypatch.setattr(injuries, "report", lambda day: None)
    with pytest.raises(SystemExit):
        injuries.fetch(2023)
    assert path.read_bytes() == old
    monkeypatch.setattr(injuries, "report", lambda day: None if day.day == 3 else {"text": "y"})
    injuries.fetch(2023)
    assert sorted(json.loads(gzip.decompress(path.read_bytes()))) == ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05", "2024-01-06"]


def test_a_reason_that_is_wrapped_is_read_whole():
    text = """                                                                                         Injury/Illness - Left Achilles Tendon;
                                                 Wiseman, James           Out
                                                                                         Tear

                       New York Knicks                                                   Injury/Illness - Left Hamstring;
                                                 Achiuwa, Precious        Out
                                                                                         Strained

                                                 Hart, Josh               Out            Injury/Illness - Left Knee; Bruise"""
    lines = text.splitlines()
    assert injuries.around(lines, 1, "Wiseman, James") == ["Injury/Illness - Left Achilles Tendon;", "Tear"]
    assert injuries.around(lines, 5, "Achiuwa, Precious") == ["Injury/Illness - Left Hamstring;", "Strained"]
    assert injuries.around(lines, 8, "Hart, Josh") == ["", ""]


def errors(minutes, margins, chance):
    """Every season of the retest, with `listed` this much closer than stage 16 on minutes, margins and the chance given to the winner."""
    r, P, M, G = np.random.default_rng(0), [], [], []
    for y in [*settings.REPORTED, *settings.EXAM, settings.TRACKED]:
        home, away = np.divmod(np.arange(900), 30)
        real, up = r.normal(0, 10, 900), np.where(r.random(900) < .5, 1, -1)
        some = pd.DataFrame({"season": y, "home": home, "away": away})[home != away]
        M.append(some.assign(stage16=real[some.index], listed=real[some.index] * (1 - (margins[1] if y == settings.TRACKED else margins[0]))))
        won = (up[some.index] > 0).astype(float)
        G.append(some.assign(won=won, **{"stage16 chance": .5 + .1 * up[some.index], "listed chance": .5 + (.1 + chance) * up[some.index]}))
        P.append(pd.DataFrame({"season": y, "team": np.arange(3000) % 30, "stage16": (x := r.normal(0, 8, 3000)), "listed": x * (1 - minutes)}))
    return tuple(pd.concat(t, ignore_index=True) for t in (P, M, G))


@pytest.mark.parametrize("minutes, margins, chance, passes", [
    (.1, (.1, .1), .05, True),
    (0, (.1, .1), .05, False),                                              # minutes have to gain, and more than BAR margins of error
    (.1, (.1, -.01), .05, False),                                           # margins may not get worse this season
    (.1, (0, 0), .05, False),                                               # and have to gain over all eight
    (.1, (.1, .1), -.01, False)])
def test_the_retest_follows_its_rule(minutes, margins, chance, passes, capsys):
    assert injuries.retest(*errors(minutes, margins, chance)) == passes
    assert ("it can be switched on" in capsys.readouterr().out) == passes
