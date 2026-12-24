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
    assert not lost and [x[:4] for x in rows] == [(a, 1, "Covington, Robert", "Out"), (a, 1, "Rose, Derrick", "Available"), (b, 4, "Bradley, Avery", "Out"), (b, 3, "", "")]
    assert injuries.group(*rows[2][3:]) == "g league" and injuries.group(*rows[0][3:]) == "out"
    rows, lost = injuries.read(NEW, BY)
    assert not lost and [x[1:4] for x in rows] == [(1, "Eason, Tari", "Out"), (1, "Hinton, Nate", "Out"), (2, "Embiid, Joel", "Questionable"), (4, "", "")]
    assert [injuries.group(*x[3:]) for x in rows[:3]] == ["out", "g league", "questionable"]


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
    monkeypatch.setattr(injuries, "people", lambda y: pd.DataFrame([(1, 10, "covington", "robert"), (1, 11, "rose", "derrick"), (4, 40, "bradley", "avery")], columns=["team", "player", "last", "first"]))
    (tmp_path / "2018").mkdir()
    write = lambda **k: (tmp_path / "2018" / "reports.json.gz").write_bytes(gzip.compress(json.dumps(k["r"]).encode()))
    one = {"printed": "2019-01-14 20:30:00", "published": "2019-01-14 20:30:09-05:00", "text": OLD}
    write(r={"2019-01-15": one, "2019-01-14": None})
    who, sent, missing, lost = injuries.listed(2018)
    assert who.values.tolist() == [[pd.Timestamp("2019-01-15"), 1, 10, "out"], [pd.Timestamp("2019-01-15"), 1, 11, "available"]]
    assert sent.team.tolist() == [1] and not sent.morning.any() and missing.empty and not lost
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
