"""The big-leads lever: its saved forecast is the model's own, and only games that count are scored."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import context
import leads
import levers
import live_season
import settings
from model import History, Options
from players import shares

real = pytest.mark.skipif(not (ROOT / "data" / "built" / "2018" / "plays.parquet").exists(), reason="needs the seasons built")
LIVE = ROOT / "data" / "raw" / "2026" / "live"
live = pytest.mark.skipif(not (LIVE / "possessions.parquet").exists() or not leads.FILE.exists() or not leads.PAST[0].exists(), reason="needs this season's games and the saved forecasts")


@real
def test_the_saved_forecast_is_the_models_own_on_close_possessions():
    opt = Options(.2, .8, True, 1, .5, 32000, True)
    full, short = History(range(2015, 2019), ("lead",)), History(range(2015, 2018), ("lead",))
    short.born = full.born[np.searchsorted(full.players, short.players)]       # three birthdates only turn up in the 2018-19 roster
    run, coef = full.backtest(opt, [2018], close=True)[2018], short.backtest(opt, [2018], close=True)[2018]["coef"]
    off, dfn = shares(short, 2018, opt, coef, np.arange(short.n))
    v = pd.DataFrame({"player": np.r_[0, short.players], "off": np.r_[coef[3], off], "def": np.r_[coef[6], dfn], "home": coef[0]})
    s, at = full.season[2018], run["rows"]
    some = SimpleNamespace(players=s.players, o=s.o[at], d=s.d[at], home=s.home[at], pts=s.pts[at])
    assert np.ptp(levers.misses(some, v) - run["miss"]) < 1e-6                 # the same up to the league's scoring average


def test_only_later_games_and_close_scores_are_counted():
    before = pd.Timestamp(settings.FRESH) - pd.Timedelta(days=1)
    day = pd.Series({1: before, 2: pd.Timestamp(settings.FRESH), 3: pd.Timestamp(settings.FRESH) + pd.Timedelta(days=9)})
    n = 6
    s = SimpleNamespace(players=np.array([7]), game=np.array([1, 1, 2, 2, 3, 3]), lead=np.array([0, 9, 5, -6, -5, 30.]), home=np.ones(n), pts=np.arange(n), o=np.zeros((n, 5), int), d=np.zeros((n, 5), int))
    assert leads.counted(s, day, "close").pts.tolist() == [2, 4]
    assert leads.counted(s, day, "all").pts.tolist() == [2, 3, 4, 5]


def test_who_is_a_regular_goes_by_the_games_that_count(monkeypatch):
    day = pd.Series({1: pd.Timestamp(settings.FRESH) - pd.Timedelta(days=1), 2: pd.Timestamp(settings.FRESH)})
    o, d = np.tile(np.arange(5), (100, 1)), np.tile(np.arange(5, 10), (100, 1))
    o[60:, 0] = 10                                                             # player 0 is hurt after the first game, 10 replaces him
    s = SimpleNamespace(players=np.arange(11), game=np.repeat([1, 2], [60, 40]), lead=np.zeros(100), home=np.ones(100), pts=np.zeros(100), o=o, d=d)
    monkeypatch.setattr(levers, "teams", lambda y: pd.Series({p: {1} for p in range(11)}))
    who = pd.DataFrame({"player": np.arange(11), "team": 1, "seconds": 60.})
    P = leads.who_counts(s, day, pd.DataFrame({"game": [2]}), who, pd.DataFrame({"player": np.arange(11), "prev_poss": 5000, "gap": 0.}))
    assert P.poss.tolist() == [0] + [40 * live_season.GAMES] * 10


def table(who, regulars=0., games=0., sure=.02):
    return pd.DataFrame({"group": ["beat box score", "all regulars", "game margin"], "gain": [who, regulars, games], "give or take": [sure] * 3})


def test_the_rule():
    good, fine = table(.05), table(-9)
    assert leads.passes(table(.001), good, fine)
    assert not leads.passes(table(0), good, fine)
    assert not leads.passes(good, table(.04), fine)                            # not more than two margins of error
    assert leads.passes(good, good, table(0, -.02, -.02))
    assert not leads.passes(good, good, table(0, -.021)) and not leads.passes(good, good, table(0, 0, -.021))


@live
def test_the_running_lead_ends_at_the_final_score():
    s, games, *_ = live_season.season()
    assert len(s.lead) == len(s.pts) and (s.lead == 0).any() and np.abs(s.lead).max() < 90
    p = pd.read_parquet(LIVE / "possessions.parquet").rename(columns={"offense_team_id": "off", "points": "pts"})
    p["game"] = p.game_id.astype(int)
    p = p[p.game.isin(games.game)].sort_values(["game", "possession_number"], ignore_index=True)
    home = games.set_index("game").home
    after = (context.leads(p, home) + p.pts) * np.where(p.off == p.game.map(home), 1, -1)
    b = pd.read_csv(LIVE / "box.csv", usecols=["game_id", "team_id", "points"])
    b = b[b.game_id.isin(games.game)].assign(points=lambda t: np.where(t.team_id == t.game_id.map(home), 1, -1) * t.points).groupby("game_id").points.sum()
    assert (after.groupby(p.game).last() == b).all()


@live
def test_the_model_against_itself_gains_nothing(monkeypatch, tmp_path):
    """Runs the whole reading on games already played without looking at how the lever did on them."""
    saved, worths = pd.read_csv(leads.FILE), pd.read_csv(leads.WORTHS)
    past = [pd.read_parquet(f) for f in leads.PAST]
    twice = lambda t: pd.concat([t[t.version == leads.NOW], t[t.version == leads.NOW].assign(version=leads.NAME)])
    for name, t in (("FILE", saved), ("WORTHS", worths)):
        twice(t).to_csv(tmp_path / name, index=False)
        monkeypatch.setattr(leads, name, tmp_path / name)
    for i, t in enumerate(past):
        twice(t).to_parquet(tmp_path / f"{i}.parquet")
    monkeypatch.setattr(leads, "PAST", [tmp_path / "0.parquet", tmp_path / "1.parquet"])
    s, games, who, names, _ = live_season.season()
    day, known = context.dates(games.game.to_numpy(), 2026, LIVE), pd.read_csv(levers.KNOWN)
    monkeypatch.setattr(settings, "FRESH", str(day.max().date() + pd.Timedelta(days=1)))
    assert leads.follow(s, games, who, known, day) == ({}, 0)
    monkeypatch.setattr(settings, "FRESH", "2026-10-01")
    tables, n = leads.follow(s, games, who, known, day)
    assert n == len(games) and list(tables) == ["close", "all"]
    for now, ever in tables.values():
        assert now.gain.abs().max() < 1e-12 and ever.gain.abs().max() < 1e-12 and (now["give or take"] < 1e-12).all()
        assert now.set_index("group").n["beat box score"] > 0 and (ever.n > now.n).all()
    leads.show(tables, n, False)
