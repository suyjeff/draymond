"""Stage 14's test bench: does it give our model back when nothing changes, does each change do what it says, and does it only look back?"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lessons
import settings
import update
from model import History, Options, guarding
from ratings import Season, ridge
from test_update import league

real = pytest.mark.skipif(not (ROOT / "data" / "built" / "2018" / "plays.parquet").exists(), reason="needs the seasons built")
OPT = Options(.4, .8, True, 1, .5, 32000, True)


@pytest.fixture(scope="module")
def lab():
    return lessons.Lab(range(2016, 2020))


def pairs(seed=1, n=300):
    """A made-up league where the best defenders are sent at the best scorers. Points per 100: scorers' and defenders' true worth."""
    r = np.random.default_rng(seed)
    score, stop, rows = r.normal(0, 8, n), r.normal(0, 4, n), []
    for a in range(n):
        p = np.exp(.6 * score[a] / 8 * stop[:] / 4)
        rows.append(pd.DataFrame({"scorer": a, "defender": r.choice(n, 60, p=p / p.sum(), replace=False), "poss": r.gamma(2, 25, 60)}))
    t = pd.concat(rows, ignore_index=True)
    t["points"] = t.poss * (25 + score[t.scorer] - stop[t.defender]) / 100 + r.normal(0, .55 * np.sqrt(t.poss))
    return t, stop


def test_rating_scorers_and_defenders_together_finds_the_better_defenders():
    P = np.arange(300)
    for seed in range(5):
        t, stop = pairs(seed)
        one, both = lessons.saved(t, P, "points")[:, 1], lessons.each_other(t, P)[:, 1]
        assert np.corrcoef(both, stop)[0, 1] > np.corrcoef(one, stop)[0, 1], seed


def test_an_earlier_season_counts_as_much_as_it_is_told_to():
    (t, stop), (u, _), P = pairs(1), pairs(1), np.arange(300)
    now = lessons.each_other(t, P)
    assert np.allclose(lessons.each_other(t, P, [(u, 1e-12)]), now)      # worth nothing, it changes nothing
    same, _ = pairs(1)
    far = lambda count: np.abs(lessons.each_other(t, P, [(u.assign(points=u.points[::-1].to_numpy()), count)]) - now).max()
    assert far(.1) < far(.5) < far(1.0) and same.equals(t)


def test_the_new_facts_are_against_the_league_and_do_not_show_playing_time():
    t, _ = pairs()
    P, n = np.arange(300), t.groupby("defender").poss.sum().reindex(np.arange(300), fill_value=0)
    m = t.groupby("scorer").poss.sum().reindex(P, fill_value=0)
    for past in ((), [(pairs(2)[0], .5)]):
        E = lessons.each_other(t.assign(points=t.points + 5), P, past)
        for x, w in ((E[:, 0], n), (E[:, 2], m)):
            assert abs(np.sum(x * (w + settings.BOX_PAD))) < 1e-6        # before the pull, the league adds up to 0


def test_rating_them_together_is_plain_ridge():
    t, _ = pairs(n=80)
    X = np.zeros((len(t), 160))
    X[np.arange(len(t)), t.scorer], X[np.arange(len(t)), 80 + t.defender] = 1, 1
    w, y = t.poss.to_numpy(), t.points / t.poss - t.points.sum() / t.poss.sum()
    want = np.linalg.solve(X.T @ (X * w[:, None]) + settings.BOX_PAD * np.eye(160), X.T @ (w * y)) * 100
    n = np.bincount(t.defender, w, 80)
    level = n @ want[80:] / n.sum()
    assert np.allclose(lessons.each_other(t, np.arange(80))[:, 1], level * n / (n + settings.BOX_PAD) - want[80:])


def test_the_points_version_of_saved_is_the_models_own():
    t, _ = pairs()
    assert np.allclose(lessons.saved(t, np.arange(300), "points"), guarding(t, np.arange(300)))


@real
def test_playing_time_is_what_the_possessions_say(lab):
    s = lab.season[2019]
    p, at = 201950, np.searchsorted(s.players, 201950)                   # Jrue Holiday
    mine = (s.o == at).any(1) | (s.d == at).any(1)
    per_game, every = mine.sum() / len(np.unique(s.game[mine])), pd.Series(s.poss, s.players)
    games = pd.concat([pd.DataFrame({"game": s.game, "player": x}) for x in np.c_[s.o, s.d].T]).drop_duplicates().player.value_counts().reindex(range(len(s.players))).to_numpy()
    level = np.average(s.poss / games, weights=s.poss)
    assert np.isclose(lessons.playing_time(s, None, "trusted")[at], (per_game - level) * every[p] / (every[p] + settings.BOX_PAD))
    whole = lessons.playing_time(s, None, "played")
    assert np.isclose(np.average(whole, weights=s.poss), 0) and np.isclose(whole[at] - whole[0], (s.poss[at] - s.poss[0]) / (len(np.unique(s.game)) / 15))


@real
def test_nothing_changed_gives_the_model_back(lab):
    want = History(range(2016, 2020)).backtest(OPT, [2018, 2019])
    for how in ({}, dict(credit=1e-12), dict(team=1e13), {}):            # no change, then changes too small to matter, then back again
        got = lab.change(**how).backtest(OPT, [2018, 2019])
        for T in want:
            assert np.allclose(got[T]["miss"], want[T]["miss"], atol=1e-5), how


@real
def test_every_idea_moves_the_forecast_and_none_sees_its_own_season(lab):
    games = lab.season[2019].pts.copy()
    r = np.random.default_rng(0)
    for name, how in {**lessons.IDEAS, "trusted": dict(time="trusted"), "played": dict(time="played")}.items():
        if not isinstance(how, dict):
            continue
        plain = games - lab.change().backtest(OPT, [2019])[2019]["miss"]
        before = games - lab.change(**how).backtest(OPT, [2019])[2019]["miss"]
        assert np.abs(before - plain).max() > .01, name
        keep = {h: lab.stat[2019][h]["c"] for h in (0, 1, None)}
        lab.kept = {k: v for k, v in lab.kept.items() if isinstance(k, tuple) and k[0] in ("bio", "around", "credit", "time")}
        for h in keep:
            lab.stat[2019][h]["c"] = r.normal(size=keep[h].shape)
        lab.season[2019].pts = r.permutation(games)
        after = lab.season[2019].pts - lab.backtest(OPT, [2019])[2019]["miss"]
        lab.season[2019].pts = games
        for h in keep:
            lab.stat[2019][h]["c"] = keep[h]
        assert np.allclose(before, after), name


@real
def test_credit_goes_to_whoever_guards_the_busy_scorer(lab):
    w = lab.credit(2019)
    assert np.allclose(w.mean(1), 1) and (w >= 0).all()
    s = lab.season[2019]
    share = pd.Series(np.bincount(s.d.ravel(), w.ravel()) / np.maximum(np.bincount(s.d.ravel()), 1), s.players)
    assert share[201950] > 1.1 > .9 > share[201959]                      # Jrue Holiday, and Taj Gibson
    assert (lab.credit(2016) == 1).all()                                 # before the matchup files, everyone counts the same


@real
def test_joint_weights_are_the_fit_of_facts_and_players_at_once(lab):
    """The short way in _weights against one big regression with a column for every fact and every player."""
    lab.change(joint=True)
    opt, s, F = replace(OPT, luck_off=0, luck_def=0), lab.season[2016], []
    A, c, m = 0, 0, len(s.players)
    k = lab.evidence(2016, 0, opt).shape[1]
    big = np.zeros((2 * k + 4 * m,) * 2)
    rhs = np.zeros(2 * k + 4 * m)
    for h in (0, 1):
        E, p, at = lab.evidence(2016, 1 - h, opt), lab.stat[2016][h], 2 * k + 2 * m * h
        B = np.zeros((2 * m, 2 * k))
        B[:m, :k], B[m:, k:] = E, E
        big[:2 * k, :2 * k] += B.T @ p["A"] @ B
        big[:2 * k, at:at + 2 * m] = B.T @ p["A"]
        big[at:at + 2 * m, :2 * k] = p["A"] @ B
        big[at:at + 2 * m, at:at + 2 * m] = p["A"] + np.diag(np.r_[np.full(m, opt.pull_off), np.full(m, opt.pull_def)])
        rhs[:2 * k] += B.T @ p["c"][:, 0]
        rhs[at:at + 2 * m] = p["c"][:, 0]
    big[np.arange(2 * k), np.arange(2 * k)] += 1
    want = np.linalg.solve(big, rhs)[:2 * k]
    assert np.allclose(np.r_[lab._weights(2016, opt)], want)


def test_an_unsure_correction_is_ridge_with_a_pull_for_each_player():
    run, _ = league(3)
    m = run.m
    run.before = np.where(np.arange(m) % 3, np.arange(m) * 500., 0)
    looser = 1 + 2 * settings.UNSEEN / (settings.UNSEEN + run.before)
    assert looser.max() == 3                                             # someone never seen
    *_, (w, b) = run.states(update.How(4000, 8000, unsure=2))
    X = Season.design(run.s)[:, np.r_[0, 2:2 * m + 2]]
    assert np.allclose(b[:, 0], ridge(X, run.miss, np.r_[0, 4000 / looser, 8000 / looser])[1:], atol=1e-6)
