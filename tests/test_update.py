"""Learning during the season: does it only look back, does it find real changes, and does it leave noise alone?"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import settings
import update
from ratings import STATS, Season, ridge

TEAMS, SQUAD, WEEKS, GAMES, LONG = 6, 8, 10, 12, 200         # a small league: games a week, possessions a game


def league(change=0.0, noise=120.0, seed=0, later=None):
    """A made-up season as a Run. `change` is how far players have moved from their forecast, `later` replaces the points
    from week 5 on."""
    r, n = np.random.default_rng(seed), WEEKS * GAMES * LONG
    game = np.repeat(np.arange(WEEKS * GAMES), LONG)
    pair = np.array([r.choice(TEAMS, 2, replace=False) for _ in range(WEEKS * GAMES)])[game]
    pair = np.where((np.arange(n) % 2 == 0)[:, None], pair, pair[:, ::-1])
    five = [np.argsort(r.random((n, SQUAD)), axis=1)[:, :5] + SQUAD * pair[:, [i]] for i in (0, 1)]
    m = TEAMS * SQUAD
    s = SimpleNamespace(y=0, game=game, home=np.ones(n), players=np.arange(m), o=five[0], d=five[1])
    true = r.normal(0, change, (m, 2)) if change else np.zeros((m, 2))
    miss = true[s.o, 0].sum(1) - true[s.d, 1].sum(1) + r.normal(0, noise, n)
    week = game // GAMES
    if later is not None:
        miss = np.where(week >= 5, later, miss)
    box, poss = [r.poisson(5, (m, len(STATS))).astype(float) for _ in range(WEEKS)], [np.full(m, 300.0)] * WEEKS
    if later is not None:
        box = [b if w < 5 else b * later for w, b in enumerate(box)]
    worths = np.linspace(-1, 1, len(STATS)), np.linspace(1, -1, len(STATS))
    return update.Run(s, week, pair[:, 0], pair[:, 1], miss, miss / 10, box, poss, np.zeros((m, 2)), worths), true


EVERY = update.How(4000, 8000, 1000, 3000, True, .95)


def test_a_week_is_forecast_only_from_the_weeks_before_it():
    (a, _), (b, _) = league(3), league(3, later=500.0)
    x, y = a.ahead_of(EVERY)[0], b.ahead_of(EVERY)[0]
    assert np.array_equal(x[a.week <= 5], y[a.week <= 5]) and not np.allclose(x[a.week > 5], y[a.week > 5])
    assert not x[a.week == 0].any()


def test_a_correction_is_plain_ridge_on_the_games_so_far():
    run, _ = league(3)
    how, m = update.How(4000, 8000), run.m
    for w, b in run.states(how):
        r = np.flatnonzero(run.week < w)
        X = Season.design(run.s, r)[:, np.r_[0, 2:2 * m + 2]]
        assert np.allclose(b[:, 0], ridge(X, run.miss[r], np.r_[0, np.full(m, 4000), np.full(m, 8000)])[1:], atol=1e-6)


def test_it_finds_real_changes_and_the_measure_does_not_reward_noise():
    how, gains = update.How(8000, 8000), {0.0: [], 4.0: []}
    for change in gains:
        for seed in range(6):
            run, true = league(change, seed=seed)
            rest = np.concatenate(run.ahead_of(how)[1])
            rms = lambda x: np.sqrt(np.average(x ** 2, weights=rest[:, 4]))
            gains[change].append(rms(rest[:, 0]) - rms(rest[:, 0] - rest[:, 1]))
            if change:
                b = list(run.states(how))[-1][1][:, 0]
                assert np.corrcoef(b[:run.m], true[:, 0])[0, 1] > .6
    assert np.mean(gains[0.0]) < 0 < np.mean(gains[4.0])


def test_box_score_news_is_what_differs_from_the_forecast():
    run, _ = league()
    tot, poss = sum(run.box), sum(run.poss)
    how = update.How(settle=1000)
    n = run.news(how, tot, poss)
    run.ahead = run.ahead + [5.0, 0.0]                                   # better forecasts for everyone alike change nothing
    assert np.allclose(run.news(how, tot, poss), n)
    run.ahead[0, 0] += 2                                                 # more was expected of him, so the same box score is worse news
    seen = poss[0] / (poss[0] + 1000)
    assert run.news(how, tot, poss)[0, 0] - n[0, 0] == pytest.approx(-2 * seen * (1 - 1 / run.m))


def test_shooting_luck_is_judged_by_who_shot():
    lines = pd.DataFrame({"game": [1, 1], "team": [7, 7], "player": [1, 2], "fg3m": [3, 0], "fg3x": [3, 2], "ftm": [0, 0], "ftx": [0, 0]})
    record = {"3": pd.DataFrame({"sum": [4000, 3000], "count": [10000, 10000]}, index=[1, 9]), "F": pd.DataFrame({"sum": [80, 70], "count": [100, 100]}, index=[1, 9])}
    tries = pd.DataFrame({"game": 1, "off": [7, 7], "3_made": [1, 0], "3_tried": [1, 1], "F_made": [0, 0], "F_tried": [0, 0]})
    star = (4000 + settings.SHOT_PAD["3"] * .35) / (10000 + settings.SHOT_PAD["3"])
    rate = (6 * star + 2 * .35) / 8                                      # player 2 has no record, so he counts as average
    assert np.allclose(update.lucky(lines, tries, record, 2.5), [250 * (1 - rate), -250 * rate])


def test_weeks_go_by_date_not_by_game_number(tmp_path):
    pd.DataFrame({"game_id": ["0022000001", "0022000002", "0022000003", "0012000001"], "game_date": ["2021-01-05", "2020-12-22", "2020-12-28", "2020-12-01"]}).to_parquet(tmp_path / "schedule.parquet")
    assert update.weeks(np.array([22000001, 22000002, 22000003]), 2020, tmp_path).tolist() == [2, 0, 1]
    with pytest.raises(AssertionError):
        update.weeks(np.array([22000009]), 2020, tmp_path)


def test_a_step_needs_two_margins_of_error():
    t = lambda regulars, outliers, games, sure=.02: pd.DataFrame({"group": ["all regulars", "outliers", "game margin"], "gain": [regulars, outliers, games], "give or take": sure})
    assert update.passes(t(.05, 0, 0), t(.001, 0, 0))
    assert not update.passes(t(.03, .1, .1), t(.1, .1, .1))
    assert not update.passes(t(.05, .1, -.01), t(.1, .1, .1)) and not update.passes(t(.05, .1, .1), t(.1, -.01, .1))


def test_todays_table_moves_from_the_saved_forecast():
    import today
    run, _ = league(4)
    v = pd.DataFrame({"player": [0, *range(1, run.m)], "off": 0.0, "def": 0.0, "home": 0.0})
    run.s.poss = np.bincount(run.s.o.ravel(), minlength=run.m) + np.bincount(run.s.d.ravel(), minlength=run.m)
    who = pd.DataFrame({"player": run.s.players, "team": run.s.players // SQUAD, "seconds": 1})
    still = today.table(run, update.How(1e12, 1e12), v, who, {})
    assert np.allclose(still[["off", "def", "now", "before"]], 0, atol=1e-3)
    t = today.table(run, update.How(8000, 8000), v, who, {}).set_index("player")
    b = list(run.states(update.How(8000, 8000)))[-1][1][:, 0]            # every game played so far counts
    assert np.allclose(t.off.sort_index() - t.off[0], b[:run.m] - b[0]) and np.allclose(t.now, t["off"] + t["def"])


def test_the_settings_saved_for_this_season_still_load():
    """The file is never remade, so a setting added to How later isn't in it and has to stay off."""
    import today
    assert today.how() == update.How(8000, 8000)
