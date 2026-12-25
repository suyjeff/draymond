"""Learning during the season: does it only look back, does it find real changes, and does it leave noise alone?"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import update
from ratings import Season, ridge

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
    return update.Run(s, week, miss), true


def test_a_week_is_forecast_only_from_the_weeks_before_it():
    (a, _), (b, _) = league(3), league(3, later=500.0)
    x, y = (run.ahead(update.How(4000, 8000)) for run in (a, b))
    assert np.array_equal(x[a.week <= 5], y[a.week <= 5]) and not np.allclose(x[a.week > 5], y[a.week > 5])
    assert not x[a.week == 0].any()


def test_a_correction_is_plain_ridge_on_the_games_so_far():
    run, _ = league(3)
    how, m = update.How(4000, 8000), run.m
    for w, b in run.states(how):
        r = np.flatnonzero(run.week < w)
        X = Season.design(run.s, r)[:, np.r_[0, 2:2 * m + 2]]
        assert np.allclose(b, ridge(X, run.miss[r], np.r_[0, np.full(m, 4000), np.full(m, 8000)])[1:], atol=1e-6)


def test_it_finds_real_changes():
    run, true = league(4.0)
    b = list(run.states(update.How(8000, 8000)))[-1][1]
    assert np.corrcoef(b[:run.m], true[:, 0])[0, 1] > .6


def test_weeks_go_by_date_not_by_game_number(tmp_path):
    pd.DataFrame({"game_id": ["0022000001", "0022000002", "0022000003", "0012000001"], "game_date": ["2021-01-05", "2020-12-22", "2020-12-28", "2020-12-01"]}).to_parquet(tmp_path / "schedule.parquet")
    assert update.weeks(np.array([22000001, 22000002, 22000003]), 2020, tmp_path).tolist() == [2, 0, 1]
    with pytest.raises(AssertionError):
        update.weeks(np.array([22000009]), 2020, tmp_path)


def test_todays_table_moves_from_the_saved_forecast():
    import today
    run, _ = league(4)
    v = pd.DataFrame({"player": [0, *range(1, run.m)], "off": 0.0, "def": 0.0, "home": 0.0})
    run.s.poss = np.bincount(run.s.o.ravel(), minlength=run.m) + np.bincount(run.s.d.ravel(), minlength=run.m)
    who = pd.DataFrame({"player": run.s.players, "team": run.s.players // SQUAD, "seconds": 1})
    still = today.table(run, update.How(1e12, 1e12), v, who, {})
    assert np.allclose(still[["off", "def", "now", "before"]], 0, atol=1e-3)
    t = today.table(run, update.How(8000, 8000), v, who, {}).set_index("player")
    b = list(run.states(update.How(8000, 8000)))[-1][1]            # every game played so far counts
    assert np.allclose(t.off.sort_index() - t.off[0], b[:run.m] - b[0]) and np.allclose(t.now, t["off"] + t["def"])


def test_the_settings_saved_for_this_season_still_load():
    import today
    assert today.how() == update.How(8000, 8000)


def test_every_season_has_the_settings_the_test_chose():
    assert [update.chosen(T) for T in (2014, 2015, 2017, 2023, 2030)] == [update.How(8000, 4000)] * 2 + [update.How(8000, 8000)] * 3
