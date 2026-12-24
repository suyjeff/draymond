"""Playing time and simulations: do they only look back, and do the made-up seasons add up?"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import playing
import settings
import simulate


def games(days):
    """Teams 1 and 2 meet on every day given, at home in turn."""
    rows = [(100 + i, t, pd.Timestamp("2020-01-01") + pd.Timedelta(days=d), (i + t) % 2 == 1, i, 0.0) for i, d in enumerate(days) for t in (1, 2)]
    return pd.DataFrame(rows, columns=["game", "team", "day", "home", "n", "tired"]).sort_values(["team", "n"], ignore_index=True)


def box(rows):
    return pd.DataFrame(rows, columns=["game", "team", "player", "played", "why"])


def test_reasons_are_read_from_old_and_new_wordings():
    said = {"DNP - Coach's Decision": "coach", "DND - Back Spasms": "hurt", "DND - Injury/Illness": "hurt", "DND - Rest": "rest", "NWT - Personal Reasons": "other", "DNP_LEAGUE_SUSPENSION": "other", np.nan: "coach"}
    assert {k: playing.reason(k) for k in said} == said


def test_usual_minutes_fade_and_start_from_last_season():
    b = box([(1, 1, 5, 30.0, ""), (2, 1, 5, 10.0, ""), (2, 1, 6, 20.0, "")])
    k, half = settings.USUAL, .5 ** .5
    assert np.allclose(playing.average(b, {5: 22.0}, 2), [(30 + 22 * k) / (1 + k), (30 * half + 10 + 22 * k) / (half + 1 + k), (20 + settings.DEBUT * k) / (1 + k)])


def test_a_row_knows_only_earlier_days():
    g = games(range(0, 12, 2))
    r = np.random.default_rng(0)
    b = box([(100 + i, t, 10 * t + p, float(r.integers(0, 2) * 20), "hurt") for i in range(6) for t in (1, 2) for p in range(4)])
    full = playing.table(b, g, {})
    changed = b.assign(played=np.where(b.game >= 104, 48.0 - b.played, b.played))
    now = playing.table(changed, g, {})
    early, facts = full.n <= 4, [c for c in full if c != "minutes_played"]        # game 104 is the first one changed, and its row can't know
    pd.testing.assert_frame_equal(full.loc[early, facts], now.loc[early, facts])
    assert not full.loc[~early, facts].equals(now.loc[~early, facts])
    cut = playing.table(b[b.game < 104], g[g.n <= 4], {})                         # and it is the same when the later games don't exist yet
    a, c = (x[(x.n == 4) & x.known].reset_index(drop=True)[facts] for x in (full, cut))
    pd.testing.assert_frame_equal(a, c)


def test_a_traded_player_leaves_and_a_missing_one_stays():
    g = games(range(5))
    b = box([(100, 1, 5, 30.0, ""), (100, 1, 6, 30.0, ""), (102, 2, 5, 30.0, "")])
    t = playing.table(b, g, {}).set_index(["team", "player", "n"])
    assert t.known[1, 5, 1] and t.known[1, 5, 2] and (1, 5, 3) not in t.index       # his old team can't know on the day itself
    assert not t.known[2, 5, 2] and t.known[2, 5, 3]
    assert t.run[1, 6, 4] == pytest.approx(np.log1p(3)) and t["away"][1, 6, 4] == 1


def certain(chance):
    """Weights that give everyone the same chance in every game."""
    w = np.zeros((len(settings.AHEAD), len(playing.FACTS)))
    w[:, 0] = norm.ppf(chance)
    return 20, w


def squad(teams, men=12):
    t = pd.DataFrame([(k, 100 * k + i, 0, 10.0 + i) for k in teams for i in range(men)], columns=["team", "player", "n", "usual_20"])
    return t.assign(**{c: 0.0 for c in ("played", "few", "many", "season", "run", "hurt", "rest", "away", "new", "tired")})


def test_strength_is_minutes_times_rating_and_absences_last():
    rest, t = games(range(40)), squad([1, 2])
    rating = lambda p: np.where(np.asarray(p) < 200, 2.0, -1.0)                      # everyone alike, so who plays can't matter
    S, n, minutes = simulate.strengths(t, rest, rating, certain(.7), .9, 400, np.random.default_rng(0))
    assert np.allclose(S[1], 10) and np.allclose(S[2], -5) and np.allclose([minutes[:12].sum(), minutes[12:].sum()], 240)
    assert abs(n.mean() / 40 - .7) < .02
    loose = simulate.strengths(t, rest, rating, certain(.7), 0.0, 400, np.random.default_rng(0))[1]
    assert n.std(1).mean() > 2 * loose.std(1).mean()


def test_wins_add_up_and_follow_the_bell_curve():
    rest = games(range(40))
    g = simulate.pairs(rest)
    assert (g.i == g.j).all() and g.day.is_monotonic_increasing and set(g.home) == {1, 2}
    S = {1: np.full((4000, 40), 5.0), 2: np.zeros((4000, 40))}
    home = simulate.play(g, S, 1.5, 0.0, 13.0, np.random.default_rng(0))
    w = simulate.tally(g, home, [1, 2])
    assert (w.sum(1) == 40).all() and np.allclose(w.mean(0), simulate.expected(g, pd.Series({1: 5.0, 2: 0.0}), 1.5, 13.0, [1, 2]), atol=.2)
    wide = simulate.tally(g, simulate.play(g, S, 1.5, 4.0, 13.0, np.random.default_rng(0)), [1, 2])
    assert wide.std(0)[0] > 1.5 * w.std(0)[0]                                        # a team that is misjudged is misjudged all season


def test_scores_and_ranges_give_known_answers():
    r = np.random.default_rng(0)
    y = r.normal(size=3000)
    assert simulate.crps(r.normal(size=(2000, 3000)), y).mean() == pytest.approx(1 / np.sqrt(np.pi), abs=.02)
    whole = lambda *n: np.floor(r.normal(30, 5, n))
    assert simulate.inside(whole(2000, 3000), whole(3000)).mean() == pytest.approx(.8, abs=.02)
    assert simulate.inside(whole(2000, 3000), np.full(3000, 99)).max() == 0


def test_every_season_has_sixteen_playoff_teams():
    teams = np.array(sorted([*simulate.EAST, *range(1, 16)]))
    r = np.random.default_rng(0)
    wins = r.integers(10, 60, (500, 30)).astype(float)
    wins[:, 0] = 82
    top, made = simulate.playoffs(wins, {k: np.zeros((500, 3)) for k in teams}, teams, 1.5, 13.0, r)
    assert top.sum() == pytest.approx(12) and made.sum() == pytest.approx(16) and top[0] == made[0] == 1 and (made >= top).all()


def test_a_postponed_game_and_a_missing_box_score_dont_spoil_what_is_known():
    g = games(range(0, 12, 2))
    b = box([(100 + i, t, 10 * t + p, 20.0, "") for i in (0, 2, 3) for t in (1, 2) for p in range(3)])       # 101 postponed, 104 played but not posted yet
    left = g.game.isin([101, 105]).to_numpy()
    now, coming = playing.as_of_now(g, left, b)
    assert 104 not in set(now.game) and now[now.team == 1].game.tolist() == [100, 102, 103, 101, 105] and now.game[coming].nunique() == 2
    t = simulate.ready(b, now, {}, coming)
    assert len(t) == 6 and (t.played == 1).all() and (t.season == 1).all() and (t.n == 3).all()                # everyone played all three games we have


def test_a_finished_team_keeps_its_place():
    teams = np.array(sorted([*simulate.EAST, *range(1, 16)]))
    S = {k: np.zeros((200, 2)) for k in teams[6:]}
    full = simulate.everyone(S, pd.Series(3.0, teams), teams)
    assert list(full) == list(teams) and (full[teams[0]] == 3).all() and full[teams[0]].shape == (200, 1)
    wins = np.tile(np.arange(30.0), (200, 1))
    assert simulate.playoffs(wins, full, teams, 1.5, 13.0, np.random.default_rng(0))[1].sum() == pytest.approx(16)
    g = simulate.pairs(games(range(2)).replace({"team": {1: teams[6], 2: teams[7]}}))
    assert simulate.tally(g, simulate.play(g, full, 1.5, 3.0, 13.0, np.random.default_rng(0)), teams).sum(1).tolist() == [2] * 200
