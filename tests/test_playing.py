"""Playing time and simulations: do they only look back, and do the made-up seasons add up?"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import live_season
import playing
import publish
import settings
import season_check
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


def test_a_team_nobody_is_known_to_play_for_isnt_made_up():
    with pytest.raises(SystemExit):
        simulate.strengths(squad([1]), games(range(4)), lambda p: np.zeros(len(p)), certain(.7), .9, 10, np.random.default_rng(0))


def test_wins_add_up_and_follow_the_bell_curve():
    rest = games(range(40))
    g = simulate.pairs(rest)
    assert (g.i == g.j).all() and g.day.is_monotonic_increasing and set(g.home) == {1, 2}
    S = {1: np.full((4000, 40), 5.0), 2: np.zeros((4000, 40))}
    home = simulate.play(g, S, 1.5, 0.0, 13.0, np.random.default_rng(0))
    w = simulate.tally(g, home, [1, 2])
    assert (w.sum(1) == 40).all() and np.allclose(home.mean(0), season_check.expected(g, pd.Series({1: 5.0, 2: 0.0}), 1.5, 13.0), atol=.03)      # game by game: over a season the home edge cancels
    wide = simulate.tally(g, simulate.play(g, S, 1.5, 4.0, 13.0, np.random.default_rng(0)), [1, 2])
    assert wide.std(0)[0] > 1.5 * w.std(0)[0]                                        # a team that is misjudged is misjudged all season


def test_scores_and_ranges_give_known_answers():
    r = np.random.default_rng(0)
    y = r.normal(size=3000)
    assert season_check.crps(r.normal(size=(2000, 3000)), y).mean() == pytest.approx(1 / np.sqrt(np.pi), abs=.02)
    whole = lambda *n: np.floor(r.normal(30, 5, n))
    assert season_check.inside(whole(2000, 3000), whole(3000)).mean() == pytest.approx(.8, abs=.02)
    assert season_check.inside(whole(2000, 3000), np.full(3000, 99)).max() == 0


def test_every_season_has_sixteen_playoff_teams():
    teams = np.array(sorted([*simulate.EAST, *range(1, 16)]))
    r = np.random.default_rng(0)
    wins = r.integers(10, 60, (500, 30)).astype(float)
    wins[:, 0] = 82
    seed = simulate.seeds(wins, np.full(30, 82), teams, r)
    top, made = simulate.playoffs(seed, {k: np.zeros((500, 3)) for k in teams}, teams, 1.5, 13.0, r)
    assert top.sum() == pytest.approx(12) and made.sum() == pytest.approx(16) and top[0] == made[0] == 1 and (made >= top).all()


def test_the_play_in_lets_the_better_team_through():
    teams, r = np.array(sorted([*simulate.EAST, *range(1, 16)])), np.random.default_rng(0)
    seed = [np.tile(side, (2000, 1)) for side in (np.arange(15), np.arange(15, 30))]
    S = {k: np.full((2000, 3), 200.0 if i in (7, 9) else 0.0) for i, k in enumerate(teams)}      # in the West, eighth and tenth are far better
    made = simulate.playoffs(seed, S, teams, 1.5, 13.0, r)[1]
    assert made[:15].tolist() == [1] * 6 + [0, 1, 0, 1] + [0] * 5
    assert made[21] > made[22] + .02 and made[22] > made[23] > made[24] > 0       # in the East only the home court differs


def test_a_postponed_game_and_a_missing_box_score_dont_spoil_what_is_known():
    g = games(range(0, 12, 2))
    b = box([(100 + i, t, 10 * t + p, 20.0, "") for i in (0, 2, 3) for t in (1, 2) for p in range(3)])       # 101 postponed, 104 played but not posted yet
    left = g.game.isin([101, 105]).to_numpy()
    now, coming = playing.as_of_now(g, left, b)
    assert 104 not in set(now.game) and now[now.team == 1].game.tolist() == [100, 102, 103, 101, 105] and now.game[coming].nunique() == 2
    t = simulate.ready(b, now, {}, coming)
    assert len(t) == 6 and (t.played == 1).all() and (t.season == 1).all() and (t.n == 3).all()                # everyone played all three games we have


def files(folder, played, lineup=lambda r, k, i: True):
    """Schedule and box scores of 30 teams over 24 days, with scores and box scores for the first `played` days only."""
    r, teams, S, B = np.random.default_rng(3), np.array(sorted([*simulate.EAST, *range(1, 16)])), [], []
    for d in range(24):
        for j, (h, a) in enumerate(r.permutation(teams).reshape(15, 2)):
            game, pts = 22000001 + 15 * d + j, r.integers(90, 130, 2) + [0, .5]
            S.append((f"{game:010d}", str((pd.Timestamp("2030-10-21") + pd.Timedelta(days=d)).date()), h, a, f"T{h}", f"T{a}", *(pts if d < played else (np.nan, np.nan))))
            for k in (h, a):
                for i in range(10):
                    on = r.random() < .8
                    if d < played:
                        B.append((game, k, 100 * (k % 1000) + i, f"{12 + 2 * i}:30" if on else np.nan, "" if on else "DND - Rest", 2))
    folder.mkdir()
    pd.DataFrame(S, columns=["game_id", "game_date", "home_team_id", "away_team_id", "home_team_abbreviation", "away_team_abbreviation", "home_pts", "away_pts"]).assign(home_team_name="H", away_team_name="A").to_parquet(folder / "schedule.parquet")
    pd.DataFrame(B, columns=["game_id", "team_id", "person_id", "minutes", "comment", "season_type_id"]).to_csv(folder / "box.csv", index=False)
    return folder


def test_a_past_season_and_the_one_being_played_go_the_same_way(tmp_path):
    """The start of week 2 of a whole season is the same as that season when only two weeks of it have been played."""
    whole, now = simulate.picture(2030, files(tmp_path / "whole", 24), week=2), simulate.picture(2030, files(tmp_path / "now", 14))
    pd.testing.assert_frame_equal(whole.t, now.t)
    pd.testing.assert_frame_equal(whole.g, now.g)
    assert (whole.won == now.won).all() and whole.won.sum() == 14 * 15 and len(whole.g) == 10 * 15
    r, c = np.random.default_rng, SimpleNamespace(off_by=2.0, sd=13.0)
    S = simulate.strengths(now.t, now.rest, lambda p: np.asarray(p) % 7 - 3.0, certain(.8), .9, 300, r(0))[0]
    o = simulate.outlook(now, S, 1.5, c, r(1))
    total = o.wins + now.won
    assert all((np.diff(np.take_along_axis(total, side, 1)) <= 0).all() for side in o.seed)       # wins so far count too
    assert (o.wins.sum(1) == 150).all() and simulate.playoffs(o.seed, S, now.teams, 1.5, 13.0, r(2))[1].sum() == pytest.approx(16)


def test_what_is_published_is_what_was_worked_out(tmp_path, monkeypatch):
    """The whole way from ratings to latest.json, on a made-up season in which every number can be checked against another."""
    folder, sd = files(tmp_path / "now", 14), 13.0
    b = playing.boxes(2030, folder)
    who = np.sort(b.player[b.played > 0].unique())
    table = pd.DataFrame({"player": who, "off": who % 7 - 2.0, "def": who % 5 * -.5, "before": 9.0, "poss": 200}).assign(name="N", team=0, now=lambda t: t["off"] + t["def"])
    now = table.set_index("player").now
    monkeypatch.setattr(settings, "TRACKED", 2030)
    with pytest.raises(SystemExit, match="Run src/season_check.py"):       # what was learned is for another season
        simulate.spreads()
    monkeypatch.setattr(simulate, "spreads", lambda: SimpleNamespace(lasting=.9, off_by=3.0, sd=sd))
    monkeypatch.setattr(simulate.today, "LIVE", folder)
    monkeypatch.setattr(simulate, "RUNS", 2000)
    monkeypatch.setattr(simulate, "learned", lambda y: certain(.8))
    monkeypatch.setattr(simulate, "now", lambda: SimpleNamespace(rating=lambda p: now.reindex(p).to_numpy(), edge=4.0, names=pd.Series("N", who), poss=pd.Series(100.0, who), day=pd.Timestamp("2030-11-03"), table=table))
    s = simulate.season()
    d = publish.results(s)
    assert publish.wrong({**d, "players": d["players"] * 1}) == [] and d["games"] == 14 * 15 and d["season"] == "2030-31"
    for p in d["players"]:
        assert (p["rating"], p["offense"], p["defense"], p["before_season"]) == (now[p["id"]], p["id"] % 7 - 2, p["id"] % 5 * -.5, 9)
        assert p["points_so_far"] == pytest.approx(p["rating"]) and p["points_season"] - p["points_so_far"] == pytest.approx(p["games_left"] * p["minutes"] * p["rating"] / 48, abs=.02)
        assert p["games_left"] == pytest.approx(8, abs=.4)
    raw = pd.read_parquet(folder / "schedule.parquet")[14 * 15:15 * 15]
    assert {(g["home"], g["away"]) for g in d["next_games"]} == set(zip(raw.home_team_abbreviation, raw.away_team_abbreviation)) and {g["day"] for g in d["next_games"]} == {"2030-11-04"}
    assert np.abs(s.home - norm.cdf(s.lead / sd)).max() < .06 and s.lead.mean() == pytest.approx(8, abs=1)      # two ways to the same chance
    next_up = publish.upcoming(s.x).index
    assert [g["home_wins"] for g in d["next_games"]] == pytest.approx(norm.cdf(s.lead[next_up] / sd), abs=.06)
    assert sum(t["top_six"] for t in d["teams"]) == pytest.approx(12, abs=.02)
    for t in d["teams"]:
        assert (t["conference"] == "East") == (int(t["team"][1:]) in simulate.EAST) and t["won"] + t["lost"] == 14 and 3 < t["high"] - t["low"] < 6 and t["low"] < t["wins"] < t["high"] and t["top_six"] <= t["playoffs"]


def test_a_game_being_played_is_counted_right(tmp_path):
    """One game small enough to count by hand: only its real possessions count, for the right side, and the play-in doesn't."""
    home, away, bench = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    rows = [(1, 700, 1, 2, 3, True, home + away), (1, 680, 2, 1, 2, True, away + home), (1, 660, 1, 2, 0, False, home + away),      # the third isn't a possession
            (2, 3, 2, 1, 2, True, away + home), (4, 500, 1, 2, 30, True, home + away), (4, 480, 2, 1, 0, True, bench)]              # a heave, and garbage time
    five = [f"{side}_player_{i}" for side in ("off", "def") for i in range(1, 6)]
    p = pd.DataFrame([(g, n, *r[:6], *r[6]) for g in ("0022600001", "0052600001") for n, r in enumerate(rows)],
                     columns=["game_id", "possession_number", "period", "start_seconds_remaining", "offense_team_id", "defense_team_id", "points", "count_as_possession", *five])
    p[::-1].to_parquet(tmp_path / "possessions.parquet")
    b = [(g, kind, team, side, who, "G" if who < 11 else None, points if who in (1, 6) else 0, "24:00", "A", f"B{who}") for g, kind in ((22600001, 2), (52600001, 5))
         for team, side, points, men in ((1, "home", 33, home + bench[5:]), (2, "away", 4, away + bench[:5])) for who in men]
    pd.DataFrame(b, columns=["game_id", "season_type_id", "team_id", "side", "person_id", "position", "points", "minutes", "first_name", "family_name"]).to_csv(tmp_path / "box.csv", index=False)
    s, games, who, names, dropped = live_season.season(2026, tmp_path)
    assert dropped == [] and games.to_numpy().tolist() == [[22600001, 1, 2]] and (who.seconds == 1440).all() and len(who) == 20 and names[7] == "A B7"
    assert s.pts.tolist() == [300, 200, 3000] and s.off.tolist() == [1, 2, 1] and s.home.tolist() == [1, -1, 1] and s.lead.tolist() == [0, -3, -1]
    assert s.players[s.o].tolist() == [home, away, home] and s.players[s.d].tolist() == [away, home, away]
    assert s.poss.tolist() == [3] * 10 and s.box_poss.tolist() == [2.0] * 10


def test_a_finished_team_keeps_its_place(tmp_path):
    x = simulate.picture(2030, files(tmp_path / "s", 23))
    level = simulate.last_lineup(x, lambda p: np.where(np.asarray(p) // 100 == x.teams[0] % 1000, 2.0, 0.0))
    assert len(level) == 30 and level[x.teams[0]] == pytest.approx(10) and level[x.teams[1]] == 0
    done = x.g.iloc[0][["home", "away"]].tolist()                                   # the last day without its first game
    x.rest = x.rest[~x.rest.team.isin(done)]
    x.g = simulate.pairs(x.rest)
    S = {k: np.full((200, 1), level[k]) for k in x.teams}
    o = simulate.outlook(x, S, 1.5, SimpleNamespace(off_by=0.0, sd=13.0), np.random.default_rng(0))
    assert (o.wins.sum(1) == 14).all() and (o.wins[:, np.isin(x.teams, done)] == 0).all() and o.seed[0].shape == (200, 15)


def test_seeds_go_by_share_of_games_won():
    teams = np.array(sorted([*simulate.EAST, *range(1, 16)]))
    games, wins = np.full(30, 72), np.tile(np.arange(20.0, 50.0), (50, 1))
    games[0], wins[:, 0] = 40, 30.0                                                  # fewer wins than most, but nearly unbeaten
    west, east = simulate.seeds(wins, games, teams, np.random.default_rng(0))[::-1]
    assert (west[:, 0] == 0).all() and (np.sort(east, axis=1) == np.arange(15, 30)).all()


def test_chances_that_are_right_have_a_slope_of_one():
    r = np.random.default_rng(0)
    t = pd.DataFrame({"season": np.repeat(np.arange(10), 400), "right": norm.cdf(r.normal(size=4000))})
    t = t.assign(flat=.5, bold=norm.cdf(2 * norm.ppf(t.right)), won=(r.random(4000) < t.right).astype(float))
    assert season_check.chances(t, "right", "flat", "won", 2000) and not season_check.chances(t, "bold", "right", "won", 2000)
