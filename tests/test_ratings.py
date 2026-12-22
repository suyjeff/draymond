"""Does RAPM find the right answer when we know it? A made-up league with real or random lineups."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import forecast
import settings
from ratings import Season, box_weights, rapm, ridge


def league(n_players=60, n=40000, seed=1):
    """Random lineups, so nobody is stuck to a teammate."""
    r = np.random.default_rng(seed)
    ten = np.argsort(r.random((n, n_players)), axis=1)[:, :10]
    s = SimpleNamespace(players=np.arange(n_players), o=ten[:, :5], d=ten[:, 5:], home=r.choice([-1.0, 1.0], n), half=r.integers(0, 2, n))
    s.design = lambda rows=slice(None): Season.design(s, rows)
    return s, r


def scoring(s, off, dfn, avg=110.0, edge=1.5):
    return avg + edge * s.home + off[s.o].sum(1) - dfn[s.d].sum(1)


def centered(x):
    return x - x.mean()


def test_exact_recovery_without_noise():
    s, r = league()
    off, dfn = r.normal(0, 2, 60), r.normal(0, 1.5, 60)
    s.pts = scoring(s, off, dfn)
    avg, edge, o, d = rapm(s, (1e-6, 1e-6))
    assert np.allclose(centered(o), centered(off), atol=1e-3) and np.allclose(centered(d), centered(dfn), atol=1e-3)
    assert abs(edge - 1.5) < 1e-6


def test_ridge_stays_at_the_prior_without_evidence_and_leaves_it_with_enough():
    X, y = np.eye(1), np.array([10.0])
    assert abs(ridge(X, y, np.array([1e9]), np.array([4.0]))[0] - 4) < 1e-6
    assert abs(ridge(X, y, np.array([1e-9]), np.array([4.0]))[0] - 10) < 1e-6


def test_box_weights_find_the_stats_that_matter():
    s, r = league(n=60000)
    F = r.normal(0, 1, (60, 13))
    s.rates = lambda halves=(0, 1), pad=0.0: F
    w = np.zeros(13); w[[2, 8]] = [2.0, 1.0]
    s.pts = scoring(s, F @ w, F @ -w)
    wo, wd = box_weights([s], pad=0)
    assert np.allclose(wo, w, atol=.01) and np.allclose(wd, -w, atol=.01)


@pytest.mark.skipif(not (ROOT / "data" / "built" / "2015").exists(), reason="needs 2015-16 built")
def test_known_answers_on_a_real_schedule():
    """Real 2015-16 lineups, made-up talent, realistic luck: estimates should be honest about what they know."""
    s = Season(2015)
    r = np.random.default_rng(7)
    m, sd = len(s.players), (1.6, 1.2)
    off, dfn = r.normal(0, sd[0], m), r.normal(0, sd[1], m)
    noise = s.pts.std()
    s.pts = scoring(s, off, dfn) + r.normal(0, noise, len(s.pts))
    lam = (noise ** 2 / sd[0] ** 2, noise ** 2 / sd[1] ** 2)             # the right penalty when talent is known to spread this much
    _, _, o, d = rapm(s, lam)
    X = s.design()
    A = (X.T @ X).toarray()
    A[np.diag_indices_from(A)] += np.r_[0, 0, np.full(m, lam[0]), np.full(m, lam[1])]
    V = noise ** 2 * np.linalg.inv(A)[2:, 2:]                            # how uncertain each rating should be
    se = np.sqrt(np.diag(V))
    truth, est = np.r_[off, dfn], np.r_[o, d]
    assert .74 < (np.abs(truth - est) < 1.2816 * se).mean() < .86        # 80% ranges hold about 80% of the time
    assert .85 < np.polyfit(est, truth, 1)[0] < 1.15                     # a rating of +2 really means about +2
    played = s.poss > 4000
    i = np.arange(m)
    left = (V[i, i] + V[i + m, i + m] + 2 * V[i, i + m])[played].mean()  # uncertainty that remains in offense + defense
    best = np.sqrt(1 - left / (sd[0] ** 2 + sd[1] ** 2))                 # the closest to the truth one season allows
    got = np.corrcoef((off + dfn)[played], (o + d)[played])[0, 1]
    print(f"correlation with the truth: {got:.2f}, best possible {best:.2f}")
    assert abs(got - best) < .1


def test_final_exam_seasons_are_off_limits():
    assert not set(settings.EXAM) & (set(settings.TUNE) | set(settings.FORECAST))
    with pytest.raises(SystemExit):
        forecast.target(settings.EXAM[0])


def test_forecast_learns_only_from_earlier_seasons(monkeypatch):
    """Scramble the target season's scoring: the ratings and what carries over must not move."""
    def tiny(y, seed=0):
        s, r = league(n=4000, seed=y)
        s.y, s.game, s.poss = y, np.repeat(np.arange(40), 100), np.full(60, 5000)
        s.rates = lambda halves=(0, 1), pad=0.0: np.random.default_rng(y).normal(0, 1, (60, 13))
        s.pts = np.random.default_rng(y + seed).normal(110, 100, 4000)
        return s
    monkeypatch.setattr(forecast, "teams", lambda y: pd.Series({p: {1} for p in range(60)}))
    out = []
    for seed in (0, 999):
        monkeypatch.setattr(forecast, "Season", lambda y, seed=seed: tiny(y, seed if y == 2015 else 0))
        out.append(forecast.target(2015))
    for m in ("rapm", "box", "blend"):
        assert np.allclose(out[0][2][m], out[1][2][m])
    assert np.allclose(out[0][1].gap, out[1][1].gap)


def test_margin_of_error_counts_teams_not_games():
    """One lucky team can't look like proof: 82 copies of the same miss are one piece of evidence."""
    r = np.random.default_rng(3)
    team = np.repeat(np.arange(30), 40)
    shared = r.normal(0, 1, 30)[team]                                   # each team is misjudged by its own amount
    t = pd.DataFrame({"season": 2015, "team": team, "a": 10 + shared, "b": 10.0})
    alone = t.assign(team=np.arange(len(t)))
    _, by_team = forecast.spread(t, "b", "a", ["team"], reps=400)
    _, by_game = forecast.spread(alone, "b", "a", ["team"], reps=400)
    assert by_team > 4 * by_game                                        # 40 games per team: about sqrt(40) too confident
