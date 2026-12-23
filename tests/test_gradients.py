"""Stage 15's test bench: are the speeds what they say, do the trees learn what is there, and does anything look ahead?"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gradients
import settings
from model import Options

real = pytest.mark.skipif(not (ROOT / "data" / "built" / "2018" / "plays.parquet").exists(), reason="needs the seasons built")
OPT = Options(.4, .8, True, 1, .5, 32000, True)


@pytest.fixture(scope="module")
def lab():
    return gradients.Daily(range(2016, 2020))


def league(n=60, seasons=4, rule=lambda X: 6. * (X[:, 0] > .3) * (X[:, 1] > .2), noise=0.0, seed=0):
    """Made-up seasons of lineups in which a rule about two of five facts decides what each player adds on offense."""
    r, out = np.random.default_rng(seed), []
    for _ in range(seasons):
        X, N = r.normal(size=(n, 5)), 40000
        five = np.argsort(r.random((N, n)), axis=1)[:, :10]
        L = np.zeros((N, 2 * n))
        L[np.arange(N)[:, None], five[:, :5]], L[np.arange(N)[:, None], n + five[:, 5:]] = 1, -1
        y = L[:, :n] @ rule(X) + r.normal(0, noise, N) if noise else L[:, :n] @ rule(X)
        L, y = L - L.mean(0), y - y.mean()
        out.append((X, L.T @ L, L.T @ y, rule(X)))
    return out


def test_trees_learn_a_rule_a_straight_line_cannot():
    *past, (X, _, _, true) = league(seasons=6, noise=60)
    out, gain = gradients.boost([t[:3] for t in past], X, [200])
    f = out[200][:, 0]
    F, y = np.concatenate([t[0] for t in past]), np.concatenate([t[3] for t in past])
    line = np.c_[np.ones(len(X)), X] @ np.linalg.lstsq(np.c_[np.ones(len(F)), F], y, rcond=None)[0]       # given the truth itself
    assert np.corrcoef(f, true)[0, 1] > np.corrcoef(line, true)[0, 1] + .05
    assert gain[:2].sum() > .9 * gain.sum()                              # and they find the two facts that matter


def test_trees_leave_noise_alone():
    past = league(rule=lambda X: 0 * X[:, 0], noise=120)
    out, _ = gradients.boost([t[:3] for t in past], past[0][0], [25])
    assert np.abs(out[25]).max() < 1


def test_a_tree_puts_players_where_it_was_grown():
    r = np.random.default_rng(0)
    B, g, h = r.integers(0, 8, (400, 3)), r.normal(0, 1e5, 400), np.full(400, 5000.)
    t = gradients.Tree(B, 8, g, h)
    values = t(B)
    for v in np.unique(values):
        at = values == v
        assert np.isclose(v, g[at].sum() / (h[at].sum() + settings.TREE_PULL)) and h[at].sum() >= settings.TREE_LEAF


def test_no_fading_gives_the_season_back_and_fast_fading_the_last_weeks():
    r = np.random.default_rng(0)
    box, poss, start = r.poisson(5, (6, 30, gradients.K)).astype(float), r.uniform(50, 100, (6, 30)), 7 * np.arange(6)
    tot, p = gradients.by_day(box, poss, start, np.full(gradients.K, 1e12))
    whole, every = box.sum(0), poss.sum(0)
    assert np.allclose(p, every) and np.allclose(tot, whole - whole.sum(0) / every.sum() * every[:, None])
    tot, p = gradients.by_day(box, poss, start, np.full(gradients.K, .1))
    assert np.allclose(tot / p[:, None], box[-1] / poss[-1][:, None] - box[-1].sum(0) / poss[-1].sum())


@real
def test_memory_is_the_sum_of_every_week_faded(lab):
    x, p = lab.levels(2018)
    k, gap, q, top = 1, None, 0.0, np.zeros(gradients.K)                 # one player by hand, 120 days
    who = np.searchsorted(lab.players, 203507)                           # Giannis Antetokounmpo
    for y in (2016, 2017):
        box, poss, start = lab.week[y]
        me = np.searchsorted(lab.season[y].players, 203507)
        league = box.sum((0, 1)) / poss.sum()
        for w in range(len(box)):
            if poss[w, me] > 0:
                fade = 1 if gap is None else .5 ** (min(start[w] - gap, settings.GAP_DAYS) / settings.MEMORY[k])
                top, q, gap = top * fade + box[w, me] - league * poss[w, me], q * fade + poss[w, me], start[w]
    end = .5 ** (min(lab.week[2017][2][-1] - gap, settings.GAP_DAYS) / settings.MEMORY[k])
    assert np.isclose(p[k, who], q * end) and np.allclose(x[k, who], top / q)


@real
def test_speeds_are_changes_and_do_not_show_playing_time(lab):
    s = lab.season[2018]
    for by in ("seasons", "days"):
        speed, more = lab.speeds(2019, by)
        F = gradients.even(np.c_[speed, more], lab.wide(2018, s.poss) + 1e-9)[lab.stat[2018]["where"]]
        assert np.allclose(np.average(F, axis=0, weights=s.poss), 0, atol=1e-6)
        assert np.abs([np.corrcoef(f, s.poss)[0, 1] for f in F.T]).max() < .3
    (a, n1), (b, n2), _ = lab.seasons(2019)
    i = np.flatnonzero((n1 > 0) & (n2 > 0))[0]
    n = n1[i] * n2[i] / (n1[i] + n2[i])
    assert np.allclose(lab.speeds(2019, "seasons")[0][i], (a[i] - b[i]) * n / (n + settings.BOX_PAD) * 100)


@real
def test_every_idea_moves_the_forecast_and_none_sees_its_own_season(lab):
    games, week, r = lab.season[2019].pts.copy(), lab.week[2019], np.random.default_rng(0)
    for name, how in gradients.IDEAS.items():
        how = {**how, "pull": 1e5} if "speed" in how else how
        plain = games - lab.change().backtest(OPT, [2019])[2019]["miss"]
        before = games - lab.change(**how).backtest(OPT, [2019])[2019]["miss"]
        assert np.abs(before - plain).max() > .01, name
        keep = {h: lab.stat[2019][h]["c"] for h in (0, 1, None)}
        lab.change(**how)
        lab.memory = {}
        for h in keep:
            lab.stat[2019][h]["c"] = r.normal(size=keep[h].shape)
        lab.season[2019].pts, lab.week[2019] = r.permutation(games), (week[0][::-1] * 2, week[1], week[2])
        after = lab.season[2019].pts - lab.backtest(OPT, [2019])[2019]["miss"]
        lab.season[2019].pts, lab.week[2019] = games, week
        for h in keep:
            lab.stat[2019][h]["c"] = keep[h]
        assert np.allclose(before, after), name


@real
def test_the_facts_for_trees_are_known_before_the_season(lab):
    coef = lab.change().backtest(OPT, [2018, 2019])
    T, games, week = 2019, lab.season[2019].pts, lab.week[2019]
    a = gradients.facts(lab, T, OPT, coef[T]["coef"])
    lab.memory, lab.season[2019].pts, lab.week[2019] = {}, games[::-1], (week[0] * 3, week[1], week[2])
    lab.change()
    b = gradients.facts(lab, T, OPT, coef[T]["coef"])
    lab.season[2019].pts, lab.week[2019] = games, week
    for k in a:
        assert np.array_equal(a[k][0], b[k][0]) and a[k][0].shape == (len(lab.season[T].players), len(a[k][1])) and np.isfinite(a[k][0]).all(), k
    moved = dict(zip(lab.season[T].players, a["who"][0][:, 5]))
    assert moved[202331] == 1 and moved[201939] == 0                     # Paul George went to the Clippers in 2019, Stephen Curry stayed
