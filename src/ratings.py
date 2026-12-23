"""The three baseline ratings, all in points per 100 possessions compared with an average player.

rapm   Regularized adjusted plus-minus: ridge regression on who was on the floor, pulled toward zero.
       Method as described by Squared Statistics:
       https://squared2020.com/2017/09/18/deep-dive-on-regularized-adjusted-plus-minus-i-introductory-example/
box    Box-score rating: weights on per-100 box-score stats. The idea follows Basketball-Reference's BPM 2.0
       (https://www.basketball-reference.com/about/bpm2.html), but simpler: no position, role or team
       adjustment, and the weights are our own.
blend  RAPM pulled toward the box rating instead of toward zero. BPM's page describes its own training
       target as RAPM with a prior; here the prior is the box rating.

Every rating has an offensive and a defensive part. Positive is good for both.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
OFF, DEF = [f"o{i}" for i in range(1, 6)], [f"d{i}" for i in range(1, 6)]
STATS = {"fg2m": "2s made", "fg2x": "2s missed", "fg3m": "3s made", "fg3x": "3s missed", "ftm": "free throws made", "ftx": "free throws missed",
         "orb": "offensive rebounds", "drb": "defensive rebounds", "ast": "assists", "stl": "steals", "blk": "blocks", "tov": "turnovers", "pf": "fouls"}

SHOOTING = {"two-point %": ("twos tried", "fg2m", "fg2x"), "three-point %": ("threes tried", "fg3m", "fg3x"), "free-throw %": ("free throws tried", "ftm", "ftx")}


def box_lines(b):
    """The box-score columns we use, from the league's player box scores."""
    return pd.DataFrame({
        "fg2m": b.field_goals_made - b.three_pointers_made, "fg3m": b.three_pointers_made, "ftm": b.free_throws_made,
        "fg2x": b.field_goals_attempted - b.three_pointers_attempted - (b.field_goals_made - b.three_pointers_made),
        "fg3x": b.three_pointers_attempted - b.three_pointers_made, "ftx": b.free_throws_attempted - b.free_throws_made,
        "orb": b.rebounds_offensive, "drb": b.rebounds_defensive, "ast": b.assists, "stl": b.steals, "blk": b.blocks, "tov": b.turnovers, "pf": b.fouls_personal,
    })[list(STATS)].fillna(0)


class Season:
    """One season's usable possessions, plus each player's box-score totals split into two halves."""

    def __init__(self, y, root=ROOT):
        pos = pd.read_parquet(root / "data" / "built" / str(y) / "possessions.parquet")
        gm = pd.read_parquet(root / "data" / "built" / str(y) / "games.parquet")
        pos = pos[~pos.tech & ~pos.garbage & ~pos.heave]
        home = pos.game.map(gm.set_index("game").home).to_numpy()
        self.y, self.game = y, pos.game.to_numpy()
        self.home = np.where(pos.off.to_numpy() == home, 1.0, -1.0)     # +1 when the home team has the ball
        self.pts = pos.pts.to_numpy(float) * 100
        both = pos[OFF + DEF].to_numpy()
        self.players, code = np.unique(both, return_inverse=True)
        code = code.reshape(both.shape)
        self.o, self.d = code[:, :5], code[:, 5:]
        order = {g: i for i, g in enumerate(np.unique(self.game))}
        self.half = np.array([order[g] % 2 for g in self.game])
        n = len(self.players)
        self.poss = np.bincount(self.o.ravel(), minlength=n) + np.bincount(self.d.ravel(), minlength=n)
        self._box(y, root, order)

    def _box(self, y, root, order):
        b = pd.read_csv(root / "data" / "raw" / str(y) / "box.csv", low_memory=False)
        b = b[(b.season_type_id == 2) & b.game_id.isin(order)]
        s = box_lines(b)
        # The box score covers whole games, garbage time included, so its possessions have to as well.
        full = pd.read_parquet(root / "data" / "built" / str(y) / "possessions.parquet", columns=["game", "tech"] + OFF + DEF)
        full = full[~full.tech]
        long = pd.DataFrame({"player": full[OFF + DEF].to_numpy().ravel(), "half": np.repeat(full.game.map(order).to_numpy() % 2, 10)})
        self.box, self.box_poss = [], []
        for h in (0, 1):
            keep = (b.game_id.map(order) % 2 == h).to_numpy()
            self.box.append(s[keep].groupby(b.person_id[keep]).sum().reindex(self.players, fill_value=0).to_numpy(float))
            self.box_poss.append(long.player[long.half == h].value_counts().reindex(self.players, fill_value=0).to_numpy(float) / 2)

    def rates(self, halves=(0, 1), pad=0.0):
        """Per-100 stats compared with the league. `pad` adds that many possessions of average play."""
        tot, poss = sum(self.box[h] for h in halves), sum(self.box_poss[h] for h in halves)
        league = tot.sum(0) / poss.sum()
        return (tot - league * poss[:, None]) / np.maximum(poss + pad, 1)[:, None] * 100

    def design(self, rows=slice(None)):
        """Columns: average scoring, home edge, every player's offense, every player's defense."""
        o, d = self.o[rows], self.d[rows]
        n, m = len(o), len(self.players)
        r = np.repeat(np.arange(n), 5)
        lineup = sparse.csr_matrix((np.r_[np.ones(5 * n), -np.ones(5 * n)], (np.r_[r, r], np.r_[o.ravel(), d.ravel() + m])), shape=(n, 2 * m))
        return sparse.hstack([np.ones((n, 1)), self.home[rows][:, None], lineup], format="csr")


def ridge(X, y, penalty, prior=None):
    """Minimize squared error + penalty * (b - prior)^2, with a penalty for each column."""
    prior = np.zeros(X.shape[1]) if prior is None else prior
    A = (X.T @ X).toarray() if sparse.issparse(X) else X.T @ X
    A[np.diag_indices_from(A)] += penalty
    return prior + np.linalg.solve(A, X.T @ (y - X @ prior))


def rapm(s, lam, prior=None, rows=slice(None)):
    """lam = (offense, defense). Returns (scoring average, home edge, offense, defense)."""
    m = len(s.players)
    pen = np.r_[0, 0, np.full(m, lam[0]), np.full(m, lam[1])]
    b = ridge(s.design(rows), s.pts[rows], pen, None if prior is None else np.r_[0, 0, prior[0], prior[1]])
    return b[0], b[1], b[2:2 + m], b[2 + m:]


def lineup_sums(s, F, rows=slice(None)):
    """Add up a per-player table over the five on offense and the five on defense."""
    return F[s.o[rows]].sum(1), F[s.d[rows]].sum(1)


def box_weights(seasons, pad, lam=1.0):
    """Learn how much each box-score stat is worth, from many seasons at once.

    Half of each season's box scores explains the scoring in the other half. Otherwise a made shot would be
    on both sides of the equation and shooting luck would look like skill. (This split is our own choice.)
    """
    k = len(STATS)
    A, c = np.zeros((2 * k, 2 * k)), np.zeros(2 * k)
    for s in seasons:
        for h in (0, 1):
            rows = s.half == h
            off, dfn = lineup_sums(s, s.rates((1 - h,), pad), rows)
            X, y = np.c_[off, -dfn], s.pts[rows]
            Z = np.c_[np.ones(len(y)), s.home[rows]]                    # each half gets its own average and home edge
            X, y = X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0], y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
            A += X.T @ X
            c += X.T @ y
    A[np.diag_indices_from(A)] += lam
    w = np.linalg.solve(A, c)
    return w[:k], w[k:]


def box(s, weights, pad):
    F = s.rates(pad=pad)
    return F @ weights[0], F @ weights[1]


def blend(s, weights, pad, lam):
    return rapm(s, lam, prior=box(s, weights, pad))[2:]
