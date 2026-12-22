"""A guess of tracked gravity for seasons that don't have it.

The NBA measures how far a player pulls defenders toward him from player tracking, public only since 2025-26:
https://www.nba.com/inside-the-game/player/gravity
Play-by-play never says where defenders stand. But players the tracking says pull hard also play a certain way, so we
learn that link on 2026-27 (not an exam season) and apply it to earlier ones. Three kinds of clues, each compared with
the league that season: his box score, how he gets his shots, and what kind of three-point shooter he has been.

What teammates do with him on the floor and who guards him were tried as clues too. They hardly improved the guess.
A player's own tracked number is never used to guess his past.

Run it to see how good the guess is: python src/gravity.py
"""
import numpy as np
import pandas as pd

import settings
from fetch import RAW
from ratings import ROOT, STATS, box_lines

SHOTS = ["assisted threes", "unassisted threes", "deep threes", "unassisted twos", "rim shots", "dunks"]
CURVE, PENALTY = 20, 30           # picked with tracked gravity, on players left out of the fit


def shot_types(t):
    """Yes or no for each kind of shot in SHOTS, plus whether it was a three and whether it went in.
    The first two and the fourth are makes only. The league also labels pull-ups and step-backs, misses included, but it
    labeled far fewer of them in early seasons, so those labels can't be compared across years. Assists can."""
    how, feet, three = t.sub_type.str.lower().fillna(""), t.shot_distance.astype(float), t.shot_value.astype(int) == 3
    good, fed, dunk = t.shot_result == "Made", t.description.str.contains(r"\d AST\)"), how.str.contains("dunk")
    rim = ~three & (how.str.contains("dunk|layup|tip|finger") | (feet <= 4))
    kinds = [three & good & fed, three & good & ~fed, three & (feet >= 28), ~three & good & ~fed, rim, dunk]
    return pd.DataFrame(dict(zip(SHOTS, kinds))).assign(three=three, good=good)


def looks(y, order=None):
    """Every regular-season shot of season y, with the half of the season its game belongs to."""
    path = RAW / str(y) / "shots.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run src/fetch.py {'--tracked' if y == settings.TRACKED else f'{y} --shots'}")
    t = pd.read_parquet(path, columns=["game_id", "season_type_id", "person_id", "sub_type", "shot_result", "shot_value", "shot_distance", "description"])
    t = t[t.season_type_id.astype(int) == 2]
    game = t.game_id.astype(int)
    out = shot_types(t).assign(player=t.person_id.astype(int), half=0 if order is None else game.map(order) % 2)
    return out if order is None else out[game.isin(order)]


def facts(box, poss, players, shots, before):
    """One row per player: the clues, in standard deviations from that season's average. `before` holds his threes
    made and taken in earlier seasons."""
    took = shots.groupby("player")[SHOTS + ["three"]].sum().reindex(players, fill_value=0).to_numpy(float)
    now = shots[shots.three].groupby("player").good.agg(["sum", "count"])
    record = now if before is None else before.add(now, fill_value=0)
    pad, league = settings.SHOT_PAD["3"], now["sum"].sum() / now["count"].sum()
    record = record.reindex(players, fill_value=0).to_numpy(float)
    accuracy = (record[:, 0] + pad * league) / (record[:, 1] + pad) - league
    tot = np.c_[box, took]
    rate = (tot - tot.sum(0) / poss.sum() * poss[:, None]) / (poss + settings.BOX_PAD)[:, None] * 100
    threes = took[:, -1] / (poss + settings.BOX_PAD) * 100
    F = np.c_[rate[:, :-1], accuracy, threes * accuracy]
    mean = np.average(F, axis=0, weights=poss)
    return np.clip((F - mean) / np.sqrt(np.average((F - mean) ** 2, axis=0, weights=poss)), -3, 3)


def answers():
    """The season with tracked gravity: the clues, the players and their tracked numbers in standard deviations."""
    y = settings.TRACKED
    pos = pd.read_parquet(RAW / str(y) / "possessions.parquet", columns=["game_id", "count_as_possession"] + [f"{a}_player_{i}" for a in ("off", "def") for i in range(1, 6)])
    pos = pos[pos.count_as_possession].dropna()
    games = pos.game_id.astype(int)
    five = pos.iloc[:, 2:].to_numpy(int)
    players, n = np.unique(five, return_counts=True)
    b = pd.read_csv(RAW / str(y) / "box.csv", low_memory=False)
    b = b[(b.season_type_id == 2) & b.game_id.isin(set(games))]
    box = box_lines(b).groupby(b.person_id).sum().reindex(players, fill_value=0).to_numpy(float)
    order = {g: i for i, g in enumerate(np.unique(games))}
    past = pd.concat([looks(t).query("three") for t in (*settings.TUNE, *settings.FORECAST)])          # the exam seasons stay out of it
    F = facts(box, n / 2, players, looks(y, order), past.groupby("player").good.agg(["sum", "count"]))
    tracked = pd.read_csv(ROOT / "reference" / "tracked_gravity.csv", comment="#").set_index("player").gravity
    at = pd.Index(players).get_indexer(tracked.index)
    tracked, at = tracked[at >= 0], at[at >= 0]
    return F[at], players[at], ((tracked - tracked.mean()) / tracked.std()).to_numpy()


class Guess:
    """Ridge regression that can also bend (a linear plus a Gaussian kernel): players who play alike get alike guesses."""

    def __init__(self, F, players, tracked):
        self.F, self.players, self.mean = F, players, tracked.mean()
        K = self._alike(F, F)
        K[np.diag_indices_from(K)] += PENALTY
        self.inv = np.linalg.inv(K)
        self.w = self.inv @ (tracked - self.mean)

    @staticmethod
    def _alike(A, B):
        apart = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
        return A @ B.T + CURVE * np.exp(-apart / A.shape[1])

    def __call__(self, F, players):
        K = self._alike(F, self.F)
        out = K @ self.w
        me = pd.Index(self.players).get_indexer(players)            # leave his own number out: the usual shortcut,
        r = np.flatnonzero(me >= 0)                                  # the same as fitting again without him
        out[r] -= (K[r] * self.inv[me[r]]).sum(1) * self.w[me[r]] / self.inv[me[r], me[r]]
        return out + self.mean


def score():
    """Share of tracked gravity guessed for a player left out of the fit: from the box score alone, and from every clue."""
    F, players, tracked = answers()
    left_out = Guess(F, players, tracked)(F, players)
    box = np.linalg.solve(F[:, :len(STATS)].T @ F[:, :len(STATS)] + PENALTY * np.eye(len(STATS)), F[:, :len(STATS)].T)
    hat = F[:, :len(STATS)] @ box
    alone = tracked - (tracked - hat @ tracked) / (1 - np.diag(hat))
    share = lambda g: 1 - ((tracked - g) ** 2).sum() / ((tracked - tracked.mean()) ** 2).sum()
    return share(alone), share(left_out)


if __name__ == "__main__":
    print("Share of tracked gravity guessed for a player left out of the fit: box score alone {:.2f}, all clues {:.2f}".format(*score()))
