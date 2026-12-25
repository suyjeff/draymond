"""Correct the forecast during the season with the games played so far.

Every week starts from the forecast made before the season and asks what the games before that week say has changed. How it was
tested, and the four other steps that were dropped, are in docs/stages.md, stage 10. The idea is the usual one for ratings that
learn as they go (DARKO updates daily, https://www.darko.app/about): an old belief moves toward new evidence, further the more
of it there is.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from context import dates
from ratings import ROOT, Season

CHOSEN = ROOT / "reference" / "pulls.csv"      # the settings the test chose for each season from the seasons before it


@dataclass(frozen=True)
class How:
    """How hard ratings are pulled to the forecast from before the season."""
    pull_off: float
    pull_def: float


def chosen(T):
    """The settings for season T. Seasons before the test take its first season's, seasons after it the last one's."""
    t = pd.read_csv(CHOSEN).set_index("season")
    r = t.loc[min(max(T, t.index.min()), t.index.max())]
    return How(float(r.pull_off), float(r.pull_def))


def weeks(games, y, folder=None):
    """The week each game was played in, by date, weeks starting on Monday. The first week is 0."""
    day = dates(games, y, folder)
    monday = day - pd.to_timedelta(day.dt.weekday, unit="D")
    return ((monday - monday.min()).dt.days // 7).to_numpy()


class Run:
    """One season, week by week. `miss` is points minus what was forecast, for every possession."""

    def __init__(self, s, week, miss):
        self.s, self.week, self.miss, self.m, self.last = s, week, miss, len(s.players), int(week.max())
        self.X = Season.design(s)[:, 2:]                                 # everyone's offense and minus defense
        self.rows = [np.flatnonzero(week == w) for w in range(self.last + 1)]
        self.sums = []
        for r in self.rows:
            X, y = self.X[r], miss[r]
            self.sums.append(((X.T @ X).tocsr(), X.T @ y, np.asarray(X.sum(0)).ravel(), y.sum(), len(r)))

    def states(self, how):
        """For every week after the first, what to add to everyone's offense, then defense, given the games before it."""
        pull, A, c, x, y, n = np.repeat([float(how.pull_off), float(how.pull_def)], self.m), 0, 0, 0, 0, 0
        for w, (a, b, sx, sy, sn) in enumerate(self.sums, 1):            # the last one is after every game we have
            A, c, x, y, n = A + a.toarray(), c + b, x + sx, y + sy, n + sn
            L = A - np.outer(x, x) / n                                   # the season's scoring level is not news about anyone
            L[np.diag_indices_from(L)] += pull
            yield w, cho_solve(cho_factor(L, lower=True, overwrite_a=True), c - x * y / n)

    def ahead(self, how):
        """What the correction says about each possession, made before its week began."""
        out = np.zeros(len(self.miss))
        for w, b in self.states(how):
            if w <= self.last:
                out[self.rows[w]] = self.X[self.rows[w]] @ b
        return out


def past(H, runs, T):
    """A Run for a season we have in full. `runs` is {season: {"miss"}}, as from players.run_all()."""
    s, miss, games = H.season[T], runs[T]["miss"], np.unique(H.season[T].game)
    return Run(s, pd.Series(weeks(games, T), games).reindex(s.game).to_numpy(), miss - miss.mean())
