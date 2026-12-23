"""A player's position and role, each from -1 to 1, so a stat can be worth more for some players than others.

BPM values stats differently by position and offensive role (https://www.basketball-reference.com/about/bpm2.html). The
idea is theirs. The measures here are our own and simpler:
  position  the league's roster listing, from guard (-1) through forward (0) to center (1)
  role      how much of the offense he runs: shots, free throws, assists and turnovers per 100 possessions against the
            league, from finisher (-1) to creator (1)
"""
import numpy as np
import pandas as pd

import settings
from fetch import RAW
from ratings import STATS

LISTED = {"G": -1, "G-F": -.5, "F-G": -.5, "F": 0, "F-C": .5, "C-F": .5, "C": 1}
RUNS = {"fg2m": 1, "fg2x": 1, "fg3m": 1, "fg3x": 1, "ftm": .44, "ftx": .44, "ast": 1, "tov": 1}     # .44: a trip to the line is usually two free throws


def listed(years):
    """{season: position by player}. Someone missing from a season's roster gets his last earlier listing, or 0."""
    seen, out = pd.Series(dtype=float), {}
    for y in years:
        now = pd.read_csv(RAW / str(y) / "roster.csv", usecols=["player_id", "position"]).drop_duplicates("player_id").set_index("player_id").position.map(LISTED).dropna()
        seen = now.combine_first(seen)
        out[y] = seen
    return out


def shape(F, position):
    """Extra columns for the table of facts: position, role, and every box-score stat times each. F starts with the box score."""
    box = F[:, :len(STATS)]
    role = np.clip(box @ np.array([RUNS.get(k, 0) for k in STATS]) / settings.ROLE_WIDTH, -1, 1)
    return np.c_[position, role, box * position[:, None], box * role[:, None]]
