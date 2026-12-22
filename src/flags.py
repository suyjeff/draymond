"""Mark the possessions the model should leave out. One rule, fixed before any rating was computed.
Both definitions are Cleaning the Glass's: https://cleaningtheglass.com/stats/guide/garbage_time

garbage  The game is decided. Fourth quarter only: the lead is at least 25 with 9:00 or more left, 20 with
         6:00 or more left, or 10 after that; at most two of the ten players started the game; and it stays
         that way to the final buzzer. If the game tightens up again, everything before that counts.
heave    The possession starts with 4 seconds or less left in the first, second or third quarter.

Neither looks at whether the shot went in, and nothing is deleted: rows are only marked.
"""
import numpy as np

LEADS = [(540, 25), (360, 20), (0, 10)]   # seconds left in the fourth quarter, lead needed
STARTERS = 2
HEAVE = 4
FIVES = [f"{s}{i}" for s in "od" for i in range(1, 6)]


def mark(pos, opening):
    """opening: {(game, player)} for everyone who started the game. Rows must be in game order."""
    home = pos.groupby("game").off.transform("first")
    signed = pos.pts.where(pos.off == home, -pos.pts)
    lead = (signed.groupby(pos.game).cumsum() - signed).abs()      # the lead when the possession began
    need = np.select([pos.start >= s for s, _ in LEADS], [n for _, n in LEADS])
    started = sum(np.fromiter(((g, p) in opening for g, p in zip(pos.game, pos[c])), bool, len(pos)).astype(int) for c in FIVES)
    decided = (pos.period == 4) & (lead >= need) & (started <= STARTERS)
    rest = decided[::-1].astype(int).groupby(pos.game[::-1]).cummin()[::-1]   # decided from here to the end
    return pos.assign(garbage=rest.astype(bool), heave=(pos.period <= 3) & (pos.start <= HEAVE))
