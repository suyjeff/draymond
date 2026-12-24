"""The season being played, from a source that updates every day. Usage: python src/live_season.py   (fetches the latest)

Our own rebuild needs play-by-play that is only posted once a season is over. Until then the possessions come ready-made
from sportsdataverse (https://github.com/sportsdataverse/sportsdataverse-data, nba_stats_possessions), with the ten
players on the floor. Garbage time and heaves are marked by our own rules. One difference: its technical free throws are
counted in the possession around them, where ours are set apart. For 2025-26, which both have, check() compares them.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import settings
from context import leads
from fetch import BIO, BOX, POSS, RAW, ROSTER, SCHEDULE, clock, get
from flags import mark
from ratings import DEF, OFF

GAMES = 1230                    # in a full regular season


class NotYet(SystemExit):
    """There is nothing to say yet, and nothing is wrong."""


def fetch(y=settings.TRACKED):
    """Replace the saved copy with today's. It is kept apart from the files gravity.py learned from."""
    folder = RAW / str(y) / "live"
    for url, name in ((POSS, "possessions.parquet"), (BOX, "box.csv"), (BIO, "bio.parquet"), (ROSTER, "roster.csv"), (SCHEDULE, "schedule.parquet")):
        new = folder / f"new_{name}"
        new.unlink(missing_ok=True)
        get(url.format(y1=y + 1), new)
        new.replace(folder / name)


def season(y=settings.TRACKED, folder=None):
    """(possessions in the shape the scoring code wants, games, players with their teams)"""
    folder = folder or RAW / str(y) / "live"
    p, b = pd.read_parquet(folder / "possessions.parquet"), pd.read_csv(folder / "box.csv", low_memory=False)
    b = b[b.season_type_id == 2]
    five = [f"{side}_player_{i}" for side in ("off", "def") for i in range(1, 6)]
    p = p[p.game_id.astype(str).str.zfill(10).str.startswith("002")]
    p = p.rename(columns={"offense_team_id": "off", "defense_team_id": "def", "points": "pts", "start_seconds_remaining": "start", **dict(zip(five, OFF + DEF))})
    p["game"] = p.game_id.astype(int)
    gaps = p[OFF + DEF].isna().any(axis=1).groupby(p.game).any()         # games with a possession missing one of the ten
    score, official = p.groupby(["game", "off"]).pts.sum(), b.groupby(["game_id", "team_id"]).points.sum()
    right = (score == official.reindex(score.index)).groupby("game").all() & (score.groupby("game").size() == 2) & ~gaps
    dropped = sorted(right.index[~right])                               # still being filled in, or misread
    if not right.any():
        raise NotYet(f"No finished games of {y}-{(y + 1) % 100} yet.")
    p, b = p[~p.game.isin(dropped)].sort_values(["game", "possession_number"], ignore_index=True), b[b.game_id.isin(right.index[right])]
    p[OFF + DEF] = p[OFF + DEF].astype(int)
    p = mark(p, set(zip(b.game_id[b.position.notna()], b.person_id[b.position.notna()])))
    side = b.drop_duplicates(["game_id", "team_id"]).pivot(index="game_id", columns="side", values="team_id")
    p["lead"] = leads(p, side.home)
    keep = p[p.count_as_possession & ~p.garbage & ~p.heave]
    both = keep[OFF + DEF].to_numpy()
    players, code = np.unique(both, return_inverse=True)
    code, m = code.reshape(both.shape), len(players)
    s = SimpleNamespace(y=y, game=keep.game.to_numpy(), off=keep.off.to_numpy(), dfn=keep["def"].to_numpy(), pts=keep.pts.to_numpy(float) * 100, players=players, o=code[:, :5], d=code[:, 5:],
                        lead=keep.lead.to_numpy(), home=np.where(keep.off.to_numpy() == keep.game.map(side.home).to_numpy(), 1.0, -1.0), poss=np.bincount(code.ravel(), minlength=m))
    s.box_poss = p.loc[p.count_as_possession, OFF + DEF].stack().value_counts().reindex(players, fill_value=0).to_numpy(float) / 2      # garbage time included, like a box score
    b = b.assign(seconds=clock(b.minutes) * 60)
    who = b[b.seconds > 0].groupby(["person_id", "team_id"]).seconds.sum().rename_axis(["player", "team"]).reset_index()
    names = b.drop_duplicates("person_id", keep="last").set_index("person_id")
    return s, side.reset_index().rename(columns={"game_id": "game"})[["game", "home", "away"]], who, names.first_name + " " + names.family_name, dropped


if __name__ == "__main__":
    fetch()
    s, games, _, _, dropped = season()
    print(f"{len(games)} of {GAMES} games, {len(s.pts):,} possessions used. Left out because their data is incomplete: {dropped or 'none'}")
