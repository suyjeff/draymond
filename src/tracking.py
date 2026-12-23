"""What the league's cameras and scorers add: season totals from player tracking (since 2013-14) and hustle stats (since
2016-17), per 100 possessions against that season's league.

These come as whole-season totals, so unlike the box score they can't be split into halves of a season. They enter one
step later instead: last season's numbers correct this season's forecast, and what each is worth is learned from how
earlier forecasts turned out. The lists were picked for what a box score leaves out, before any result was seen.
"""
import numpy as np
import pandas as pd

import settings
from fetch import RAW

OFFENSE = {"drives": ("drives", "drives"), "potential assists": ("passing", "potential_ast"), "secondary assists": ("passing", "secondary_ast"),
           "time with the ball": ("possessions", "time_of_poss"), "catch-and-shoot threes": ("catchshoot", "catch_shoot_fg3_a"),
           "pull-up threes": ("pullupshot", "pull_up_fg3_a"), "paint touches": ("possessions", "paint_touches"),
           "miles run on offense": ("speeddistance", "dist_miles_off"), "screen assists": ("hustle", "screen_assists")}
DEFENSE = {"shots faced at the rim": ("defense", "def_rim_fga"), "points saved at the rim": ("defense", "saved"),
           "contested defensive rebounds": ("rebounding", "dreb_contest"), "miles run on defense": ("speeddistance", "dist_miles_def"),
           "deflections": ("hustle", "deflections"), "contested twos": ("hustle", "contested_shots_2_pt"),
           "contested threes": ("hustle", "contested_shots_3_pt"), "charges drawn": ("hustle", "charges_drawn")}
FIRST, HUSTLE = 2013, 2016      # the 2015-16 hustle file at our source is a copy of 2016-17's, so it is never read


def table(y, name):
    t = pd.read_parquet(RAW / str(y) / "tracking" / f"{name}.parquet")
    kind = t.season_type.str.lower().str.replace("-", " ")               # the hustle files write regular-season, the others Regular Season
    t = t[(kind == "regular season") & (t.per_mode.str.lower() == "totals")].set_index("player_id")
    if t.empty or t.index.has_duplicates:
        raise ValueError(f"{name} {y}: expected one row of regular-season totals per player")
    if name == "defense":
        usual = t.def_rim_fgm.sum() / t.def_rim_fga.sum()
        t["saved"] = 2 * (usual * t.def_rim_fga - t.def_rim_fgm)
    return t


def facts(y, players, poss):
    """(offense, defense): one row per player, one column per measure, 1 being a typical gap between players.
    A measure that didn't exist yet, or a player it doesn't cover, is 0: average."""
    tables, out = {}, []
    for wanted in (OFFENSE, DEFENSE):
        F = np.zeros((len(players), len(wanted)))
        for j, (name, column) in enumerate(wanted.values()):
            if y < (HUSTLE if name == "hustle" else FIRST):
                continue
            if name not in tables:
                tables[name] = table(y, name)
            x = tables[name][column].reindex(players).to_numpy(float)
            has = ~np.isnan(x)
            level = x[has].sum() / poss[has].sum()
            gap = np.where(has, x - level * poss, 0) / (poss + settings.BOX_PAD)
            F[:, j] = gap / np.sqrt(np.average(gap ** 2, weights=poss))
        out.append(F)
    return out
