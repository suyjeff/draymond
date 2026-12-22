"""Reader for the league's live feed (cdnnba), the only log that covers 2025-26.

Turns each row into the event shape rebuild.py already understands. This feed logs the substitutions
made between quarters, so quarter starters are known instead of inferred.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KIND = {"2pt": 1, "3pt": 1, "heave": 2, "freethrow": 3, "rebound": 4, "turnover": 5, "foul": 6, "substitution": 8}
KEEPS_BALL = {"flagrant", "clear-path", "transition take"}  # free throws, then the ball back


def free_throw(kind, desc):
    if desc == "technical":
        return 16
    if desc in KEEPS_BALL:
        return 18
    n, of = kind.split(" of ")
    return 10 if of == "1" else 12 if n == of else 11


def ball_back(e, after):
    """One-shot free throws after these fouls return the ball, unless the same team also scored on the play."""
    key = ["GAME_ID", "PERIOD", "sec", "PLAYER1_TEAM_ID"]
    scored = pd.MultiIndex.from_frame(e.loc[e.EVENTMSGTYPE == 1, key].drop_duplicates())
    basket = pd.MultiIndex.from_frame(e[key]).isin(scored)
    e.loc[(e.EVENTMSGTYPE == 3) & (e.EVENTMSGACTIONTYPE == 10) & after & ~basket, "EVENTMSGACTIONTYPE"] = 18
    return e


def load_events(y):
    cols = ["gameId", "actionNumber", "clock", "period", "teamId", "personId", "actionType", "subType", "descriptor", "shotResult", "shotDistance"]
    e = pd.read_csv(ROOT / "data" / "raw" / str(y) / "cdnnba" / "cdnnba.csv", usecols=cols, low_memory=False)
    e = e.drop_duplicates(["gameId", "actionNumber"]).reset_index(drop=True)
    t = e.clock.str.extract(r"PT(\d+)M([\d.]+)S").astype(float)
    e["sec"] = t[0] * 60 + t[1]
    e["kind"] = e.actionType.map(KIND)
    e.loc[e.actionType.isin(["2pt", "3pt"]) & e.shotResult.eq("Missed"), "kind"] = 2
    e.loc[e.actionType.eq("period"), "kind"] = e.subType.map({"start": 12, "end": 13})
    e = e[e.kind.notna()].copy()
    e["other"] = 0

    # "out" and "in" are separate rows: pair them up in order, team by team
    sub = e.actionType.eq("substitution")
    key = ["gameId", "period", "sec", "teamId"]
    s = e[sub].copy()
    s["k"] = s.groupby(key + ["subType"]).cumcount()
    out, inn = s[s.subType == "out"].reset_index(), s[s.subType == "in"]
    pair = out.merge(inn[key + ["k", "personId"]], on=key + ["k"], suffixes=("", "_in"), validate="1:1")
    assert len(pair) == len(out) == len(inn), "a substitution without its other half"
    e.loc[pair["index"], "other"] = pair.personId_in.values
    e = e[~(sub & e.subType.eq("in"))]

    act = [free_throw(s, d) if k == 3 else 11 if k == 6 and s == "technical" else 1 for k, s, d in zip(e.kind, e.subType, e.descriptor)]
    team = e.teamId.fillna(0).astype(int)
    r = pd.DataFrame({
        "GAME_ID": e.gameId, "EVENTNUM": e.actionNumber, "EVENTMSGTYPE": e.kind.astype(int), "EVENTMSGACTIONTYPE": act, "PERIOD": e.period,
        "PLAYER1_ID": e.personId.where(e.personId != 0, team).astype(int), "PLAYER1_TEAM_ID": team, "PLAYER2_ID": e.other.astype(int), "PLAYER3_ID": 0,
        "sec": e.sec, "counted": True, "text": e.actionType.map({"3pt": "3PT "}).fillna("") + e.shotResult.eq("Missed").map({True: "MISS ", False: ""})
                + e.shotDistance.map(lambda f: f"{f:.0f}' " if f == f else "") + e.subType.where(e.actionType.isin(["2pt", "3pt"]), "").fillna(""),
    })
    r = ball_back(r, e.descriptor.eq("away-from-play"))
    r["row"] = range(len(r))
    return r.sort_values(["GAME_ID", "PERIOD", "sec", "row"], ascending=[True, True, False, True])
