"""Compare the rebuild with the official box score. Usage: python src/check.py 2015"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SLACK = 3   # seconds; the log and the box score round differently


def check(y):
    built = ROOT / "data" / "built" / str(y)
    pos, ply, gm = (pd.read_parquet(built / f"{n}.parquet") for n in ("possessions", "players", "games"))
    box = pd.read_csv(ROOT / "data" / "raw" / str(y) / "box.csv", low_memory=False)
    box = box[box.season_type_id == 2]
    box = box.assign(official=box.minutes.fillna("0:00").astype(str).map(lambda s: int(s.split(":")[0]) * 60 + int(s.split(":")[1]) if ":" in s else 0))
    m = ply.merge(box[["game_id", "person_id", "official", "plus_minus_points", "name_i"]], left_on=["game", "player"], right_on=["game_id", "person_id"])
    m["dsec"] = m.seconds - m.official
    m["dpm"] = m.pm - m.plus_minus_points.fillna(0)
    pts = box.groupby(["game_id", "side"]).points.sum().unstack()
    g = gm.set_index("game")
    p = pos.groupby(["game", "off"]).pts.sum()
    g["score_ok"] = (g.home_pts == pts.home.reindex(g.index)) & (g.away_pts == pts.away.reindex(g.index))
    g["poss_ok"] = [p.get((i, h), 0) == a and p.get((i, w), 0) == b for i, h, w, a, b in zip(g.index, gm.home, gm.away, gm.home_pts, gm.away_pts)]
    by = m.groupby("game")
    g["max_dsec"] = by.dsec.apply(lambda s: s.abs().max())
    g["max_dpm"] = by.dpm.apply(lambda s: s.abs().max())
    g["clean"] = g.score_ok & g.poss_ok & (g.max_dsec <= SLACK) & (g.max_dpm == 0)
    return g, m, pos


def played(y):
    """Every regular-season game on the schedule."""
    t = pd.read_parquet(ROOT / "data" / "raw" / str(y) / "schedule.parquet", columns=["game_id"]).game_id.astype(str).str.zfill(10)
    return t[t.str.startswith("002")].unique()


if __name__ == "__main__":
    y = int(sys.argv[1])
    g, m, pos = check(y)
    n = len(g)
    print(f"{y}: {n} games")
    print("score matches        ", g.score_ok.sum(), "| possessions add up to it", g.poss_ok.sum())
    print("minutes all within 3s", (g.max_dsec <= SLACK).sum(), "| within 30s", (g.max_dsec <= 30).sum())
    print("plus-minus all exact ", (g.max_dpm == 0).sum(), "| within 2", (g.max_dpm <= 2).sum())
    print("clean on everything  ", g.clean.sum())
    print("player rows exact: seconds", round((m.dsec.abs() <= 2).mean() * 100, 2), "%, plus-minus", round((m.dpm == 0).mean() * 100, 2), "%")
    print("games with inferred starters", (g.inferred > 0).sum(), "slots", g.inferred.sum(), "| subs that didn't fit", g.bad_subs.sum())
    if (missing := len(played(y)) - n) > 10:
        raise SystemExit(f"{missing} games of the season aren't here. Fetch it again with --again, then rebuild it.")
