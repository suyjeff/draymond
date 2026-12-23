"""Where a player starts before we have seen him play. Usage: python src/newcomers.py   (tests the idea and saves the model's settings, about a minute)

DARKO starts a newcomer from his age, draft slot and height (https://www.darko.app/about). We use the same three facts,
but what each is worth, on offense and on defense, is learned from the newcomers of earlier seasons.
The rule for keeping it is in settings.py.
"""
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

import settings
from fetch import RAW

LAST_PICK = 60
MIDDLE = {"age": 22, "height": 79}      # roughly a typical newcomer. Only sets where zero is
FACTS = ["slot", "age", "height"]
GAP = {"age": 2, "height": 3.5}         # roughly a typical gap between two of them, so one pull fits all three facts


def table(y, folder=None):
    """The league's bio page for season y: height, age and draft slot of everyone who played."""
    t = pd.read_parquet((folder or RAW / str(y)) / "bio.parquet")
    t = t[t.season_type == "Regular Season"].set_index("player_id")
    if t.empty or t.index.has_duplicates:
        raise ValueError(f"bio {y}: expected one regular-season row per player")
    pick = pd.to_numeric(t.draft_number, errors="coerce")
    height = pd.to_numeric(t.player_height_inches, errors="coerce")
    return pd.DataFrame({"slot": slot(pick), "height": height, "age": t.age.astype(float)})


def slot(pick):
    """1 for the first pick, falling with the logarithm of the pick to 0 for anyone undrafted."""
    pick = np.where(np.isfinite(pick) & (pick > 0), pick, LAST_PICK + 1)
    return 1 - np.log(np.minimum(pick, LAST_PICK + 1)) / np.log(LAST_PICK + 1)


def facts(bio, age):
    """Three columns per player: slot, age and height, each around 0 for a typical newcomer. `age` is his exact age where we
    know his birthdate; otherwise the bio page's whole years are used. An unknown fact counts as typical."""
    age = np.where(np.isnan(age), bio.age, age)
    typical = lambda x, k: np.nan_to_num((x - MIDDLE[k]) / GAP[k])
    return np.c_[bio.slot.fillna(0), np.clip(typical(age, "age"), -2, 4), typical(bio.height.to_numpy(float), "height")]


def first_listed(tables, T):
    """Each player as first listed, from {season: table}: heights get relisted later. Ages are counted forward to season T."""
    t = pd.concat([t.assign(age=t.age + T - y) for y, t in sorted(tables.items())])
    return t[~t.index.duplicated()]


def debuts(T, folder, earlier):
    """The facts about everyone who has played in season T, for a season that isn't in History yet. `earlier` are the seasons
    before it: a few players were listed there without playing a possession that counts. Ages come from birthdates: while a
    season is on, the bio page's whole years run about half a year behind."""
    now = table(T, folder)
    bio = first_listed({**{y: table(y) for y in earlier}, T: now}, T).reindex(now.index)
    r = pd.concat([pd.read_csv(f / "roster.csv", usecols=["player_id", "birth_date"]) for f in [*(RAW / str(y) for y in earlier), folder]])
    born = pd.to_datetime(r.drop_duplicates("player_id").set_index("player_id").birth_date, format="%b %d, %Y").reindex(now.index)
    return pd.DataFrame(facts(bio, ((pd.Timestamp(f"{T + 1}-02-01") - born).dt.days / 365.25).to_numpy()), index=now.index, columns=FACTS)


def darko(T, players):
    """DARKO's offense and defense on opening night of season T, blank where we have no file or it has no rating."""
    if not (RAW / "darko" / f"{T}.csv").exists():
        return np.full((len(players), 2), np.nan)
    from darko import ratings
    return ratings(T)[["off", "def"]].reindex(players).to_numpy()


def compare(H, old, new, seasons):
    """Like stage3.compare, for the groups this idea is about. old and new are (games, players)."""
    from forecast import spread, with_teams
    P = pd.concat([pd.DataFrame({"season": T, "player": H.season[T].players, "poss": H.season[T].poss, "before": H.seen_before(T)[H.stat[T]["where"]]}) for T in seasons])
    G = old[0].merge(new[0], on=["season", "game"], suffixes=("_old", "_new"))
    G, P = with_teams(G, P.merge(old[1], on=["season", "player"]).merge(new[1], on=["season", "player"], suffixes=("_old", "_new")))
    known = pd.concat([pd.read_parquet(RAW.parent / "forecast" / f"{f}.parquet")[["season", "player", "prev_poss"]] for f in ("players", "exam_players")])
    P = P.merge(known, on=["season", "player"], how="left")
    enough = P.poss >= settings.NEWCOMER
    rows = {"newcomers": enough & (P.before == 0), "barely known": enough & P.before.between(1, settings.REGULAR - 1), "all regulars": (P.poss >= settings.REGULAR) & (P.prev_poss >= settings.REGULAR)}
    out = []
    for name, t, teams, w in [("game margin", G, ["home", "away"], None)] + [(k, P[v], ["team"], P[v].poss) for k, v in rows.items()]:
        rms = [np.sqrt(np.average(t[c] ** 2, weights=w)) for c in ("miss_old", "miss_new")]
        gain, sure = spread(t, "miss_new", "miss_old", teams, w, reps=1000)
        out.append({"group": name, "n": len(t), "before": rms[0], "after": rms[1], "gain": gain, "give or take": sure})
    return pd.DataFrame(out)


def passes(table, group, clear=True):
    """`clear`: the group has to gain more than the margin of error. Otherwise it only may not get worse."""
    t = table.set_index("group")
    return bool(t.gain[group] > (t["give or take"][group] if clear else 0) and t.gain["all regulars"] >= 0 and t.gain["game margin"] >= 0)


STEPS = [("start", dict(start=[3e3, 3e4, 3e5]), "newcomers"), ("unsure", dict(unsure=[500, 2000, 8000]), "barely known")]


def climb():
    """Both steps, then DARKO's numbers in place of ours. Returns the log and the settings kept for each season."""
    from concurrent.futures import ThreadPoolExecutor
    from model import History
    from stage3 import FIRST, NEXT, choose, summary, variants
    from stage4 import stage3_model
    H = History(range(settings.TUNE[0], settings.EXAM[-1] + 1))
    pick, runs, log = stage3_model(), {}, []

    def run(wanted):
        todo = {}
        for o, T in wanted:
            todo[o] = max(todo.get(o, FIRST), settings.EXAM[-1] if T == NEXT else T)
        todo = {o: T for o, T in todo.items() if o not in runs or max(runs[o]) < T}
        with ThreadPoolExecutor(5) as ex:
            runs.update(zip(todo, ex.map(lambda o: H.backtest(o, range(FIRST, todo[o] + 1), final=True), todo)))

    def both(name, old, new, group, again=True):
        late = lambda p: dict.fromkeys(settings.EXAM, p[NEXT])
        out = []
        for span, seasons, p, q in (("2015-16 to 2022-23", settings.FORECAST, old, new), ("exam seasons", settings.EXAM, late(old), late(new))):
            t = compare(H, summary(H, runs, p, seasons), summary(H, runs, q, seasons), seasons)
            print(f"\n{name}, {span}\n" + t.round(3).to_string(index=False), flush=True)
            log.append(t.assign(step=name, span=span))
            out.append(passes(t, group, clear=span != "exam seasons"))
        return all(out)

    run((o, T) for T, o in pick.items())
    first = pick
    for name, grid, group in STEPS:
        tried = {T: variants(o, grid) for T, o in pick.items()}
        run((o, T) for T, v in tried.items() for o in v)
        new = {T: choose(runs, tried[T], T) for T in pick}
        print(f"\n{name}: chosen", {T: [asdict(o)[k] for k in grid][0] for T, o in new.items()})
        keep = both(name, pick, new, group)
        print(f"{name}: {'keep' if keep else 'drop'}")
        pick = new if keep else pick
    theirs = {T: replace(first[T], start=1.0, start_from="DARKO") for T in first}
    run((o, T) for T, o in theirs.items())
    both("DARKO's starting numbers", first, theirs, "newcomers")
    return pd.concat(log), pick


if __name__ == "__main__":
    log, pick = climb()
    out = RAW.parent / "forecast"
    log.to_parquet(out / "stage7.parquet")
    pd.DataFrame([{"season": T, **asdict(o)} for T, o in pick.items()]).to_parquet(out / "stage7_options.parquet")
