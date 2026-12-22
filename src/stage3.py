"""Try each improvement in turn and keep it only if next season's miss shrinks. Usage: python src/stage3.py [fading age luck defense matchups]

For every target season, a setting is chosen by how well it forecast the seasons before that one, never the season itself.
The rule for keeping an improvement is in settings.py. At the end, each kept improvement is taken out again on its own,
to see whether it still helps next to the others. That check only informs; it doesn't change what is kept.
"""
import itertools, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import numpy as np
import pandas as pd

import settings
from forecast import regulars, spread, with_teams
from model import History, Options
from ratings import ROOT

STEPS = {
    "fading": dict(box_fade=[0, .2, .4, .6, .8], edge_fade=[0, .2, .4, .6, .8, 1]),
    "age": dict(age=[True]),
    "luck": dict(luck_def=[0, .5, 1], luck_off=[0, .5, 1]),
    "defense": dict(defense=[2000, 8000, 32000]),
    "matchups": dict(matchups=[True]),
}
FIRST = settings.TUNE[-1]                                       # the earliest season any setting can be judged on
TARGETS = range(FIRST, settings.FORECAST[-1] + 1)
NEXT = settings.FORECAST[-1] + 1                                # its settings are chosen here, but it is never forecast


def variants(base, grid):
    return [replace(base, **dict(zip(grid, v))) for v in itertools.product(*grid.values())]


def choose(runs, tried, T):
    """The option with the smallest total miss over the seasons before T."""
    return min(tried, key=lambda o: sum(runs[o][t]["error"] for t in range(FIRST, T)))


def summary(H, runs, pick):
    G, P = zip(*[H.summarize(T, runs[pick[T]][T]["miss"]) for T in settings.FORECAST])
    return pd.concat(G), pd.concat(P)


def compare(old, new, base):
    """old and new are (games, players). Returns one line per group: both misses and the gain with its margin of error."""
    G = with_teams(old[0].merge(new[0], on=["season", "game"], suffixes=("_old", "_new")), old[1])[0]
    P = base.merge(old[1], on=["season", "player"]).merge(new[1], on=["season", "player"], suffixes=("_old", "_new"))
    P, groups = regulars(P)
    out = []
    for name, t, teams, w in [("game margin", G, ["home", "away"], None)] + [(k, P[v], ["team"], P[v].poss) for k, v in groups.items()]:
        rms = [np.sqrt(np.average(t[c] ** 2, weights=w)) for c in ("miss_old", "miss_new")]
        gain, sure = spread(t, "miss_new", "miss_old", teams, w, reps=1000)
        out.append({"group": name, "n": len(t), "before": rms[0], "after": rms[1], "gain": gain, "give or take": sure})
    return pd.DataFrame(out)


def passes(table):
    t = table.set_index("group").gain
    return bool(t["game margin"] > 0 and t["all regulars"] >= 0)


if __name__ == "__main__":
    steps, full = sys.argv[1:] or list(STEPS), not sys.argv[1:]
    assert set(steps) <= set(STEPS), f"choose from {list(STEPS)}"
    clock = time.time()
    H = History(range(settings.TUNE[0], settings.FORECAST[-1] + 1))
    base = pd.read_parquet(ROOT / "data" / "forecast" / "players.parquet")
    print(f"prepared {len(H.years)} seasons in {time.time() - clock:.0f}s", flush=True)
    runs = {}

    def run(options):
        todo = [o for o in dict.fromkeys(options) if o not in runs]
        with ThreadPoolExecutor(5) as ex:
            runs.update(zip(todo, ex.map(lambda o: H.backtest(o, TARGETS), todo)))

    pick = {T: Options() for T in [*settings.FORECAST, NEXT]}    # start from the stage 2 blend
    run([Options()])
    start = now = summary(H, runs, pick)
    log, kept = [], []
    for name in steps:
        grid = STEPS[name]
        tried = {T: [pick[T]] + variants(pick[T], grid) if name != "age" else variants(pick[T], grid) for T in pick}
        run([o for v in tried.values() for o in v])
        # a season's candidates are judged on earlier seasons with that same candidate
        new_pick = {T: choose(runs, tried[T], T) for T in pick}
        new = summary(H, runs, new_pick)
        table = compare(now, new, base)
        keep = passes(table)
        print(f"\n{name.upper()}: {'keep' if keep else 'drop'}   ({time.time() - clock:.0f}s)\n" + table.round(3).to_string(index=False))
        print("   chosen:", {T: {k: asdict(o)[k] for k in grid} for T, o in new_pick.items()}, flush=True)
        log.append(table.assign(step=name, keep=keep))
        if keep:
            pick, now = new_pick, new
            kept.append(name)
    table = compare(start, now, base)
    print("\nALL TOGETHER, against the stage 2 blend\n" + table.round(3).to_string(index=False), flush=True)
    log.append(table.assign(step="total", keep=True))
    off = {name: {k: getattr(Options(), k) for k in STEPS[name]} for name in kept}
    without = {name: {T: replace(o, **off[name]) for T, o in pick.items()} for name in kept}
    run([p[T] for p in without.values() for T in settings.FORECAST])
    for name in kept:
        table = compare(summary(H, runs, without[name]), now, base)
        print(f"\nwhat {name} adds next to the others   ({time.time() - clock:.0f}s)\n" + table.head(2).round(3).to_string(index=False), flush=True)
        log.append(table.assign(step=f"without {name}", keep=True))
    print("\nfinal options per season\n" + pd.DataFrame([{"season": T, **asdict(o)} for T, o in pick.items()]).to_string(index=False))
    if not full:
        raise SystemExit("Only some steps ran, so the saved results were left alone.")
    out = ROOT / "data" / "forecast"
    pd.concat(log).to_parquet(out / "stage3.parquet")
    pd.DataFrame([{"season": T, **asdict(o)} for T, o in pick.items()]).to_parquet(out / "stage3_options.parquet")
