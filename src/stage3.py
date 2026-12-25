"""Try each improvement in turn and keep it only if next season's miss shrinks. Usage: python src/stage3.py

For every target season, a setting is chosen by how well it forecast the seasons before that one, never the season itself.
The rule for keeping an improvement is in docs/stages.md, stage 3. At the end, each kept improvement is taken out again on its own,
to see whether it still helps next to the others. That check only informs; it doesn't change what is kept.
"""
import itertools, time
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
    """The option with the smallest total miss over the seasons before T. The first of them on a tie, which rounding noise mustn't decide."""
    return min(tried, key=lambda o: round(sum(runs[o][t]["error"] for t in range(FIRST, T)), 6))


def summary(H, runs, pick, targets=settings.FORECAST):
    G, P = zip(*[H.summarize(T, runs[pick[T]][T]["miss"]) for T in targets])
    return pd.concat(G), pd.concat(P)


def compare(old, new, base):
    """old and new are (games, players). Returns one line per group: both misses and the gain with its margin of error."""
    G = old[0].merge(new[0][["season", "game", "miss"]], on=["season", "game"], suffixes=("_old", "_new"))
    if "home" not in G:
        G = with_teams(G, old[1])[0]
    P = base.merge(old[1], on=["season", "player"]).merge(new[1], on=["season", "player"], suffixes=("_old", "_new"))
    P, groups = regulars(P)
    groups["outliers"] = groups["beat box score"] | groups["trailed box score"]
    out = []
    for name, t, teams, w in [("game margin", G, ["home", "away"], None)] + [(k, P[v], ["team"], P[v].poss) for k, v in groups.items()]:
        rms = [np.sqrt(np.average(t[c] ** 2, weights=w)) for c in ("miss_old", "miss_new")]
        gain, sure = spread(t, "miss_new", "miss_old", teams, w, reps=1000)
        out.append({"group": name, "n": len(t), "before": rms[0], "after": rms[1], "gain": gain, "give or take": sure})
    return pd.DataFrame(out)


def passes(table):
    t = table.set_index("group").gain
    return bool(t["game margin"] > 0 and t["all regulars"] >= 0)


def stage3_model():
    return saved_options("stage3")


def saved_options(stage):
    """{season: the settings kept at the end of a stage}"""
    t = pd.read_parquet(ROOT / "data" / "forecast" / f"{stage}_options.parquet").set_index("season")
    return {T: Options(**{k: v.item() if hasattr(v, "item") else v for k, v in row.items() if k in Options.__dataclass_fields__}) for T, row in t.to_dict("index").items()}


class Climb:
    """Add improvements one at a time to a starting point, keeping those that pass."""

    def __init__(self, H, start):
        self.H, self.pick, self.runs, self.log, self.kept = H, start, {}, [], []
        self.base = pd.read_parquet(ROOT / "data" / "forecast" / "players.parquet")
        self.clock = time.time()
        self.run((o, T) for T, o in start.items())
        self.start = self.now = summary(H, self.runs, start)

    def run(self, wanted):
        """wanted: (options, season) pairs. Options are only backtested as far as the last season they are wanted for."""
        last = {}
        for o, T in wanted:
            last[o] = max(last.get(o, FIRST), min(T, TARGETS[-1]))
        todo = {o: T for o, T in last.items() if o not in self.runs or max(self.runs[o]) < T}
        with ThreadPoolExecutor(5) as ex:
            self.runs.update(zip(todo, ex.map(lambda o: self.H.backtest(o, range(FIRST, todo[o] + 1)), todo)))

    def say(self, title, table, step, keep=True):
        print(f"\n{title}   ({time.time() - self.clock:.0f}s)\n" + table.round(3).to_string(index=False), flush=True)
        self.log.append(table.assign(step=step, keep=keep))

    def step(self, name, grid, passes, forced=False):
        """`forced` tries only the new options, for a yes-or-no idea judged by the rule alone."""
        tried = {T: ([] if forced else [o]) + variants(o, grid) for T, o in self.pick.items()}
        self.run((o, T) for T, v in tried.items() for o in v)
        # a season's candidates are judged on earlier seasons with that same candidate
        pick = {T: choose(self.runs, tried[T], T) for T in self.pick}
        new = summary(self.H, self.runs, pick)
        table = compare(self.now, new, self.base)
        keep = passes(table)
        self.say(f"{name.upper()}: {'keep' if keep else 'drop'}", table, name, keep)
        print("   chosen:", {T: tuple(asdict(o)[k] for k in grid) for T, o in pick.items()}, tuple(grid), flush=True)
        self.last = pick
        if keep:
            self.pick, self.now = pick, new
            self.kept.append((name, grid))

    def without(self):
        """Take each kept improvement out again on its own."""
        less = {name: {T: replace(o, **{k: getattr(Options(), k) for k in grid}) for T, o in self.pick.items()} for name, grid in self.kept}
        self.run((p[T], T) for p in less.values() for T in settings.FORECAST)
        for name, p in less.items():
            self.say(f"what {name} adds next to the others", compare(summary(self.H, self.runs, p), self.now, self.base), f"without {name}")

    def save(self, name):
        options = pd.DataFrame([{"season": T, **asdict(o)} for T, o in self.pick.items()])
        print("\nfinal options per season\n" + options.to_string(index=False))
        out = ROOT / "data" / "forecast"
        pd.concat(self.log).to_parquet(out / f"{name}.parquet")
        options.to_parquet(out / f"{name}_options.parquet")


def seasons():
    return History(range(settings.TUNE[0], settings.FORECAST[-1] + 1))


if __name__ == "__main__":
    climb = Climb(seasons(), {T: Options() for T in [*settings.FORECAST, NEXT]})     # start from the stage 2 blend
    for name, grid in STEPS.items():
        climb.step(name, grid, passes, forced=name == "age")
    climb.say("ALL TOGETHER, against the stage 2 blend", compare(climb.start, climb.now, climb.base), "total")
    climb.without()
    climb.save("stage3")
