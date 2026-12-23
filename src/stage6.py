"""Try position and role, tracking data, then a fade for each stat, on top of the stage 3 model. Usage: python src/stage6.py

The rule is in settings.py: regulars have to gain more than the margin of error over FORECAST with nobody else worse,
and then it has to repeat on the exam seasons.
"""
from dataclasses import asdict

import pandas as pd

import settings
from darko import players
from model import History
from ratings import ROOT
from stage3 import NEXT, Climb, compare, seasons, summary
from stage4 import stage3_model

STEPS = {"shape": dict(shape=[3e4, 3e5, 3e6]), "tracking": dict(tracking=[1e5, 1e6, 1e7]), "fades": dict(fades=["all"])}


def passes(table):
    t = table.set_index("group")
    return bool(t.gain["all regulars"] > t["give or take"]["all regulars"] and t.gain["outliers"] >= 0 and t.gain["game margin"] >= 0)


def repeats(table):
    t = table.set_index("group").gain
    return bool(t["all regulars"] >= 0 and t["game margin"] >= 0)


if __name__ == "__main__":
    climb, base = Climb(seasons(), stage3_model()), players()
    later = History(range(settings.TUNE[0], settings.EXAM[-1] + 1))
    for name, grid in STEPS.items():
        before = climb.pick
        climb.step(name, grid, passes, forced=True)
        tried = climb.last
        old, new = before[NEXT], tried[NEXT]
        runs = {o: later.backtest(o, list(settings.EXAM), final=True) for o in {old, new}}
        table = compare(*(summary(later, runs, dict.fromkeys(settings.EXAM, o), settings.EXAM) for o in (old, new)), base)
        again = repeats(table)
        climb.say(f"{name} on the exam seasons, settings {[asdict(new)[k] for k in grid]}: {'repeats' if again else 'does not repeat'}", table, f"{name} later", again)
        if climb.pick is not before and not again:
            climb.undo(before)
    climb.save("stage6")
