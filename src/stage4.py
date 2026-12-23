"""Try the ideas meant for outliers and movers on top of the stage 3 model. Usage: python src/stage4.py

Same procedure as stage3.py, with the stricter rule in settings.py: an idea has to help the group it is meant for
by more than its margin of error, and hurt neither regulars nor game margins.
"""
import numpy as np
import pandas as pd

import settings
from forecast import regulars
from model import Options
from ratings import ROOT
from stage3 import Climb, compare, seasons, summary

STEPS = {
    "outliers": dict(tail=[0, 2, 4, 8], split=[False, True]),
    "movers": dict(movers=[True]),
    "gravity": dict(gravity=[1000, 4000, 16000]),
    "attention": dict(attention=[True]),
}


def passes(group):
    def rule(table):
        t = table.set_index("group")
        return bool(t.gain[group] > t["give or take"][group] and t.gain["all regulars"] >= 0 and t.gain["game margin"] >= 0)
    return rule


def stage3_model():
    return saved_options("stage3")


def saved_options(stage):
    """{season: the settings kept at the end of a stage}"""
    t = pd.read_parquet(ROOT / "data" / "forecast" / f"{stage}_options.parquet").set_index("season")
    return {T: Options(**{k: v.item() if hasattr(v, "item") else v for k, v in row.items()}) for T, row in t.to_dict("index").items()}


def lean(base, *models):
    """How far each group beat its forecast on average. Near zero means nothing systematic is left to fix."""
    out = {}
    for name, (_, P) in models:
        t, groups = regulars(base.merge(P, on=["season", "player"]))
        out[name] = {k: np.average(t[v].miss, weights=t[v].poss) for k, v in groups.items()}
    return pd.DataFrame(out).rename_axis("group").reset_index()


if __name__ == "__main__":
    climb = Climb(seasons(), stage3_model())
    for name, grid in STEPS.items():
        climb.step(name, grid, passes(settings.STAGE4[name]))
    climb.without()
    blend = {T: Options() for T in climb.pick}
    climb.run((o, T) for T, o in blend.items())
    was = summary(climb.H, climb.runs, blend)
    climb.say("THE BAR: the finished model against the stage 2 blend", compare(was, climb.now, climb.base), "total")
    left = lean(climb.base, ("blend", was), ("model", climb.now))
    print("\nhow far each group beat its forecast, on average\n" + left.round(2).to_string(index=False))
    left.to_parquet(ROOT / "data" / "forecast" / "lean.parquet")
    climb.save("stage4")
