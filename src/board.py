"""Draw the build board from what is actually on disk. Usage: python src/board.py

Reads every built season, writes reports/board/index.html. Rerun it after any rebuild.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import gravity
import settings
from check import SLACK, check
from forecast import gains, report

ROOT = Path(__file__).resolve().parents[1]
SEASONS = range(2012, 2026)  # 2012-13 through 2025-26


def season(y):
    if not (ROOT / "data" / "built" / str(y) / "games.parquet").exists():
        return {"y": y, "g": "", "poss": 0, "out": 0}
    g, _, pos = check(y)
    # 0 = everything exact, 1 = only plus-minus is off, 2 = score or minutes are off
    broken = ~g.score_ok | ~g.poss_ok | (g.max_dsec > SLACK)
    code = (g.max_dpm > 0).astype(int).where(~broken, 2)
    return {"y": y, "g": "".join(map(str, code.sort_index())), "poss": int((~pos.tech).sum()),
            "out": int((~pos.tech & (pos.garbage | pos.heave)).sum())}


def squares(codes, cols, cls, label):
    """One season as an SVG: a patterned field of matching games, with the exceptions drawn on top."""
    n, full = len(codes), len(codes) // cols
    rest = n - full * cols
    rows = full + (rest > 0)
    field = f"M0 0H{cols * 7}V{full * 7}" + (f"H{rest * 7}V{rows * 7}" if rest else "") + "H0Z"
    cells = {c: "".join(f"M{k % cols * 7} {k // cols * 7}h7v7h-7z" for k, x in enumerate(codes) if x == c) for c in "12"}
    dots = {c: "".join(f"M{k % cols * 7} {k // cols * 7}h5.5v5.5h-5.5z" for k, x in enumerate(codes) if x == c) for c in "12"}
    return (f'<svg class="{cls}" viewBox="0 0 {cols * 7} {rows * 7}" role="img" aria-label="{label}"><path class="a" d="{field}"/>'
            f'<path style="fill:var(--bg)" d="{cells["1"]}{cells["2"]}"/><path class="b" d="{dots["1"]}"/><path class="c" d="{dots["2"]}"/></svg>')


def row(d):
    name = f"{d['y']}-{(d['y'] + 1) % 100:02d}"
    g = d["g"]
    if not g:
        return f'<div><span>{name}</span><p class="none" style="margin:0">Not built yet. This season’s log comes in a different format.</p><em></em></div>'
    label = f"{name}: {g.count('0')} of {len(g)} games match on everything, {g.count('2')} are off on score or minutes"
    return (f"<div><span>{name}</span>{squares(g, 128, 'wide', label)}{squares(g, 68, 'slim', label)}"
            f"<em>{g.count('0'):,} of {len(g):,} exact</em></div>")


GROUPS = {"all regulars": "All regulars", "stayed": "Stayed with their team", "moved": "Changed teams",
          "beat box score": "Beat their box score", "trailed box score": "Trailed their box score"}
ORDER = [("average", "m0"), ("box", "m2"), ("rapm", "m1"), ("blend", "m3")]   # the blend is drawn last, on top
SCALE = (3.5, 5.7)                                                           # points per 100, left to right


def forecasts():
    """Stage 2: the typical miss of each baseline, as dots and as a table."""
    G, P = (pd.read_parquet(ROOT / "data" / "forecast" / f"{n}.parquet") for n in ("games", "players"))
    miss, sure = report(G, P)[0].set_index("group"), gains(G, P).set_index("group")
    dots, rows = [], []
    for g, name in GROUPS.items():
        m = miss.loc[g]
        at = lambda v: (v - SCALE[0]) / (SCALE[1] - SCALE[0]) * 100
        assert all(0 <= at(m[c]) <= 100 for c, _ in ORDER)
        marks = "".join(f'<i class="{k}" style="left:{at(m[c]):.1f}%"></i>' for c, k in ORDER)
        label = f"{name}: blend {m.blend:.2f}, RAPM {m.rapm:.2f}, box score {m.box:.2f}, average {m.average:.2f}"
        dots.append(f'<div><span>{name}<small>{int(m.n):,} player-seasons</small></span><div class="track" role="img" aria-label="{label}">{marks}<b style="left:{at(m.blend):.1f}%">{m.blend:.2f}</b></div></div>')
        cells = "".join(f"<td>{m[c]:.2f}</td>" for c in ("blend", "rapm", "box", "average"))
        rows.append(f"<tr><td>{name}</td>{cells}" + "".join(f"<td>{sure.loc[g, c].replace('+/-', '±')}</td>" for c in sure.columns) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in ("Group", "Blend", "RAPM", "Box score", "Average", "Blend’s lead over RAPM", "Blend’s lead over box score"))
    return "\n".join(dots), f"<table><tr>{head}</tr>{''.join(rows)}</table>"


ADDED = {"fading": ("Older seasons, faded", "box_fade"), "age": ("Age curve", "age"), "luck": ("Shooting luck", "luck_def"),
         "defense": ("Opponents’ shots on the floor", "defense"), "matchups": ("Who he guards", "matchups")}
IDEAS = {"outliers": ("Outlier rule", "outliers"), "movers": ("Separate carry-over for movers", "moved"), "gravity": ("Gravity from teammates’ shots", "outliers"),
         "attention": ("Gravity guessed from tracking", "outliers")}


def gain_row(name, small, g, e, reach):
    """One line of a gain chart: a dot, its margin of error, and a dashed line at no change. reach: the axis, left to right."""
    at = lambda v: (v - reach[0]) / (reach[1] - reach[0]) * 100
    assert reach[0] <= g - e and g + e <= reach[1], f"{name} runs off the chart"
    return (f'<div><span>{name}<small>{small}</small></span><div class="track" role="img" aria-label="{name}: miss smaller by {g:.3f}, give or take {e:.3f}">'
            f'<u style="left:{at(0):.1f}%"></u><s style="left:{at(g - e):.1f}%;width:{at(g + e) - at(g - e):.1f}%"></s>'
            f'<i class="m3" style="left:{at(g):.1f}%"></i><b style="left:{at(g):.1f}%">{f"{g:.2f}".replace("-0.00", "0.00").replace("-", "−")}</b></div></div>')


def improvements():
    """Stage 3: how much each addition shrank the miss for regulars, one after the other, and then all of them."""
    log = pd.read_parquet(ROOT / "data" / "forecast" / "stage3.parquet")
    picked = pd.read_parquet(ROOT / "data" / "forecast" / "stage3_options.parquet").query("season in @settings.FORECAST")
    t = log.set_index(["step", "group"])
    out, rows = [], []
    for step, (name, col) in {**ADDED, "total": ("All together", None)}.items():
        g, e = t.loc[(step, "all regulars"), ["gain", "give or take"]]
        assert t.loc[(step, "all regulars"), "keep"], f"{step} was dropped, so the board has to say so"
        used = f"Used in {int((picked[col] > 0).sum())} of {len(picked)} seasons" if col else "Against the stage 2 blend"
        out.append(gain_row(name, used, g, e, (-.03, .26)))
        cells = "".join(f"<td>{t.loc[(step, k), 'gain']:.3f} ± {t.loc[(step, k), 'give or take']:.3f}</td>" for k in ("game margin", *GROUPS))
        rows.append(f"<tr><td>{name}</td>{cells}</tr>")
    head = "".join(f"<th>{h}</th>" for h in ("Added", "Game margin", *GROUPS.values()))
    total = t.loc[("total", "all regulars")]
    return "\n".join(out), f"<table><tr>{head}</tr>{''.join(rows)}</table>", f"{total.before:.2f} to {total.after:.2f}"


def bar():
    """Stage 4: the finished model against the blend for each group, and the ideas that didn't make it."""
    t = pd.read_parquet(ROOT / "data" / "forecast" / "stage4.parquet").set_index(["step", "group"])
    reach, sure = (-.05, .42), ["gain", "give or take"]
    won = [gain_row(name, f"{t.loc[('total', g), 'before']:.2f} to {t.loc[('total', g), 'after']:.2f}", *t.loc[("total", g), sure], reach) for g, name in GROUPS.items()]
    lost = []
    for step, (name, g) in IDEAS.items():
        assert not t.loc[(step, g), "keep"], f"{step} was kept, so the board has to say so"
        lost.append(gain_row(name, f"Judged on {'players who moved' if g == 'moved' else 'outliers'}", *t.loc[(step, g), sure], reach))
    return "\n".join(won), "\n".join(lost)


def final():
    """Stage 5: the exam's result for each group, how often the ranges held, and the two players looked up at the end."""
    folder = ROOT / "data" / "forecast"
    t = pd.read_parquet(folder / "exam.parquet").query("step == 'exam'").set_index("group")
    P = pd.read_parquet(folder / "exam_players.parquet")
    names = {"all regulars": GROUPS["all regulars"], "outliers": "Outliers, both kinds", **GROUPS}
    dots = [gain_row(name, f"{t.before[g]:.2f} to {t.after[g]:.2f}", t.gain[g], t["give or take"][g], (-.08, .56)) for g, name in names.items()]
    rows = [f"<tr><td>{name}</td><td>{t.n[g]:,}</td><td>{t.before[g]:.2f}</td><td>{t.after[g]:.2f}</td><td>{t.gain[g]:.3f} ± {t['give or take'][g]:.3f}</td></tr>"
            for g, name in {"game margin": "Game margin", **names}.items()]
    table = f"<table><tr><th>Group</th><th>Count</th><th>Blend’s miss</th><th>This model’s miss</th><th>Gain</th></tr>{''.join(rows)}</table>"
    f = pd.read_parquet(folder / "forecasts.parquet").rename(columns={"def": "dfn"})
    signed = lambda v: f"{v:+.1f}".replace("-", "−")
    duo = ""
    for name in ("Stephen Curry", "Draymond Green"):
        cells = "".join(f"<tr><td>{v.season}-{(v.season + 1) % 100:02d}</td><td>{signed(v.off)}</td><td>{signed(v.dfn)}</td><td>{signed(v.total)}</td><td>{v.rank}</td><td>{signed(v.miss)}</td></tr>"
                        for v in f[f.name == name].itertuples())
        duo += f"<table><caption>{name}</caption><tr><th>Season</th><th>Offense</th><th>Defense</th><th>Total</th><th>Rank</th><th>Result</th></tr>{cells}</table>"
    return {"exam": "\n".join(dots), "exam_table": table, "held": f"{P.inside.mean() * 100:.0f}", "regulars": f"{len(P)}", "duo": duo}


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        data = list(ex.map(season, SEASONS))
    games = "".join(d["g"] for d in data)
    poss = sum(d["poss"] for d in data)
    done, total = sum(bool(d["g"]) for d in data), len(data)
    pattern = ('<svg width="0" height="0" style="position:absolute" aria-hidden="true"><pattern id="a" width="7" height="7" patternUnits="userSpaceOnUse">'
               '<rect width="5.5" height="5.5" style="fill:var(--star)"/></pattern></svg>')
    dots, table = forecasts()
    added, added_table, fell = improvements()
    won, lost = bar()
    boxed, guessed = gravity.score()
    fill = {**final(), "boxed": f"{boxed * 100:.0f}", "guessed": f"{guessed * 100:.0f}", "won": won, "lost": lost, "added": added, "added_table": added_table, "fell": fell, "dots": dots, "table": table, "title": f"{done} of {total} seasons rebuilt", "sub": f"That’s {len(games):,} games and {poss:,} possessions, each with its ten players.",
            "pct": f"{done / total * 100:.0f}", "stage1": f"{done} of {total} seasons" if done < total else "Done",
            **{f"k{c}": f"{games.count(c):,}" for c in "012"}, "out": f"{sum(d['out'] for d in data) / poss:.1%}", "grid": pattern + "\n" + "\n".join(map(row, data))}
    page = (ROOT / "src" / "board.template").read_text()
    for k, v in fill.items():
        assert "{{" + k + "}}" in page, k
        page = page.replace("{{" + k + "}}", v)
    assert "{{" not in page and "<script" not in page  # plain HTML, so it shows in any viewer
    out = ROOT / "reports" / "board"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    print({"games": len(games), "exact": games.count("0"), "plus-minus only": games.count("1"), "needs a look": games.count("2"), "possessions": poss, "KB": len(page) // 1024})
