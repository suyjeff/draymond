"""Draw the build board from what is actually on disk. Usage: python src/board.py

Reads every built season, writes reports/board/index.html. Rerun it after any rebuild.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check import SLACK, check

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


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        data = list(ex.map(season, SEASONS))
    games = "".join(d["g"] for d in data)
    poss = sum(d["poss"] for d in data)
    done, total = sum(bool(d["g"]) for d in data), len(data)
    pattern = ('<svg width="0" height="0" style="position:absolute" aria-hidden="true"><pattern id="a" width="7" height="7" patternUnits="userSpaceOnUse">'
               '<rect width="5.5" height="5.5" style="fill:var(--star)"/></pattern></svg>')
    fill = {"title": f"{done} of {total} seasons rebuilt", "sub": f"That’s {len(games):,} games and {poss:,} possessions, each with its ten players.",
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
