"""Choose five settings together, each season's from the seasons before it. Usage: python src/retune.py   (a few minutes)

They were picked early and one at a time. The rule is in settings.py. Running every combination through History.backtest
would take most of an hour, but a forecast only depends on sums over player pairs, so the possessions are summed once.
"""
import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from scipy.linalg import solve

import settings
from model import History
from ratings import ROOT, STATS
from stage3 import FIRST, NEXT, compare
from stage4 import saved_options

OUT = ROOT / "data" / "forecast"
KNOBS = list(settings.RETUNE)


class Quick:
    """The same forecasts as History.backtest, from sums. Only for options that differ in KNOBS."""

    def __init__(self, H, base):
        self.H, self.base, self.box, self.edge, self.sums = H, base, {}, {}, {}
        for T in H.years:
            s = H.season[T]
            X, y = s.design()[:, 1:], s.pts - s.pts.mean()                # home, then every player's offense and minus defense
            mean = np.asarray(X.mean(0)).ravel()
            self.sums[T] = ((X.T @ X).toarray() - len(y) * np.outer(mean, mean), X.T @ y, y @ y, len(y))

    def prepare(self, asof):
        """Both parts of every rating after season `asof`, for each combination."""
        H, base, n = self.H, self.base, self.H.n
        seasons = [t for t in H.years if t <= asof]
        k, seen, W = len(STATS), np.unique(np.concatenate([H.stat[t]["where"] for t in seasons])), {}
        for pad in settings.RETUNE["pad"]:
            o = replace(base, pad=pad)
            W[pad], E = H.weights(asof, o), {t: H.evidence(t, None, o) for t in seasons}
            for fade in settings.RETUNE["box_fade"]:
                tot, extra, poss = np.zeros((n, k)), np.zeros((n, E[asof].shape[1] - k)), np.zeros(n)
                for t in seasons:
                    a, b = H.rates(t)
                    f, at = fade ** (asof - t), H.stat[t]["where"]
                    tot[at] += f * a
                    extra[at] += f * E[t][:, k:] * b[:, None]
                    poss[at] += f * b
                now = np.c_[tot / (poss + pad)[:, None] * 100, extra / np.maximum(poss, 1)[:, None]]
                self.box[asof, pad, fade] = np.c_[now @ W[pad][0], now @ W[pad][1]]
        for fade in settings.RETUNE["edge_fade"]:
            A, c = np.zeros((2 * n, 2 * n)), np.zeros((2 * n, 2 * len(W)))
            for t in seasons:
                p, w, f = H.stat[t][None], np.r_[H.stat[t]["where"], H.stat[t]["where"] + n], fade ** (asof - t)
                A[np.ix_(w, w)] += f * p["A"]
                y = p["c"][:, :2] @ np.array([[1, 1], [base.luck_off, base.luck_def]])
                for j, pad in enumerate(W):
                    E = H.evidence(t, None, replace(base, pad=pad))
                    c[w, 2 * j:2 * j + 2] += f * (y - (p["A"] @ np.r_[E @ W[pad][0], E @ W[pad][1]])[:, None])
            i = np.r_[seen, seen + n]
            A, c = A[np.ix_(i, i)], c[i]
            for off, dfn in itertools.product(settings.RETUNE["pull_off"], settings.RETUNE["pull_def"]):
                L = A.copy()
                L[np.diag_indices_from(L)] += np.r_[np.full(len(seen), off), np.full(len(seen), dfn)]
                u = np.zeros((2 * n, c.shape[1]))
                u[i] = solve(L, c, assume_a="pos", overwrite_a=True)
                for j, pad in enumerate(W):
                    self.edge[asof, pad, fade, off, dfn] = np.c_[u[:n, 2 * j], u[n:, 2 * j + 1]]
        known = np.zeros(n, bool)
        known[seen] = True
        self.box[asof] = known

    def errors(self, o, last):
        """{season: the miss per possession, squared}, as History.backtest reports it."""
        H, A, c, out = self.H, 0, 0, {}
        for T in range(H.years[0] + 1, last + 1):
            key = replace(o, age=False, split=False, movers=False, tracking=0.0, start=0.0, start_from="facts", unsure=0.0)
            with H.gate:
                H.kept["parts", T - 1, key] = self.box[T - 1, o.pad, o.box_fade], self.edge[T - 1, o.pad, o.edge_fade, o.pull_off, o.pull_def], self.box[T - 1]
            blocks, m = H.about(T, o), len(H.stat[T]["where"])
            with H.gate:
                del H.kept["parts", T - 1, key]
            cols, pull = [np.r_[1.0, np.zeros(2 * m)][:, None]], [0.0]
            for off, dfn, hold in blocks:
                cols += [np.r_[np.zeros((1, off.shape[1])), off, np.zeros((m, off.shape[1]))], np.r_[np.zeros((1 + m, dfn.shape[1])), dfn]]
                pull += [hold] * (off.shape[1] + dfn.shape[1])
            F, (G, y, yy, n) = np.concatenate(cols, 1), self.sums[T]
            a, b = F.T @ G @ F, F.T @ y
            if T >= FIRST:
                w = np.linalg.lstsq(A + np.diag(pull), c, rcond=None)[0]
                out[T] = float((yy - 2 * w @ b + w @ a @ w) / n)
            A, c = A + a, c + b
        return out


if __name__ == "__main__":
    clock = time.time()
    base = saved_options("stage7")[NEXT]
    H = History(range(settings.TUNE[0], settings.EXAM[-1] + 1))
    quick = Quick(H, base)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(quick.prepare, range(settings.TUNE[0], settings.EXAM[-1])))
    print(f"prepared in {time.time() - clock:.0f}s", flush=True)
    tried = [replace(base, **dict(zip(KNOBS, v))) for v in itertools.product(*settings.RETUNE.values())]
    with ThreadPoolExecutor(4) as ex:
        errors = pd.DataFrame(dict(enumerate(ex.map(lambda o: quick.errors(o, settings.EXAM[-1]), tried)))).T
    errors = pd.concat([pd.DataFrame([[getattr(o, k) for k in KNOBS] for o in tried], columns=KNOBS), errors], axis=1)
    errors.columns = errors.columns.astype(str)
    errors.to_parquet(OUT / "stage9_errors.parquet")
    print(f"{len(tried)} combinations in {time.time() - clock:.0f}s", flush=True)
    pick = {T: tried[int(errors[[str(t) for t in range(FIRST, T)]].sum(axis=1).to_numpy().argmin())] for T in [*settings.FORECAST, NEXT]}
    print(pd.DataFrame([{"season": T, **{k: getattr(o, k) for k in KNOBS}} for T, o in pick.items()]).to_string(index=False), flush=True)
    late = {**pick, **dict.fromkeys(settings.EXAM, pick[NEXT])}
    todo = {o: [T for T in late if late[T] == o or o == base] for o in {base, *late.values()}}
    with ThreadPoolExecutor(3) as ex:
        runs = dict(zip(todo, ex.map(lambda x: H.backtest(*x, final=True), todo.items())))
    gap = max(abs(r["error"] - errors.loc[tried.index(o), str(T)]) for o, d in runs.items() for T, r in d.items())
    print("largest difference between the quick sums and the real forecast:", gap)
    assert gap < 1e-3
    known = pd.concat([pd.read_parquet(OUT / f"{f}.parquet")[["season", "player", "poss", "gap", "prev_poss", "stayed", "moved", "team"]] for f in ("players", "exam_players")])
    of = lambda p, seasons: tuple(map(pd.concat, zip(*[H.summarize(T, runs[p(T)][T]["miss"]) for T in seasons])))
    log = []
    for span, seasons in (("2015-16 to 2022-23", settings.FORECAST), ("exam seasons", settings.EXAM)):
        t = compare(of(lambda T: base, seasons), of(late.get, seasons), known[known.season.isin(seasons)])
        print(f"\n{span}\n" + t.round(3).to_string(index=False), flush=True)
        log.append(t.assign(span=span))
    early, exam = (t.set_index("group") for t in log)
    main = ["game margin", "all regulars", "outliers"]
    keep = early.gain["game margin"] > early["give or take"]["game margin"] and (early.gain[main] >= 0).all() and (exam.gain[main] >= 0).all()
    print("\nretuning:", "keep" if keep else "drop", f"({time.time() - clock:.0f}s)")
    pd.concat(log).assign(keep=keep).to_parquet(OUT / "stage9.parquet")
    pd.DataFrame([{"season": T, **asdict(o)} for T, o in pick.items()]).to_parquet(OUT / "stage9_options.parquet")
