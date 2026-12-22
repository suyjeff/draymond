"""Compare our single-season RAPM with a published one. Usage: python src/published.py

The published tables are by Simon Zou and Raj Vir, regular seasons 2012-13 to 2018-19:
https://basketball-analytics.gitlab.io/rapm-data/
"""
import json, unicodedata
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

import settings
from fetch import RAW, get
from ratings import Season, rapm

URL = "https://basketball-analytics.gitlab.io/rapm-data/data/{y}-{e:02d}-rapm.json"
YEARS = range(2012, 2019)


def plain(name):
    """Same player, same spelling: drop accents, dots, and Jr. or III."""
    t = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace(".", "").replace("'", "").replace("-", " ").split()
    return " ".join(w for w in t if w not in ("jr", "sr", "ii", "iii", "iv"))


def compare(y):
    get(URL.format(y=y, e=(y + 1) % 100), RAW / "published" / f"{y}.json")
    rows = json.loads((RAW / "published" / f"{y}.json").read_text())["data"]
    pub = pd.DataFrame(rows, columns=["rank", "name", "team", "poss", "o", "d", "total"])
    s = Season(y)
    _, _, o, d = rapm(s, settings.RAPM)
    b = pd.read_csv(RAW / str(y) / "box.csv", usecols=["person_id", "first_name", "family_name"], low_memory=False).drop_duplicates("person_id")
    names = {p: plain(f"{f} {l}") for p, f, l in zip(b.person_id, b.first_name.fillna(""), b.family_name)}
    ours = pd.DataFrame({"key": [names[p] for p in s.players], "our_o": o, "our_d": d, "our_poss": s.poss})
    pub["key"] = pub.name.map(plain)
    traded = pub.key.isin(pub.key[pub.team == "TOT"])
    pub = pub[~traded | (pub.team == "TOT")]                         # traded players: use the row for all their teams
    one = lambda t: t[~t.key.duplicated(keep=False)]                 # two players with one name: leave both out
    m = one(ours).merge(one(pub), on="key", how="left")
    big = m[m.our_poss >= settings.REGULAR]
    ok = big[big.total.notna()]
    c = lambda a, b: np.corrcoef(a, b)[0, 1]
    return {"season": y, "players": len(ok), "unmatched": len(big) - len(ok), "total": c(ok.our_o + ok.our_d, ok.total), "offense": c(ok.our_o, ok.o), "defense": c(ok.our_d, ok.d)}


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        t = pd.DataFrame(ex.map(compare, YEARS))
    print(t.round(3).to_string(index=False))
