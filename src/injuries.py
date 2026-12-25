"""Do the league's injury reports tell us who plays? Usage: python src/injuries.py --fetch   (the reports: once, about 3 minutes)
                                                       python src/injuries.py           (the test, after src/playing.py)
Once the regular season of 2026-27 is over, the test ends with the verdict of the retest. Run src/levers.py and --fetch first, for the last games.

Playing time only, and nothing here is used by the forecasts we publish. The rules are in docs/stages.md, stage 20.
The reports are the league's own PDFs, at URL below. Only the text of the one report a day that counts is kept, in
data/raw/<season>/reports.json.gz (1.4 MB for all seasons). Reading them needs `pdftotext`, from poppler. --look shows how well they were read.
"""
import gzip
import json
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

import odds
import playing
import settings
from fetch import RAW
from ratings import ROOT
from stage3 import FIRST

URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}.pdf"
SEASONS = range(2018, settings.TRACKED + 1)
STATUS = ("Out", "Doubtful", "Questionable", "Probable", "Available")
GROUPS = ("out", "g league", "doubtful", "questionable", "probable", "available", "not listed")
NEW_YORK = "America/New_York"
RENAMED = {("kanter", "enes"): ("freedom", "enes"), ("williams", "jeenathan"): ("williams", "nate"), ("carrington", "carlton"): ("carrington", "bub")}   # on the report: in the box scores
START = pd.Timestamp("2018-12-17")                                          # the first report, that evening
QUARTERS = pd.Timestamp("2025-12-22")                                       # from this day on there is a report every 15 minutes, and its name has the minutes


# ---- getting the reports ----

def names(day):
    """The names a day's report could have, latest first: from CUTOFF back to 5 pm the day before. Older names only have the hour, and
    the report can be from later in that hour, so the time printed on it decides."""
    end, start = day + pd.Timedelta(hours=settings.CUTOFF), day - pd.Timedelta(hours=7)
    if end >= QUARTERS + pd.Timedelta(hours=settings.CUTOFF):
        for at in pd.date_range(start, end, freq="15min")[::-1]:
            if at >= QUARTERS:
                yield f"{at:%Y-%m-%d_%I_%M%p}"
    for at in pd.date_range(start, end, freq="h")[::-1]:
        if at < QUARTERS:
            yield f"{at:%Y-%m-%d_%I%p}"


def download(name):
    """A report and when the league's server says it was published, or None if there is none by that name."""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL.format(name), headers={"User-Agent": "research-script"}), timeout=60) as r:
                return r.read(), pd.Timestamp(parsedate_to_datetime(r.headers["Last-Modified"])).tz_convert(NEW_YORK)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):                                        # what the server says for a file it doesn't have
                return None
            if attempt == 3:
                raise
        except OSError:
            if attempt == 3:
                raise
        time.sleep(3 * (attempt + 1))


def stamp(text):
    """The time printed at the top of a report, in New York."""
    m = re.search(r"Injury Report:\s*(\d\d/\d\d/\d\d)\s+(\d\d:\d\d [AP]M)", text)
    return pd.to_datetime(" ".join(m.groups()), format="%m/%d/%y %I:%M %p")


def in_time(day, printed, published):
    """Was a report out in time to forecast the games of `day`? `published` has a time zone, `printed` is New York's clock."""
    return printed <= day + pd.Timedelta(hours=settings.CUTOFF) and published.tz_localize(None) < day + pd.Timedelta(hours=12)


def report(day):
    """The last report of a day that counts, or None."""
    for name in names(day):
        got = download(name)
        if got is None:
            continue
        text = subprocess.run(["pdftotext", "-layout", "-", "-"], input=got[0], capture_output=True, check=True).stdout.decode()
        printed = stamp(text)
        if in_time(day, printed, got[1]):
            return {"printed": str(printed), "published": str(got[1]), "text": text}


def folder(y):
    return RAW / str(y) / "live" if y == settings.TRACKED else RAW / str(y)


def fetch(y):
    """The reports of every game day of a season so far. Days already on file aren't asked for again."""
    path = RAW / str(y) / "reports.json.gz"
    have = json.loads(gzip.decompress(path.read_bytes())) if path.exists() else {}
    have = {d: r for d, r in have.items() if r}
    games = playing.schedule(y, folder(y))
    every = games.day[games.game.isin(playing.boxes(y, folder(y)).game)].drop_duplicates().sort_values()
    days = [d for d in every if d > START and str(d.date()) not in have]
    with ThreadPoolExecutor(12) as ex:
        new = {str(d.date()): r for d, r in zip(days, ex.map(report, days)) if r is not None}      # a day without one is asked for again next time
    if len(days) - len(new) > 2:                                            # one day in 2023-24 really has none. A server that turns us away looks the same
        raise SystemExit(f"{len(days) - len(new)} of {len(days)} days in {y} have no report. Is {URL.split('/')[2]} blocked? Nothing was saved.")
    path.write_bytes(gzip.compress(json.dumps({**have, **new}).encode()))
    print(y, f"{len(every)} days with games, {len(have) + len(new)} with a report")


# ---- reading them ----

def teams(y):
    """Every team's id and name by its three letters."""
    t = pd.read_parquet(folder(y) / "schedule.parquet", columns=["home_team_abbreviation", "home_team_id", "home_team_name"]).drop_duplicates("home_team_abbreviation")
    return {a: (int(i), "LA Clippers" if a == "LAC" else n) for a, i, n in t.itertuples(index=False, name=None)}


def around(lines, i, who):
    """The parts of a player's reason on the lines right above and below his, where a long one is wrapped: what starts right of his name."""
    right = re.search(re.escape(who), lines[i]).end()
    out = []
    for j in (i - 1, i + 1):
        cells = list(re.finditer(r"\S+(?: \S+)*", lines[j])) if 0 <= j < len(lines) else []
        own = [c[0] for c in cells if c.start() >= right and c[0] != "-"]
        out.append(" ".join(own) if own and not any(c[0] in STATUS or "NOT YET SUBMITTED" in c[0] for c in cells) else "")
    return out


def read(text, by):
    """The rows of a report: day, matchup, team, player, status, reason on his line, whole reason. A team that hasn't submitted has the status "waiting" and one
    with nobody to list has "", both without a player. `by` is teams(). Also returns the lines that look like a player but couldn't be read."""
    day = pair = team = None
    rows, lost, on = [], [], {}
    lines = text.replace("\f", "").splitlines()
    for i, line in enumerate(lines):
        if m := re.match(r"\s*(\d\d/\d\d/\d{4})\b", line):                 # the time after it can be missing
            day, line = pd.to_datetime(m[1], format="%m/%d/%Y"), line[m.end():]
        line = re.sub(r"^\s*\d\d:\d\d \(ET\)", "", line)
        if m := re.match(r"\s*([A-Z]{3})@([A-Z]{3})\b", line):
            pair, team, line = m.groups(), None, line[m.end():]
            on.update({(day, pair, by[a][0]): False for a in pair if a in by and (day, pair, by[a][0]) not in on})
        cells = [c for c in re.split(r"\s{2,}", line.strip()) if c]
        if not cells or pair is None:
            continue
        for a in pair:                                                      # a long team name can go on in the next line, so the start is enough
            if a in by and len(cells[0]) > 3 and by[a][1].startswith(cells[0]):
                team, cells = by[a][0], cells[1:]
                break
        if any("NOT YET SUBMITTED" in c for c in cells):
            rows.append((day, pair, team, "", "waiting", "", ""))
            on[day, pair, team] = True
            continue
        at = next((i for i, c in enumerate(cells) if c in STATUS), None)
        if at is None:
            continue
        who = next((c for c in cells[:at] if "," in c), None)
        if who is None or team is None or day is None:
            lost.append(line.strip())
            continue
        reason, (above, below) = " ".join(cells[cells.index(who) + 1:at] + cells[at + 1:]), around(lines, i, who)
        rows.append((day, pair, team, who, cells[at], reason, " ".join(f"{above} {reason} {below}".split())))
        on[day, pair, team] = True
    return rows + [(*k, "", "", "", "") for k, named in on.items() if not named], lost


def plain(name):
    """A name without accents, dots, or Jr. and the like."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s))


def people(y):
    """Everyone in a box score of the season: team, player, last and first name."""
    b = pd.read_csv(folder(y) / "box.csv", usecols=["team_id", "person_id", "first_name", "family_name", "season_type_id"], low_memory=False)
    b = b[b.season_type_id == 2].drop_duplicates(["team_id", "person_id"])
    return pd.DataFrame({"team": b.team_id, "player": b.person_id, "last": b.family_name.map(plain), "first": b.first_name.map(plain)})


def group(status, reason):
    return "g league" if status == "Out" and "G LEAGUE" in reason.upper() else status.lower()


def listed(y):
    """Who was on the report that counts, for games of that same day: day, team, player, group. Teams that have submitted are in
    the second table. Whoever isn't in a box score with his team all season is left out: we never forecast him."""
    by, rows, lost = teams(y), [], []
    g = playing.schedule(y, folder(y))
    real = set(g.groupby(["day", "game"]).team.agg(frozenset).reset_index("game", drop=True).items())      # a postponed game can still be printed
    for d, r in json.loads(gzip.decompress((RAW / str(y) / "reports.json.gz").read_bytes())).items():
        day = pd.Timestamp(d)
        assert in_time(day, pd.Timestamp(r["printed"]), pd.Timestamp(r["published"])), f"The report for {d} came out too late"
        got, bad = read(r["text"], by)
        lost += bad
        rows += [(x[0], *x[2:], pd.Timestamp(r["printed"]) >= day) for x in got if x[0] == day and (day, frozenset(by[a][0] for a in x[1] if a in by)) in real]
    t = pd.DataFrame(rows, columns=["day", "team", "name", "status", "reason", "whole", "morning"])
    waiting = t[t.status == "waiting"][["day", "team"]].drop_duplicates().assign(waiting=True)
    sent = t[["day", "team", "morning"]].drop_duplicates(["day", "team"]).merge(waiting, on=["day", "team"], how="left")
    sent = sent[sent.waiting.isna()].drop(columns="waiting")
    t = t[t.name != ""]
    t = t.assign(last=t.name.str.split(",").str[0].map(plain), first=t.name.str.split(",", n=1).str[1].map(plain), group=[group(s, r) for s, r in zip(t.status, t.reason)])
    now = [RENAMED.get(k, k) for k in zip(t["last"], t["first"])]
    t = t.assign(last=[k[0] for k in now], first=[k[1] for k in now])
    p = people(y)
    exact = t.merge(p, on=["team", "last", "first"], how="left")
    alone = p.assign(first=p["first"].str[0]).drop_duplicates(["team", "last", "first"], keep=False).set_index(["team", "last", "first"]).player      # Nic for Nicolas
    short = pd.Series(alone.reindex(pd.MultiIndex.from_arrays([exact.team, exact["last"], exact["first"].str[0]])).to_numpy(), exact.index)
    exact["player"] = exact.player.fillna(short)
    missing = exact[exact.player.isna()]
    found = exact.dropna(subset=["player"]).astype({"player": int}).drop_duplicates(["day", "team", "player"], keep="last")
    return found[["day", "team", "player", "group", "whole"]], sent, missing, lost


def season(y):
    """playing.season() with the group every player is in. Blank if his team has no report."""
    if y == settings.TRACKED:
        b, games = playing.boxes(y, folder(y)), playing.schedule(y, folder(y))
        t = playing.table(b, playing.numbered(games[games.game.isin(b.game)].copy()), playing.before(y))
    else:
        t = playing.season(y)
    if y not in SEASONS:
        return t.assign(group="", morning=False)
    who, sent, *_ = listed(y)
    t = t.merge(sent, on=["day", "team"], how="left").merge(who.drop(columns="whole"), on=["day", "team", "player"], how="left")
    t["group"] = np.where(t.morning.isna(), "", t.group.fillna("not listed"))
    return t.assign(morning=t.morning.eq(True))


# ---- the two steps ----

def learn(tables, fit):
    """What each group says, from whole seasons with reports. {group: (weights, minutes when he plays over his usual ones)}. Weights are
    of stage 16's facts for `not listed`, and of 1 and stage 16's chance for the others."""
    t = pd.concat(tables, ignore_index=True)
    t = t[t.known & (t.group != "")]
    usual, on = t[f"usual_{fit[0]}"].to_numpy(), (t.minutes_played > 0).to_numpy()
    z, out = playing.chances(t, usual, fit[1]), {}
    for k in GROUPS:
        m = (t.group == k).to_numpy()
        played = m & on
        X = playing.columns(t[m], usual[m]) if k == "not listed" else np.column_stack([np.ones(m.sum()), z[m]])
        out[k] = (odds.probit(X, on[m].astype(float)) if m.sum() >= settings.SEEN else None, t.minutes_played.to_numpy()[played].sum() / usual[played].sum() if played.sum() >= settings.SEEN else 1.0)
    return out


def tonight(t, fit, says):
    """playing.tonight() and the same with each of the two steps, next to the chance that he plays."""
    usual = t[f"usual_{fit[0]}"].to_numpy()
    out = playing.tonight(t, fit).rename(columns={"expect": "stage16"})
    z = playing.chances(t, usual, fit[1])
    new, ratio = z.copy(), np.ones(len(t))
    first = ~t.known.groupby([t.game, t.team]).transform("any").to_numpy()
    for k, (w, r) in says.items():
        m = (t.group == k).to_numpy() & t.known.to_numpy() & ~first
        ratio[m] = r
        if w is not None:
            new[m] = (playing.columns(t[m], usual[m]) if k == "not listed" else np.column_stack([np.ones(m.sum()), z[m]])) @ w
    use = (t.group != "").to_numpy() & t.known.to_numpy() & ~first
    out["listed"] = np.where(use, norm.cdf(new) * usual, out.stage16)
    out["limits"] = np.where(use, out.listed * ratio, out.listed)
    out["limits alone"] = np.where(use, out.stage16 * ratio, out.stage16)
    return out.assign(group=t.group, morning=t.morning, known=t.known, before=norm.cdf(z), after=norm.cdf(new))


STEPS = ["stage16", "listed", "limits", "limits alone"]                      # the last is what `limits` means if `listed` fails


def misses(x, times, w, g, y):
    """Our forecasts of a season as errors: one table of players' minutes, one of games. `times` is who really played."""
    p = None
    for c in STEPS:
        e = odds.full(x[["game", "team", "player"]].assign(expect=x[c])).rename(columns={"expect": c})
        p = e if p is None else p.merge(e, on=["game", "team", "player"], how="outer")
    morning = x.groupby("game").morning.any()
    p = p.merge(times[["game", "team", "player", "played"]], on=["game", "team", "player"], how="outer")
    p = p.fillna({**dict.fromkeys(STEPS, 0.0), "played": 0.0})
    P = pd.DataFrame({"season": y, "team": p.team, "game": p.game, **{c: p[c] - p.played for c in STEPS}})
    G = g.assign(season=y, **{c: playing.scored(x[["game", "team", "player"]].assign(expect=x[c]), w, g) for c in STEPS})
    return P.assign(morning=P.game.map(morning).eq(True)), G.assign(morning=G.game.map(morning).eq(True))


def judged(P, M, a, b, spans):
    """playing.judge() for minutes and for games, every span on its own core."""
    jobs = [(t[t.season.isin(s)][["season", a, b, *sides]], a, b, sides, [(n, s)]) for t, sides in ((P, ["team"]), (M, ["home", "away"])) for n, s in spans]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(playing.judge, *zip(*jobs)))
    return pd.concat(out[:len(spans)]), pd.concat(out[len(spans):])


def verdict(P, M, G, a, b):
    """The rule for step `a` against `b`."""
    spans = [("2019-20 to 2022-23", settings.REPORTED), ("exam seasons", settings.EXAM), ("all seven, no say", [*settings.REPORTED, *settings.EXAM]), *((f"{y}-{(y + 1) % 100}", [y]) for y in [*settings.REPORTED, *settings.EXAM])]
    minutes, games = judged(P, M, a, b, spans)
    late = G[G.season.isin(odds.SEASONS)]
    gain, sure = odds.closer(late, f"{a} chance", f"{b} chance")
    print(f"\n===== {a} against {b}\nTypical miss: minutes per player\n{minutes.round(4).to_string()}\n\nTypical miss: game margin\n{games.round(4).to_string()}\n\nBrier score, 2021-22 to 2025-26: gain {gain:.4f} ± {sure:.4f}")
    m, g = minutes.iloc[0], games.iloc[0]
    exam = minutes.gain.iloc[1] >= 0 and games.gain.iloc[1] >= 0
    if a == "listed":                                                       # the two steps have rules of their own
        ok = {"both misses fall": m.gain > settings.BAR * m["give or take"] and g.gain > settings.BAR * g["give or take"], "holds on the exam seasons": exam, "Brier score no worse": gain >= 0}
    else:
        ok = {"minutes gain": m.gain > settings.BAR * m["give or take"], "games no worse": g.gain >= -g["give or take"], "holds on the exam seasons": exam}
    print("\nthe rule:", {k: bool(v) for k, v in ok.items()}, "->", "passes" if all(ok.values()) else "fails")
    return all(ok.values())


def this_season(T):
    """The season being played as errors, replayed as in grade.replayed(), and whether its regular season is over. Until then
    the clean games of the retest are left out, so nobody sees them early."""
    import grade
    import levers
    import live_season
    import simulate
    import today
    y = settings.TRACKED
    s, games, *_, dropped = live_season.season()
    day = playing.schedule(y, folder(y)).drop_duplicates("game").set_index("game").day
    over = len(games) + len(dropped) >= live_season.GAMES and not (day.reindex(dropped) > pd.Timestamp.now() - pd.Timedelta(days=4)).any()      # the latest can still be filled in
    if over:
        out = json.loads(gzip.decompress((RAW / str(y) / "reports.json.gz").read_bytes()))
        gone = [d for d in map(str, day[(day >= settings.RETEST_FROM) & day.index.isin(games.game)].dt.date.unique()) if d not in out]
        if len(gone) > 2:                                                   # as many as fetch() lets through
            raise SystemExit(f"{len(gone)} days have no injury report on file, the first {min(gone)}. Run src/injuries.py --fetch first.")
        print(f"\nLeft out of margins and chances because their possessions are incomplete: games {dropped or 'none'}\nDays without a report, where stage 16 stands: {gone or 'none'}")
    v = levers.debut(pd.read_csv(levers.FORECASTS), today.LIVE)
    w = grade.weekly(s, v[v.version == settings.JOINED])
    g = games[games.game.isin(w.week.index)][["game", "home", "away"]].merge(grade.results().drop(columns=["home", "away"]), on="game", validate="1:1")
    fit = simulate.learned(y)
    x = tonight(T[y], fit, learn([T[k] for k in SEASONS if k < y], fit))
    b = playing.boxes(y, folder(y))
    P, G = misses(x, b[b.played > 0], w, g, y)
    P = P.assign(clean=P.game.map(day) >= settings.RETEST_FROM)
    G = G.assign(clean=G.day >= settings.RETEST_FROM)
    return (P, G, over) if over else (P[~P.clean], G[~G.clean], over)


def seen(P, M, G):
    """2026-27 before the retest's clean games. For information only."""
    y = settings.TRACKED
    for name, t, sides in (("minutes per player", P, ["team"]), ("game margin", M, ["home", "away"])):
        print(f"\n2026-27 before {settings.RETEST_FROM}: {name}\n" + pd.concat([playing.judge(t, a, "stage16", sides, [(a, [y])]).rename(columns={a: "miss"}) for a in STEPS[1:]]).round(4).to_string())
    for a in STEPS[1:]:
        print(a, "Brier gain {:.4f} ± {:.4f}".format(*odds.closer(G, f"{a} chance", "stage16 chance")))


def retest(P, M, G):
    """The rule of the retest in docs/stages.md, stage 20: `listed` against stage 16. Of the season being played, these are its clean games only."""
    y = settings.TRACKED
    minutes, games = judged(P, M, "listed", "stage16", [("clean games", [y]), ("2019-20 to 2026-27", [*settings.REPORTED, *settings.EXAM, y])])
    gain, sure = odds.closer(G[G.season == y], "listed chance", "stage16 chance")
    print(f"\n===== The retest: listed against stage16, clean games from {settings.RETEST_FROM} on\nTypical miss: minutes per player\n{minutes.round(4).to_string()}\n\nTypical miss: game margin\n{games.round(4).to_string()}\n\nBrier score, clean games: gain {gain:.4f} ± {sure:.4f}")
    (m, _), (g, every) = ([x for _, x in t.iterrows()] for t in (minutes, games))
    ok = {"minutes gain": m.gain > settings.BAR * m["give or take"], "games no worse": g.gain >= 0, "Brier score no worse": gain >= 0, "games gain since 2019-20": every.gain > settings.BAR * every["give or take"]}
    print("\nthe rule:", {k: bool(v) for k, v in ok.items()}, "->", "passes: it can be switched on for 2027-28" if all(ok.values()) else "fails: the idea is dropped")
    return all(ok.values())


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        for y in SEASONS:
            fetch(y)
        raise SystemExit
    every = range(settings.TUNE[0], settings.TRACKED + 1)
    if "--look" in sys.argv:                                                # what was read, without any forecast
        for y in SEASONS:
            who, sent, missing, lost = listed(y)
            games = playing.schedule(y, folder(y))
            games = games[games.game.isin(playing.boxes(y, folder(y)).game)]
            print(y, f"team games {len(games)}, submitted {len(games.merge(sent, on=['day', 'team'])) / len(games):.0%}, in the morning {sent.morning.mean():.0%}; rows {len(who)}, names not found {len(missing)}, lines not read {len(lost)}",
                  missing.name.value_counts().head(6).to_dict(), lost[:3], who.group.value_counts().to_dict())
        raise SystemExit
    with ProcessPoolExecutor(4) as ex:
        T = dict(zip(every, ex.map(season, every)))
    kept = pd.read_parquet(playing.OUT / "playing.parquet")                 # stage 16's own weights for every season, learned from the ones before it
    fits = {y: (int(k.wane.iloc[0]), k.sort_values("ahead")[playing.FACTS].to_numpy()) for y, k in kept.groupby("for")}
    W = odds.every_week()
    P, G, X = [], [], []
    for y in range(FIRST, settings.EXAM[-1] + 1):
        past = [T[k] for k in SEASONS if k < y]
        x = tonight(T[y], fits[y], learn(past, fits[y]) if past else {})
        g = pd.read_parquet(ROOT / "data" / "built" / str(y) / "games.parquet")[["game", "home", "away"]]
        p, g = misses(x, odds.minutes(y), W[y], g[g.game.isin(W[y].week.index)].merge(odds.results(y), on="game", validate="1:1"), y)
        P.append(p), G.append(g), X.append(x.assign(season=y))
    again = settings.TRACKED == int(settings.RETEST_FROM[:4])               # the retest is about 2026-27 and no other season
    if again:
        p, g, over = this_season(T)
        P.append(p), G.append(g)
    P, G, X = (pd.concat(t, ignore_index=True) for t in (P, G, X))
    for y in [*odds.SEASONS, settings.TRACKED]:
        old, now = G[G.season < y], G.season == y
        for c in STEPS:
            G.loc[now, f"{c} chance"] = norm.cdf(G.loc[now, c] * odds.probit(old[[c]], old.won.to_numpy())[0])
    M = G.assign(**{c: G[c] - (G.home_pts - G.away_pts) for c in STEPS})
    first = verdict(P, M, G, "listed", "stage16")
    print("\n`limits`, on top of what was kept" + ("" if first else ", which is stage 16. For information, also on top of `listed`"))
    verdict(P, M, G, *(("limits", "listed") if first else ("limits alone", "stage16")))
    if not first:
        verdict(P, M, G, "limits", "listed")
    print("\nBrier score")
    odds.report(G[G.season.isin(odds.SEASONS)], [f"{c} chance" for c in STEPS])
    m = [("2019-20 to 2022-23", settings.REPORTED), ("exam seasons", settings.EXAM)]
    print("\nOnly games with a morning report\n" + pd.concat(judged(P[P.morning], M[M.morning], "listed", "stage16", m)).round(4).to_string())
    X = X[X.known & (X.group != "") & (X.season >= settings.REPORTED[0])]
    X["did"] = (X.minutes_played > 0).astype(float)
    X["span"] = np.where(X.season.isin(settings.EXAM), "exam", "2019-22")
    print("\nWhat each group says: share who played, and what we had said\n" + X.groupby(["span", "group"]).agg(n=("did", "size"), stage16=("before", "mean"), with_report=("after", "mean"), played=("did", "mean")).round(3).to_string())
    print({y: {k: round(float(v[1]), 2) for k, v in learn([T[k] for k in SEASONS if k < y], fits[y]).items()} for y in (settings.REPORTED[0], settings.TRACKED)}, "minutes over usual, by group")
    if again:
        seen(*(t[(t.season == settings.TRACKED) & t.clean.ne(True)] for t in (P, M, G)))
        if over:
            retest(*(t[(t.season != settings.TRACKED) | t.clean.eq(True)] for t in (P, M, G)))
        else:
            print(f"\nThe retest waits until the regular season is over and its last games are complete. Games from {settings.RETEST_FROM} on aren't scored before that.")
