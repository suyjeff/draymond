"""Rebuild possessions with the ten players on the floor. Usage: python src/rebuild.py 2015

Reads data/raw/<season>/ and writes four tables to data/built/<season>/:
  possessions  one row per possession: offense, defense, their five players, points
  plays        one row per shot, free throw, turnover and offensive rebound, with the possession it belongs to
  players      one row per player per game: rebuilt seconds and plus-minus
  games        one row per game: rebuilt score, and how many quarter starters had to be inferred
"""
import itertools, re, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

import live
from flags import mark

ROOT = Path(__file__).resolve().parents[1]
MAKE, MISS, FT, REB, TOV, FOUL, SUB, EJECT, START, END = 1, 2, 3, 4, 5, 6, 8, 11, 12, 13
LAST_FT = {10, 12, 15}            # the free throw that ends a normal trip
TECH_FT = {16, 17, 21, 22}        # technicals: points with no possession
KEEP_BALL_FT = {18, 19, 20, 25, 26, 27, 28, 29}  # flagrant and clear path: offense keeps the ball
BALL_BACK_FOULS = {6, 31}          # away from play, transition take: one free throw, then the ball back
BENCH_FOULS = {11, 12, 13, 16, 18, 19, 25, 30}   # technicals and similar: can be called on the bench


PM_AT_FOUL = True   # official plus-minus credits free throws to the lineup at the foul


AT_RIM = re.compile(r"\b(layup|dunk|tip)\b", re.I)
FEET = re.compile(r"(\d+)' ")


def shot_kind(text):
    """3 for a three, R for a shot at the rim (a layup, dunk or tip, or 4 feet and in), M for any other two. Our own split."""
    if "3PT" in text:
        return "3"
    feet = FEET.search(text)
    return "R" if AT_RIM.search(text) or (feet and int(feet.group(1)) <= 4) else "M"


def clock(s):
    m, x = s.split(":")
    return int(m) * 60 + int(x)


def length(period):
    return 720 if period <= 4 else 300


def load(y):
    """Events and box scores. Uses the live feed when that is the season's only log."""
    raw = ROOT / "data" / "raw" / str(y)
    b = pd.read_csv(raw / "box.csv", low_memory=False)
    b = b[b.season_type_id == 2].copy()
    b["seconds"] = b.minutes.fillna("0:00").astype(str).map(lambda s: clock(s) if ":" in s else 0)
    if not (raw / "nbastats").exists():
        return live.load_events(y), b, True
    cols = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD", "PCTIMESTRING", "HOMEDESCRIPTION",
            "VISITORDESCRIPTION", "SCORE", "PLAYER1_ID", "PLAYER1_TEAM_ID", "PERSON1TYPE", "PLAYER2_ID", "PLAYER2_TEAM_ID",
            "PERSON2TYPE", "PLAYER3_ID", "PLAYER3_TEAM_ID", "PERSON3TYPE"]
    e = pd.read_csv(raw / "nbastats" / "nbastats.csv", usecols=cols, low_memory=False)
    e = e.drop_duplicates(["GAME_ID", "EVENTNUM"]).copy()   # a few events are logged twice
    e["sec"] = e.PCTIMESTRING.map(clock)
    e["counted"] = e.SCORE.notna()                           # a made shot with no score was wiped out
    e["row"] = range(len(e))
    e = e.sort_values(["GAME_ID", "PERIOD", "sec", "row"], ascending=[True, True, False, True])
    e["text"] = e.HOMEDESCRIPTION.fillna("") + " " + e.VISITORDESCRIPTION.fillna("")
    e = e.fillna({"PLAYER1_TEAM_ID": 0, "PLAYER2_TEAM_ID": 0, "PLAYER3_TEAM_ID": 0})
    foul = e.EVENTMSGACTIONTYPE.where(e.EVENTMSGTYPE == FOUL).groupby([e.GAME_ID, e.PERIOD, e.sec]).ffill()
    return live.ball_back(e, foul.isin(BALL_BACK_FOULS)), b, False


def starters(events, roster):
    """Players who must have started this period: seen before they were ever subbed in."""
    start, came_in = defaultdict(list), set()
    for v in events:
        t = v.EVENTMSGTYPE
        if t == SUB:
            out, inn = int(v.PLAYER1_ID), int(v.PLAYER2_ID)
            if out in roster and out not in came_in and out not in start[roster[out]]:
                start[roster[out]].append(out)
            came_in.add(inn)
            continue
        if t in (EJECT, START, END, 9) or (t == FOUL and v.EVENTMSGACTIONTYPE in BENCH_FOULS):
            continue
        for p in (int(v.PLAYER1_ID), int(v.PLAYER2_ID), int(v.PLAYER3_ID)):
            if p in roster and p not in came_in and p not in start[roster[p]]:
                start[roster[p]].append(p)
    return start, came_in


def seconds_on(events, five, period):
    """Seconds each player is on the floor in one period, given the five starters."""
    on = {p: length(period) for p in five}
    tot = defaultdict(int)
    for v in events:
        if v.EVENTMSGTYPE == SUB:
            out, inn = int(v.PLAYER1_ID), int(v.PLAYER2_ID)
            if out in on:
                tot[out] += on.pop(out) - v.sec
                on[inn] = v.sec
    for p, s in on.items():
        tot[p] += s
    return tot


def solve_starters(by_period, roster, box):
    """Fill the starters the log doesn't reveal by matching official minutes."""
    found, open_slots, inferred = {}, [], 0
    for per, ev in by_period.items():
        st, came = starters(ev, roster)
        for team in set(roster.values()):
            five = st[team]
            found[per, team] = five
            if len(five) != 5:
                inferred += abs(5 - len(five))
                open_slots.append((per, team, came))
    for team in {t for _, t, _ in open_slots}:
        slots = [(p, c) for p, t, c in open_slots if t == team]
        base = defaultdict(int)
        for per, ev in by_period.items():
            if per not in [p for p, _ in slots]:
                for k, s in seconds_on([v for v in ev if roster.get(int(v.PLAYER1_ID)) == team], found[per, team], per).items():
                    base[k] += s
        choices = []
        for per, came in slots:
            have = found[per, team]
            ev = [v for v in by_period[per] if roster.get(int(v.PLAYER1_ID)) == team]
            if len(have) < 5:
                pool = [p for p, t in roster.items() if t == team and box.get(p, 0) > 0 and p not in have and p not in came]
                fives = [have + list(x) for x in itertools.combinations(pool, 5 - len(have))]
            else:
                fives = [list(x) for x in itertools.combinations(have, 5)]
            choices.append([(f, seconds_on(ev, f, per)) for f in fives] or [(have, seconds_on(ev, have, per))])
        # one period at a time, repeated until nothing improves (exact when there is one open period)
        pick = [0] * len(slots)
        def miss(pk):
            t = defaultdict(int, base)
            for c, i in zip(choices, pk):
                for k, s in c[i][1].items():
                    t[k] += s
            return sum(abs(t[p] - box.get(p, 0)) for p, tm in roster.items() if tm == team)
        best = miss(pick)
        size = 1
        for c in choices:
            size *= len(c)
        if size <= 5000:
            for pk in itertools.product(*[range(len(c)) for c in choices]):
                m = miss(pk)
                if m < best:
                    best, pick = m, list(pk)
        else:
            moved = True
            while moved:
                moved = False
                for j, c in enumerate(choices):
                    for i in range(len(c)):
                        q = pick[:]; q[j] = i
                        m = miss(q)
                        if m < best:
                            best, pick, moved = m, q, True
        for (per, _), c, i in zip(slots, choices, pick):
            found[per, team] = c[i][0]
    return found, inferred


def carry(by_period, roster, opening):
    """Quarter starters when the log includes the changes made between quarters."""
    on, found = {t: list(f) for t, f in opening.items()}, {}
    for per, ev in by_period.items():
        for t in on:
            found[per, t] = list(on[t])
        for v in ev:
            if v.EVENTMSGTYPE == SUB:
                t = roster[int(v.PLAYER1_ID)]
                on[t] = [p for p in on[t] if p != int(v.PLAYER1_ID)] + [int(v.PLAYER2_ID)]
    return found


def game(gid, ev, bx, opening=None):
    roster = dict(zip(bx.person_id.astype(int), bx.team_id.astype(int)))
    box = dict(zip(bx.person_id.astype(int), bx.seconds))
    home = int(bx[bx.side == "home"].team_id.iloc[0]); away = int(bx[bx.side == "away"].team_id.iloc[0])
    other = {home: away, away: home}
    by_period = {p: list(g) for p, g in itertools.groupby(ev, key=lambda v: v.PERIOD)}
    by_period = {p: g for p, g in by_period.items() if any(v.EVENTMSGTYPE not in (START, END) for v in g)}  # drop phantom overtimes
    five, inferred = (carry(by_period, roster, opening), 0) if opening else solve_starters(by_period, roster, box)
    secs, pm, score, poss, plays, bad = defaultdict(int), defaultdict(int), defaultdict(int), [], [], 0

    for per, events in by_period.items():
        on = {t: list(five[per, t]) for t in (home, away)}
        since = {p: length(per) for t in on for p in on[t]}
        foul = None                      # who was on the floor at the last foul, for free throws
        cur = None                       # the possession in progress
        miss = None                      # (team, is this miss live) for the next rebound
        opened = length(per)

        def close(off, lineup, sec):
            nonlocal cur, opened
            pts = cur["pts"] if cur and cur["off"] == off else 0
            plays.extend((gid, len(poss), *x) for x in (cur["plays"] if cur and cur["off"] == off else []))
            poss.append((gid, per, opened, sec, off, other[off], pts, *sorted(lineup[off]), *sorted(lineup[other[off]])))
            cur, opened = None, sec

        def touch(off, lineup, sec):
            nonlocal cur
            if cur and cur["off"] != off:   # the ball changed hands without a logged reason
                close(cur["off"], lineup, sec)
            if cur is None:
                cur = {"off": off, "pts": 0, "plays": []}

        for i, v in enumerate(events):
            t, a, sec = v.EVENTMSGTYPE, v.EVENTMSGACTIONTYPE, v.sec
            p1 = int(v.PLAYER1_ID)
            team = roster.get(p1) or (p1 if p1 in other else int(v.PLAYER1_TEAM_ID) if int(v.PLAYER1_TEAM_ID) in other else None)
            if t == SUB:
                out, inn = p1, int(v.PLAYER2_ID)
                if out in since:
                    secs[out] += since.pop(out) - sec
                    on[team] = [p for p in on[team] if p != out] + [inn]
                    since[inn] = sec
                else:
                    bad += 1
                continue
            if t == FOUL:
                foul = (sec, {k: list(x) for k, x in on.items()})
                continue
            if team is None:
                if t == END and cur:
                    close(cur["off"], on, sec)
                continue
            pts = 0
            if t == MAKE:
                pts = 3 if "3PT" in v.text else 2
            elif t == FT and "MISS" not in v.text:
                pts = 1
            if not v.counted:
                pts = 0
            if pts:
                score[team] += pts
                line = foul[1] if PM_AT_FOUL and t == FT and foul and foul[0] == sec else on
                for k in line:
                    for p in line[k]:
                        pm[p] += pts if k == team else -pts
            if t == MAKE:
                touch(team, on, sec)
                cur["pts"] += pts
                cur["plays"].append((shot_kind(v.text), p1, pts > 0))
                and1 = any(w.EVENTMSGTYPE == FT and w.EVENTMSGACTIONTYPE == 10 and w.sec == sec and roster.get(int(w.PLAYER1_ID)) == team
                           for w in events[i + 1:i + 12])
                if not and1:
                    close(team, on, sec)
                miss = None
            elif t == MISS:
                touch(team, on, sec)
                cur["plays"].append((shot_kind(v.text), p1, False))
                miss = team
            elif t == FT:
                line = foul[1] if foul and foul[0] == sec else on
                if a in TECH_FT:
                    if pts:              # a point with no possession attached
                        poss.append((gid, per, sec, sec, team, other[team], -1, *sorted(line[team]), *sorted(line[other[team]])))
                    miss = None
                    continue
                touch(team, line, sec)
                cur["pts"] += pts
                cur["plays"].append(("F", p1, pts > 0))
                if a in LAST_FT:
                    if pts:
                        close(team, line, sec); miss = None
                    else:
                        miss = team
                else:
                    miss = None
            elif t == REB:
                if miss is not None:
                    if team != miss:
                        if cur:
                            close(miss, on, sec)
                    elif cur:
                        cur["plays"].append(("O", p1, True))
                    miss = None
            elif t == TOV:
                touch(team, on, sec)
                cur["plays"].append(("T", p1, True))
                close(team, on, sec); miss = None
        if cur:
            close(cur["off"], on, 0)
        for p, s in since.items():
            secs[p] += s
    ply = [(gid, p, t, secs[p], pm[p]) for p, t in roster.items()]
    first = {p for t in (home, away) for p in five[1, t]}
    ply = [(*x, x[1] in first) for x in ply]
    return poss, plays, ply, (gid, home, away, score[home], score[away], len(by_period), inferred, bad)


def main(y):
    e, b, between = load(y)
    boxes = {g: x for g, x in b.groupby("game_id")}
    P, L, Q, G, skipped = [], [], [], [], []
    for gid, ev in itertools.groupby(e.itertuples(index=False), key=lambda v: v.GAME_ID):
        ev = list(ev)
        if gid not in boxes:
            skipped.append(gid); continue
        bx = boxes[gid]
        opening = {int(t): x.person_id.astype(int).tolist() for t, x in bx[bx.position.notna()].groupby("team_id")} if between else None
        p, l, q, g = game(gid, ev, bx, opening)
        L += [(len(P) + n, kind, who, good) for _, n, kind, who, good in l]
        P += p; Q += q; G.append(g)
    out = ROOT / "data" / "built" / str(y); out.mkdir(parents=True, exist_ok=True)
    pos = pd.DataFrame(P, columns=["game", "period", "start", "end", "off", "def", "pts"] + [f"o{i}" for i in range(1, 6)] + [f"d{i}" for i in range(1, 6)])
    pos["tech"] = pos.pts.eq(-1); pos.loc[pos.tech, "pts"] = 1
    pd.DataFrame(L, columns=["possession", "kind", "player", "good"]).to_parquet(out / "plays.parquet")   # possession: row number in that table
    ply = pd.DataFrame(Q, columns=["game", "player", "team", "seconds", "pm", "started"])
    pos = mark(pos, set(zip(ply.game[ply.started], ply.player[ply.started])))
    pos.to_parquet(out / "possessions.parquet")
    ply.to_parquet(out / "players.parquet")
    pd.DataFrame(G, columns=["game", "home", "away", "home_pts", "away_pts", "periods", "inferred", "bad_subs"]).to_parquet(out / "games.parquet")
    print(f"{y}: {len(G)} games, {(~pos.tech).sum()} possessions, {len(skipped)} games with no box score, {len(set(boxes) - {g[0] for g in G})} box scores with no log")


if __name__ == "__main__":
    main(int(sys.argv[1]))
