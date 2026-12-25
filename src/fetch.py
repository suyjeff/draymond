"""Download raw data. Usage: python src/fetch.py 2015 2016 ...   (2015 means 2015-16)

Add --tracking for the league's season totals from player tracking (since 2013-14) and hustle stats (since 2016-17: our
source's 2015-16 hustle file is a copy of the next season's).
Add --shots for shot locations. `python src/fetch.py --live` gets only what today.py and simulate.py need from past seasons
(about 8 MB, 15 seconds). `python src/fetch.py --tracked` gets the season that has tracked gravity: its shots,
box scores and possessions, as they stand today."""
import sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import settings

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PBP = "https://github.com/shufinskiy/nba_data/raw/main/datasets/{name}_{y}.tar.xz"
BOX = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_player_boxscores/player_boxscores_{y1}.csv"
SHOTS = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_shots/shots_{y1}.parquet"    # where and how each shot was taken
POSS = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_possessions/nba_possessions_{y1}.parquet"
TRACKING = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_leaguedash/player_tracking_{name}_{y1}.parquet"
HUSTLE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_hustle/leaguehustlestatsplayer_regular-season_totals_{y1}.parquet"
TABLES = ["drives", "passing", "possessions", "catchshoot", "pullupshot", "painttouch", "speeddistance", "rebounding", "defense"]
BIO = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_leaguedash/player_bio_{y1}.parquet"    # height, age and draft slot
SCHEDULE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_schedules/nba_schedule_{y1}.parquet"    # the date of every game
ROSTER = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_rosters/rosters_{y1}.csv"  # birthdates


def get(url, dest):
    if dest.exists():
        return f"have {dest.name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                if r.length:                                             # Python reads a download that was cut short as if it had ended
                    raise OSError(f"{dest.name} was cut short: {r.length:,} bytes are missing")
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    tmp.rename(dest)
    return f"got {dest.name} {dest.stat().st_size / 1e6:.1f} MB"


def again(url, dest):
    """Replace the copy we have, once the new one is all there. A season fetched while it was being played has only part of its games."""
    new = dest.with_name(f"new_{dest.name}")
    new.unlink(missing_ok=True)
    said = get(url, new)
    new.replace(dest)
    return said


def pbp(name, y):
    d = RAW / str(y) / name
    msg = get(PBP.format(name=name, y=y), d / "archive.tar.xz")
    if name == "matchups" and not (d / "matchups.parquet").exists():      # every script reads these, and the archive is slow to open
        log(name, y).to_parquet(d / "matchups.part")                      # a run that is cut short leaves nothing that looks finished
        (d / "matchups.part").rename(d / "matchups.parquet")
    return msg


def clock(minutes):
    """Minutes played from a box score's "34:12". Older files have whole minutes, and someone who didn't play has none."""
    t = minutes.fillna("0:00").astype(str).str.split(":", expand=True).astype(float)
    return t[0] + (t[1].fillna(0) / 60 if 1 in t else 0)


def log(name, y, columns=None):
    """One of the play-by-play source's tables, read straight out of its archive. Unpacked, they take ten times the room."""
    with tarfile.open(RAW / str(y) / name / "archive.tar.xz") as t:
        m = [x for x in t.getmembers() if x.isfile() and x.name.endswith(".csv")]
        assert len(m) == 1, [x.name for x in m]
        return pd.read_csv(t.extractfile(m[0]), usecols=columns, low_memory=False)


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:] if a.isdigit()]
    with ThreadPoolExecutor(4) as ex:
        if "--live" in sys.argv:                                         # everyone's age, height and draft slot, and last season's minutes
            past = range(settings.TUNE[0], settings.TRACKED)
            jobs = [ex.submit(get, u.format(y1=y + 1), RAW / str(y) / f) for y in past for u, f in ((ROSTER, "roster.csv"), (BIO, "bio.parquet"))]
            for j in [*jobs, ex.submit(get, BOX.format(y1=settings.TRACKED), RAW / str(settings.TRACKED - 1) / "box.csv")]:
                print(j.result())
        if "--tracked" in sys.argv:
            y = settings.GRAVITY
            for j in [ex.submit(get, u.format(y1=y + 1), RAW / str(y) / f) for u, f in ((SHOTS, "shots.parquet"), (POSS, "possessions.parquet"), (BOX, "box.csv"))]:
                print(j.result())
        one = again if "--again" in sys.argv else get
        jobs = [ex.submit(pbp, n, y) for y in years for n in (["nbastats"] if y < 2025 else ["cdnnba"]) + (["matchups"] if y >= 2017 else [])]
        jobs += [ex.submit(one, BOX.format(y1=y + 1), RAW / str(y) / "box.csv") for y in years]
        jobs += [ex.submit(one, ROSTER.format(y1=y + 1), RAW / str(y) / "roster.csv") for y in years]
        jobs += [ex.submit(one, BIO.format(y1=y + 1), RAW / str(y) / "bio.parquet") for y in years]
        jobs += [ex.submit(one, SCHEDULE.format(y1=y + 1), RAW / str(y) / "schedule.parquet") for y in years]
        jobs += [ex.submit(one, SHOTS.format(y1=y + 1), RAW / str(y) / "shots.parquet") for y in years if "--shots" in sys.argv]
        if "--tracking" in sys.argv:
            jobs += [ex.submit(one, TRACKING.format(name=n, y1=y + 1), RAW / str(y) / "tracking" / f"{n}.parquet") for y in years if y >= 2013 for n in TABLES]
            jobs += [ex.submit(one, HUSTLE.format(y1=y + 1), RAW / str(y) / "tracking" / "hustle.parquet") for y in years if y >= 2016]
        for j in jobs:
            print(j.result())
