"""Download raw data. Usage: python src/fetch.py 2015 2016 ...   (2015 means 2015-16)

Add --cross to also fetch the independent possession file used as a cross-check.
Add --tracking for the league's season totals from player tracking (since 2013-14) and hustle stats (since 2016-17: our
source's 2015-16 hustle file is a copy of the next season's).
Add --shots for shot locations. `python src/fetch.py --tracked` gets the season that has tracked gravity: its shots,
box scores and possessions, as they stand today."""
import sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    tmp.rename(dest)
    return f"got {dest.name} {dest.stat().st_size / 1e6:.1f} MB"


def pbp(name, y):
    d = RAW / str(y) / name
    msg = get(PBP.format(name=name, y=y), d / "archive.tar.xz")
    out = d / f"{name}.csv"
    if not out.exists():
        with tarfile.open(d / "archive.tar.xz") as t:
            m = [x for x in t.getmembers() if x.isfile() and x.name.endswith(".csv")]
            assert len(m) == 1, [x.name for x in m]
            out.write_bytes(t.extractfile(m[0]).read())  # only the bytes, never the archive's own paths
    return msg


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:] if a.isdigit()]
    extra = ["pbpstats"] if "--cross" in sys.argv else []
    with ThreadPoolExecutor(4) as ex:
        if "--tracked" in sys.argv:
            y = settings.TRACKED
            for j in [ex.submit(get, u.format(y1=y + 1), RAW / str(y) / f) for u, f in ((SHOTS, "shots.parquet"), (POSS, "possessions.parquet"), (BOX, "box.csv"))]:
                print(j.result())
        jobs = [ex.submit(pbp, n, y) for y in years for n in (["nbastats"] + extra if y < 2025 else ["cdnnba"]) + (["matchups"] if y >= 2017 else [])]
        jobs += [ex.submit(get, BOX.format(y1=y + 1), RAW / str(y) / "box.csv") for y in years]
        jobs += [ex.submit(get, ROSTER.format(y1=y + 1), RAW / str(y) / "roster.csv") for y in years]
        jobs += [ex.submit(get, BIO.format(y1=y + 1), RAW / str(y) / "bio.parquet") for y in years]
        jobs += [ex.submit(get, SCHEDULE.format(y1=y + 1), RAW / str(y) / "schedule.parquet") for y in years]
        jobs += [ex.submit(get, SHOTS.format(y1=y + 1), RAW / str(y) / "shots.parquet") for y in years if "--shots" in sys.argv]
        if "--tracking" in sys.argv:
            jobs += [ex.submit(get, TRACKING.format(name=n, y1=y + 1), RAW / str(y) / "tracking" / f"{n}.parquet") for y in years if y >= 2013 for n in TABLES]
            jobs += [ex.submit(get, HUSTLE.format(y1=y + 1), RAW / str(y) / "tracking" / "hustle.parquet") for y in years if y >= 2016]
        for j in jobs:
            print(j.result())
