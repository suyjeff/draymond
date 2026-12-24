"""Which saved copies of the inputs can go. Reads a release's files (`gh release view <tag> --json assets`) and prints their names.

Every copy holds the whole season so far, so an old one only shows what the source said back then. What stays: all from the last two weeks,
the first of each month, and the newest. A failed run's copy counts only in a month without another, and a broken upload never does. Files with any other name are left alone.
"""
import json
import re
import sys
from datetime import datetime, timedelta, timezone

DAYS = 14
GOOD, FAILED = re.compile(r"\d{4}-\d\d-\d\dT\d+Z?\.tar\.gz"), re.compile(r"failed-\d+\.tar\.gz")


def old(files, now):
    files = sorted(files, key=lambda f: f["createdAt"])
    whole = [f for f in files if f.get("state", "uploaded") == "uploaded" and f.get("size", 1) > 0]
    good = [f for f in whole if GOOD.fullmatch(f["name"])]
    stay = {f["name"] for f in good[-1:]}
    months = set()
    for f in good + [f for f in whole if FAILED.fullmatch(f["name"])]:
        if f["createdAt"][:7] not in months:
            months.add(f["createdAt"][:7])
            stay.add(f["name"])
    cut = (now - timedelta(days=DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return [f["name"] for f in files if (GOOD.fullmatch(f["name"]) or FAILED.fullmatch(f["name"])) and f["name"] not in stay and f["createdAt"] < cut]


if __name__ == "__main__":
    print("\n".join(old(json.load(sys.stdin)["assets"], datetime.now(timezone.utc))))
