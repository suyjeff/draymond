#!/usr/bin/env bash
# Wait until our source has posted last night's games. GitHub starts schedules one to seven hours late, so the morning's run is asked for
# early and waits here. From 8:00 UTC it looks every three minutes for files newer than 8:00, until 15:50: then the forecasts have to be saved,
# because in summer time noon in New York is at 16:00. After that it looks once. When it gives up it says so to the workflow, which then
# starts a run with LATE=true. That one looks until 21:45, so the games still come the same day, after the forecasts are safe. In the evening
# and before 8:00 it doesn't look, because the night's games may still be on.
# Usage: wait_for_source.sh [most minutes to wait]   (needs gh and GH_TOKEN. NOW and PAUSE are for the tests)
set -euo pipefail
most=${1:-340} # GitHub stops a job after six hours
now=${NOW:-$(date -u +%Y-%m-%dT%H:%M)}
clock=${now#*T}
minute=$((10#${clock%:*} * 60 + 10#${clock#*:}))
from=$((8 * 60)) until=$((15 * 60 + 50)) last=$((21 * 60 + 45))
if ((minute < from || minute >= last)); then echo "No need to wait at $clock UTC."; exit 0; fi
if [ "${LATE:-}" = true ]; then until=$last; fi
if ((minute > until)); then until=$minute; fi
if ((until - minute < most)); then most=$((until - minute)); fi
preseason=0
if [[ $now == *-10-* ]]; then preseason=1; fi # seasons start in October. Later in the year a missing file is a fault, and comes back
echo "Waiting up to $most minutes."

y1=$(python3 -c "import sys; sys.path.insert(0, 'src'); import settings; print(settings.TRACKED + 1)")
since="${now%T*}T08:00:00Z"
# The box scores come first. The player list is the last of what we use, a minute after the possessions.
files=("nba_stats_player_boxscores player_boxscores_$y1.csv" "nba_stats_possessions nba_possessions_$y1.parquet" "nba_stats_leaguedash player_bio_$y1.parquet")
posted() { gh api "repos/sportsdataverse/sportsdataverse-data/releases/tags/$1" --jq ".assets[] | select(.name == \"$2\") | .updated_at"; }

end=$((SECONDS + most * 60))
gone=0
while true; do
  new=0 missing=0
  for f in "${files[@]}"; do
    read -r tag name <<< "$f"
    if ! at=$(posted "$tag" "$name"); then echo "Couldn't ask about $name."; continue; fi # try again later
    if [ -z "$at" ]; then missing=1; continue; fi
    if [[ $at > $since ]]; then new=$((new + 1)); fi
  done
  if ((new == ${#files[@]})); then echo "Posted."; exit 0; fi
  # A file is also gone for a moment while the source replaces it
  if ((missing)); then gone=$((gone + 1)); else gone=0; fi
  if ((preseason && gone == 5)); then echo "A file is missing, so the season hasn't started."; exit 0; fi
  if ((SECONDS >= end)); then
    echo "Still nothing new."
    if [ "${LATE:-}" != true ] && ! ((preseason && missing)); then echo "late=true" >> "${GITHUB_OUTPUT:-/dev/null}"; fi
    exit 0
  fi
  sleep "${PAUSE:-180}"
done
