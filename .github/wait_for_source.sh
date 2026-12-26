#!/usr/bin/env bash
# Wait until our source has posted last night's games. GitHub starts schedules one to seven hours late, so the morning's run is asked for
# early and waits here. Between 8:00 and 16:00 UTC it looks every three minutes for files newer than 8:00. At other hours it goes straight on:
# before 8:00 the games may still be on, and after 16:00 the source is done or late, and a later run picks it up.
# Usage: wait_for_source.sh [most minutes to wait]   (needs gh and GH_TOKEN)
set -euo pipefail
most=${1:-340} # GitHub stops a job after six hours
hour=${HOUR:-$(date -u +%H)}
if ((10#$hour < 8 || 10#$hour >= 16)); then echo "No need to wait at $hour:00 UTC."; exit 0; fi

y1=$(python3 -c "import sys; sys.path.insert(0, 'src'); import settings; print(settings.TRACKED + 1)")
since="$(date -u +%Y-%m-%d)T08:00:00Z"
# The source updates the player list last, a minute after the possessions.
files=("nba_stats_possessions nba_possessions_$y1.parquet" "nba_stats_leaguedash player_bio_$y1.parquet")
posted() { gh api "repos/sportsdataverse/sportsdataverse-data/releases/tags/$1" --jq ".assets[] | select(.name == \"$2\") | .updated_at"; }

end=$((SECONDS + most * 60))
while true; do
  new=0
  for f in "${files[@]}"; do
    read -r tag name <<< "$f"
    if ! at=$(posted "$tag" "$name"); then echo "Couldn't ask about $name."; continue; fi # try again later
    if [ -z "$at" ]; then echo "There is no $name yet, so the season hasn't started."; exit 0; fi
    if [[ $at > $since ]]; then new=$((new + 1)); fi
  done
  if ((new == ${#files[@]})); then echo "Posted at $at."; exit 0; fi
  if ((SECONDS >= end)); then echo "Still nothing new after $most minutes."; exit 0; fi
  sleep "${PAUSE:-180}"
done
