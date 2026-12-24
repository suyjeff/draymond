#!/usr/bin/env bash
# Keep today's downloads as they were, in a release of their own per season: our source corrects old games, and its files only show
# the latest version. A copy is named after the latest.json it made, so a second run with nothing new adds nothing.
# Then clear out old copies, in earlier seasons' releases too (old_inputs.py says which).
# Usage: keep_inputs.sh results/latest.json   (needs gh, GH_TOKEN and GH_REPO)
set -euo pipefail
season=$(python -c "import sys; sys.path.insert(0, 'src'); import settings; print(settings.TRACKED)")
live="data/raw/$season/live"
if ! compgen -G "$live/*" > /dev/null; then echo "Nothing was downloaded."; exit 0; fi
made=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['updated'].replace(':', ''))" "$1" 2> /dev/null || echo none)
tag="inputs-$season"
name="$made.tar.gz"
if [ "${JOB_FAILED:-}" = true ]; then name="failed-${GITHUB_RUN_ID:-0}.tar.gz"; fi
gh release view "$tag" > /dev/null 2>&1 || gh release create "$tag" --prerelease --title "Inputs of $season-$(( (season + 1) % 100 ))" --notes "What the daily job downloaded, one file per run. The data is sportsdataverse's: https://github.com/sportsdataverse/sportsdataverse-data"
if gh release view "$tag" --json assets --jq '.assets[].name' | grep -qxF "$name"; then
  echo "Have $name already."
else
  tar czf "$name" -C "$live" .
  gh release upload "$tag" "$name"
  echo "Kept $name"
fi
tags=$(gh release list --limit 100 --json tagName --jq '.[].tagName | select(test("^inputs-[0-9]{4}$"))') # on its own line, so an error stops the script
for t in $tags; do
  names=$(gh release view "$t" --json assets | python "$(dirname "$0")/old_inputs.py")
  for old in $names; do
    gh release delete-asset "$t" "$old" --yes
    echo "Cleared $old from $t"
  done
done
