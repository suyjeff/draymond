#!/usr/bin/env bash
# Keep today's downloads as they were, in a release of their own per season: our source corrects old games, and its files only show
# the latest version. A copy is named after the latest.json it made, so a second run with nothing new adds nothing.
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
if gh release view "$tag" --json assets --jq '.assets[].name' | grep -qxF "$name"; then echo "Have $name already."; exit 0; fi
tar czf "$name" -C "$live" .
gh release upload "$tag" "$name"
echo "Kept $name"
