#!/usr/bin/env bash
# Ask for tomorrow morning's run now, because GitHub's schedules can't be relied on to start before the source posts. This starts
# tomorrow.yml, which GitHub holds for 20 hours (the wait timer of the `tomorrow` environment, in the repo's settings) and which then starts
# daily.yml again. Asked for between 14:10 and 19:50 UTC, that one starts between 10:10 and 15:50, in time to wait for the source
# (.github/wait_for_source.sh waits 340 minutes at most). Asked for later in the day, it comes too late the next day and is on time a day or
# two after. Before 14:10 it doesn't ask: the next run would come in the night, and today's morning run is still to come and asks itself.
# Usage: ask_for_tomorrow.sh   (needs gh, GH_TOKEN with actions: write, and GH_REPO. NOW and PAUSE are for the tests)
set -euo pipefail
now=${NOW:-$(date -u +%Y-%m-%dT%H:%M)}
clock=${now#*T} month=${now#*-}
month=$((10#${month%%-*}))
if ((month >= 5 && month <= 9)); then echo "No games to wait for. The schedule starts this again in October."; exit 0; fi
if ((10#${clock%:*} * 60 + 10#${clock#*:} < 14 * 60 + 10)); then echo "Too early at $clock UTC. A later run asks."; exit 0; fi

retry() { for i in 1 2 3 4; do if "$@"; then return; fi; sleep "${PAUSE:-20}"; done; "$@"; }

# Without the timer the two workflows would start each other without end
held=$(retry gh api "repos/$GH_REPO/environments" --jq '[.environments[] | select(.name == "tomorrow") | .protection_rules[] | select(.type == "wait_timer") | .wait_timer] | add // 0')
if ((held < 600)); then echo "::error::The environment \`tomorrow\` has no wait timer of 10 hours or more, so tomorrow's run isn't asked for."; exit 1; fi
# One that is in progress has started today's run and is about to end
asked=$(retry gh run list --workflow tomorrow.yml --limit 20 --json status --jq 'map(select(.status != "completed" and .status != "in_progress")) | length')
if ((asked > 0)); then echo "Tomorrow's run is asked for already."; exit 0; fi
retry gh workflow run tomorrow.yml --ref main
echo "Asked for tomorrow's run."
