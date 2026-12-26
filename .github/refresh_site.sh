#!/usr/bin/env bash
# Tell the website there may be new data, by pushing to the `refresh` branch of its repo. Its publish.yml does the rest.
# Usage: refresh_site.sh   (needs gh, GH_TOKEN and SITE_KEY, a deploy key that can push to that repo. Without the key it does nothing.)
set -euo pipefail
if [ -z "${SITE_KEY:-}" ]; then echo "No SITE_KEY, so the website finds the new data on its own schedule."; exit 0; fi
tmp=$(mktemp -d) && trap 'rm -rf "$tmp"' EXIT
(umask 077 && printf '%s\n' "$SITE_KEY" > "$tmp/key")
gh api meta --jq '.ssh_keys[] | "github.com " + .' > "$tmp/hosts"
export GIT_SSH_COMMAND="ssh -i $tmp/key -o IdentitiesOnly=yes -o UserKnownHostsFile=$tmp/hosts"
git clone -q --depth 1 git@github.com:suyjeff/draymond-site.git "$tmp/site"
cd "$tmp/site"
git -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" commit -q --allow-empty -m "The model may have new data"
git push -q --force origin HEAD:refs/heads/refresh
echo "Asked the website to look."
