#!/usr/bin/env bash
# Put a folder on the `site-data` branch as its only commit. The branch is replaced every time, so old copies don't build up. All of it
# can be made again from the inputs we keep, except the shots, which only the website uses. Usage: save_site_data.sh folder   (in a checkout that can push)
set -euo pipefail
export GIT_INDEX_FILE="$(mktemp -d)/index" # leaves the checkout's own list of files alone
export GIT_AUTHOR_NAME="github-actions[bot]" GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
test -s "$1/players.json"
root=$(git rev-parse --show-toplevel)
git --git-dir="$root/.git" --work-tree="$1" add -A -f .
tree=$(git write-tree)
if git fetch -q --depth 1 origin site-data 2> /dev/null && [ "$(git rev-parse 'FETCH_HEAD^{tree}')" = "$tree" ]; then
  echo "Nothing new."
  exit 0
fi
commit=$(git commit-tree "$tree" -m "$(python -c "import json, sys; d = json.load(open(sys.argv[1])); print(d['games'], 'games, through', d['through'])" "$1/players.json")")
git push -q --force origin "$commit:refs/heads/site-data"
echo "Saved $(git ls-tree -r --name-only "$tree" | wc -l) files."
