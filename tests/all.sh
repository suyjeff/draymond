#!/bin/bash
# Every test, four files at a time, in about two minutes. Usage: bash tests/all.sh   (or: bash tests/all.sh tests/test_odds.py tests/test_grade.py)
# Prints one line a file, then everything the failing files had to say, and fails if any of them did.
cd "$(dirname "$0")/.." || exit 1
if [ $# = 0 ]; then
  slow="tests/test_model.py tests/test_lessons.py tests/test_rebuild.py tests/test_gradients.py"     # first, so none is left running alone at the end
  set -- $slow $(ls tests/test_*.py | grep -vxF "$(printf '%s\n' $slow)")
fi
said=$(mktemp -d) && trap 'rm -rf "$said"' EXIT
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c '
  log="$1/$(basename "$2").txt"
  .venv/bin/python src/run.py -m pytest -q -p no:cacheprovider "$2" > "$log" 2>&1; code=$?
  echo "$2: $(tail -n 1 "$log")"
  if [ $code != 0 ]; then mv "$log" "$log.failed"; exit 1; fi' _ "$said" {}
code=$?
for f in "$said"/*.failed; do if [ -f "$f" ]; then echo; cat "$f"; fi; done                    # after the rest, so they do not mix
exit $code
