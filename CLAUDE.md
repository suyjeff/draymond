# DRAYMOND

An NBA player impact model that forecasts next season. `docs/stages.md` is the lab notebook: every test, its rule and its result, the levers being followed, and all known gaps. The README is for visitors: keep it short, and keep tests, article write-ups and development history in the notebook.

## Working rules

- **Credit what we borrow.** When a definition, formula, constant or method comes straight from another model or writer, name it and link it in a short comment where it's used, and in the README's credits if it shapes results. Only cite a page that was actually read. If a choice is ours, say so.
- **Review after each build.** Once a stage or feature works, run `/code-review` on the diff (high for modeling and data code, medium for the board) and fix the important findings before committing.
- **No peeking.** Choose rules and settings before seeing how they change a particular player's rating. Tune only on seasons earlier than the ones being forecast, and leave the final-exam seasons alone until stage 5.
- **One rule for everyone.** No player gets his own setting.
- **List what doesn't match.** Report known mismatches and failed checks. Don't hide them.
