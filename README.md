# DRAYMOND

**D**ynamic **R**atings **A**djusted **Y**early for **M**overs, **O**utliers, **N**oise and **D**eterrence.

An NBA player impact model that forecasts next season, and aims to handle outliers better than a standard blend of box score and lineup data.

- Plan and decisions: https://claude.ai/artifact/EazmatKPC4euKsaTDDA8iM
- Explainer: https://claude.ai/artifact/Ushy6uvkuANEshVQzXETPT
- Build board: https://claude.ai/artifact/9jbkLRP9GRHocDVbJtVEGP

## Stage 1: possessions

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/fetch.py 2015      # download 2015-16
.venv/bin/python src/rebuild.py 2015    # possessions with ten players
.venv/bin/python src/check.py 2015      # compare with the official box score
.venv/bin/python src/board.py           # redraw the build board
.venv/bin/python -m pytest -q
```

Seasons are named by the year they start. `data/` is not in git; rerun the commands to rebuild it.

## Rules the rebuild follows

- Free throws belong to the ten players on the floor when the foul happened. That is how the official plus-minus works.
- Technical free throws count as points but not as a possession (`tech` is true). Flagrant and clear-path free throws don't end one.
- The log doesn't say who starts each quarter. Anyone who does something before being subbed in must have started. For the few it can't tell, the lineup that best fits official minutes is used, so the minutes check isn't independent there.

- After an away-from-play or transition take foul, the offense shoots one free throw and keeps the ball, so it stays one possession. The exception is a basket scored on the same play.
- 2025-26 only exists in the league's live feed, so it has its own reader (`src/live.py`). That feed logs the changes between quarters, so no starters are inferred. Run on 2024-25 as a test, it gave the same possessions as the older log 99.9% of the time.

## What the model leaves out

`src/flags.py` marks two kinds of possession. Nothing is deleted. Both definitions are [Cleaning the Glass's](https://cleaningtheglass.com/stats/guide/garbage_time), chosen before any rating was computed.

- `garbage`: fourth quarter, a lead of 25 (first three minutes), 20 (next three) or 10 (last six), two or fewer starters on the floor, and it stays that way to the end.
- `heave`: starts with 4 seconds or less left in one of the first three quarters.

## Known gaps

- 2019-20 is missing three games that have box scores but no log.
- About 20 games are off on score or minutes, and roughly 1 in 13 has a plus-minus that is off, usually by 1 to 3 points.

Data: [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) for play-by-play, [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data) for box scores.

<!-- Unofficially: Dirty Regression Accounting for Yelling, Moving screens, Officials, Nut shots and Defense. -->
