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

## Stage 2: baselines

```bash
.venv/bin/python src/tune.py            # pick settings on 2012-13 to 2014-15
.venv/bin/python src/published.py       # compare our RAPM with a published one
.venv/bin/python src/forecast.py        # next-season error for each rating
```

Three ratings, in points per 100 possessions (`src/ratings.py`):

- **RAPM:** ridge regression on who was on the floor, as described by [Squared Statistics](https://squared2020.com/2017/09/18/deep-dive-on-regularized-adjusted-plus-minus-i-introductory-example/).
- **Box score:** weights on per-100 box-score stats. The idea follows [Basketball-Reference's BPM 2.0](https://www.basketball-reference.com/about/bpm2.html), without its position, role and team adjustments. The weights are our own, learned by explaining half of each season's scoring with the other half's box scores.
- **Blend:** RAPM pulled toward the box-score rating instead of toward average.

What we found:

- In a made-up league with known answers, RAPM's 80% ranges hold about 80% of the time.
- Our single-season RAPM correlates 0.89 to 0.91 with the one [published by Simon Zou and Raj Vir](https://basketball-analytics.gitlab.io/rapm-data/) for 2012-13 to 2018-19.
- The blend forecasts the next season better than either ingredient. For all regulars its typical miss is 3.74, against 3.91 for RAPM and 3.97 for the box score. Its lead on whole-game margins over RAPM (0.07 ± 0.05 points) is not yet certain.

All settings are in `src/settings.py`. The 2023-24 to 2025-26 seasons are kept aside for the final exam, and `forecast.py` refuses to forecast them.

## Stage 3: forecast

```bash
.venv/bin/python src/stage3.py          # add each improvement in turn, keep it only if it helps (about 90 seconds; run forecast.py first)
```

`src/model.py` starts from the blend and adds five things, each with its own switch:

- **Fading:** older seasons count, less each year. Weighting past seasons and adjusting for age follows [Neil Paine's projections](https://neilpaine.substack.com/p/simple-estimated-raptor-projections). The fade rates and the age curve are our own.
- **Age:** how much players gain or lose each year, learned from earlier seasons.
- **Shooting luck:** threes and free throws move toward what the shooter usually makes, halfway on offense and all the way on defense. The idea follows [Kevin Dewandeler's RAPM-EU](https://kevindewandeler.substack.com/p/introducing-rapm-eu).
- **Defensive evidence:** opponents' rim shots, threes, free throws, turnovers and offensive rebounds with him on the floor.
- **Matchups:** how much the men he guards usually score, and points saved against that. The league's data starts in 2017-18.

The rule, set beforehand: an improvement stays if it lowers next season's miss on game margins and doesn't raise it for regulars, over 2015-16 to 2022-23. Settings for each season are chosen from earlier seasons only.

| Added | Regulars' miss shrinks by | Game margin miss shrinks by |
|---|---|---|
| Fading | 0.052 ± 0.061 | 0.038 ± 0.037 |
| Age | 0.059 ± 0.030 | 0.005 ± 0.018 |
| Shooting luck | 0.018 ± 0.032 | 0.016 ± 0.018 |
| Defensive evidence | 0.029 ± 0.011 | 0.009 ± 0.006 |
| Matchups | 0.014 ± 0.009 | 0.010 ± 0.007 |
| All together | 0.172 ± 0.070 | 0.077 ± 0.041 |

How far to trust it:

- All five passed, but the rule allows any gain, however small. Fading, shooting luck and matchups could each be luck on their own.
- Defensive evidence failed its first run. That run pulled half-season numbers as hard as full-season ones. It passed after that was fixed, and only two of the eight seasons chose to use it.
- Matchups weren't in the plan. They were added after the first defensive result, so 2015-16 to 2022-23 is no longer a clean test for them. The final exam is.

## Known gaps

- 89 of 1,056 games in 2019-20 have no matchup data, and a few are missing in 2017-18, 2018-19 and 2021-22.
- Players with no birthdate on file (under 1% of minutes in the seasons forecast so far) count as 27.

- 2019-20 is missing three games that have box scores but no log.
- About 20 games are off on score or minutes, and roughly 1 in 13 has a plus-minus that is off, usually by 1 to 3 points.

Data: [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) for play-by-play and matchups, [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data) for box scores and rosters.

<!-- Unofficially: Dirty Regression Accounting for Yelling, Moving screens, Officials, Nut shots and Defense. -->
