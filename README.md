# DRAYMOND

**D**ynamic **R**atings **A**djusted **Y**early for **M**overs, **O**utliers, **N**oise and **D**eterrence.

An NBA player impact model. It forecasts how many points per 100 possessions a player will be worth next season, against an average player, and it aims to handle outliers better than a standard blend of box score and lineup data.

## How good is it?

The model was frozen, then forecast 2023-24 to 2025-26 once. "Miss" is how far off it typically was, so smaller is better. A ± is one standard error.

| Against | Players with regular minutes | Whole games |
|---|---|---|
| A standard blend of box score and lineup data | 4.10 against 4.34, closer by 0.240 ± 0.097 | 14.56 against 14.70, closer by 0.137 ± 0.062 |
| [DARKO](https://www.darko.app/about), a leading public model | 4.10 against 4.39, closer by 0.288 ± 0.132 | 14.56 against 14.62, a tie |

- On outliers, the lead over the blend is thin: 0.145 ± 0.130.
- Its 80% ranges held 74% of the time on those seasons. They have been widened since.
- Closing betting odds are still better at picking winners: a Brier score of 0.2057, against 0.2093 for ours when it knows who played and 0.2141 when it doesn't.

Those seasons have been looked at many times since, so the next clean test is 2026-27. Every test, including all the ideas that failed, is in [the lab notebook](docs/stages.md).

## How it works

1. **Possessions.** Play-by-play since 2012-13 becomes one row per possession, with the ten players on the floor.
2. **Stats part.** Box scores, on-court defense and matchup data say what a player's stats are usually worth.
3. **The extra.** What happens with him on the floor moves the rating away from his stats, as far as the evidence allows.
4. **Next season.** The rating carries over with an adjustment for age. Newcomers start from draft slot, age and height.
5. **During the season.** Results update every rating weekly.

[reference/spec.md](reference/spec.md) has the exact recipe, detailed enough to rebuild the model from.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # Python 3.9 to 3.12
.venv/bin/python src/fetch.py {2012..2025} --tracking     # download the raw data
for y in {2012..2025}; do .venv/bin/python src/rebuild.py $y; done
.venv/bin/python -m pytest -q                             # about 5 minutes. Tests that need missing data are skipped
```

Seasons are named by the year they start. `data/` isn't in git. The commands below also need the settings chosen by the stages in the lab notebook, run in order.

```bash
.venv/bin/python src/today.py                  # every rating as of today, from the latest games
.venv/bin/python src/players.py Curry Green    # every season's forecast for anyone, by last name, next to DARKO's
.venv/bin/python src/levers.py                 # how the ideas we're still following are doing this season
```

## What's where

| | |
|---|---|
| `src/fetch.py`, `rebuild.py`, `live.py`, `flags.py`, `check.py` | Raw data to possessions, checked against the official box score |
| `src/ratings.py`, `model.py`, `newcomers.py`, `ranges.py` | The model |
| `src/settings.py` | Every setting, and every rule written down before its test |
| `src/update.py`, `today.py`, `live_season.py` | Ratings during the season |
| `src/forecast.py`, `exam.py`, `players.py`, `darko.py`, `odds.py`, `published.py` | Forecasts, and how good they are |
| `src/levers.py`, `leads.py`, `reference/levers/` | Ideas followed through 2026-27, with forecasts saved beforehand |
| `src/stage3.py`, `stage4.py`, `stage6.py`, `tune.py`, `retune.py`, `fades.py`, `gravity.py`, `positions.py`, `tracking.py`, `context.py`, `lessons.py`, `gradients.py` | Experiments. Most failed and are switched off, but they can be rerun |
| `src/board.py`, `reports/` | The build board and the plain-words page |

## Levers: ideas followed through 2026-27

```bash
.venv/bin/python src/levers.py                 # fetch the latest games and score every version (under a minute)
.venv/bin/python src/levers.py Wembanyama      # the same, then his forecast under each version
```

Four ideas are built but switched off: position and role, tracking data, own fading rates (the seven stats that aren't shooting), and own carry-over (the lead from stage 4). Each has its own 2026-27 forecast, made only from earlier seasons and saved in `reference/levers/` before its first score. The command shows whether each one gets closer than the model does, and whose forecasts it moves most. Every reading is added to `reference/levers/2026_log.csv`.

- **When to use one.** The reading that counts is at the end of the regular season. A lever earns its place if regulars gain this season with outliers and games no worse, and regulars' gain since 2015-16 is larger than its margin of error. The full rule is in `src/settings.py`. To switch one on, add its name to `SWITCHED_ON` there.
- **First reading, 434 games:** tracking data 0.040 ± 0.029 on regulars, own fading rates -0.026 ± 0.041, own carry-over -0.027 ± 0.019, position and role -0.055 ± 0.044.
- **Where this season's games come from.** Our play-by-play source posts a season once it's over, so `src/live_season.py` uses [sportsdataverse's possessions](https://github.com/sportsdataverse/sportsdataverse-data), updated daily. On 2025-26, which both have, the scores match the official box score in every game and regulars' net ratings correlate 0.996 with ours.
- **Starting points joined later.** The levers are followed against the model as it was before stage 7, so that version is on the scoreboard too, to see whether it holds up. Its forecast was saved after 434 games had been scored for the others. What the three facts are worth is saved with it, so a rookie who debuts later gets his forecast from the same numbers. First reading: 0.080 ± 0.068 on regulars and 0.082 ± 0.292 on this season's 23 newcomers with real minutes, which is too few to say anything yet.
- **Big leads joined on December 23, 2026.** The ratings with big leads taken out (stage 12) have their own forecast, compared with the model as it is now. Only games from that day on count, and the first reading comes after 100 of them. It earns its place at the end of the season if players who beat their box score gain on close-score possessions, this season and by more than two margins of error since 2015-16, and regulars and games on all possessions get no worse than their margin of error. There are only about 20 such players a season, so expect a hint, not an answer. The forecasts were made once with `src/leads.py --freeze`, which also rebuilds how each version did before if `data/` is ever made again.
- The gravity guess isn't a lever. It learned from this season's tracked gravity, so this season can't test it.
- Seven players from last season had no birthdate in the rosters we use, so they count as 27 in every version.
- If `data/` is ever made again, run `src/levers.py --freeze` to rebuild how each version did in past seasons. It leaves the saved forecasts alone and stops if it can't reproduce them.

## Known gaps

- Older on-court and matchup evidence is averaged by how much it still counts, but never divided by less than one possession. For someone away for years that shrinks it toward average, which the write-up in `reference/spec.md` doesn't say. It touches a few players a season, by up to 0.35 points per 100.
- Birthdates come from every roster we have, so 1 to 11 players a season have one that wasn't on file yet at the time. It changes misses by 0.001 or less, but fixing it would shift this season's saved forecast, so it waits until next season's.
- 89 of 1,056 games in 2019-20 have no matchup data, and a few are missing in 2017-18, 2018-19 and 2021-22.
- Players with no birthdate on file (under 1% of minutes in the seasons forecast so far) count as 27.
- 2019-20 is missing three games that have box scores but no log.
- About 20 games are off on score or minutes, and roughly 1 in 13 has a plus-minus that is off, usually by 1 to 3 points.

## Credits

The code is ours. These are the ideas and data it builds on. The lab notebook says what came from where, stage by stage.

- **Method:** regularized adjusted plus-minus as described by [Squared Statistics](https://squared2020.com/2017/09/18/deep-dive-on-regularized-adjusted-plus-minus-i-introductory-example/), box-score weights after [BPM 2.0](https://www.basketball-reference.com/about/bpm2.html), aging and past seasons after [Neil Paine](https://neilpaine.substack.com/p/simple-estimated-raptor-projections), shooting luck after [Kevin Dewandeler's RAPM-EU](https://kevindewandeler.substack.com/p/introducing-rapm-eu), starting points after [DARKO](https://www.darko.app/about) by Kostya Medvedovsky, garbage time and heaves as defined by [Cleaning the Glass](https://cleaningtheglass.com/stats/guide/garbage_time).
- **Data:** [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) for play-by-play and matchups, [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data) for box scores, rosters, draft slots, heights and game dates.
- **Pages about the model** (private): [how it works](https://claude.ai/artifact/MhKEcgHxFZgtRG8pR4wpeq), whose numbers are copied in by hand, [build board](https://claude.ai/artifact/9jbkLRP9GRHocDVbJtVEGP), [plan](https://claude.ai/artifact/EazmatKPC4euKsaTDDA8iM), [explainer](https://claude.ai/artifact/Ushy6uvkuANEshVQzXETPT).

<!-- Unofficially: Dirty Regression Accounting for Yelling, Moving screens, Officials, Nut shots and Defense. -->
