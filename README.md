# DRAYMOND

**D**ynamic **R**atings **A**djusted **Y**early for **M**overs, **O**utliers, **N**oise and **D**eterrence.

An NBA player impact model. It forecasts how many points per 100 possessions a player will add next season, compared with an average player, then updates his rating as the season is played. It's built with outliers in mind: players whose impact doesn't show up in their box score.

## How it works

1. **Possessions.** Play-by-play since 2012-13 becomes one row per possession, with the ten players on the floor.
2. **Stats.** Box scores, on-court defense and matchup data give each player a starting rating.
3. **Results.** What happens with him on the floor moves that rating, as far as the evidence allows.
4. **Next season.** The rating carries over, adjusted for age. Newcomers start from draft slot, age and height.
5. **In season.** Every rating is updated with each day's games.
6. **Simulations.** Ratings and expected playing time play out the rest of the season 10,000 times.

The exact recipe is in [reference/spec.md](reference/spec.md).

## How good is it?

Typical miss when forecasting 2023-24 to 2025-26, in points. Smaller is better.

| | Players, per 100 possessions | Game margins |
|---|---|---|
| **DRAYMOND** | **4.10** | **14.56** |
| [DARKO](https://www.darko.app/about) | 4.39 | 14.62 |
| Standard box score and lineup blend | 4.34 | 14.70 |

- The game gap to DARKO is too small to call, and so is the lead over the blend on outliers.
- The 80% ranges held 74% of the time, and have been widened since.
- Closing betting odds still pick winners better.
- Simulated win totals typically miss by 6.4 over the rest of a season, against 6.8 from each team's margin so far. Playoff chances were about right on past seasons. The 80% ranges for wins held 70% of the time, so treat them as too narrow.

## Daily results

During the season, a [daily job](.github/workflows/daily.yml) saves every rating, projected wins, playoff chances and the next games in one file, [latest.json](https://raw.githubusercontent.com/suyjeff/draymond/results/latest.json). Its history is on the [`results` branch](https://github.com/suyjeff/draymond/commits/results).

The same job saves every game forecast before it is played (`forecasts.csv`) and grades the earlier ones (`grades.json`). Two alarms watch for changes in the league: the home edge and scoring.

The rest of what a website needs (box scores, on/off, lineups, shots, past seasons) is on the [`site-data` branch](https://github.com/suyjeff/draymond/tree/site-data). The [notebook](docs/stages.md#data-for-the-website) says what is in each file.

## Run it

You need Python 3.9 to 3.12. Seasons are named by the year they start.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/fetch.py --live                      # what it needs from past seasons, about 8 MB
.venv/bin/python src/today.py                             # everyone's rating as of today
.venv/bin/python src/today.py Curry Green                 # the same, then these players
.venv/bin/python src/simulate.py                          # projected wins, playoff chances and the next games
```

To work on the model itself, get everything, rebuild the past seasons and run the tests:

```bash
.venv/bin/python src/fetch.py {2012..2025} --tracking     # about 0.3 GB
for y in {2012..2025}; do .venv/bin/python src/rebuild.py $y; done
bash tests/all.sh                                         # every test, about a minute
```

## Where things are

| | |
|---|---|
| `src/model.py`, `ratings.py`, `newcomers.py`, `ranges.py` | The model |
| `src/settings.py` | The settings |
| `src/fetch.py`, `rebuild.py`, `live.py` | Raw data to possessions |
| `src/today.py`, `update.py`, `live_season.py` | Ratings during the season |
| `src/playing.py`, `simulate.py`, `season_check.py` | Playing time, season simulations and their tests |
| `src/publish.py`, `.github/workflows/daily.yml` | The daily results file |
| `src/sitedata.py`, `careers.py` | Everything else for a website, and past seasons |
| `src/grade.py`, `alarms.py`, `evaluate.py` | Grades for the live forecasts, alarms, and a check of every part of the model |
| `src/exam.py`, `darko.py`, `odds.py` | Comparisons with other forecasts |
| `docs/stages.md` | The lab notebook: every idea, the rule it had to pass and the outcome |
| `reference/levers/` | Forecasts saved for 2026-27 |

The rest of `src/` follows ideas that are switched off. Scripts of the ones we dropped are in commit `def6f00`.

## Known gaps

- Players with no birthdate on file count as 27. That's under 1% of minutes.
- Some games since 2017-18 have no matchup data, mostly in 2019-20.
- About 20 games since 2012-13 are off on score or minutes.

## Credits

- **Methods:** [Squared Statistics](https://squared2020.com/2017/09/18/deep-dive-on-regularized-adjusted-plus-minus-i-introductory-example/) (adjusted plus-minus), [BPM 2.0](https://www.basketball-reference.com/about/bpm2.html) (box score weights), [Neil Paine](https://neilpaine.substack.com/p/simple-estimated-raptor-projections) (aging), [RAPM-EU](https://kevindewandeler.substack.com/p/introducing-rapm-eu) (shooting luck), [DARKO](https://www.darko.app/about) (newcomers), [Cleaning the Glass](https://cleaningtheglass.com/stats/guide/garbage_time) (garbage time).
- **Data:** [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) and [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data).
