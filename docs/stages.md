# Lab notebook

Every stage of the model in the order it was built: what was tried, the rule set beforehand, and what happened, failures included. Stage 13 is the big-leads lever, described [at the end](#levers-ideas-followed-through-2026-27).

A "±" is one standard error, from redrawing whole team-seasons, and that is what "margin of error" means here. Commands run from the top of the repo.

**Two spans.** "FORECAST" is 2015-16 to 2022-23, which every choice is made on. "The exam seasons" are 2023-24 to 2025-26, untouched until stage 5. In stages 3 to 10 a season's settings come from earlier seasons only, and the exam seasons use the ones chosen for 2023-24. The exception is stage 8, which sizes a season's ranges on every season before it. From stage 11 on, each stage says how its settings are chosen. They are in `src/settings.py`.

**Rules come first.** Each stage's rule was written before its results. Where the rule has a commit of its own, git shows it: stage 5 `5def608`, 11 `940138c`, 12 `992d5d1`, 13 `474d84a`, 14 `a5adb80`, `1649e35` and `b2317c1` (one per round), 15 `bcaa82f`, 16 and 17 `5fd4208`, 18 `037cb3c`, 19 `d16ea78` and `9c32ccd`, 20 `267aa7a`, its retest `f1eb25e`, 22 `d3842b2`, 23 `ca7c73d` and `79f500a`, the levers `e974028`, and what a small pass means for them `2b2fb78`. The rules of stages 3, 4, 6 to 10 and the DARKO comparison were committed together with their results, so for those there is only our word. All of them stood in `src/settings.py` before they moved here, so `git log -p src/settings.py` has the first wording.

Scripts that only tested ideas we dropped were deleted on December 25, 2026. Commit `def6f00` is the last one that has them. To run one again: `git worktree add ../experiments def6f00 && ln -s "$PWD/data" "$PWD/.venv" ../experiments/`, then run it there. That commit's `src/settings.py` also has every value that was tried.

## Stage 1: possessions

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/fetch.py 2015      # download 2015-16
.venv/bin/python src/rebuild.py 2015    # possessions with ten players
.venv/bin/python src/check.py 2015      # compare with the official box score
bash tests/all.sh                       # every test, four files at a time, about a minute on four processors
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
.venv/bin/python src/published.py       # compare our RAPM with a published one
.venv/bin/python src/forecast.py        # next-season error for each rating
```

The settings were picked on 2012-13 to 2014-15 by `src/tune.py` (commit `def6f00`). Three ratings, in points per 100 possessions (`src/ratings.py`):

- **RAPM:** ridge regression on who was on the floor, as described by [Squared Statistics](https://squared2020.com/2017/09/18/deep-dive-on-regularized-adjusted-plus-minus-i-introductory-example/).
- **Box score:** weights on per-100 box-score stats. The idea follows [Basketball-Reference's BPM 2.0](https://www.basketball-reference.com/about/bpm2.html), without its position, role and team adjustments. The weights are our own, learned by explaining half of each season's scoring with the other half's box scores.
- **Blend:** RAPM pulled toward the box-score rating instead of toward average.

What `tune.py` found, as the change in squared error against rating everyone average (lower is better). Pulls are in possessions, on offense and defense. RAPM did best at 2,000 and 2,000 (-24.105) and the box score with 300 possessions of padding (-24.673). The blend did best with 100 of padding and pulls of 8,000 and 4,000 (-30.225). We use 300 with those pulls, which scored -30.176, so that part isn't quite the winner. Tries added to a shooter's record: 300 threes, 25 free throws.

What we found:

- In a made-up league with known answers, RAPM's 80% ranges hold about 80% of the time.
- Our single-season RAPM correlates 0.89 to 0.91 with the one [published by Simon Zou and Raj Vir](https://basketball-analytics.gitlab.io/rapm-data/) for 2012-13 to 2018-19.
- The blend forecasts the next season better than either ingredient. For all regulars its typical miss is 3.74, against 3.91 for RAPM and 3.97 for the box score. Its lead on whole-game margins over RAPM (0.07 ± 0.05 points) is not yet certain.

All settings are in `src/settings.py`. The 2023-24 to 2025-26 seasons were kept aside for the final exam. `forecast.py` still refuses to forecast them; only `exam.py` can.

## Stage 3: forecast

```bash
.venv/bin/python src/stage3.py          # add each improvement in turn, keep it only if it helps (run forecast.py first)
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
- Matchups weren't in the plan. They were added after the first defensive result, so 2015-16 to 2022-23 is no longer a clean test for them. The final exam was, and they passed it (stage 5).

## Stage 4: outliers

The script was `src/stage4.py` (commit `def6f00`).

The bar was: beat the stage 2 blend on outliers and be no worse overall. The model clears it, with the stage 3 improvements alone.

| Group | Blend's miss | This model's miss | Gain |
|---|---|---|---|
| Outliers (most extreme tenth on each side) | 3.87 | 3.65 | 0.226 ± 0.083 |
| Beat their box score | 3.98 | 3.70 | 0.280 ± 0.116 |
| Trailed their box score | 3.75 | 3.59 | 0.164 ± 0.110 |
| Changed teams | 3.94 | 3.78 | 0.155 ± 0.107 |
| All regulars | 3.74 | 3.57 | 0.172 ± 0.070 |

Four ideas were tested on top and dropped. The rule, set beforehand and stricter than in stage 3: the group an idea is meant for has to gain more than the margin of error, and neither regulars nor game margins may get worse.

| Idea | Judged on | Gain |
|---|---|---|
| Outlier rule: the pull toward a player's box score loosens as evidence against it builds up (a Student-t prior) | Outliers | 0.008 ± 0.010 |
| Movers: a separate carry-over for time spent on another team | Changed teams | 0.001 ± 0.017 |
| Gravity from teammates: do they get and make better shots with him on the floor? | Outliers | -0.007 ± 0.016 |
| Gravity guessed from tracking: how hard would he pull defenders, judging by how he plays? | Outliers | -0.007 ± 0.017 |

- All four are in commit `def6f00`, in `src/model.py`. On made-up data the outlier rule and the first gravity idea find the right answer, and the movers measure matches real moves.
- The gravity idea follows [AUGUR by Vates Sports](https://vates-sports.com/insights/gravity/). Its better-shots half repeats well between halves of a season (0.8 correlation). As a rough outside check, a [published top eight for 2015-16](https://hardscreenherald.substack.com/p/an-incomplete-theory-of-gravity) averages the 89th percentile on it.
- The second gravity idea is covered below.
- One lead, not used: letting the part the box score misses carry over at its own rate gained 0.021 ± 0.016 on outliers and 0.024 ± 0.013 on regulars when forced on in every season. It was noticed after the results were in, so adding it now would be peeking.
- Players who beat their box score still beat this model's forecast by 0.29 ± 0.28 more than regulars do. That could be noise.

### Gravity, second try

Play-by-play never says where the defenders stand. The NBA's own [tracked gravity](https://www.nba.com/inside-the-game/player/gravity) does, but only since 2025-26. So `src/gravity.py` (commit `def6f00`) learned from the 272 players listed for 2026-27 (saved in `reference/tracked_gravity.csv`, read on 2026-12-22) which kinds of players pull defenders, and guessed it for earlier seasons. 2026-27 is not an exam season.

- **The guess is decent, but the box score already knows most of it.** For players left out of the fit it explains 78% of the differences in tracked gravity. The box score alone explains 76%.
- **What teammates do says less.** The better-shots half of the first idea has a 0.61 correlation with tracked gravity, and the better-shooting half 0.14. Added to the other clues, neither they nor the league's matchup files improved the guess, so they were left out. Matchup time is shared out to about one defender per player, which hides double teams.
- **Would real tracked gravity help?** Maybe. In a one-off check on 2026-27, a player one standard deviation up in tracked gravity was worth 1.0 ± 0.4 points per 100 more than his box score said, using box-score weights from 2012-13 to 2022-23. The part of it that his box score and shot types can't guess was worth 0.5 ± 0.5, too noisy to call.
- **Two runs, not one.** The first run told self-made shots apart by the league's shot labels, and gave outliers -0.003 ± 0.014. Those labels got far more common over the years, so the clue now uses assisted and unassisted makes. The second run is the one in the table. The guess was designed after the first gravity idea had failed. Its design was picked only by how well it matches tracked gravity on players left out of the fit, never by forecast error. The rule stayed the same, but these seasons had been looked at, so a pass would have counted for less.
- A player's own tracked number is never used to guess his past seasons.

## Stage 5: final exam

```bash
.venv/bin/python src/fetch.py 2023 2024 2025       # matchups for the exam seasons, if they are missing
.venv/bin/python src/exam.py --rehearse            # the same steps on 2020-21 to 2022-23, to test the code
.venv/bin/python src/exam.py                       # the real one. It refuses to run twice
.venv/bin/python src/players.py Curry Green        # every season's forecast for anyone, by last name, next to DARKO's
```

The model was frozen in commit `5def608`, rules included, then forecast 2023-24 to 2025-26 once. All three seasons use the settings stage 3 chose for 2023-24. Weights, aging and carry-over are still learned from every season before the one being forecast, as they would be in real use. **It passed the main test and narrowly failed the other.**

**1. Beat the stage 2 blend on outliers and be no worse overall: passed.** The rule: outliers' miss is smaller than the blend's, and neither regulars nor game margins are worse. The pass is solid if the outliers' gain is also larger than its margin of error, which it is. Every gain below is, except for the two kinds of outliers taken separately.

| Group | Blend's miss | This model's miss | Gain |
|---|---|---|---|
| Game margin (points) | 14.70 | 14.56 | 0.137 ± 0.062 |
| All regulars | 4.34 | 4.10 | 0.240 ± 0.097 |
| Outliers, both kinds | 4.22 | 4.07 | 0.145 ± 0.130 |
| Beat their box score | 3.80 | 3.66 | 0.140 ± 0.196 |
| Trailed their box score | 4.63 | 4.48 | 0.151 ± 0.168 |
| Stayed with their team | 4.48 | 4.25 | 0.225 ± 0.101 |
| Changed teams | 4.09 | 3.75 | 0.340 ± 0.171 |

The outlier gain is only just past its margin of error, and nearly all of it comes from 2025-26. By season: -0.04, 0.02, 0.42.

**2. Between 75% and 85% of regulars land inside their 80% range: failed, at 74%** (431 of 586, give or take 3 points). By season: 77%, 72%, 71%. The ranges were sized on 2015-16 to 2022-23, where they held 81% of the time for seasons left out of the fit. Misses grew in the exam seasons, for the blend too. How much single possessions vary hardly changed, so luck on single possessions doesn't explain it. Stage 8 found what did grow: how far whole teams end up from their forecast.

What else the exam showed. By the rule none of it could change the model or the verdict:

- **Who he guards helps.** Taking matchups out makes the miss on regulars 0.095 ± 0.034 larger and on outliers 0.133 ± 0.049 larger.
- **What opponents do with him on the floor doesn't.** Without it, 0.006 ± 0.022 larger. Over more seasons it does help (stage 14), so it stays.
- **The lead from stage 4 was nothing.** Letting the part the box score misses carry over at its own rate gained 0.003 ± 0.029.

Ranges cover the result with a player on the floor, not his own value, which nobody can observe.

## Next to DARKO

```bash
.venv/bin/python src/darko.py                      # score DARKO's forecasts the way ours are scored
```

[DARKO](https://www.darko.app/about), by Kostya Medvedovsky, is a leading public model and, like ours, a forecast. Its leaderboard for a past season shows each player as he stood before his team's opening game, which is when our forecast is made too. The top of `darko.py` says where to get its files.

The rules, written before any score was seen: the main result is the exam seasons, the only ones that had no say in building our model. DARKO gets the same help as ours, so what its points are worth, the home edge and players it has no rating for are learned from earlier seasons. Its ratings start in 2015-16 here, so 2016-17 is the first season it can be scored on. One model beats the other in a group only if the gap is larger than its margin of error. Nothing here changes ours.

A positive gain means our miss was smaller.

| Group | DARKO's miss | Our miss | Gain, 2023-24 to 2025-26 | Gain, 2016-17 to 2025-26 |
|---|---|---|---|---|
| Game margin (points) | 14.62 | 14.56 | 0.059 ± 0.080 | 0.023 ± 0.047 |
| All regulars | 4.39 | 4.10 | 0.288 ± 0.132 | 0.158 ± 0.082 |
| Outliers, both kinds | 4.34 | 4.07 | 0.265 ± 0.159 | 0.081 ± 0.094 |

- **Whole games: a tie.** The gap is smaller than its margin of error.
- **Regulars: ours was closer.** It isn't steady, though: ours was ahead in each of the last six seasons, and behind in 2018-19 and 2019-20. The seasons before 2023-24 also helped build our model.
- **They agree on most players.** Across regulars the two totals correlate 0.86 to 0.91 each season. Ours spread out more.
- **The average of the two is about as good as ours or better.** On the exam seasons it can't be told apart from ours. Over all ten it is better on game margins, by 0.044 ± 0.024.
- Taking DARKO's points at face value, rather than learning what they are worth, changes little.

The table shows the model as it was frozen for the final exam. With the starting points of stage 7, the gains on the exam seasons are 0.158 ± 0.089 on game margins and 0.382 ± 0.153 on regulars. That isn't as clean a test, because stage 7 was allowed to fail on those seasons.

This isn't a verdict on DARKO. It is built to update after every game, and we only score its number from before the season. Its past ratings also come from today's version, which may have been tuned on some of these seasons. That would help it here.

## Stage 6: position, role, tracking data and fading

```bash
.venv/bin/python src/fetch.py {2013..2025} --tracking
```

The scripts were `src/stage6.py`, for all three ideas, and `src/fades.py`, for how fast each box-score stat goes stale (commit `def6f00`).

Three more ideas, tested on top of the stage 3 model and dropped. The rule, set beforehand: regulars have to gain more than the margin of error over 2015-16 to 2022-23 with outliers and game margins no worse, and then it has to repeat on the exam seasons, with regulars and game margins no worse. Those seasons were no longer untouched, but nothing about these ideas was chosen on them. Even after a pass the real test would be 2026-27. The third idea was written down later than the first two, before its first run, and judged by the same rule.

| Idea | Regulars, 2015-16 to 2022-23 | Outliers | Game margins | Regulars, exam seasons |
|---|---|---|---|---|
| Position and role: each stat can be worth more or less by position and by how much offense he runs | -0.010 ± 0.017 | -0.012 ± 0.021 | -0.009 ± 0.010 | 0.058 ± 0.029 |
| Tracking data: 17 season totals, such as drives, potential assists, shots faced at the rim and deflections | 0.019 ± 0.020 | 0.014 ± 0.023 | 0.000 ± 0.010 | 0.020 ± 0.020 |
| Fading: a rate for each stat, with how often he shoots kept apart from how well | -0.030 ± 0.024 | -0.030 ± 0.027 | -0.013 ± 0.012 | -0.101 ± 0.046 |

- **None is adopted.** Position and role helped on the exam seasons but not on the eight before them. Tracking helped a little both times and missed the bar by a hair. Taking either now would mean changing the rule after seeing the result, so both stay in `src/model.py`, switched off, and 2026-27 can judge them (see Levers).
- **Fading by stat made it worse.** Splitting shooting did the damage: it hurts by 0.031 ± 0.016 even with every rate left at 20%. A likely reason, not tested, is that accuracy gets pulled toward average twice, once in the split and once in the stat weights. The other seven rates alone changed little (0.005 ± 0.013).
- Valuing stats by position and role is [BPM's idea](https://www.basketball-reference.com/about/bpm2.html). The measures are ours: the league's roster listing, and shots, free throws, assists and turnovers per 100.
- Tracking comes as whole-season totals, so it can't go through the halves the box score uses. It corrects the forecast one step later instead. The camera data itself, where everyone stands, isn't in these files.
- Our source's 2015-16 hustle file is a copy of 2016-17's (485 of 485 players match 2016-17, 386 match 2015-16), so hustle stats start in 2016-17.
- `fades.py` finds that steals, blocks, rebounds and shooting accuracy stay useful for longer than shots tried. That is broadly the order of [DARKO's half-lives](https://www.darko.app/about), except that turnovers fade faster here. The rates tested are ours, rounded into five groups: 0.2 for shots and free throws tried, 0.35 for assists, turnovers and fouls, 0.5 for rebounds, blocks, two-point and free-throw accuracy, 0.65 for steals and 0.85 for three-point accuracy. The model still fades every stat at one rate.

How much a stat still counts for each season it is older (0.30 means 30%), over 2015-16 to 2022-23. The range is what comes out with one season left out. The last two columns are the share of next season's differences between players that stays unexplained:

| Stat | Best | Range | DARKO's | Unexplained at best | At 0.20 |
|---|---|---|---|---|---|
| Twos tried | 0.20 | 0.20 to 0.25 | | 0.228 | 0.228 |
| Threes tried | 0.20 | 0.20 to 0.25 | 0.013 | 0.194 | 0.194 |
| Free throws tried | 0.25 | 0.20 to 0.35 | | 0.247 | 0.248 |
| Offensive rebounds | 0.45 | 0.40 to 0.50 | 0.349 | 0.136 | 0.141 |
| Defensive rebounds | 0.50 | 0.50 to 0.55 | 0.291 | 0.166 | 0.174 |
| Assists | 0.40 | 0.35 to 0.45 | 0.094 | 0.171 | 0.174 |
| Steals | 0.65 | 0.60 to 0.65 | 0.469 | 0.398 | 0.423 |
| Blocks | 0.55 | 0.50 to 0.60 | 0.250 | 0.196 | 0.207 |
| Turnovers | 0.40 | 0.35 to 0.40 | 0.533 | 0.298 | 0.302 |
| Fouls | 0.30 | 0.25 to 0.35 | | 0.323 | 0.324 |
| Two-point % | 0.50 | 0.45 to 0.55 | | 0.493 | 0.507 |
| Three-point % | 0.85 | 0.80 to 0.90 | 0.630 | 0.807 | 0.844 |
| Free-throw % | 0.55 | 0.50 to 0.65 | 0.610 | 0.333 | 0.352 |

## Stage 7: starting points for newcomers

```bash
.venv/bin/python src/newcomers.py       # both steps (under a minute)
```

Everyone who had never played used to get the same forecast. Now a newcomer starts from his draft slot, age and height, the three facts [DARKO starts from](https://www.darko.app/about). What each is worth is learned from earlier seasons' newcomers. The starting point then fades as he plays: after 500 possessions, half of it is left. **Both steps are in the model** since December 22, 2026.

The rule, set beforehand: the group a step is meant for has to gain more than its margin of error with regulars and game margins no worse, and none of the three may get worse on the exam seasons. Step 1 is judged on newcomers with at least 2,000 possessions, step 2 on "barely known" players: some possessions before, but fewer than 4,000. Step 2 is tried on top of step 1.

| Gain | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| Step 1, facts: newcomers | 0.139 ± 0.087 | 0.386 ± 0.137 |
| Step 1: regulars | 0.032 ± 0.014 | 0.025 ± 0.041 |
| Step 1: game margins | 0.021 ± 0.013 | 0.041 ± 0.031 |
| Step 2, fading: barely known players | 0.069 ± 0.043 | 0.128 ± 0.152 |
| Step 2: regulars | 0.033 ± 0.011 | 0.068 ± 0.034 |
| Step 2: game margins | 0.023 ± 0.010 | 0.058 ± 0.028 |

- **Height matters most, and on defense.** 3.5 inches are worth about 1.1 points per 100 there and nothing on offense. The first pick is worth about 1.8 more than an undrafted player of the same age and height, and two years of age about 0.8.
- **Step 2 fixes a flaw.** A player with a handful of possessions used to count as nearly average the next season, better than someone who had never played.
- 500 possessions was the smallest value tried. Smaller ones weren't tried, because the exam seasons had been seen by then.
- **DARKO's own starting numbers** in place of ours gained -0.003 ± 0.023 on newcomers in the first span and 0.131 ± 0.084 in the second. They were for comparison only (commit `def6f00`): the files start in 2015-16 and have to be downloaded by hand, so there was less to learn from, and they come from today's DARKO, which may have been tuned on these seasons.
- The size of the draft effect moved around from year to year as seasons were added. College stats aren't used.

## Stage 8: wider ranges

```bash
.venv/bin/python src/ranges.py          # every season's sizes (about half a minute)
```

The exam's 80% ranges held 74% of the time. **They are now a little wider: about 4.7 points per 100 each way for a typical regular in 2026-27, up from 4.55.** The exam's were sized on seasons up to 2022-23. Now each season's are sized on every season before it, and nothing later.

- **Why they missed.** A miss is part luck from game to game and part season-long surprise. Luck barely grew, from 43,000 to 51,000 per possession. The season-long part did: from about 6 before 2023-24 (as a variance) to 7, 9 and 13. Most of it is whole teams doing far better or worse than expected. We don't know why. The bell curve itself fits, and among regulars the ranges held equally well for players with many and with few possessions. All this was looked at before the rule was written.
- **It may be chance.** There are only 30 teams a season, and the growth is 1.8 times its margin of error. Sized this way, ranges held 79% of the time over 2016-17 to 2025-26, but 80%, 74% and 70% in the last three. If the coming seasons are like 2025-26, these are still too narrow.
- **For players we have seen little of they are too narrow.** With fewer than 4,000 possessions behind them, 74% landed inside, and 68% in the exam seasons. The ranges are sized on regulars.

Three steps were tried on top (commit `def6f00`), each on top of what was kept before it, with the rule set beforehand: lower the range score by more than its margin of error over 2017-18 to 2022-23, and be no worse on the exam seasons. For the third step regulars may get no worse either. The score is the width plus 10 times however far the result landed outside, [credited to Gneiting and Raftery](https://en.wikipedia.org/wiki/Scoring_rule). It is lowest on average for the true 80% range. How much more recent seasons count is chosen for each season from the ones before it, and the third step fades at the rate of stage 7's step 2. The exam seasons' misses had been seen, so they could only veto. **None passed,** so all seasons count alike and the sizes come from the misses alone.

| Step | Judged on | Gain, 2017-18 to 2022-23 | Gain, exam seasons |
|---|---|---|---|
| Measure luck from how much results jump between games, in the latest season | Regulars | 0.006 ± 0.026 | -0.008 ± 0.023 |
| Count recent seasons more | Regulars | 0: counting all alike did best every time | 0 |
| Wider for players we have seen little of | Those players | 0.039 ± 0.145 | 0.448 ± 0.152 |

The last one helped a lot on the exam seasons and hardly before them. Taking it now would mean changing the rule after seeing the result.

This season's sizes are saved in `reference/levers/2026_ranges.csv` and are never remade. `src/levers.py` shows how many regulars are inside so far: 85% of 200 after 436 games, with ranges that are still wide because few games have been played. The reading that counts is at the end of the regular season, and should be 75% to 85%. One season has only 30 teams and swings by about 6 points on luck alone (the rule had guessed 5).

## Stage 9: audit and retuning

The script for part 4 was `src/retune.py` (commit `def6f00`), which tried 576 combinations of five settings.

Done on 2026-12-23, to find out whether the model computes what it claims, and whether tuning can still improve it.

**1. A blind rebuild gives the same forecast.** Another agent rebuilt the model from `reference/spec.md` and the data alone, without seeing our code. For 2023-24 and 2025-26 the players' forecasts correlate 0.9999 or better with ours and are typically 0.01 to 0.02 points apart. About a dozen low-minute players differ by more than 0.02, and at most by 0.42 on one end, for three reasons found by removing each: seasons of garbage time only, whose box score we skip; players away for years, whose old defensive evidence we count for less (see Known gaps); and one birthdate taken from a later roster.

**2. An audit tried to break it.**

- Destroying all results from the forecast season on changed the forecast by exactly 0, so it doesn't peek.
- In made-up leagues with known answers, estimates came back at the right size: slope 0.99 ± 0.02 for regulars. The top 3% of players came back less exactly, 0.84 ± 0.12.
- **Our bar was too easy.** Every ± in this file is one standard error. Ideas made of random numbers passed stage 3's rule up to 33% of the time and stage 4's up to 17%. New ideas now need two (`BAR`). Rules already written, such as the one for levers, stay as they are, but a pass by less than two is only a lead.
- **What that means for past results.** On the exam, the gain on regulars (0.240 ± 0.097) and on games (0.137 ± 0.062) clears two. The gain on outliers (0.145 ± 0.130) doesn't. It did over 2015-16 to 2022-23 (0.226 ± 0.083), but those seasons built the model. So "better on outliers" is still unproven.
- Teams score less when ahead: 0.15 to 0.27 points per 100 less for each point of lead. Correcting for it moves some regulars' ratings by up to 0.8 but doesn't improve forecasts.

**3. There isn't much left to gain before a season starts.** The typical miss on a game's margin, in points:

| Seasons | Everyone average | Our forecast | Also knowing the rest of that season's results |
|---|---|---|---|
| 2015-16 to 2022-23 | 14.63 | 13.47 | 13.24 |
| 2023-24 to 2025-26 | 16.19 | 14.46 | 14.02 |

**4. Retuning failed.** The pulls and the padding were picked on 2012-13 to 2014-15 for one-season ratings, before older seasons, aging and the defensive evidence were added, and the fades one step at a time. Here the five are chosen together: every season gets the combination with the smallest miss over the seasons before it, from 2014-15 on. Everything else stays as chosen for 2023-24 in both versions. The rule, written after the table above and before any combination was run: over 2015-16 to 2022-23 game margins gain more than their margin of error with regulars and outliers no worse, and none of the three gets worse on the exam seasons.

Choosing them together gained -0.003 ± 0.013 on games and -0.017 ± 0.022 on regulars over 2015-16 to 2022-23, and -0.003 ± 0.022 and -0.054 ± 0.041 on the exam seasons. Even the best combination in hindsight barely differs from ours. (The old fades had been picked with all of 2015-16 to 2022-23 in view, which favors them there, but not on the exam seasons.)

**5. Learning during the season would help more than any tuning.** In a one-off check, correcting the forecast with the season's results so far, ten times a season, cut the miss on later games by 0.17 ± 0.04 points over 2015-16 to 2022-23 and 0.29 ± 0.09 on the exam seasons. Stage 10 builds it.

**6. This season, which nothing was tuned on:** over the first 436 games the saved forecast misses a game by 14.66 points, against 16.00 for calling everyone average (gain 1.33 ± 0.54). Both are told who was on the floor.

## Stage 10: learning during the season

```bash
.venv/bin/python src/today.py                  # fetch the latest games, then every player's rating as of today (under a minute)
.venv/bin/python src/today.py Curry Green      # the same, then those players
```

The forecast made before the season stays where it is. `today.py` corrects it with every game played so far: if a player's teams keep doing better with him on the floor than all ten forecasts said, his rating moves up. It moves slowly, because each player is held to his forecast until there is enough evidence. The full table goes to `data/forecast/today.csv`.

Tested on past seasons week by week (`src/update.py` in commit `def6f00`), each week forecast only from games on earlier dates. "Rest of season" freezes the forecast after a quarter, half and three quarters of the games and scores it on what's left.

| Gain over leaving the forecast alone | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| Rest of season, regulars | 0.27 ± 0.07 | 0.39 ± 0.15 |
| Rest of season, outliers | 0.19 ± 0.11 | 0.46 ± 0.19 |
| Game margins | 0.16 ± 0.04 | 0.29 ± 0.09 |

The rule, written before any step was run on games in their true order. Every Monday the forecast is corrected with the games played before that day, and scored on the week that follows. The forecast from before the season is the starting point and is never remade. Five steps, in this order, each on top of what was kept before it:

- `results`: how teams did with each player on the floor, against the forecast. `pull_off` and `pull_def` hold every player to his forecast until there is evidence.
- `box`: his box scores this season against what the forecast implied. They count for half after `settle` possessions, and how much of such a change lasts is learned from the seasons before.
- `team`: a team can surprise as a whole, so its players don't get all the credit or blame. `team` holds that to zero.
- `luck`: hot and cold shooting on threes and free throws is taken out of the results, all of it for the defense and half for the offense, as in the model.
- `recent`: a week counts for a little less with every week that passes, results and box scores alike.

Every season's settings are the ones with the smallest miss over the seasons before it, from 2014-15 on. A step stays if regulars gain more than two margins of error with outliers and game margins no worse, and none of the three gets worse on the exam seasons.

`results` passed, with a pull of 8,000 on both ends. The other four were dropped. Gains are for regulars over the rest of the season:

| Idea | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| This season's box scores | 0.010 ± 0.029 | 0.004 ± 0.035 |
| A whole team can surprise (games on the exam seasons: 0.017 ± 0.012) | 0.002 ± 0.009 | 0.024 ± 0.021 |
| Take out hot and cold shooting | -0.022 ± 0.035 | 0.021 ± 0.044 |
| Recent weeks count more | 0.004 ± 0.005 | -0.012 ± 0.008 |

- **The first way of scoring this was wrong, and was replaced.** It added up the weekly misses over a season, which lets an overreaction in one week cancel the luck that caused it. On pure noise it showed a gain of 0.60. It was replaced after the first run and before the new measure was computed: players are now judged by freezing the forecast, as described above. The first run's results for regulars (1.05 for `results`, 0.16 `box`, 0.07 `team`, -0.28 `luck`, -0.05 `recent`) mean nothing. Game margins don't have the problem. They were seen in that run, where only `results` gained more than its margin of error. The steps, settings, order and the rest of the rule stayed. Earlier stages forecast each season once, so they don't have this problem.
- **What isn't a fresh test.** A quick look at the main idea on all seasons came before the rule, with one pull for both ends and games ordered by number (stage 9). The fresh test is this season's games from 2026-12-23 on, which `today.py` tracks. After 436 games the correction had gained 0.01 ± 0.13, about what's expected this early: in past seasons most of the gain came late.
- **Ranges aren't updated.** The 80% ranges from stage 8 belong to the forecast made before the season.
- The settings the test chose for each past season are in `reference/pulls.csv`. This season's are saved in `reference/levers/2026_update.csv` and stay fixed.
- Game dates come from sportsdataverse's schedules. Game numbers don't follow the calendar when games are moved.

## Stage 11: next to the closing odds

```bash
.venv/bin/python src/odds.py                   # our pregame forecasts, and the closing odds if their file is there (under a minute)
```

A yardstick only: nothing in the model is changed because of it. The odds are [Bet Better's](https://betbetter.world/studies), published by Edward Glush as [open data](https://data.mendeley.com/datasets/5mygfmbjsj/1) (CC BY 4.0). The site only gives the file to a browser, so it has to be saved by hand. The top of `odds.py` says which one and where. It ends in March 2026 and misses a handful of other games.

Until here every test was told who was on the floor. A bookmaker isn't, so this one forecasts each game beforehand: stage 10's ratings going into that week, times the minutes each player usually plays, plus the home edge. The Brier score is the squared distance between the chance given to the home team and what happened. Lower is better, and a coin flip gets 0.25.

The rules, written before the odds file had been opened:

- **Games:** every regular-season game in the file that is also in ours, from 2021-22 to 2025-26. The odds are the last ones before tip-off, with the bookmakers' margin taken out.
- **Ours uses only what was known before the game:** ratings corrected with the games before that week, and each player's usual minutes in his games before that day, starting from last season's average counted as 5 games. Rest, minutes limits and coaching only the market knows.
- **Two versions,** because we have no record of what was known at tip-off, and a fair one lies between them. "Ours" knows who got into the game, but leaves out anyone expected to play less than 12 minutes: the deep bench plays in blowouts and could give the result away. "Ours, blind" expects the players of each team's last game. (On our side alone, before the odds, they scored 0.2069 and 0.2121.)
- **A margin becomes a chance** through a bell curve whose width is learned from the seasons before.
- **Two readings:** the Brier score of both versions minus the market's, and whether ours still counts for more than two margins of error when the result is fitted on both at once.
- **Expected beforehand:** the market wins clearly on the first. Closing odds are the hardest public forecast to beat.

| 2021-22 to 2025-26, 5,894 games | Brier score | The market's lead |
|---|---|---|
| Only who is at home | 0.2477 | |
| Ours, blind: expects the players of each team's last game | 0.2141 | 0.0084 ± 0.0022 |
| Ours, knowing who played | 0.2093 | 0.0035 ± 0.0017 |
| Closing odds | 0.2057 | |

- **The market is better, as expected.** What it knows about who plays lies between our two versions, so a fair score for ours does too. Of what the odds add to knowing who is at home, ours gets 80% blind and 92% knowing who played.
- **We can't show that ours knows anything the market doesn't.** Fitting results on both at once, ours counts for 0.21 ± 0.13 knowing who played and 0.10 ± 0.11 blind, against 0.82 and 0.94 for the market. Neither clears two margins of error. The first run gave ± 0.08 for that 0.21, which would have passed. It took every game as independent, which they aren't, so the script was corrected to draw team-seasons again like everywhere else.
- **Our chances are the right size.** Home teams it gave 70% to 80%, 75% on average, won 73% of the time. Fitted on its own, ours counts for 0.97 ± 0.06, where 1 is perfect.
- **One lead, not used: rest.** Over 2014-15 to 2020-21, a rested team did 1.3 ± 0.5 points better than our forecast when only its opponent was on the second night of a back-to-back. Adding that would cut our score by 0.0007 ± 0.0004. This was looked at after the odds were in.

## Stage 12: rest and big leads

The test was the main part of `src/context.py` (commit `def6f00`).

Two things land on players that aren't their doing. Teams ease off when ahead: they score 0.24 ± 0.01 points per 100 less for each point of lead. And a team that played yesterday gives up 1.2 ± 0.1 more per 100 to one that didn't. Jeremias Engelmann showed the first one, according to [the page on BPM 2.0](https://www.basketball-reference.com/about/bpm2.html), which corrects teams for it by 0.35. Ours is measured by season, next to everyone's ratings, the way the home edge is.

The rule, written before either was run. Both are taken out the way the home edge is: as a number of their own, fitted each season next to everyone's ratings. The lead counts up to 30 points either way. Rest is 1 if only the defense played yesterday and -1 if only the offense did, and since it is known before a game, the forecast also gets it. Each is tried alone, then both together, against the model without either.

- **Lead** is judged on close-score possessions of the next season, at most 5 points either way, just under half of all. There nobody eases off, so neither version is favored. On all possessions the old ratings are: a good team's players look a little worse in them for easing off, and next season they ease off again. How much of a rating carries over is learned on close possessions too, in both versions. It stays if regulars gain more than two margins of error over 2015-16 to 2022-23, and on all possessions neither games nor regulars get worse by more than two.
- **Rest** is judged on all possessions. It stays if game margins gain more than two margins of error over 2015-16 to 2022-23.
- **For both:** none of game margins, regulars and outliers may be worse by more than one margin of error, over either span, by the step's own judge. If both stay, they are used together only if the pair isn't worse than either alone.
- **Known beforehand,** so not a fresh test: an audit had tried the lead with one fixed size for all seasons, on all possessions only (games -0.014 ± 0.010, regulars -0.023 ± 0.019), and rest was seen to be worth a little after the odds were in (stage 11). Nobody had looked at close possessions. On made-up seasons without a lead effect, this way of measuring finds about 0.01.

**Neither stays.** Gains are over the model without them, with one margin of error.

| | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| **Leads**, regulars, close-score possessions | 0.026 ± 0.021 | 0.058 ± 0.029 |
| Leads, game margins, close-score possessions | -0.019 ± 0.006 | -0.009 ± 0.008 |
| Leads, game margins, all possessions | -0.009 ± 0.010 | 0.018 ± 0.014 |
| Leads, regulars, all possessions | -0.014 ± 0.020 | |
| **Rest**, game margins, all possessions | 0.018 ± 0.011 | 0.027 ± 0.022 |
| Rest, regulars, all possessions | -0.002 ± 0.003 | -0.014 ± 0.005 |

- **Leads** were judged on possessions with the score within 5, where nobody eases off. Regulars came out slightly better there and game margins slightly worse. A regular's rating moves by 0.16 on average and 0.83 at most.
- **Rest** helps a little when guessing a game, because the forecast knows who is tired. It does nothing for the ratings: the schedule evens out, and they move by 0.02.
- **Together** their effects simply add up: game margins gain 0.009 ± 0.015, then 0.045 ± 0.026 in the later seasons. They fail as a pair because leads fail.
- **One lead to follow:** with big leads taken out, players who beat their box score were forecast better by both judges, by 0.089 ± 0.032 on close possessions and 0.057 ± 0.027 on all, and by 0.103 ± 0.046 and 0.049 ± 0.042 in the later seasons. That is one group of seven, noticed afterwards, so it isn't proof. It is followed as a lever through the rest of 2026-27, below.

## Stage 14: ideas from three other pieces

The script was `src/lessons.py` (commit `def6f00`).

The ideas come from [COOPER](https://www.natesilver.net/p/a-guide-to-cooper-and-sbpm), Nate Silver and Joseph George's college ratings, [George Berry on a WNBA model](https://georgeberry.substack.com/p/lessons-from-building-a-good-wnba), and [Data Dunk](https://datadunknba.substack.com/i/202201103/gap-1-they-treat-every-defender-as-the-same-person) on shot models that don't ask who the defender was. None of them gives formulas, so how each idea is built here is ours. **None of them passed, so the model is as it was.** Each round's rule was committed before it was run.

The rule. Each idea is tested on its own against the model with the settings of 2023-24 in every season:

1. Over 2015-16 to 2022-23 regulars gain more than two margins of error, and neither outliers nor game margins get worse by more than one.
2. On the exam seasons none of the three gets worse.
3. With this many tries one or two in a hundred would pass by luck each time, so a pass also has to do no worse than now next to the closing odds, and
4. beat its own fake: the same idea with the players shuffled.

`unsure` (moving faster on players we know less) is judged the way stage 10 was. If several pass, they are tested together. As a check on the rule itself, 40 made-up facts about players, pure noise that stays with a player, go through 1 and 2.

**Round two,** written after round one, in which nothing had passed. `pairs` (scorers and defenders rated against each other) had come closest: regulars 0.007 ± 0.016, then 0.049 ± 0.019. It is three facts at once, and who guarded whom is only known from 2017-18 on, so half of the first span can't show what it is worth. Round two takes it apart: `faced` is the two matchup facts of today plus how good the defenders were who guarded him, `better` is the men he guards and the points he saves rated together without that, and `years` is all three, rated from this season and the ones before, each counting half as much as the next. The exam seasons had been seen for this idea, so nothing could go into the model on past seasons alone. The best of the four by regulars since 2018-19 would have been followed as a lever, on games from December 23 on, if it gained more than two margins of error there, beat its fakes and was no worse next to the odds.

**Round three,** the last: is playing time worth a fact? COOPER leans on minutes where it has little else. `trusted` is possessions per game he played in, `played` possessions over the whole season, so missing games counts against him, both against the league's average. Same rule, and for the fakes the numbers go to the wrong players. The idea came from an accident on the exam seasons, so they are no clean test of it, and a pass would have made it a lever and not a part of the model.

First, what our forecast still gets wrong was searched for room to gain, over 2014-15 to 2022-23. There was none in a home edge for each team or for recent seasons, pace, a width of its own for each game, faster growth for tall or busy young players, or a team's leftover carrying over (0.09 ± 0.06). Berry's check on spread came out right: real margins move 1.01 for each point we forecast (± 0.02 if games were independent, so really a bit more).

Gains for regulars, over the model without the idea, with one margin of error. The rule asked for two on the first span and no loss on the second.

| Idea | From | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|---|
| Fit box-score weights and what they miss together | Berry | 0.005 ± 0.006 | -0.003 ± 0.006 |
| Fewer facts: no on-court defense | Berry | -0.044 ± 0.017 | -0.017 ± 0.021 |
| Fewer facts: only those that helped before | Berry | -0.034 ± 0.025 | 0.015 ± 0.015 |
| Rate scorers and defenders against each other | Data Dunk | -0.000 ± 0.009 | 0.014 ± 0.011 |
| Points saved, with threes at the shooter's usual rate | Data Dunk, COOPER | -0.001 ± 0.001 | -0.004 ± 0.001 |
| Points saved, split by kind of shot | Data Dunk | -0.004 ± 0.006 | -0.005 ± 0.016 |
| More credit for guarding the busiest scorer | Data Dunk | -0.003 ± 0.010 | -0.029 ± 0.027 |
| The same, half as strong | Data Dunk | -0.005 ± 0.005 | -0.009 ± 0.015 |
| Set a team's common share apart first | COOPER | 0.008 ± 0.005 | 0.011 ± 0.012 |
| The same, less held back | COOPER | 0.011 ± 0.018 | 0.015 ± 0.041 |
| Leave out possessions once a game is 99% decided | COOPER | -0.027 ± 0.027 | -0.007 ± 0.033 |
| Count possessions less as a game gets decided | COOPER | -0.040 ± 0.034 | -0.067 ± 0.048 |
| During the season, move faster on players we know less | COOPER | 0.006 ± 0.007 | 0.022 ± 0.010 |
| Playing time per game as a fact | ours | 0.033 ± 0.019 | -0.019 ± 0.026 |
| Playing time over the season as a fact | ours | 0.034 ± 0.015 | -0.019 ± 0.026 |

- **In the code** the rows are called `joint`, `fewer` (two), `pairs`, `calm`, `kinds`, `credit` (two), `team` (two), `lopsided` (two), `unsure`, `trusted` and `played`.
- **A gain that wasn't.** Rating scorers and defenders against each other first looked like the best idea here: 0.049 ± 0.019 on the later seasons, better than all 20 versions with players shuffled, and slightly better next to the closing odds. The code review then found that its numbers weren't set against the league's average, so they grew with playing time. All four versions were run again with that fixed, only the second run counts, and the gain was gone. What had looked like better defense numbers was mostly playing time. Rating them on several seasons at once, or using only part of it, didn't bring it back (0.000 to 0.006 since 2018-19, with 0.005 ± 0.009 for `pairs`).
- **So playing time got its own test, and failed it.** It clears the bar on the first span and loses on the second.
- **We already ask who the defender was**, since stage 3. The simple way, crediting a defender against what his men usually score, correlates 0.99 with rating everyone at once, among regular defenders.
- **The on-court defense numbers earn their place.** After the exam we said they could be dropped. Over 2015-16 to 2022-23, leaving them out makes regulars' miss 0.044 ± 0.017 larger.
- **The rule isn't easy to fool.** Of 40 made-up facts, pure noise that stays with a player, none passed. Their best gain was 0.005.
- **The closest to worth another look** is the one for updating during the season. It helps a little on both spans and makes no group worse. It misses the bar, so it is off.

## Stage 15: how DARKO forgets

The script was `src/gradients.py` (commit `def6f00`).

Ideas from [How DARKO forgets](https://www.darko.app/research/how-darko-forgets) by Kostya Medvedovsky, tried on our model. **None is adopted.** The page names the ideas but gives few numbers, so how each is built here is ours. The boosted trees are LightGBM's in DARKO; ours are a small learner of the same kind.

The rule, written beforehand, is stage 14's, parts 1 to 4. The exam seasons had judged many ideas by then, so a pass would have been looked at by hand and not switched on by itself. Nothing passed part 1, so parts 3 and 4 weren't needed. How each is built:

- **Speed and acceleration** get one worth each for all 13 stats. By season, speed is how much a stat changed from the season before last to the last one, and acceleration how much that change changed. By month, speed is his level with a half-life of 120 days minus his level with 480, and acceleration is (30 minus 120) minus (120 minus 480). Gaps without games count as at most 30 days on that clock.
- **Trees** learn from what our forecast missed in earlier seasons, 3 questions deep: our rating, age, height, draft slot, experience, new team, and each stat's level, speeds and accelerations. Keeping only facts that beat shuffled copies is the idea of Boruta, which DARKO uses. The trees in place of our rating are a comparison, not a candidate.
- **By the day,** box scores fade at the rate we use now, 0.2 a year, so spring counts more than fall. With two rates, shots, free throws and assists have a half-life of 120 days and the rest 240.
- **Under 22** a year has a worth of its own, beside the one for years under 27.
- **Best, second and worst** player on the floor have a worth of their own on each end.

The pull on speeds and the number of trees are chosen for each season from the seasons before it. Gains in the misses on regulars, where above 0 is better:

| Idea | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| Speed of all 13 stats, season to season | -0.076 ± 0.037 | -0.032 ± 0.023 |
| Speed and acceleration, season to season | -0.065 ± 0.040 | -0.062 ± 0.035 |
| Speed, recent months against long memory | -0.016 ± 0.021 | -0.048 ± 0.025 |
| Speed and acceleration, recent months | -0.026 ± 0.034 | -0.083 ± 0.040 |
| Boosted trees on 73 facts | -0.034 ± 0.036 | 0.008 ± 0.029 |
| Boosted trees without speed and acceleration | -0.051 ± 0.035 | 0.019 ± 0.041 |
| Boosted trees on the facts that beat shuffled copies | -0.005 ± 0.032 | -0.051 ± 0.035 |
| Boosted trees in place of our rating | -0.572 ± 0.120 | -0.709 ± 0.175 |
| Box scores fade by the day | -0.001 ± 0.010 | 0.018 ± 0.013 |
| Same, shots and assists faster than the rest | -0.009 ± 0.011 | 0.009 ± 0.014 |
| Players under 22 improve at their own rate | -0.002 ± 0.004 | -0.000 ± 0.001 |
| Best, second and worst player on the floor count differently | -0.044 ± 0.032 | 0.012 ± 0.026 |

- **Speed fits DARKO's job better than ours.** DARKO forecasts the next game. `stats` tries both: for the next week, a rising stat tends to keep rising (11 of 13 stats), and speed and acceleration lift what we can explain from 48.9% to 49.4%. By the next season, 10 of 13 partly fall back, and acceleration adds nothing. This look came after the results and decided nothing.
- **The test can see speed when it's there.** With a made-up effect of half a point per 100 planted in the scoring, speed gained 0.35 ± 0.08 (seasons) and 0.29 ± 0.05 (months).
- **It's weaker for trees.** They missed a planted rule worth 1.5 points for players under 25 whose assists rose, and found it at 3. We have about 500 players a season to learn from, so a small real pattern could still be hidden.
- **Our range of settings isn't to blame.** The strongest pull on speed and the fewest trees were often chosen. Going further, after the fact, only moved the results toward zero (between -0.050 and 0.013).
- **Dropped before testing:** time off, since players back after a season or more away miss by -0.20 ± 0.28, so we don't sell them short as DARKO once did with Kevin Durant; and one overall trend per player, which could take 0.001 off a miss of 3.45 at most.
- **Seen before testing,** so the first span is no clean test of the last two rows: players of 21 and under beat their forecast by 2.0 ± 0.6 (28 player-seasons), and the second best scorer on the floor adds less than his rating.
- **Already here:** pulling small samples to the average, box scores first and on-court results later, starting points from draft slot, age and height. **Tried before:** a memory for each stat (stage 6), movers (4), lopsided games (14), recent weeks (10), moving faster on players we know less (14).
- The planted effects and the wider settings were one-off checks, and their scripts aren't kept.

## Stage 16: who plays, and how much

```bash
.venv/bin/python src/playing.py            # test it on past seasons (about 2 minutes, after src/newcomers.py)
```

For every game, each player's chance to play and his minutes if he does. It uses his recent minutes, whether he has been playing, how many games in a row he has missed and why, back-to-backs and how far along the season is. Before this, a forecast made before the game expected the players of the last one again. **It passes the rule written beforehand, and it's in.** It doesn't touch the ratings. The design is our own.

It knows everyone a team has had in a box score and who hasn't turned up elsewhere since. His minutes are his average when he plays, with recent games counting more (the half-life is learned) and last season's counted as 5 games. The chance is worked out for 1 to 64 team games ahead, through a bell curve. Everything for a season is learned from the seasons before it.

The rule. It replaces the old forecast if

1. over 2015-16 to 2022-23 the typical miss on players' minutes and on game margins both fall by more than two margins of error,
2. neither gets worse on the exam seasons, and
3. its Brier score over 2021-22 to 2025-26 is no worse.

| Typical miss | Before | Now | Gain |
|---|---|---|---|
| Minutes per player, 2015-16 to 2022-23 | 8.91 | 8.20 | 0.714 ± 0.019 |
| Minutes per player, 2023-24 to 2025-26 | 9.39 | 8.48 | 0.909 ± 0.030 |
| Game margin, 2015-16 to 2022-23 | 13.00 | 12.92 | 0.079 ± 0.024 |
| Game margin, 2023-24 to 2025-26 | 14.13 | 14.05 | 0.084 ± 0.044 |

- **Win chances** get a little better too: a Brier score of 0.2105 against 0.2121 over 2021-22 to 2025-26, a gain of 0.0016 ± 0.0008. Knowing exactly who played was worth 0.0048 there, which was known beforehand, so this finds about a third of what there is to find.
- **It can't see** a trade, a signing, or the return of someone who hasn't been listed with his team yet this season.

## Stage 17: playing out the season

```bash
.venv/bin/python src/simulate.py           # the season being played (about 10 seconds)
.venv/bin/python src/season_check.py       # test it on past seasons (about 90 seconds, after src/playing.py)
```

The rest of the season is played many times with today's ratings and the playing times of stage 16. Absences last, each team can be better or worse than we think all season, and every game has luck of its own. The recipe is at the end of `reference/spec.md`. **The win totals pass the rule. The 80% ranges fail it: on the exam seasons they are too narrow.** By the rule we use the simulations and say so next to the ranges.

The design is our own. Each man plays or not by his chance for that game, and his luck in one game carries over to the next (`LASTING`). Each team is off by a fixed amount for the rest of the season (`OFF_BY`), and every game has luck of its own. Both settings are chosen for each season from the seasons before it. The rule, over all four starting weeks together:

1. Over 2015-16 to 2022-23 the typical miss on wins is more than two margins of error smaller than from each team's average margin so far (pulled toward zero by an amount learned earlier, with the same home edge and schedule), and it is no worse on the exam seasons.
2. The 80% ranges hold between 75% and 85% of the time in both spans. A result on the edge of a range counts for the part of it inside.

If 1 fails, the simulations aren't used. If only 2 fails, they are, and it is said wherever a range is shown. The row with last game's players is shown without a rule, to see what stage 16 is worth here.

Typical miss on each team's wins in the rest of the season, forecast 2, 6, 10 and 15 weeks in:

| | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| Simulated | 5.37 | 6.43 |
| From each team's average margin so far | 6.37 | 6.76 |
| Last game's players all season | 5.86 | 6.88 |
| Gain on the margin so far | 0.994 ± 0.175 | 0.336 ± 0.299 |
| 80% ranges held | 79.6% | 70.0% |

- **Most of the gain comes early.** Two weeks in, the miss is 7.5 wins against 9.3. After 15 weeks it's 3.4 against 3.5.
- **The first run didn't count.** It chose two settings from seasons matched with the wrong ratings, and its ranges held 86.1% and 81.9%. The bug was fixed and the test run again, with nothing else changed. The second run is the one above.
- 2019-20 is played on the games that did take place. Trades, signings and returns of players who haven't played for a team yet this season aren't foreseen.

## Stage 18: checking the simulations

Eight checks, written down before they were run, though after stage 17's results were known. The ratings don't change, whatever comes out. **Seven hold. One failed and is fixed.**

What each had to show. The first four ask whether it is built right, the others whether it is right about basketball, over 2015-16 to 2025-26 together, because playoff places are few. Margins of error there come from redrawing whole seasons.

1. In every run the wins add up to the games played, and a second version, written apart from the first, gives the same average wins (within 0.3) and spread (within 5%).
2. Changing every result and box score after the starting day changes nothing.
3. The season being played goes through the same code as past seasons, and gives the same answer from the same files.
4. Another set of 2,000 runs moves no team by more than 0.5 wins or 4 points of playoff chance.
5. Win chances have a better Brier score than with each team's margin so far in place of our strengths, and the slope of what happened on what we said is within two margins of error of 1.
6. Playoff chances, the same two questions. Until 2019-20 the first eight of each conference went, since then the first six and two from the play-in games.
7. The typical miss on a player's minutes in the rest of the season is smaller than from his minutes per team game so far.
8. The 80% ranges hold 80% of the time within two margins of error. The 50% and 90% ranges are shown too.

Whatever fails is said where it's shown, or fixed if it's a bug. One fix for the ranges is tried either way: choose how far off a team can be, in finer steps, so that the ranges of the seasons before held closest to 80%, in place of the best score. It is used if the ranges then hold between 75% and 85%, closer to 80% than now, and the score is no worse by more than its margin of error. The exam seasons had been seen, so only 2026-27 can be a clean pass.

| Is it built right? | |
|---|---|
| Wins add up in every run, and a version written by another agent from the spec alone agrees | Average wins within 0.06 a team, spread within 2.1% |
| Scrambling every later result and box score changes nothing | Exactly the same, 3 seasons |
| The season being played and past seasons go the same way | Exactly the same, 3 seasons |
| Another set of runs gives the same answer | **Failed:** twenty sets of 2,000 runs were up to 0.85 wins and 6 points of playoff chance apart. It's 10,000 now |

| Is it right about basketball? 2015-16 to 2025-26 | Ours | From margins so far | Gain | Slope |
|---|---|---|---|---|
| Win chances, Brier score | 0.2193 | 0.2245 | 0.0052 ± 0.0010 | 0.93 ± 0.04 |
| Playoff chances, Brier score | 0.1157 | 0.1390 | 0.0233 ± 0.0048 | 0.94 ± 0.06 |
| Minutes per player left, typical miss | 353 | 406 | 53 ± 4 | |

A slope of 1 means chances are as bold as they should be. Below 1 they are a little too bold.

- **Ranges, all eleven seasons:** 50% ranges held 46%, 80% held 77.0% ± 2.5% and 90% held 87.5%. That is within the margin of error, but the last three seasons are all below 80%: 77%, 64% and 69%.
- **A fix passed its rule and isn't used,** which goes against the rule as written. It sets how far off a team can be by what earlier ranges held. The ranges then held 77.6% instead of 77.0%, and it sets 2.5 points a game this season where the best score sets 3, so the ranges would get narrower, when the worry is that they're too narrow. With 3 in every season they'd have held 82.7%, and 76.7% on the exam seasons, but that is looking back. 2026-27 is the next clean test.
- **Replayed this season** from October 27, November 9, November 23 and December 7. Each time win chances and win totals beat margins so far, by almost nothing on November 23. That's one season so far, so it's a check that the live code works, not proof.
- **Opening week:** it now stops with a message until every team has a box score. On the second day of this season it was worse than a coin flip, because it knew nobody on most teams.
- **Known limits.** Nobody leaves a team until another one lists him, so players who were waived or are out for the year keep a small chance to play. About 1 in 110 player-games gets more than 48 minutes, when few are available. Ties are settled by lot. Neutral games get a home edge. Players are expected in about 2 more of the 50 games left than they play, two weeks in.

## Stage 19: grading the live model

```bash
.venv/bin/python src/alarms.py             # set the alarms on past seasons and test them (20 seconds, after src/playing.py)
.venv/bin/python src/grade.py results --keep   # save today's forecasts (the daily job does this, and the next)
.venv/bin/python src/grade.py results      # grade the earlier ones
```

The rules were committed before any alarm was computed and before this season was scored. No rating changes. What was known by then: past seasons' average miss at home and its size by season, where 2020-21, played mostly without fans, stood out at 1.8 points.

**Two records, kept apart.** Saved forecasts were written to the `results` branch before the game, and only the last one made before noon in New York counts. Replayed ones are made again from the ratings at the start of each week, as past seasons were tested. Only the saved ones are proof, and they start on December 24, 2026. If every morning run starts after noon, the forecast from the day before is the one that counts.

**This season so far, replayed: 436 games.** The settings were learned from earlier seasons, but the code was written in December, so this is a check and not proof.

| | Ours | Each team's margin so far | Only who is at home |
|---|---|---|---|
| Brier score | 0.2137 | 0.2326 | 0.2536 |
| Our gain | | 0.019 ± 0.007 | 0.040 ± 0.015 |

- The typical miss on a margin is 14.0 points, and the slope of our chances is 1.01, where 1 is perfect. Forecasts lean 0.9 points toward the home team, which is within luck.
- Of the Brier score, 0.012 is lost because chances are the wrong size. That part is never below 0 and shrinks with more games, so it says little yet. The split is [George Berry's](https://georgeberry.substack.com/p/lessons-from-building-a-good-wnba).

**Alarms.** Each adds up misses that lean one way and rings past a limit ([CUSUM](https://en.wikipedia.org/wiki/CUSUM)). An alarm means look at the data, then at the league. It never changes the model, and neither does a season of silence. They watch the replayed forecasts, because their limits come from past seasons forecast the same way.

The rule. With r = (real margin - forecast) / the usual miss, the four sums add up, game by game:

- `misses`: r squared, less 1. Upward only.
- `home`: r.
- `bold`: r times the forecast without its home edge, over that forecast's usual size.
- `scoring`: points per 100 possessions in a game, against the season's first 28 days and the usual climb since.

Each sum forgives a little per game (`SLACK`), half of the change it should find: misses 12% bigger, a home edge 2 points off, forecasts a quarter too bold, scoring 2 points off. The limits come from 2015-16 to 2022-23 with each season's own drift taken out, whole weeks drawn again into 4,000 made-up seasons. Each is passed in 1 season in 40, so all four together would ring for nothing in about 1 season in 10. `home` leaves out the games without fans: 2020-21, and 2019-20 after March. Two tests:

1. Faults planted a quarter into made-up seasons have to be found before the end in at least 80% of them: those in the table, and forecasts handed to the wrong games (any alarm). An alarm that fails for its own fault isn't used.
2. The alarms may ring in at most 2 of the 11 real seasons, not counting two known changes that should ring: the home edge in 2020-21 and scoring in 2023-24. If this fails, the alarms are shown with how often they rang.

| Alarm | Planted fault | Found in | Real seasons it rang in, of 11 | Used |
|---|---|---|---|---|
| Home edge | 3 points off | 99.8%, after about 270 games | 2020-21 (few fans) | Yes |
| Scoring | 3 points per 100 lower | 84%, after about 470 games | 2021-22, 2023-24 (fouls called less from February), 2024-25, 2025-26 | Yes |
| Size of misses | 15% bigger | 59% | None | No |
| Too bold or too timid | Slope of 0.7 | 50% | 2017-18 | No |

- **The first version was useless.** It found every planted fault in 96% to 100% of made-up seasons, and 11% of quiet ones rang, but so did 8 of 11 real seasons without a known reason, misses in 6 and scoring in 3 of them. It treated ordinary differences between seasons as faults: misses have been bigger since 2020-21, and scoring climbs 1 point in some seasons and 5 in others. One correction was written down, committed and run, with the same tests, faults, slack and seasons. The usual miss comes from the last 3 seasons (`YARDSTICK`), and every made-up season gets an ordinary difference of its own in all four, as large as those seen from 2015-16 to 2022-23 once luck is taken out. There is no third version.
- **Scoring still rings too often.** Three seasons rang without a known reason, and the rule allowed two. So an alarm there is a reason to look, and no more. In quiet made-up seasons the two that are left ring for nothing 4% of the time.
- **A bug was fixed between two runs of the second version:** 2020-21 had no games with fans to measure, which set the ordinary difference in the home edge to 0. Its limit went from 41.6 to 53.5, and 2025-26 stopped ringing for it.
- **What they can't see.** The two that failed are shown without ringing. Forecasts matched with the wrong games would go unnoticed by the two that are left, in 96% of made-up seasons. The gain over the plain forecasts would show it.
- **Both take a while:** a month and a half to two and a half months of games for changes this big. The real seasons were seen before the correction, so 2026-27 is the first clean test.

**What the daily job now keeps:** `forecasts.csv` (games of the next two days), `wins.csv` (each team's range, once a week, graded in April), `grades.json`, and a copy of the downloaded inputs under Releases, about 2 MB now and more as the season goes on. Each copy holds the whole season so far, so old ones are cleared: all copies stay for two weeks, then only the first of each month and the newest. The run shows as failed the first day an alarm rings, so GitHub sends an email.

- **Replaying doesn't peek:** scrambling every result and box score from December 7 on changed no earlier forecast. The first try did change some, by up to 0.2 points: someone who hadn't played yet was rated as a newcomer. That's fixed. `odds.Weekly` treats past seasons that way still.
- **Found on the way:** a postponed game without a new date was published as one of the next games. Fixed.
- **Missing: closing odds and DARKO.** Our odds file ends in March 2026 and nothing free and automatic has been connected yet. Kalshi's prices can be fetched afterwards (stage 23). DARKO's files are saved by hand, so that comparison stays a yearly one.

## Stage 20: injury reports

```bash
.venv/bin/python src/injuries.py --fetch   # the reports, 1.4 MB in all (about 3 minutes, needs pdftotext from poppler)
.venv/bin/python src/injuries.py --look    # how well they were read, without any forecast
.venv/bin/python src/injuries.py           # the test (about 3 minutes, after src/playing.py)
```

Does the league's injury report improve stage 16's forecast of who plays and how much? Playing time only. **The main step fails the rule written beforehand, so nothing changes.** It gets players' minutes much closer, but game margins gain 1.6 margins of error and the rule asks for two.

The rule and the design, written before any forecast was made with a report. The design is our own, there is nothing to tune, and nothing is switched on this season whatever comes out. A pass means: ready for a later season, if Jeff wants it.

- **The report that counts** is the last one stamped 11:00 or earlier in New York on game day, back to 5 pm the day before. The file's own date on the league's server has to be before noon too, or it isn't used. If a team hasn't submitted, or its game isn't on the report, stage 16's forecast stays.
- **Step 1, `listed`:** the chance to play. Every player of a team that has submitted is in one of seven groups: out, out with the G League, doubtful, questionable, probable, available, or not listed. For those not listed, stage 16's facts are weighed again on such players alone. The others get a number for the group, and how much stage 16's chance still counts there. A group seen fewer than 50 times keeps stage 16's.
- **Step 2, `limits`:** his minutes if he plays, times a number for his group: minutes played over usual minutes.
- **Learning:** from the seasons before that have reports, so the first one forecast is 2019-20, from half of 2018-19.
- **`listed` passes if** over 2019-20 to 2022-23 players' minutes and game margins both gain more than two margins of error against stage 16, neither gets worse on the exam seasons, and the Brier score over 2021-22 to 2025-26 is no worse. All games of a season count, with or without a report.
- **`limits` passes if,** against `listed` (or stage 16 if that failed), minutes gain more than two margins of error, game margins get no worse by more than one, and neither gets worse on the exam seasons.
- **Known beforehand:** stage 16's results, and about 20 reports. Until 2020-21 most reports are from the night before, so what is learned for 2021-22 comes from older news than it is used on. The exam seasons had been seen by stage 16, but not with reports.

| Gain on stage 16 | 2019-20 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| **Chance to play**, minutes per player | 0.744 ± 0.025 (8.46 to 7.72) | 0.865 ± 0.033 (8.48 to 7.61) |
| Chance to play, game margin | 0.053 ± 0.034 | 0.070 ± 0.044 |
| **Minutes if he plays**, minutes per player | 0.064 ± 0.003 | 0.105 ± 0.004 |
| Minutes if he plays, game margin | 0.004 ± 0.004 | 0.008 ± 0.004 |

- **Which reports.** The last one stamped 11:00 or earlier in New York on game day. The league's server dates every file, and all of them were out in time. The first is from December 17, 2018. Until 2020-21 most are from the night before, and since 2021-22 all are from the morning. The day's last one comes out at 8:30 pm. About one team in six hasn't submitted by 11:00, mostly on the second night of a back-to-back, and keeps stage 16's forecast.
- **What the words mean by that hour**, 2023-24 to 2025-26: out played 0.1% of the time, doubtful 4%, questionable 50%, probable 88%, available 81%, and players not listed 75%. Stage 16 alone had given the ones who were out a 20% chance.
- **Win chances** get better by 0.0015 ± 0.0008, to a Brier score of 0.2090. Stage 11's version that was told who played got 0.2093, with a simpler guess of minutes. So there may be little left to find here, and that is why margins gain so little.
- **The second step passes but isn't worth using.** It changes a player's minutes by his group, mostly 25% less for players out with the G League who play after all. On its own it does a little of the first step's work. On top of the first step it gains nothing: -0.002 ± 0.002.
- **This season so far**, 436 games replayed: minutes gain 0.687 ± 0.054, game margins -0.011 ± 0.086 and the Brier score -0.0004 ± 0.0020. That is too few games to say anything about margins.
- **All seven seasons together** margins gain 0.061 ± 0.028, a little over two margins of error. That wasn't the rule, so it's only a lead.
- **Two corrections after a first look at the scores.** The second step had been tried on top of the failed first one, not on stage 16 as the rule says. And the review found five mistakes in reading the reports, about 240 team games, mainly teams with nobody hurt taken for teams without a report. No verdict changed. The first step had gained 0.741 ± 0.025 and 0.053 ± 0.035 before.
- **Not seen:** a player traded away stays with his old team until he turns up elsewhere, as in stage 16. When the first reports were learned from, there was only half a season of them.
- **One retest, after the regular season of 2026-27.** The rule was written on December 24, 2026, after Jeff chose to test once more. It runs once.
  - Only `listed`, against stage 16, with the same code, groups, cutoff and judge. What it learns for 2026-27 comes from the seasons before. `limits` is dropped: it adds nothing on top.
  - Clean games are those from December 24, 2026 on (`RETEST_FROM`). The 436 before were scored that day, so they are shown but have no say in part 1.
  - It passes if 1. over the clean games minutes gain more than two margins of error, and neither game margins nor the Brier score get worse, and 2. over 2019-20 to 2026-27 together, clean games only for the last, game margins gain more than two margins of error.
  - Known beforehand: part 2 stands at 0.061 ± 0.028 without the new games, so it would pass today, and part 1 is the real test. One season moves margins by about 0.08 either way from luck alone. An idea worth nothing would still pass part 1's margins about half the time, and one worth 0.06 would fail them about one time in four. So a pass is modest evidence.
  - A pass means it can be switched on for 2027-28, if Jeff says so then. A fail means it is dropped. There is no third test.
  - The code was written on December 25, before any of those games was played, and doesn't score them until the season is over. After the last game on April 11, 2027, and before `TRACKED` moves, run `src/levers.py` for the last games, then `src/injuries.py --fetch`, then `src/injuries.py`. The verdict is at the end.
- **If it is ever used:** the daily job has a run at 11:17 in winter (its second) and 11:37 on summer time (its first), both after the 11:00 report and before noon if GitHub starts them on time. It would have to install poppler.

## Stage 21: are the season odds any good next to other people's?

Playoff chances and win totals set against outside forecasts made on the same days. **A look, not a test: no rule was written first, and nothing in the model changes.** Four starts a season, as in stage 18, so the same team counts up to four times.

**What the numbers mean.** Projected wins is the average over 10,000 runs of the rest of the season, plus the wins so far. The 80% range is the 10th to 90th percentile of those runs. Playoff chance is the share of runs in which a team ends up among the eight in its conference's bracket, through the play-in or not. Top six is the share without needing the play-in.

| Playoff chances, Brier score (lower is better) | Ours | Theirs | Gain |
|---|---|---|---|
| [FiveThirtyEight](https://github.com/fivethirtyeight/checking-our-work-data), 2015-16 to 2021-22, 840 forecasts | 0.1112 | 0.1067 | -0.0046 ± 0.0058 |
| [Kalshi](https://kalshi.com) prices, 2025-26, 120 forecasts | 0.1198 | 0.1113 | -0.0085 ± 0.0117 |

- **Both are ahead of us, by less than the margin of error.** Margins so far alone get 0.1385 against FiveThirtyEight's seasons. Theirs is the forecast dated the Monday we start from. The day before gives them 0.1090 and the day after 0.1068. Kalshi is the middle of bid and ask at midnight in New York as that Monday began, with a margin of error from redrawing teams, because it's one season.
- **The highest chances have held.** Of 181 forecasts at 99% or more, from 79 different team seasons, none missed. Of 267 at 95% or more, 98.9% made it and we had said 99.0%. All three misses came two weeks into 2017-18. With 79 out of 79, the true rate could still be as low as 96%, so 99% can't be told from 97%.
- **The middle is a little too bold:** 75% to 90% came true 76% of the time where we said 83%, and 90% to 95% came true 88% of the time.
- **This season's setting is more careful than the one those seasons used.** A team can now be off by 3 points a game all season. With 3 in 2016-17 to 2025-26, the slope is 1.05 ± 0.06 instead of 0.91 ± 0.06, the 80% ranges hold 82% instead of 75%, and 77% instead of 70% in the last three seasons. The 3 was learned from these same seasons, so this is looking back.
- **December 24, 2026, next to three others.** Average distance in projected wins: 1.5 from [TeamRankings](https://www.teamrankings.com/nba/projections/standings/), 1.7 from [Crafted NBA](https://craftednba.com/season-projections), 1.5 from Kalshi's win totals. They are 1.1 to 1.6 from each other. The spread Kalshi's prices imply is about a tenth wider than ours. The biggest gaps in playoff chances: Indiana (ours 28%, TeamRankings 62%, Kalshi 40%), Orlando (86%, 63%, 67%) and Golden State (28%, 17%, 50%).
- **Return dates would matter for few teams.** Putting in [ESPN's estimated return dates](https://www.espn.com/nba/injuries) for 33 players out into January or later, with a flat 80% chance to play after that, moves a team by about a quarter of a win on average. The exception is a regular lost for the season: Goga Bitadze is, we still give him 35 games, and Orlando falls from 87% to 79% (games through December 22). They don't explain Indiana or Golden State.

## Stage 22: players who are out for the season

The script was `src/ruled_out.py` (commit `def6f00`).

Do the simulations get better if someone who is out for the season gets no more minutes? Stage 21 showed Orlando losing 8 points of playoff chance that way. **It fails its rule and is dropped.** Jeff asked for it. The design is our own, nothing is learned or tuned, no rating changes, and it is kept apart from stage 20's retest.

The rule, committed before any score. Someone is out for the season from the day a report that counts (stage 20's, before noon) lists him as out with a hurt ACL, whatever the words, unless it is only a sprain, sore or being managed, or with an Achilles tendon that is torn, ruptured, repaired or operated on. He has to have played this season before that day: whoever hasn't may be coming back from last year's injury. If he plays again, it is off. Until then he gets no minutes and his team's others share them. It is judged from the four starting weeks of stage 17, 2018-19 to 2025-26, exam seasons included because nothing is chosen, with the same random numbers with and without. It passes if

1. at most 1 in 20 of them play again in that regular season,
2. the typical miss on wins in the rest of the season, over the teams that have such a man, falls by more than two margins of error, and
3. the Brier score of playoff chances, over all teams, is no worse.

If only 2 had failed, with a gain between one and two margins of error, it would have been watched for another year. What was known by then: stage 21, and a count of what the reports say about knees and Achilles tendons, without looking at who came back. Few men qualify, so 2 can fail for lack of cases. To tell that apart from an idea worth nothing, a ceiling is shown, with no say.

| Gain, 2018-19 to 2025-26 | Teams touched | Wins, typical miss | Playoff chances, Brier score |
|---|---|---|---|
| Ruled out by the league's reports | 42 | -0.002 ± 0.110 (4.901 to 4.903) | 0.00014 ± 0.00021 |
| ... only teams losing a man of 20 minutes or more | 22 | 0.044 ± 0.250 | |
| The ceiling: everyone who never came back | 435 | 0.052 ± 0.068 (5.226 to 5.174) | 0.00106 ± 0.00063 |
| ... only teams losing a man of 20 minutes or more | 150 | 0.108 ± 0.201 | |

- **Who counts as out.** The reports never say it, so the diagnosis does. That finds 32 men in eight seasons, and none of them played again.
- **Why it does so little.** Stage 16 already expects little of them, 15 more games on average, and half of them are below average players. Their teams' simulated wins move by 0.2, next to a typical miss of 4.9.
- **The ceiling** takes everyone who missed the latest game and never played again, which nobody could know in advance. Even that gains about 0.1 wins for teams that lose a regular, but with so few of them we can't tell a small gain from none. So a better list of injuries isn't ruled out, but there is no sign that it would help much.
- **It can still matter for one team.** The largest change in a playoff chance was 9 points. Orlando this season is like that, and stays a known gap.
- **A source that couldn't be used.** Pro Sports Transactions' archive, as copied [in this repo](https://github.com/CNSchaller/nbariskinjuryclassifier), does say "out for season", but next to the day someone was first hurt. Mike Conley has it on November 15, 2017, for a sore Achilles tendon. Apart from the summer of 2020, 1 of the 205 men with more than three weeks left played again. Testing with it would have been peeking.
- **Corrected after a first look at the scores.** The ceiling had left out players who drop off the box score, so it had caught only 9 of the 38 who were ruled out and shown a gain of 0.097 ± 0.125 wins. It now takes everyone who missed the latest game, for whatever reason. And the review found that reasons wrapped over several lines were read cut off, which had missed 4 of the 32 men. Before that the gain was 0.011 ± 0.120 wins, and the verdict was the same. Stage 20 only uses the first part of a reason, so its groups are exactly as they were.
- Every season was played with this season's settings, as in stage 21's look back.

## Stage 23: is the live model doing what the tests said it would?

```bash
.venv/bin/python src/evaluate.py results   # every question below, on the season so far (a minute, after src/levers.py --freeze, src/ranges.py and src/playing.py)
```

Jeff asked on December 28, 2026 for a check of the whole model, from its priors to its largest misses on players. The rules below were committed before any of it was run. What was known by then: `grades.json` after 477 games (Brier score 0.2159, better than both plain forecasts, slope 0.98, no alarm), the levers after 434 games, and stage 21. So question 3 isn't a fresh one.

**Nothing here can change a rating.** 477 games are too few to choose anything on, and this season is the only clean test of the ideas already being followed. What it can do: find a bug, which is fixed at once, or suggest an idea, which is then tested on past seasons by the rule at the end.

Two yardsticks are used throughout. A "margin of error" comes from drawing teams again, as everywhere else. And every question that past seasons can answer is asked of 2015-16 to 2025-26 too, cut off after the same number of games, so that a reading can be told from what an ordinary season looks like by then. Something is **off** only if it is more than two margins of error from where it should be and also outside the range of those eleven seasons.

1. **Is what we publish what we tested?** Making the season's forecast again from the raw data gives the saved one. Every finished game since December 24 has a forecast saved before noon in New York. Saved and replayed margins of the same game are typically less than 1 point apart. The possessions add up to the official score in every game.
2. **Would we notice?** For each question, the smallest effect that would show 80% of the time, 2.8 margins of error. A question that can't see an effect of a useful size gets "can't tell", not "fine".
3. **Are the forecasts better than plain ones?** Replayed Brier score against home court alone and each team's margin so far, by more than two margins of error.
4. **Is each prior the right size?** The forecast is a sum: what the stats say, what results beyond the stats say, age and starting points, on each end, plus the home edge. Real points are fitted on those parts, each with a worth of its own. 1 means the part is the right size, 0 that it says nothing.
5. **What is each part worth?** Each is taken out in turn, everything is learned again without it, and both forecasts are scored on the same games: matchups, on-court defense, shooting luck, age, starting points, seasons before the last, results beyond the box score, and the weekly corrections. A part is **harmful** if leaving it out is better by more than two margins of error.
6. **Do players surprise us more than luck allows?** Each regular's miss is set against his 80% range so far. Between 75% and 85% should be inside, as in stage 5.
7. **What are the largest surprises made of?** Every regular outside his range gets the first label that fits, in this order: `data` (his box-score and possession minutes disagree by over 5%), `shooting luck` (back inside once threes and free throws, at both ends, are set to the shooters' usual rates), `teammates` (the weekly correction, which shares a miss out among the ten on the floor, gives him under a quarter of the usual share for his possessions), `playing differently` (his box-score rating this season differs from what we expected in the same direction, by more than one usual difference), `new situation` (new team, or under 4,000 possessions before), `unexplained`. The labels are counted before anything is proposed.
8. **What are the largest misses on games made of?** The same for the 40 worst: `who played` (knowing the real minutes shrinks the miss by a quarter or more), then `shooting luck` (the same for threes and free throws), then `other`. Next to them the same two shares for all games, because a cause that is as common in ordinary games explains nothing.
9. **Who plays?** How often a man we expected to play did, and how often one who played was expected, at a chance of 50%. The chances in ten bins, and minutes per player, next to the exam seasons.

What could be improved is taken from the counts in 7 and 8, at most three ideas, and none for a single player. Each gets its rule here, in a commit of its own, before it is run: over 2015-16 to 2022-23 it gains more than two margins of error on what it is meant for, with games, regulars and outliers no worse, and it doesn't get worse on the exam seasons. A change to ratings that passes waits for the fall like the levers. This season's games are never used to choose.

**The answer after 477 games: the model does what its tests said it would, and nothing in it changes.** Every question that can be answered comes out right, no prior is off by the rule, and no part is harmful. The one idea the misses led to failed its test. What this season can't show yet is said below, because most of the finer questions belong there.

**1. Is what we publish what we tested? Yes.** The forecast made again matches the saved one. All 25 games since December 24 had a forecast saved before noon. Saved and replayed margins are typically 0.95 points apart, 2.25 at most, just inside the rule: a saved forecast uses the ratings of that day, a replayed one those of Monday. No game is left out.

**2 and 3. Games.**

| 477 games, Brier score | 2026-27 | 2015-16 to 2025-26 at the same point |
|---|---|---|
| Ours | 0.2159 | 0.2005 to 0.2400 |
| Gain on home court alone | 0.0385 ± 0.0145 | 0.0102 to 0.0448 |
| Gain on each team's margin so far | 0.0182 ± 0.0062 | 0.0019 to 0.0186 |
| Slope of our chances, where 1 is perfect | 0.98 | 0.66 to 1.32 |

The typical miss on a margin, 14.3 points, is larger than in any of the eleven seasons (11.6 to 14.0). Home court alone also misses by more than in any of them (15.6, against 13.1 to 15.1), so games are harder to call this year.

**4. The priors.** Each number is how much real points move for each point that part of the forecast says. 1 is the right size.

| Part | This season | Eleven past seasons at this point | Smallest error we'd notice |
|---|---|---|---|
| All of offense | 0.84 ± 0.19 | 0.76 to 1.35 | 0.52 |
| All of defense | 1.07 ± 0.24 | 0.76 to 1.38 | 0.67 |
| Stats, offense | 0.92 ± 0.25 | 0.74 to 1.41 | 0.70 |
| Stats, defense | 1.24 ± 0.29 | 0.70 to 1.47 | 0.81 |
| Results beyond the stats, offense | 0.74 ± 0.59 | -0.35 to 1.45 | 1.66 |
| Results beyond the stats, defense | 0.48 ± 0.57 | 0.80 to 1.86 | 1.60 |
| Age and starting points, offense | 0.36 ± 0.51 | 0.62 to 1.57 | 1.44 |
| Age and starting points, defense | 1.31 ± 0.55 | -0.08 to 1.28 | 1.53 |
| Home edge | 0.61 ± 0.51 | 0.44 to 1.35 | 1.41 |
| Weekly correction | 0.77 ± 0.46 | 0.33 to 1.29 | 1.28 |

None is off. The two totals and the two stats parts say something. For the other six even a part worth nothing could go unnoticed, so the reading there is "can't tell".

**5. What each part is worth.** How much smaller the miss is with it than without it. The settings were chosen on 2015-16 to 2022-23, so the seasons since are the cleaner comparison.

| Part | Games, this season | Regulars, this season | Games, since 2023-24 | Regulars, since 2023-24 | Seasons of 11 it helped regulars |
|---|---|---|---|---|---|
| Seasons before the last | 0.159 ± 0.142 | 0.341 ± 0.160 | 0.090 | 0.152 | 9 |
| Results beyond the box score | -0.021 ± 0.122 | 0.216 ± 0.136 | 0.099 | 0.149 | 9 |
| Starting points | 0.085 ± 0.067 | 0.129 ± 0.068 | 0.051 | 0.016 | 9 |
| Age | 0.028 ± 0.054 | 0.071 ± 0.075 | 0.068 | 0.127 | 8 |
| Matchups | 0.033 ± 0.053 | 0.057 ± 0.038 | 0.027 | 0.017 | 7 |
| Shooting luck | 0.045 ± 0.060 | 0.037 ± 0.067 | -0.002 | -0.010 | 6 |
| On-court defense | 0.003 ± 0.027 | 0.012 ± 0.033 | 0.011 | 0.027 | 7 |
| Weekly corrections | -0.002 ± 0.108 | | 0.132 | | 10 (games) |

- **Seven of the eight help this season, by one judge or both, and only one clears two margins:** counting seasons before the last. That is what 477 games can do.
- **The weekly corrections have gained nothing on games yet.** They had helped by now in ten of eleven seasons, by 0.08 in the middle one, and most of their gain comes later. Worth reading again in January.
- **Shooting luck is the thinnest part of the model.** It has gained nothing since 2023-24. That is too little to drop it on, and it is a question for the summer.

**6. Ranges: 83% of 202 regulars are inside their 80% range,** where the rule asks for 75% to 85%. Past seasons stood at 78% to 87% at this point and mostly ended lower, so it says little about April.

**7. Players.** 35 regulars are outside their range, where 40 would be expected.

| Label | Players | Who |
|---|---|---|
| Shooting luck | 26 | Among them Cam Spencer, Cedric Coward, Stephen Curry, Alperen Sengun (better), Devin Booker, AJ Green, Andrew Wiggins (worse) |
| Playing differently | 5 | Cooper Flagg, Victor Wembanyama, Dyson Daniels (better), Luke Kornet, DeMar DeRozan (worse) |
| Unexplained | 3 | Taylor Hendricks, Daniel Gafford, Ayo Dosunmu |
| New situation | 1 | Nikola Vučević |
| Data, teammates | 0 | |

- **"Shooting luck" is an upper limit.** With threes and free throws at the shooters' usual rates everyone's misses shrink, to 78% of their size. With ranges that much narrower, 21 of the 35 would still be outside. So luck clearly explains 14, not 26. Real changes in how well a team shoots or defends the three are in there too.
- **Cooper Flagg is the largest surprise.** His teams did 10.6 points per 100 better with him on the floor than all ten forecasts said, and none of it is shooting luck. His box-score rating went from 0.4 to 6.6. We've moved him up by 1.8.
- **Are we too slow when someone's box score jumps?** Barely. Over 2015-16 to 2025-26, a box-score rating 1 point above what we expected after 477 games meant 0.13 ± 0.06 more in the rest of the season than our corrected rating said (2,461 player-seasons). For a jump like Flagg's that is about 0.8. Over all regulars it would take about 0.004 off a typical miss of 4.3. Stage 10 had tried this season's box scores and dropped them, and this agrees. The same goes for falls, such as Nikola Jokić (10.3 to 4.9) and Shai Gilgeous-Alexander (7.4 to 3.0).
- **Second-year players** (Flagg, Coward, Dylan Harper and Ace Bailey are all above their range) beat their forecast by 0.8 ± 0.4 over 2015-16 to 2022-23, by 0.0 ± 0.6 over the three seasons after that, and by 1.8 ± 1.3 now. A rate of their own for players under 22 failed in stage 15, so this wasn't tried again.

**8. Games.** Of the 40 largest misses 35 are labelled shooting luck, against 18 in 40 of all games. One was about who played. Taking out threes and free throws cuts the typical miss from 14.3 to 10.5, nearly half of the squared miss, which is again an upper limit. Knowing the real minutes takes it from 14.3 to 14.3. So better lineup news wouldn't have fixed this season's bad nights.

**9. Who plays.** A man we expected to play did 86% of the time, and 89% of those who played were expected, the same as in the exam seasons. Minutes are off by 7.8, against 7.9 to 8.3. Chances between 50% and 80% are 5 to 7 points too high, and have been too high in all eight seasons looked at.

**A code review found nine faults in the check before these numbers were final.** The ones that moved something: threes in garbage time weren't counted as luck (32 of the 40 games became 35), newcomers to a team weren't counted as men we hadn't expected, and free-throw luck went by season totals. No verdict changed. An earlier error of ours, reading the source's "end" of a possession as its real end, had labelled all 35 players `data`.

**10. An outside judge.** Added after the rest was read, so it is a look and not a test. [Kalshi](https://kalshi.com) had a price for all 477 games. This is the middle of bid and ask at noon in New York on game day, when a forecast of ours has to be saved.

| 477 games | Brier score |
|---|---|
| Kalshi at noon | 0.2103 |
| Ours, replayed | 0.2159 |
| Each team's margin so far | 0.2341 |
| Only who is at home | 0.2545 |

- **The market is ahead by 0.0056 ± 0.0050,** a little less than closing odds were on past seasons with our simplest guess of who plays (0.0084 ± 0.0022, stage 11). Of what the market adds to knowing who is at home, ours gets 87%.
- **We can't show that ours knows anything the market doesn't.** Fitted on both at once, ours counts for 0.09 ± 0.48 and the market for 0.91 ± 0.43.
- **This fills part of a gap:** stage 19 had no free odds. These can be fetched afterwards, so April can use them. The scripts and prices are in the project's files, under `upkeep/odds_check/games`.

### The one idea it led to: bending the chance to play

Written after questions 1 to 9 had been read and before the idea was run. Stage 16's chance to play is off in the same way in all eight seasons looked at, 2019-20 to this one: men given 50% to 80% play 3 to 8 points less often than that, and men given 10% to 40% usually play 1 to 8 points more often. The facts go through one bell curve, which can't bend in the middle.

`bent` puts the bell curve's score through a cubic before it becomes a chance, with four numbers for each of the seven distances ahead, learned from the seasons before, right after the weights of the facts. Scores beyond 3 either way count as 3. Nothing else changes, and no rating does. The cubic is our choice, and it is the only shape tried.

It passes if

1. over 2015-16 to 2022-23 the typical miss on minutes per player gains more than two margins of error, and so does the Brier score of the chance to play in the next game,
2. game margins get no worse in that span, and none of the three gets worse on the exam seasons, and
3. from the four starting weeks of stage 17, the typical misses on minutes and on wins in the rest of the season get no worse over 2015-16 to 2025-26.

Known beforehand: the lean itself was seen in five of the seasons that judge it, so a pass on the Brier score is close to certain and the other parts are the real test. A pass is shown to Jeff before anything is switched on, because April's retest of the injury reports is set against stage 16 as it is.

**It fails, and is dropped.** The script was `src/bent.py` (commit `fddebda`).

| Gain | 2015-16 to 2022-23 | 2023-24 to 2025-26 |
|---|---|---|
| Minutes per player (miss of 8.2 and 8.5) | 0.0021 ± 0.0005 | 0.0000 ± 0.0005 |
| Chance to play, typical miss (0.32 and 0.34) | -0.0002 ± 0.0000 | -0.0002 ± 0.0000 |
| Game margin | -0.0005 ± 0.0005 | -0.0003 ± 0.0007 |
| Minutes in the rest of the season (345 and 371) | 1.98 ± 0.13 | 2.67 ± 0.23 |
| Wins in the rest of the season | 0.004 ± 0.003 | -0.009 ± 0.004 |

- **We had called the Brier score a near certain pass, and it got worse.** That looked like a bug, so it was checked. The cubic is fitted well, but nearly all men are close to 0% or 100%, so it bends there and leaves the middle as it was.
- **There is little to win.** The best possible correction of these chances, made by looking back at the results themselves, takes 0.02 to 0.03 off a miss of 7.8 to 8.7 minutes in the three seasons tried. So no other shape was tried.

**When it is asked again.** At the end of January, when there are over 230 saved forecasts: at this season's gain that is about where it would clear two margins of error against each team's margin so far. And after the last game in April, next to the verdicts that are already due. No reading before April decides anything.

## The daily job

`.github/workflows/daily.yml` runs from October to April, as soon as our source has posted the games of the night before. That was between 15:21 and 15:26 UTC on all eleven days looked at in December 2026, about 10:20 in the morning in New York. [GitHub says](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows) runs can start late or be dropped when it is busy, and ours do: on December 26, 2026 the 15:37 run started at 19:39. In the week before, another repo of ours, which asks for a run every three hours, got one around 10:00 to 10:40 UTC every day and hardly any between then and 17:30. On December 27, the first morning of the runs asked for at 9:47 and 12:17, neither had started by 16:06, and the day's was started by hand. So a run now asks for the next morning's itself (`.github/ask_for_tomorrow.sh`): it starts `tomorrow.yml`, which GitHub holds for 20 hours without using a machine, by the wait timer of the environment `tomorrow` in the repo's settings, and which then starts the daily job. One that ends its wait at 15:22 leads to one that starts at about 11:22. That one waits for the files until 15:50, or up to 5 hours and 40 minutes (`.github/wait_for_source.sh`). By then it has to go on, because a forecast only counts if it was made before noon in New York. On December 28 the box scores weren't there by then, and the ratings went out without the night's games. So a run that gives up now starts another, which looks until 21:45, or up to 5 hours and 40 minutes, and updates everything again. A scheduled run that starts between 15:50 and 21:45 looks once, and does the same. The scheduled ones, at 9:47, 12:17, 15:37, 16:17 and 20:17, are there to start this again in October or after it broke, and in case the source is late. If one of them starts it again after 19:50, the next day's run comes too late, and the ones after that are on time. Before 14:10 no run asks, because the next one would come in the night. A run started by hand doesn't wait, unless it is asked to. At the end it tells the website, if the repo has a `SITE_KEY` (`.github/refresh_site.sh`). Every run saves the forecasts for that day and the next, so an evening run covers the next day if the morning ones come after noon. It runs `src/publish.py`, which writes `latest.json` on the `results` branch: about 115 KB, or 27 KB as a browser downloads it. Then it saves the forecasts, grades the earlier ones and keeps the inputs (stage 19).

- **A page can load it directly** from `https://raw.githubusercontent.com/suyjeff/draymond/results/latest.json`. GitHub lets any site read it and may serve a copy up to 5 minutes old.
- **If something is off, nothing goes out.** The file stays as it was when a download fails, a number is missing or absurd, wins don't add up, offense and defense don't add up to a rating, it knows fewer games than the one before, the ratings leave out ten games and 2% of the season so far (not counting the last three days), or our source has fallen days behind. The run shows as failed. In opening week it waits without failing until every team has a box score. If that is still so on November 15, it fails.
- **A crash that came and went.** On December 24, 2026 one run failed after its grades were saved. pyarrow, which reads our data files, sometimes crashes as a script closes: 68 of 500 times for a script that only reads one file, on a busy computer. One thread was tried first and wasn't enough: 0 of 600 for a script that reads one file, but 9 of 600 for one that reads two, as ours do. pyarrow 19 and 20 crash too. So the job starts every script through `src/run.py`, which leaves without Python's closing steps and passes on the exit code: 0 of 600 for the same two files.
- **After the last game** it saves the final ratings and wins, with `over` set to true and no playoff chances.
- **Every fall, by hand,** after the April verdicts and before October. GitHub turns schedules off after 60 days without activity in a public repo, so also check that this one is on.

```bash
export OMP_NUM_THREADS=1
.venv/bin/python src/fetch.py 2026 --tracking --again && .venv/bin/python src/rebuild.py 2026 && .venv/bin/python src/check.py 2026     # the finished season
# then move TRACKED in src/settings.py to the new season. EXAM stays. Switch on the levers that passed in SWITCHED_ON. In this order:
.venv/bin/python src/levers.py --freeze    # the new season's forecast. Commit it before the first game
.venv/bin/python src/today.py --freeze     # how fast ratings move during the season
.venv/bin/python src/ranges.py             # the 80% ranges
.venv/bin/python src/playing.py            # playing time
.venv/bin/python src/season_check.py       # simulations, after playing.py
.venv/bin/python src/alarms.py             # the alarms' limits, after playing.py
.venv/bin/python src/careers.py            # past seasons for the website
.venv/bin/python src/leads.py --freeze     # only if big leads is followed for another year
```

- **Rehearsed on December 24, 2026** in a copy, as if 2025-26 were about to start and only 2023-24 had been the exam. All of it ran, then the daily steps ran on that whole season. Fetching and rebuilding weren't part of it. It found that five scripts stopped at 2025-26, so the finished season would have been left out without a word: how players' playing time, the ranges, the simulations and the alarms are learned, and how each lever did before. They now go up to the last finished season (`LAST`). Reviewing the fix found three more traps, all closed: the weekly settings stop at 2025-26, the finished season needs its tracking files, and part of it is saved already from December, so `--again` replaces that and `check.py` stops if games are missing. Tracked gravity had also hung on the season being played, and is now fixed to 2026-27 (`GRAVITY`).
- **Still open:** the levers' record of past seasons leaves out who was a regular or an outlier in 2026-27, because `exam.py` made that table and won't run again. It has to be added before any idea is followed through 2027-28.
- **If a lever is switched on**, the new season's forecast and ranges are made with it. Two of the four, tracking data and own carry-over, still stop `src/careers.py`: the website shows where a rating comes from, and has no part for them yet.

## Data for the website

```bash
.venv/bin/python src/careers.py                                      # past seasons, once a year (about 3 minutes)
.venv/bin/python src/publish.py results/latest.json                  # the ratings
.venv/bin/python src/sitedata.py results/latest.json site-data       # everything else (half a minute)
```

`latest.json` stays as it is. The rest goes to the `site-data` branch, which the daily job replaces with a single commit, so old copies don't build up. A page can load a file from `https://raw.githubusercontent.com/suyjeff/draymond/site-data/players.json`. All of it is about 8 MB in December and grows with the season. A page only needs one or two files.

| File | Holds |
|---|---|
| `players.json` | One row per player: age, position, height, weight, college, draft; box-score totals, shooting, usage and rates per 100; on/off; rating by week on each end; where the rating comes from; rank among regulars |
| `players/{id}.json` | His seasons since 2012-13, every game of this one, and every shot with its place on the floor |
| `games.json` | Every regular-season game under `forecasts`, played or to come: teams, score, our chance and margin for the home team, and `kind` |
| `lineups.json` | Every five with at least 200 possessions together, both ends counted |
| `seasons/{year}.json` | The table for a past season, named by the year it started |

- **On/off** is points per 100 possessions with him on the floor and with him on the bench, without garbage time. Only games he got into count. It is raw: teammates and whoever replaces him are in it, so it belongs next to the rating and not in its place.
- **Where a rating comes from** has four parts that add up to it. `from_stats`: last seasons' box scores, on-court defense and matchups. `from_court`: how much his teams beat that with him on the floor. `from_rest`: age, and for newcomers draft slot and height. `from_season`: what this season's results have changed. "Beats his stats" is `from_court` plus `from_season`.
- **`kind` says when a game's forecast was made.** `saved`: before noon in New York on the day, and kept. Only these are proof. `replayed`: made again later from the ratings at the start of that week. `current`: for a game to come, as things stand now. A finished game whose possessions are incomplete has none, and a postponed game without a new date has no `day`.
- **`last_change`** is the rating now minus the rating worked out again as if his last game had never been played, by anyone in it. It is exact. One game moves little: usually less than 0.1. It is blank when the ratings leave his last game out.
- **Past ratings start in 2015-16** and are what today's model says for back then, from earlier seasons only. They were not published at the time. The seasons 2012-13 to 2014-15 have box scores and on/off, and no rating.
- **Rates per 100** count garbage time, as the box score does. A game whose possessions are incomplete counts in the totals and not in the rates. `left_out` lists those games.
- **Nothing goes out if** the players or ratings differ from `latest.json`, the parts of a rating don't add up, the game logs don't match the totals, the next games have other chances, or more than 2% of shots are missing. Yesterday's files stay. The ratings, forecasts and grades are saved before this step, so it can't stop them. Shots are the one input we don't keep a copy of.
- **Not there:** tracking and matchups for this season, playoffs, and 80% ranges on a rating. Ours are for a team's results with him on the floor, not for the rating itself.
- **Every fall:** run `src/careers.py` once the new season's forecast is saved and `TRACKED` has moved. Without it, the daily step fails for lack of the new season's `_parts.csv`.

## Levers: ideas followed through 2026-27

```bash
.venv/bin/python src/levers.py                 # fetch the latest games and score every version (under a minute)
.venv/bin/python src/levers.py Wembanyama      # the same, then his forecast under each version
```

Four ideas are built but switched off: position and role, tracking data, own fading rates (the seven stats that aren't shooting), and own carry-over (the lead from stage 4). Each has its own 2026-27 forecast, made only from earlier seasons and saved in `reference/levers/` before its first score. The command shows whether each one gets closer than the model does, and whose forecasts it moves most. Every reading is added to `reference/levers/2026_log.csv`.

- **When to use one.** The rule, written before any 2026-27 game was scored:
  - Every version's forecast is made only from seasons before it and saved in git before its first score. A saved forecast is never remade.
  - The one reading that counts is at the end of the regular season. Earlier ones are for watching: looking often and stopping on a good day would let luck pick.
  - A lever earns its place if 1. this season regulars' gain is above 0 and neither outliers nor game margins get worse, and 2. over every season since 2015-16, this one included, regulars' gain is larger than its margin of error.
  - Added on December 24, 2026, Jeff's call, when 434 games had been scored: it is switched on only if the gain in 2 is larger than two margins of error. With one to two it is followed for another year.
  - Each is judged on its own against the model as it stands. If two pass, they are tested together before both are used.
  - The scoreboard says "yes", "another year" or "no".
  - To switch one on, add its name to `SWITCHED_ON` in `src/settings.py` in the fall, when `TRACKED` moves. Earlier, `levers.py --freeze`, `careers.py` and `ranges.py` stop, because the season's saved forecast was made without it.
- **First reading, 434 games:** tracking data 0.040 ± 0.029 on regulars, own fading rates -0.026 ± 0.041, own carry-over -0.027 ± 0.019, position and role -0.055 ± 0.044.
- **Where this season's games come from.** Our play-by-play source posts a season once it's over, so `src/live_season.py` uses [sportsdataverse's possessions](https://github.com/sportsdataverse/sportsdataverse-data), updated daily. On 2025-26, which both have, the scores match the official box score in every game and regulars' net ratings correlate 0.996 with ours.
- **Starting points joined later.** The levers are followed against the model as it was before stage 7, so that version is on the scoreboard too, to see whether it holds up. Nothing about it was chosen on this season's games. Its forecast was saved after 434 games had been scored for the others. What the three facts are worth is saved with it, so a rookie who debuts later gets his forecast from the same numbers. First reading: 0.080 ± 0.068 on regulars and 0.082 ± 0.292 on this season's 23 newcomers with real minutes, which is too few to say anything yet.
- **Big leads joined on December 23, 2026.** The ratings with big leads taken out (stage 12) have their own forecast, compared with the model as it is now. Starting points are in both, and nothing else differs. The rule, written before its forecast was made:
  - Only games from that day on count, and the first reading comes after 100 of them. Who is a regular, and how much he counts, also goes by those games alone, scaled up to a full season.
  - The one reading that counts is at the end of the regular season. It earns its place if 1. on close-score possessions from that day on, players who beat their box score gain, 2. on close-score possessions since 2015-16, these included, their gain is larger than two margins of error, and 3. on all possessions from that day on, neither regulars nor game margins get worse by more than one margin of error. Then it is used for everyone, not only for the players it helps.
  - What to expect: only about 20 such players a season, so one season can easily point the wrong way. The second part mostly repeats what is known already (stage 12), so the first is the real test, and a pass is still modest evidence. The known cost is that close-score game margins got worse there.

  The forecasts were made once with `src/leads.py --freeze`, which also rebuilds how each version did before if `data/` is ever made again.
- The gravity guess isn't a lever. It learned from this season's tracked gravity, so this season can't test it.
- Seven players from last season had no birthdate in the rosters we use, so they count as 27 in every version.
- If `data/` is ever made again, run `src/forecast.py`, `src/stage3.py`, `src/exam.py`, `src/newcomers.py` and then `src/levers.py --freeze` and `src/leads.py --freeze` to rebuild how each version did in past seasons. The two at the end leave the saved forecasts alone and stop if they can't reproduce them. The exam only refuses to run twice while its results are in `data/`: this repeats it and changes nothing.

## Known gaps

- Players who are out for the season keep a chance to play in the simulations. Over many teams it hardly matters (stage 22), but one team can be off by 8 or 9 points of playoff chance.
- Older on-court and matchup evidence is averaged by how much it still counts, but never divided by less than one possession. For someone away for years that shrinks it toward average, which the write-up in `reference/spec.md` doesn't say. It touches a few players a season, by up to 0.35 points per 100.
- Birthdates come from every roster we have, so 1 to 11 players a season have one that wasn't on file yet at the time. It changes misses by 0.001 or less, but fixing it would shift this season's saved forecast, so it waits until next season's.
- 89 of 1,056 games in 2019-20 have no matchup data, and a few are missing in 2017-18, 2018-19, 2021-22, 2023-24 and 2024-25.
- Players with no birthdate on file (under 1% of minutes in the seasons forecast so far) count as 27.
- 2019-20 is missing three games that have box scores but no log.
- About 20 games are off on score or minutes, and roughly 1 in 13 has a plus-minus that is off, usually by 1 to 3 points.

## Pages

- **Pages about the model** (private): [how it works](https://claude.ai/artifact/MhKEcgHxFZgtRG8pR4wpeq), whose numbers are copied in by hand, [build board](https://claude.ai/artifact/9jbkLRP9GRHocDVbJtVEGP), [plan](https://claude.ai/artifact/EazmatKPC4euKsaTDDA8iM), [explainer](https://claude.ai/artifact/Ushy6uvkuANEshVQzXETPT).

<!-- Unofficially: Dirty Regression Accounting for Yelling, Moving screens, Officials, Nut shots and Defense. -->
