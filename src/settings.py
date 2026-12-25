"""Every number we chose, in one place. Seasons are named by the year they start."""

TUNE = range(2012, 2015)        # settings are picked here
FORECAST = range(2015, 2023)    # next-season forecasts are compared here while we build
EXAM = range(2023, 2026)        # not forecast or looked at until stage 5

# Picked by tune.py: rate players on half of a season, score the ratings on the other half.
RAPM = (2000, 2000)             # pull toward average: offense, defense
BOX_PAD = 300                   # possessions of average play added to every box-score line
BLEND = (8000, 4000)            # pull toward the box rating: offense, defense

REGULAR = 4000                  # possessions, offense plus defense: about 1,000 minutes. Our choice, not tuned
OUTLIERS = 0.10                 # the most extreme tenth on each side, as on the plan page

# Stage 3, written down before any result was seen: an improvement stays only if, over FORECAST, it lowers the miss
# on game margins and does not raise the miss for regulars. Its settings for a season come from earlier seasons only.

SHOT_PAD = {"3": 300, "F": 25}   # attempts at the league rate added to a shooter's record: best guess of his next season on TUNE

# Stage 4, written down before any result was seen. Each improvement has a group it is meant to help: outliers (the
# "beat" and "trailed box score" groups together) or players who moved. It stays only if, over FORECAST, that group's
# miss falls by more than its margin of error, and neither regulars nor game margins get worse. Settings for a season
# still come from earlier seasons only. The finished model has to beat the stage 2 blend on outliers and be no worse overall.
STAGE4 = {"outliers": "outliers", "movers": "moved", "gravity": "outliers", "attention": "outliers"}

# "attention" is a second try at gravity, designed after the first one failed. Its design was picked only by how well it
# matches tracked gravity on players left out of the fit, never by forecast error, and it was fixed before its first run
# here. That run used shot labels that changed meaning over the years, so it was fixed and run once more. The rule is
# the same, but these seasons had been looked at before, so a pass would count for less.
TRACKED = 2026                  # the season being played. It moves every fall
LAST = TRACKED - 1              # the last finished season. Everything learned for the season being played goes up to here
GRAVITY = 2026                  # the season with tracked gravity to learn from. Not an exam season. It stays

# Stage 5, the final exam, written down before any exam season was forecast. The model is frozen: all three exam seasons
# use the settings stage 3 chose for 2023-24, from earlier seasons only. Weights, aging and carry-over are still learned
# from every season before the one being forecast, as they would be in real use. It is run once, and passes if:
#   1. outliers' miss is smaller than the stage 2 blend's, and neither regulars nor game margins are worse
#      (solid if the outliers' gain is also larger than its margin of error)
#   2. between 75% and 85% of regulars land inside their 80% range
# Everything else it prints is for information: single seasons, groups, each defensive idea taken out, and `split`, the
# lead noticed after stage 4. None of it can change the model or the verdict.
IN_RANGE = (.75, .85)

# DARKO, scored on the same games and players as ours (darko.py). Written down before any score was seen:
#   - Main result: the exam seasons, the only ones that had no say in building our model. 2016-17 on is shown too.
#   - DARKO gets the same help as ours: what its points are worth, the home edge and players it has no rating for are
#     learned from earlier seasons. Its ratings start in 2015-16 here, so 2016-17 is the first season it can be scored on.
#   - Also shown, for information: DARKO's points taken at face value, and the plain average of the two forecasts.
#   - One model beats the other in a group only if the gap is larger than its margin of error. Nothing here changes ours.
DARKO = range(2015, 2026)

# Stage 6, written down before any result was seen. Two ideas, tried in this order on top of the stage 3 model:
#   shape     what a stat is worth may depend on the player's position and role (positions.py)
#   tracking  season totals from the league's player tracking and hustle stats correct the forecast (tracking.py)
# An idea stays only if, over FORECAST, regulars' miss falls by more than its margin of error and neither outliers nor
# game margins get worse. Settings for a season still come from earlier seasons only. FORECAST has been used for every
# choice so far, so an idea also has to repeat on the exam seasons, with the settings chosen for 2023-24: regulars and
# game margins no worse. Those seasons are no longer untouched, but nothing about these two ideas was chosen on them.
# Even then the real test is 2026-27, once it has been played.
ROLE_WIDTH = 15                 # possessions run per 100, above or below the league, that count as a full creator or finisher. Our choice, not tuned

# Stage 6, a third idea, written down before its first run and judged by the same rule: every stat fades at its own rate,
# and how often a player shoots fades apart from how well he shoots. 0.35 means a stat counts 35% as much for each season
# it is older. The rates come from fades.py (what best forecast the same stat a season later, over FORECAST), rounded into
# five groups so we don't fit noise, with DARKO's published half-lives as a check on the order.
# It failed. Taken apart afterwards, the split of shooting did the damage. The other seven rates on their own changed
# little (regulars 0.005 ± 0.013). They ("other") are a lever below, not part of the model.
FADES = {"twos tried": .2, "threes tried": .2, "free throws tried": .2, "ast": .35, "tov": .35, "pf": .35, "orb": .5, "drb": .5, "blk": .5, "stl": .65,
         "two-point %": .5, "free-throw %": .5, "three-point %": .85}
ACCURACY_PAD = {"two-point %": 100, "three-point %": 250, "free-throw %": 50}   # tries at the league's rate added to a shooter's record. Our choice, not tuned

# Levers: ideas that are built but switched off, followed through 2026-27 (levers.py). Written down before any 2026-27
# game was scored.
#   - Every version's forecast for the season is made only from seasons before it and saved in reference/levers/, in git,
#     before its first score. A saved forecast is never remade.
#   - The one reading that counts is at the end of the regular season. A lever earns its place if
#       1. this season, regulars' gain is above 0 and neither outliers nor game margins get worse, and
#       2. over every season since 2015-16, this one included, regulars' gain is larger than its margin of error.
#     Earlier readings are for watching. Looking often and stopping on a good day would let luck pick.
#   - A lever is judged on its own against the model as it stands. If two pass, test them together before using both.
#   - Added on 2026-12-24, Jeff's call: a lever that passes is switched on only if its gain in 2 is larger than BAR margins of error. With one
#     to two it is followed for another year. The levers had been scored on 434 games by then.
# The gravity guess isn't one of them: it learned from this season's tracked gravity, so this season can't test it.
# "own carry-over" lets what the stats miss carry into next season at its own rate, a lead noticed after stage 4.
LEVERS = {"position and role": dict(shape=3e6), "tracking data": dict(tracking=1e7), "own fading rates": dict(fades="other"), "own carry-over": dict(split=True)}
# The levers are followed against the model as it was before the season's first score. "starting points" (stage 7) is in
# the model already. It joined the scoreboard later, after 434 games had been scored for the others, though nothing about
# it was chosen on them. It is there to see whether it holds up.
JOINED = "starting points"
SWITCHED_ON = ()                # names from LEVERS to use in the model. Only change it in the fall, together with TRACKED: a season's forecast is saved with it

# Stage 7, starting points for newcomers (newcomers.py), written down before any result was seen. Until now everyone who
# had never played got one and the same forecast. Tried in this order, each on top of what was kept before it:
#   start   a newcomer's forecast may depend on his draft slot, age and height, the three facts DARKO starts from
#           (https://www.darko.app/about). What each is worth is learned from the newcomers of earlier seasons.
#   unsure  the starting point fades as a player plays instead of vanishing after his first possession. Until now a rookie
#           with ten possessions counted as nearly average the next year, better than one with none.
# Judged on newcomers with at least NEWCOMER possessions: the miss with them on the floor has to fall by more than its
# margin of error over FORECAST, with regulars and game margins no worse, and the same three may not get worse on the
# exam seasons. `unsure` is judged the same way on "barely known" players: some possessions before, but fewer than REGULAR.
# DARKO's own starting numbers, put through the same steps, are shown for comparison only: they come from today's DARKO,
# which may have been tuned on these seasons, and they have to be downloaded by hand.
# Both passed on both sets of seasons and are in the model since 2026-12-22. `unsure` settled at the smallest value tried
# (500); smaller ones weren't tried, because the exam seasons had been seen by then.
NEWCOMER = 2000                 # about 500 minutes. Our choice, not tuned

# Stage 8, wider ranges (ranges.py), written down before any of the three steps was tried. Why it is needed: the exam's
# ranges held 74% of the time. Looked at before writing this, on all seasons: the bell curve fits, and players with many or
# few possessions held equally well. Misses have two parts. Luck from game to game grew a little (43,000 to 51,000 per
# possession). The season-long part, mostly whole teams doing better or worse than expected, went from about 6 before
# 2023-24 to 7, 9 and 13. With 30 teams a season that could still be chance (the trend is 1.8 margins of error).
# Always: a season's ranges are sized only on the seasons before it, all of them. The exam's stopped at 2022-23. Then, in
# this order, each on top of what was kept before it:
#   luck     the game-to-game part is measured from how much a player's result jumps between games, in the latest season,
#            instead of being guessed from how misses shrink with playing time
#   recent   older seasons count less when sizing the season-long part
#   unknown  the season-long part may be larger for players we have seen little of, fading at the rate of `unsure`. Until
#            now the ranges were sized for regulars only
# Judged by the range score: the width, plus 10 times however far the result landed outside. Lower is better, and it is
# lowest on average for the true 80% range. A step stays if the score over 2017-18 to 2022-23 falls by more than its margin
# of error (regulars for the first two, players with fewer than REGULAR possessions behind them for the third, with
# regulars no worse), and it isn't worse on the exam seasons. `recent` is chosen for each season from the seasons before
# it. The exam seasons' misses have been seen, so they can only veto. The real test is 2026-27: at the end of the regular
# season, the share of regulars inside should be within IN_RANGE. One season has only 30 teams, so expect about 5 points
# of luck either way.
# None of the three passed, so none is used: all seasons before count alike, and the sizes are guessed from the misses alone.
RANGE = .80
RECENT = (0, .1, .2, .3, .5)    # how much less a season's misses count for each season older. 0 counts all alike

# Stage 9, retuning (retune.py), written down before any combination was run. BLEND and BOX_PAD were picked on 2012-13 to
# 2014-15 for one-season ratings, before older seasons, aging and the defensive evidence were added, and never again. The
# fades were picked one step at a time. Here the five are chosen together: the pull toward the stats rating on each end, the
# box-score padding and the two fades.
#   - Every season's combination is the one with the smallest miss over the seasons before it, from 2014-15 on. Everything
#     else stays as chosen for 2023-24, in both versions, so only these five are compared.
#   - It stays only if, over FORECAST, the miss on game margins falls by more than its margin of error and regulars and
#     outliers get no worse, and then none of the three gets worse on the exam seasons, with the combination chosen for
#     2023-24.
#   - How much there is to gain was measured first: someone who also knew the rest of the season's results would miss a game
#     by 13.24 instead of our 13.47 over FORECAST, and by 14.02 instead of 14.46 on the exam seasons.
# It failed: nothing gained before 2023-24 and regulars a little worse after, so the five stay as they were. (The old fades
# had been picked with all of FORECAST in view, which favors them there, but not on the exam seasons.)
#
# From here on: a "margin of error" in this project has always been one standard error. An outside audit ran made-up ideas
# through our rules, and up to a third passed stage 3's and one in six stage 4's. So a new idea has to gain more than TWO.
# Rules already written, such as the one for levers, stay as they are, but a pass by less than two is only a lead.
RETUNE = dict(pull_off=(4000, 8000, 16000, 32000), pull_def=(2000, 4000, 8000, 16000), pad=(100, 300, 1000), box_fade=(.1, .2, .35, .5), edge_fade=(.6, .8, 1))

# Stage 10, learning during the season (update.py), written down before any step was run on games in their true order. Every
# Monday the forecast is corrected with the games played before that day, and scored on the week that follows. The forecast
# made before the season stays the starting point and is never remade. Tried in this order, each on top of what was kept
# before it:
#   results  how teams did with each player on the floor, against the forecast. `pull_off` and `pull_def` hold every player to
#            his forecast until there is evidence
#   box      his box scores this season, against what the forecast implied. `settle` is the possessions after which they count
#            for half. How much of such a change lasts is learned from the seasons before
#   team     a team can surprise as a whole, so its players don't get all the credit or blame. `team` holds that to zero
#   luck     hot and cold shooting on threes and free throws is taken out of the results, all of it for the defense and half for the
#            offense, as in the model
#   recent   a week counts for a little less with every week that passes, results and box scores alike
# Every season's settings are the ones with the smallest miss over the seasons before it, from 2014-15 on, and the exam
# seasons use the ones chosen for 2023-24. A step stays if, over FORECAST, the miss on regulars falls by more than BAR margins
# of error, with outliers and game margins no worse, and none of the three gets worse on the exam seasons.
# What was known before: a quick check of `results` alone, on all seasons, with one pull for both ends and games ordered by
# number instead of date, gained 0.17 ± 0.04 on games over FORECAST and 0.29 ± 0.09 on the exam seasons. So for `results` the
# exam is not a fresh test. The fresh test is the rest of 2026-27, from 2026-12-23 on.
#
# Changed after the first run, before computing the new measure: players are now judged by freezing the forecast after a
# quarter, half and three quarters of the season's games (CHECKS) and scoring it on the rest of the season. At first it was
# the season total of the weekly misses, as in the other stages, and that rewards overreacting: a lucky October raises the
# forecast, November then misses low, and the two cancel in the total. On pure noise, with nothing to learn, it showed a gain
# of 0.60. Its results (1.05 for `results`, 0.16 for `box`, 0.07 for `team`, -0.28 for `luck`, -0.05 for `recent`) mean
# nothing. Game margins don't have the problem, since each game is forecast once. They were seen in that run: `results`
# gained 0.16 ± 0.04 and 0.29 ± 0.09, and none of the other four gained more than its margin of error on FORECAST. The steps,
# their settings, the order and the rest of the rule are as they were.
# Outcome: `results` passed (regulars 0.27 ± 0.07, exam 0.39 ± 0.15) with a pull of 8,000 on both ends, and is used by
# today.py. Over FORECAST none of the other four gained more than its margin of error on regulars, so they are switched off.
# On the exam seasons `team` gained a little (regulars 0.024 ± 0.021, games 0.017 ± 0.012), which is not enough on its own.
BAR = 2
FRESH = "2026-12-23"            # games from this day on had not been played when the rule was written
CHECKS = (.25, .5, .75)
UPDATE = {"results": dict(pull_off=(4000, 8000, 16000, 32000), pull_def=(4000, 8000, 16000, 32000)), "box": dict(settle=(500, 1000, 2000, 4000)),
          "team": dict(team=(1000, 3000, 10000)), "luck": dict(luck=(True,)), "recent": dict(recent=(.9, .95, .98))}

# Stage 11, next to the closing odds (odds.py), written down before the odds file had been opened. A yardstick, not a step:
# nothing in the model is chosen or changed because of it.
#   - The odds are the last ones before tip-off, with the bookmakers' margin taken out, from Bet Better's open data. Games:
#     every regular-season game in the file that is also in ours, from 2021-22 to 2025-26.
#   - Ours may only use what was known before the game: ratings corrected with the games before that week (stage 10), and
#     each player's usual minutes in his games before that day. Things only the market knows: rest, minutes limits, coaching.
#   - Who plays is the hard part, since we have no record of what was known at tip-off. So ours comes in two versions, and a
#     fair one lies between them. "ours" knows who got into the game, leaving out anyone expected to play less than BENCH
#     minutes: the deep bench plays in blowouts and could give the result away. "ours, blind" expects the players of each
#     team's last game and knows nothing about tonight. (Scored on our side alone, before the odds: 0.2069 and 0.2121.)
#   - A forecast margin becomes a chance to win through a bell curve, whose width is learned from the seasons before.
#   - Main reading, for both versions: the Brier score, the squared distance between the chance given and what happened (0 or 1), ours minus
#     the market's, with its margin of error. For scale, also a forecast that only knows who is at home.
#   - Second reading: does our forecast know anything the market doesn't? Fit the result on both at once. If ours counts for
#     more than BAR margins of error, it does.
#   - Expected beforehand: the market wins clearly on the first. Closing odds are the hardest public forecast to beat.
# Outcome, 5,894 games: the market's Brier score is lower, by 0.0035 ± 0.0017 against "ours" and 0.0084 ± 0.0022 against the blind
# one. On both at once ours counts for 0.21 ± 0.13 and 0.10 ± 0.11: not enough to say it knows anything the market doesn't.
# The first run gave ± 0.08 for that 0.21, which would have passed. It took every game as independent, which they aren't, and
# isn't what a margin of error means in this project (team-seasons drawn again), so the script was corrected.
USUAL = 5                       # a player's usual minutes start from last season's average, counted as this many games. Our choice, not tuned
BENCH = 12                      # expected minutes. Our choice, not tuned
DEBUT = 10.0                    # minutes expected of someone we have never seen play. Our choice, not tuned

# Stage 12, rest and big leads (context.py), written down before either version was run. Two things now land on players that
# aren't their doing. Both are taken out the way the home edge is: as a number of their own, fitted each season next to
# everyone's ratings.
#   lead  how far ahead the team with the ball is, up to MOST points either way. Teams ease off when ahead
#   rest  1 if only the defense played yesterday, -1 if only the offense did. This is known before a game, so the forecast
#         also gets it, with its worth learned from the seasons before
# Measured beforehand, with that season's ratings taken out: 0.24 ± 0.01 points per 100 less for each point ahead, and
# 1.2 ± 0.1 more against a team that played yesterday. On made-up seasons without a lead effect, that way of measuring finds
# about 0.01.
# Everything else stays as it is. Each is tried alone, then both together. Gains are against the model without either.
#   - lead is judged on close-score possessions of the next season, at most CLOSE points either way, just under half of all.
#     There nobody eases off, so neither version is favored. On all possessions the old ratings are: a good team's players
#     look a little worse in them for easing off, and next season they ease off again. How much of a rating carries over is
#     learned on close possessions as well, in both versions. It stays if regulars gain more than BAR margins of error over
#     FORECAST, and on ordinary games (all possessions) neither games nor regulars get worse by more than BAR.
#   - rest is judged on all possessions, like everything before. It stays if game margins gain more than BAR margins of error
#     over FORECAST.
#   - For both: none of game margins, regulars and outliers may be worse by more than one margin of error, over FORECAST or on
#     the exam seasons, by the step's own judge.
#   - If both stay, they are used together only if the two together aren't worse than either alone, by its own judge.
# Known beforehand, so not a fresh test: an outside audit tried the lead with one fixed size for all seasons, on all
# possessions only: games -0.014 ± 0.010, regulars -0.023 ± 0.019 over FORECAST. And after the odds were in, rest was seen to be
# worth 0.0007 ± 0.0004 of Brier score. Nobody has looked at close possessions.
# Outcome: neither stays, so the model is as it was.
#   - lead, close possessions: regulars 0.026 ± 0.021 over FORECAST and 0.058 ± 0.029 on the exam, but game margins got worse,
#     -0.019 ± 0.006 and -0.009 ± 0.008. On all possessions it is about even (games -0.009 ± 0.010, regulars -0.014 ± 0.020).
#   - rest: game margins 0.018 ± 0.011 and 0.027 ± 0.022, all of it from telling the forecast who is tired. The ratings
#     themselves move by 0.02 on average, and gain nothing. Regulars lost 0.014 ± 0.005 on the exam.
#   - both: the effects add up, on all possessions games 0.009 ± 0.015 and 0.045 ± 0.026. The pair fails because lead does.
#   - Seen in the tables, not what the rule asked, so only a lead to follow: with the lead taken out, players who beat their box
#     score were forecast better by both judges: 0.089 ± 0.032 and 0.103 ± 0.046 on close possessions, 0.057 ± 0.027 and
#     0.049 ± 0.042 on all. It is one group of seven.
MOST = 30
CLOSE = 5

# Stage 13, one more lever: "big leads" (leads.py), written down before its forecast was made. Stage 12 dropped the ratings with
# big leads taken out, but they forecast players who beat their box score better, one group of seven and noticed afterwards.
#   - Its forecast for 2026-27 is made only from seasons before it, saved in reference/levers/ and never remade. It is compared
#     with the model as it is now, starting points included. Nothing else differs.
#   - Only games from FRESH on count. Earlier games of this season are never scored for it. The first reading comes after WAIT
#     such games. Who is a regular, and how much he counts, also goes by those games alone, scaled up to a full season.
#   - The one reading that counts is at the end of the regular season. It earns its place if
#       1. on close-score possessions from FRESH on, players who beat their box score gain,
#       2. on close-score possessions since 2015-16, these included, their gain is larger than BAR margins of error, and
#       3. on all possessions from FRESH on, neither regulars nor game margins get worse by more than one margin of error.
#     Then it is used for everyone, not only for the players it helps.
#   - What to expect: only about 20 such players a season, so one season can easily point the wrong way. The second part mostly
#     repeats what is known already (0.089 ± 0.032 and 0.103 ± 0.046), so the first is the real test, and a pass is still
#     modest evidence. A known cost is that close-score game margins got worse in stage 12, by 0.019 ± 0.006 and 0.009 ± 0.008.
WAIT = 100

# Stage 14, ideas from three other pieces of work (lessons.py), written down before any of them was run on our forecasts:
#   COOPER    Nate Silver and Joseph George's college ratings, https://www.natesilver.net/p/a-guide-to-cooper-and-sbpm
#   Berry     George Berry on a WNBA model, https://georgeberry.substack.com/p/lessons-from-building-a-good-wnba
#   DataDunk  on shot models that don't ask who defended,
#             https://datadunknba.substack.com/i/202201103/gap-1-they-treat-every-defender-as-the-same-person
# First we measured what each could gain on what our forecast still gets wrong, over 2014-15 to 2022-23. Dropped there, with no
# room to gain: a home edge of its own for recent seasons or for a team, pace, a width of its own for each game, faster growth
# for tall or busy young players, a team's leftover carrying over to next season (0.09 ± 0.06), and pulling the whole forecast
# in (its spread is right: 1.01 ± 0.02).
# Tested, each on its own against the model with the settings of 2023-24 in every season:
#   joint      box-score weights and what they miss about each player are fitted together, not one after the other (Berry)
#   fewer      without the on-court defensive evidence, and without every fact that didn't help in earlier seasons (Berry)
#   pairs      scorers and defenders rated against each other from who guarded whom (DataDunk)
#   calm       points saved, with threes counted at what the shooter usually makes (DataDunk; the shooting-luck ledger of COOPER)
#   kinds      points saved split into the shots, free throws and turnovers of the men he guarded (DataDunk)
#   credit     a possession counts more for the defender on the busiest scorer, less for the others; full and half (DataDunk)
#   team       a team's common share is set apart before its players are rated, held to zero hard or less hard (COOPER)
#   lopsided   possessions count less the more a game is decided, or not at all past 99% (COOPER)
#   unsure     during the season, a player we have seen less of moves faster (COOPER)
# The rule:
#   1. Over FORECAST regulars gain more than BAR margins of error, and neither outliers nor game margins get worse by more than one.
#   2. On the exam seasons none of the three gets worse.
#   With this many tries one or two in a hundred would pass by luck each time, so a pass also has to
#   3. do no worse than now next to the closing odds, and
#   4. beat its own fake: the same idea with the players shuffled.
#   `unsure` is judged the way stage 10 was. If several pass, they are tested together.
# As a check on the rule itself, FAKES made-up facts about players, pure noise that stays with a player, go through 1 and 2.
FAKES = 40
# Round two, written after round one and before any of it was run. In round one nothing passed. `pairs` came closest: regulars
# 0.007 ± 0.016 on FORECAST, 0.049 ± 0.019 on the exam seasons. It is three facts at once, and who guarded whom is only known
# from 2017-18 on, so half of FORECAST can't show what it is worth. Round two takes it apart and tries to make it steadier:
#   faced      today's two matchup facts, plus how good the defenders were who guarded him
#   better     the men he guards and the points he saves, rated together, without `faced`
#   pairs, years    all three, rated from this season and the ones before it, each season counting half as much as the next
# Same rule. The exam seasons have now been seen for this idea, so nothing from round two goes into the model on past seasons
# alone, pass or not. The best of `pairs` and these three by regulars over 2018-19 to 2025-26 together, if it gains more than
# BAR margins of error there, beats its shuffled fakes and is no worse next to the closing odds, is followed through 2026-27
# as a lever, scored only on games from FRESH on.
# A correction, made after both rounds had been run once: `pairs`, `faced`, `better` and `years` were measured from 0 and not from
# the league's average, so a player's number also grew with his playing time. The numbers above are from before that. All four
# were run again with it fixed, and only the second run counts. The rule is the same.
# Outcome of round two: with it fixed the gain is gone. `pairs` gains regulars -0.000 ± 0.009 on FORECAST and 0.014 ± 0.011 on the
# exam seasons, and 0.005 ± 0.009 since 2018-19. What had looked like better defense numbers was mostly playing time.
# Round three, the last, written before it was run: is playing time itself worth a fact? COOPER leans on minutes where it has
# little else. Two versions, each one more fact per player beside those we have, against the league's average that season:
#   trusted    possessions per game he played in
#   played     possessions over the whole season (or half), so missing games counts against him
# Same rule as round one, 1 to 4, and for its fakes the same numbers go to the wrong players. This idea came from an accident
# on the exam seasons, so they are no clean test of it. A pass would make it a lever for 2026-27, not a part of the model.
# Outcome of stage 14: nothing passed, so the model is as it was. Every number is in docs/stages.md. The nearest:
#   - trusted 0.033 ± 0.019 and played 0.034 ± 0.015 on FORECAST, but both lose 0.019 ± 0.026 on the exam seasons.
#   - unsure 0.006 ± 0.007 and 0.022 ± 0.010, no group worse, but far from BAR on FORECAST.
#   - None of the FAKES made-up facts passed. The best gained regulars 0.005.
UNSEEN = 5000                   # `unsure`: possessions before the season after which a player's extra looseness is half gone
UNSURE = (.5, 1, 3)             # and how much looser to try, chosen for each season from the seasons before it
MARGIN = 13.5                   # how far final margins stray from their forecast, for the chance that a lead holds

# Stage 15, ideas from how DARKO forgets, by its creator Kostya Medvedovsky (https://www.darko.app/research/how-darko-forgets),
# in gradients.py. Written down before any of it was run on our forecasts. The page gives ideas and few numbers, so how each is
# built, and every number below, is our own. Its boosted trees are LightGBM's; ours is a small learner of the same kind.
# First, the room for each was measured on what our forecast still gets wrong, over 2014-15 to 2022-23:
#   - Dropped there: time off (players back after a season or more away miss by -0.20 ± 0.28, so we don't sell them short), and
#     one overall trend per player (it could take 0.001 off a miss of 3.45 at the very most).
#   - Seen there, so FORECAST is no clean test of `young` and `stars`: players of 21 and under beat their forecast by 2.0 ± 0.6
#     (28 player-seasons), and the second best scorer on the floor adds less than his rating.
#   - Tried in earlier stages: a memory for each stat (6), movers (4), lopsided games (14), recent weeks (10), unsure (14).
# Tested, each on its own against the model with the settings of 2023-24 in every season, as in stage 14:
#   Speed and acceleration, one of each for all 13 stats:
#     speed, seasons    how much each stat changed from the season before last to the last one
#     both, seasons     that, and how much the change itself changed
#     speed, days       his level with a half-life of 120 days minus his level with 480
#     both, days        that, and (30 minus 120) minus (120 minus 480)
#   Boosted trees, which learn from what our forecast missed in earlier seasons, 3 questions deep:
#     trees             on our rating, age, height, draft slot, experience, new team, and each stat's level, speeds, accelerations
#     trees, levels     the same without speed and acceleration
#     trees, chosen     only the facts that beat shuffled copies of the facts in the seasons before (the idea of Boruta, which DARKO uses)
#     trees, alone      without our rating: the facts have to do it all. A comparison, not a candidate
#   Forgetting:
#     days              box scores fade by the day at the rate we use now, 0.2 a year, so spring counts more than fall
#     days, two rates   shots, free throws and assists with a half-life of 120 days, the rest 240, as measured above
#     young             a year under 22 has a worth of its own, beside the one for years under 27
#   Lineups:
#     stars             the best, second and worst man on the floor on each end have a worth of their own
# Gaps without games count as at most GAP_DAYS on the clock of the `days` speeds. The pull on speeds (SPEED_PULL) and the number of
# trees (TREES) are chosen for each season from the seasons before it.
# The rule is stage 14's: 1. regulars gain more than BAR margins of error over FORECAST, neither outliers nor game margins worse by
# more than one; 2. none of the three worse on the exam seasons; 3. no worse next to the closing odds; 4. better than the same with
# players shuffled. The exam seasons have now judged many ideas, so a pass is looked at by hand and not switched on by itself.
# Outcome: none passed part 1, so nothing changed and parts 3 and 4 weren't needed. Speed and acceleration made regulars worse in
# both spans, all four ways. The table is in docs/stages.md. `days` was closest to harmless (-0.001 ± 0.010, exam 0.018 ± 0.013).
SPEED_PULL = (1e5, 4e5, 1.6e6)  # on columns with a spread of 1
MEMORY = (30, 120, 480)         # half-lives in days
GAP_DAYS = 30
TREES = (25, 50, 100, 200, 400)
TREE_STEP, TREE_DEPTH = .05, 3
TREE_LEAF = 100000              # possessions a leaf needs, and
TREE_PULL = 50000               # possessions of a player without a miss that every leaf is mixed with

# Stage 16, playing time (playing.py), and stage 17, simulations (simulate.py). Neither touches the ratings. Written down before
# anything below was run. The designs are our own.
# Stage 16. Who plays tonight, and how much? Until now the blind forecast expects the players of the last game again (odds.blind).
# The new one knows, for everyone a team has had in a box score and who hasn't turned up elsewhere since:
#   minutes    his average when he plays, last season's counted as USUAL games, recent games counting more (half-life from WANE)
#   chance     that he plays, 1 to 64 team games from now (AHEAD), from whether he played lately, how many games in a row he has
#              missed and why, his usual minutes, back-to-backs and how far along the season is, through a bell curve
# Everything for a season is learned from the seasons before it. Someone's first game for a team can't be seen coming.
# Known beforehand: knowing exactly who played is worth 0.0048 of Brier score over the blind forecast, so that is about all there is to gain.
# It replaces the blind forecast if
#   1. over FORECAST the typical miss on players' minutes and the typical miss on game margins both fall by more than BAR margins of error,
#   2. neither gets worse on the exam seasons, and
#   3. its Brier score over 2021-22 to 2025-26 is no worse than the blind forecast's.
# Stage 17. The rest of a season is played out SIMS times from the start of the weeks in SEASON_FROM, with the ratings as of then:
#   - each man plays or not by his chance for that game. Absences last: his luck in one game carries over to the next (LASTING)
#   - each team is off by a fixed amount for the rest of the season (OFF_BY), and every game has luck of its own
#   LASTING and OFF_BY are chosen for each season from the seasons before it.
# Judged on how many games each team wins from then on, over all four weeks together:
#   1. over FORECAST the typical miss is more than BAR margins of error smaller than from each team's average margin so far (pulled
#      toward zero by an amount learned earlier, with the same home edge and schedule), and it is no worse on the exam seasons.
#   2. the 80% ranges hold between 75% and 85% of the time in both spans. A result on the edge of a range counts for the part of it inside.
#   If 1 fails, the simulations aren't used. If only 2 fails, they are, and it is said wherever a range is shown.
#   Also shown, without a rule: the same with the players of the last game all season, to see what stage 16 is worth here.
#   Trades, signings and returns of players who haven't played yet for a team this season aren't foreseen. 2019-20 is played on the
#   games that were in fact played.
# Outcome of stage 16: it passes and is in. Minutes 0.714 ± 0.019 closer over FORECAST and 0.909 ± 0.030 on the exam seasons, game
# margins 0.079 ± 0.024 and 0.084 ± 0.044, Brier score 0.0016 ± 0.0008 better.
# Outcome of stage 17: part 1 passes, 0.99 ± 0.18 wins closer over FORECAST and 0.34 ± 0.30 on the exam seasons. Part 2 fails: the 80%
# ranges held 79.6% over FORECAST but 70.0% on the exam seasons, so lately they are too narrow. The simulations are used, and that is
# said next to the ranges. A first run matched seasons with the wrong ratings when it chose LASTING and OFF_BY, and gave 86.1% and
# 81.9%. That was a bug, so only the second run counts. Nothing else about the test changed.
# Stage 18, checking the simulations (season_check.py). Written down before any of it was run, but after stage 17's results were known: the
# 80% ranges held 80% over FORECAST and 70% on the exam seasons. The ratings don't change, whatever comes out.
#   Is it built right?
#   1. In every run the wins add up to the games played. A second, plain version, written apart from the first, gives the same average
#      wins (within 0.3) and the same spread (within 5%).
#   2. Changing every result and box score after the starting day changes nothing in the forecast.
#   3. The season being played goes through the same code as the past seasons it was tested on, and gives the same answer from the same files.
#   4. Another set of 2,000 runs moves no team by more than 0.5 wins or 4 points of playoff chance.
#   Is it right about basketball? From the start of the weeks in SEASON_FROM, FORECAST and exam seasons together, because playoff
#   places are few. Margins of error come from redrawing whole seasons.
#   5. Win chances: the Brier score is better than with each team's margin so far in place of our strengths, and the chances are neither
#      too bold nor too timid: the slope of what happened on what we said is within BAR margins of error of 1.
#   6. Playoff chances: the same two questions. Until 2019-20 the first eight of each conference went, since then the first six and two
#      from the play-in games.
#   7. Players: the typical miss on minutes in the rest of the season is smaller than from his minutes per team game so far.
#   8. Ranges: the share that 50%, 80% and 90% ranges hold, by season. They hold if 80% is within BAR margins of error of what they held.
#   Whatever fails is said where it's shown, or fixed if it's a bug.
#   One fix for the ranges is tried, whether or not 8 passes: OFF_BY is chosen from FINER so that the ranges of the seasons before held closest to
#   80%, in place of the best score. It's used if over all seasons together the ranges hold between 75% and 85%, closer to 80% than now,
#   and the score (crps) is no worse by more than its margin of error. The exam seasons were seen before this, so it can't be a clean
#   pass: that takes 2026-27.
# Outcome: 1, 2, 3, 5, 6, 7 and 8 hold. An independent version, written by another agent from reference/spec.md alone, gave the same average
# wins within 0.06 a team on average and the same spread within 2.1%. Win chances: Brier score 0.2193 against 0.2245 (gain 0.0052 ± 0.0010), slope
# 0.93 ± 0.04. Playoffs: 0.1157 against 0.1390 (0.0233 ± 0.0048), slope 0.94 ± 0.06. Minutes: a miss of 353 against 406 (53 ± 4).
# Ranges: 80% held 77.0% ± 2.5%, 50% held 46.2% and 90% held 87.5%. 4 failed: twenty sets of 2,000 runs were up to 0.85 wins and 6 points
# apart. The season being played gets 10,000 runs since.
# The fix passed by the letter and is NOT used, against the rule as written: the ranges held 77.6% instead of 77.0%, and it sets OFF_BY to 2.5
# this season where the best score sets 3, so it would make ranges narrower when the worry is that they are too narrow. With 3 in
# every season they'd have held 82.7%, and 76.7% on the exam seasons, but that is looking back.
WANE = (5, 10, 20, 40, 1000)    # his own games
AHEAD = (1, 2, 4, 8, 16, 32, 64)    # team games from now. In between, by the logarithm
SEASON_FROM = (2, 6, 10, 15)    # weeks into the season
SIMS = 2000
LASTING = (.8, .9, .95, .98)
OFF_BY = (0., 1., 2., 3., 4.)   # points per game

# Stage 19, grading the live model (grade.py) and alarms for when it drifts (alarms.py). Written down before any alarm was computed
# and before this season was scored with it. Nothing here changes a rating.
# What was known before: past seasons' average miss at home and its size by season, printed while lining up files (2020-21, played
# mostly without fans, stood out at 1.8 points), and everything in the notebook.
# Two records, never mixed:
#   saved      forecasts written to the `results` branch before the games. The last one made before noon in New York on the day of the
#              game counts, so none can know a result. Only these are proof.
#   replayed   every game of the season forecast again with the ratings at the start of its week, as past seasons were tested. The
#              alarms watch these, because their limits come from past seasons forecast the same way.
# Four alarms, each a CUSUM (https://en.wikipedia.org/wiki/CUSUM): a sum that grows when misses keep leaning one way, and rings past a limit.
# r is (real margin - forecast) / the usual miss, learned from the seasons before.
#   misses     r squared, less 1: are misses getting bigger? Upward only
#   home       r: is the home edge off?
#   bold       r times the forecast without its home edge, over that forecast's usual size: are forecasts too bold or too timid?
#   scoring    points per 100 possessions in a game, against the season's first SETTLE days and the usual climb since: has the game changed?
# SLACK is what each sum forgives per game, half of the change it should find: misses 12% bigger (r squared up .25), a home edge 2 points
# off, forecasts a quarter too bold, scoring 2 points off.
# Limits: 2015-16 to 2022-23 with each season's own drift taken out, whole weeks drawn again into FAKE_SEASONS seasons. Each limit is
# passed in 1 season in 40, so all four together ring for nothing in about 1 season in 10. Home leaves out 2020-21, and 2019-20 after
# March, when there were no fans.
# Tests, once the limits are set:
#   1. Faults planted a quarter into those fake seasons have to be found before the end in at least 80% of them: misses 15% bigger, a home edge
#      3 points off, forecasts whose slope is .7, scoring 3 points lower, and the forecasts handed to the wrong games (any alarm).
#   2. Seasons as they were: the alarms may ring in at most 2 of the 11 from 2015-16 to 2025-26, not counting two known changes, the
#      home edge in 2020-21 and scoring in 2023-24, when fouls were called less from February on. Those two should ring.
#   An alarm that fails 1 for its own fault isn't used. If 2 fails, the alarms are shown, with how often they rang.
# An alarm means: look. First at the data, then at the league. It never changes the model by itself, and neither does a season of silence.
# Outcome of the first version: test 1 passed (every planted fault found in 96% to 100% of made-up seasons, 11% of quiet ones rang), and
# test 2 failed badly: 8 of 11 real seasons rang without a known reason, misses in 6 and scoring in 3 of them.
# Why: real seasons differ from one another by more than the made-up ones did. Misses have been bigger since 2020-21 than in the years
# before, and scoring climbs 1 point in some seasons and 5 in others. With each season's own drift taken out, the limits took that for a fault.
# Changed after seeing that, written down before running it, and before this season was scored:
#   - the usual miss comes from the last YARDSTICK seasons, not all of them
#   - every made-up season gets an ordinary difference of its own in all four: how big misses are, the home edge, how bold forecasts are
#     and how scoring climbs, as large as those seen from 2015-16 to 2022-23 once luck is taken out
# The tests, planted faults, slack and seasons stay the same, and there is no third version: an alarm that now fails test 1 is dropped.
# The real seasons were seen before this change, so passing test 2 now is a check, not proof. 2026-27 is the first clean season.
# Outcome of the second version: `home` finds its fault in 99.8% of made-up seasons and `scoring` in 83.6%, so both are used. `misses` (59%)
# and `bold` (50%) fail test 1 and are dropped: they are shown, but never ring. The two that are left ring for nothing in 4% of quiet
# seasons. They can't see forecasts handed to the wrong games (4%), which the dropped ones could: compare the grades with the plain
# forecasts for that. Test 2 fails by one: scoring rang without a known reason in 2021-22, 2024-25 and 2025-26, where the rule allows 2
# seasons. Both known changes rang. So whoever sees the scoring alarm should know it rang in 4 of 11 past seasons, once for a known change.
# A bug was fixed between two runs of the second version: 2020-21 had no games with fans to measure, which set the ordinary difference in
# the home edge to 0. Its limit went from 41.6 to 53.5, and 2025-26 stopped ringing for it. Nothing else changed.
YARDSTICK = 3
SETTLE = 28                     # days
SLACK = {"misses": .125, "home": .075, "bold": .06, "scoring": .12}
FAKE_SEASONS = 4000
PLANTED = {"misses": 1.15, "home": -3., "bold": .7, "scoring": -3.}

# Stage 20, the league's injury reports (injuries.py). Written down before any forecast was made with them. Playing time only: no
# rating changes, and nothing is switched on this season whatever comes out. The design is our own.
# What was known before: stage 16's results, that knowing exactly who played was worth 0.0048 of Brier score over the old blind forecast
# and stage 16 found a third of that, and from a look at about 20 reports: the first is from 2018-12-17, morning ones exist only
# since 2021-22 (and on a few days before), the day's last one comes out at 8:30 pm, and teams on the second night of a
# back-to-back have often NOT YET SUBMITTED theirs in the morning.
# Which report counts: the last one stamped CUTOFF or earlier in New York on the day of the game, back to 5 pm the day before. That is
#   before noon, when forecasts have to be made, and before the daily job starts at 11:17. The file's own date on the league's server has
#   to be before noon too, or the report isn't used. If a team hasn't submitted, or its game isn't on the report, stage 16's forecast stays.
# Two steps, each on top of what was kept before it:
#   listed   the chance to play. Every player of a team that has submitted is in one of seven groups: out, out with the G League, doubtful,
#            questionable, probable, available, or not listed. Not listed: stage 16's facts, weighed again on such players alone. The others: a
#            number for the group, and how much stage 16's chance still counts there. A group seen fewer than SEEN times keeps stage 16's
#   limits   his minutes if he plays: his usual ones times a number for his group, the ratio of minutes played to usual minutes
# Everything for a season is learned from the seasons before it that have reports, so the first one forecast is 2019-20, from half of
# 2018-19. There is nothing to tune. All seven groups, both steps and the cutoff are used as written here, for everyone.
# Judged like stage 16, over all games of a season, with or without a report. `listed` passes if
#   1. over 2019-20 to 2022-23 (REPORTED) the typical miss on players' minutes and the typical miss on game margins both fall by more than BAR
#      margins of error against stage 16,
#   2. neither gets worse on the exam seasons, and
#   3. its Brier score over 2021-22 to 2025-26 is no worse.
# `limits` passes if, against `listed` (or stage 16 if that failed), minutes gain more than BAR margins of error over REPORTED, game margins
# get no worse by more than one, and neither gets worse on the exam seasons.
# Known weak spots: until 2020-21 most reports are from the night before, so what is learned for 2021-22 comes from older news than it is used
# on. The exam seasons were seen by stage 16, but not with reports.
# For information, with no say: every season apart, the seven groups (how often we said they play and how often they did), games
# with a morning report only, and 2026-27 so far, which stage 16 was never tuned on.
# A pass means: ready to be switched on for a later season, if Jeff wants it.
# Outcome: `listed` fails, so stage 16 stays as it is. Players' minutes gain a lot, 0.744 ± 0.025 over REPORTED and 0.865 ± 0.033 on the exam
# seasons, but game margins gain 0.053 ± 0.034 over REPORTED, 1.6 margins of error where the rule asks for two. On the exam seasons they gain
# 0.070 ± 0.044, and the Brier score is 0.0015 ± 0.0008 better. `limits`, on top of stage 16, passes: minutes 0.064 ± 0.003 and 0.105 ± 0.004.
# But it only stands in for `listed`: on top of that it gains nothing (-0.002 ± 0.002). Nothing is switched on.
# Two corrections to the code, both made after a first look at the scores. `limits` had been tried on top of the failed `listed` and not of
# stage 16, as the rule says. And a review found five mistakes in reading the reports, mainly teams with nobody to list taken for teams
# without a report, about 240 team games. `listed` had 0.741 ± 0.025 and 0.053 ± 0.035 before them. No verdict changed.
# The retest, written down on 2026-12-24 after Jeff chose to test once more. It runs once, when the regular season of 2026-27 is over.
#   - Only `listed`, against stage 16, with the same code, groups, cutoff and judge. What it learns for 2026-27 comes from the seasons before.
#     `limits` is dropped: it adds nothing on top.
#   - Clean games are those from RETEST_FROM on. The 436 before were scored on 2026-12-24, so they are shown but have no say in part 1.
#   - It passes if
#       1. over the clean games minutes gain more than BAR margins of error, and neither game margins nor the Brier score get worse, and
#       2. over 2019-20 to 2026-27 together, clean games only for the last, game margins gain more than BAR margins of error.
#   - Known beforehand: part 2 stands at 0.061 ± 0.028 without the new games, so it would pass today, and part 1 is the real test. One season
#     moves margins by about 0.08 either way from luck alone. An idea worth nothing would still pass part 1's margins about half the time, and
#     one worth 0.06 would fail them about one time in four. So a pass is modest evidence.
#   - A pass means it can be switched on for 2027-28, if Jeff says so then. A fail means it is dropped. There is no third test.
#   - Coded on 2026-12-25, before any clean game was played. Chances for 2026-27 are learned from all seasons before it, as for the past ones.
RETEST_FROM = "2026-12-24"

# Stage 22, players who are out for the season (ruled_out.py). Written down before any forecast was made with it. It only touches the
# simulations of stage 17: no rating changes, and it is kept apart from stage 20's retest. The design is our own. Jeff asked for it.
# What was known before: stage 21, where Orlando's chance fell from 87% to 79% this season without a man who is out for the year, and
# from a count of what the reports say about knees and Achilles tendons, without looking at who came back.
# The league's reports never say "out for the season". A public archive of injuries does (Pro Sports Transactions), but it writes that next to the
# day someone was first hurt, also when it was decided weeks later. That is knowing the future, so it isn't used. What is left is the
# diagnosis. Someone is out for the season from the day a report that counts (stage 20's, before noon) lists him as out with
#   - a hurt ACL, whatever the words, unless it is only a sprain, sore, or being managed (MILD), or
#   - an Achilles tendon that is torn or ruptured, or was repaired or operated on (TORN),
# if he has played this season before that day. Whoever hasn't may be coming back from last year's injury. If he plays again, it is off.
# From then on he gets no minutes in the simulations and his team's others share them. Nothing is learned or tuned.
# Judged from the start of the weeks in SEASON_FROM, 2018-19 to 2025-26, exam seasons included because nothing is chosen, every season with the
# settings of the season being played. Same random numbers with and without. It passes if
#   1. at most 1 in 20 of them play again in that regular season,
#   2. the typical miss on wins in the rest of the season, over the teams that have such a man, falls by more than BAR margins of error, and
#   3. the Brier score of playoff chances, over all teams, is no worse.
# If only 2 fails, with a gain between one and BAR margins of error, it is watched for another year. Otherwise it is dropped.
# Few men will qualify, so 2 may fail for lack of cases. To tell that apart from an idea worth nothing, one ceiling is shown, with no say:
# the same for everyone who missed his team's latest game hurt and never played again that season, whoever knew. That is about the most any list of injuries could do.
# Correction to the ceiling, after a first look at the scores: it now takes everyone who missed that game for whatever reason, because players who
# are out for long often drop off the box score and it had caught only 9 of the 38 who were ruled out. It had shown a gain of 0.097 ± 0.125 wins.
# Outcome: dropped. None of the 32 men ruled out played again that season, but the 42 teams that had one get -0.002 ± 0.110 wins closer, and
# playoff chances 0.00014 ± 0.00021. The ceiling is 0.052 ± 0.068 wins and 0.00106 ± 0.00063. A review found that reasons on several lines had been
# read cut off, missing 4 of the 32. Before that it was 0.011 ± 0.120 wins, with the same verdict.
TORN, MILD = r"tear|torn|rupture|repair|surg", r"sprain|sore|manage"
MAY_RETURN = 1 / 20
REPORTED = range(2019, 2023)
CUTOFF = 11                     # o'clock in New York
SEEN = 50
