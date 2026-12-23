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
TRACKED = 2026                  # the season with tracked gravity to learn from. Not an exam season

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
