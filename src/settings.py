"""The model's settings, and the numbers its tests share. Seasons are named by the year they start.

What each stage tried, the rule it was judged by and the outcome are in docs/stages.md. Stages that needed no setting of their
own, or whose settings went with a dropped idea, aren't listed. "Ours" means our own choice, not tuned.
"""

TUNE = range(2012, 2015)        # settings are picked here
FORECAST = range(2015, 2023)    # next-season forecasts are compared here while we build
EXAM = range(2023, 2026)        # not forecast or looked at until stage 5
TRACKED = 2026                  # the season being played. It moves every fall
LAST = TRACKED - 1              # the last finished season. Everything learned for the season being played goes up to here
BAR = 2                         # a new idea has to gain more than this many margins of error (stage 9)

# Stage 2. Picked by tune.py (commit `def6f00`): rate players on half of a season, score the ratings on the other half
RAPM = (2000, 2000)             # pull toward average: offense, defense
BOX_PAD = 300                   # possessions of average play added to every box-score line
BLEND = (8000, 4000)            # pull toward the box rating: offense, defense
REGULAR = 4000                  # possessions, offense plus defense: about 1,000 minutes. Ours
OUTLIERS = 0.10                 # the most extreme tenth on each side

# Stage 3
SHOT_PAD = {"3": 300, "F": 25}  # attempts at the league rate added to a shooter's record: best guess of his next season on TUNE

# Stage 5
IN_RANGE = (.75, .85)           # the share of regulars that should land inside their 80% range

# Next to DARKO
DARKO = range(2015, 2026)       # the seasons we have its ratings for

# Stage 6
ROLE_WIDTH = 15                 # possessions run per 100, above or below the league, that count as a full creator or finisher. Ours
# How much a stat still counts for each season it is older: .35 means 35% as much. From fades.py (commit `def6f00`), rounded
FADES = {"ast": .35, "tov": .35, "pf": .35, "orb": .5, "drb": .5, "blk": .5, "stl": .65}

# Levers: built but switched off, and followed through 2026-27
LEVERS = {"position and role": dict(shape=3e6), "tracking data": dict(tracking=1e7), "own fading rates": dict(fades="other"), "own carry-over": dict(split=True)}
JOINED = "starting points"      # in the model already (stage 7), and followed next to them
SWITCHED_ON = ()                # names from LEVERS to use in the model. Only change it in the fall, together with TRACKED: a season's forecast is saved with it

# Stage 7
NEWCOMER = 2000                 # possessions before a newcomer is judged: about 500 minutes. Ours

# Stage 8
RANGE = .80

# Stage 10
FRESH = "2026-12-23"            # games from this day on had not been played when the rule was written

# Stage 11
USUAL = 5                       # a player's usual minutes start from last season's average, counted as this many games. Ours
BENCH = 12                      # expected minutes below which "ours" leaves a man out. Ours
DEBUT = 10.0                    # minutes expected of someone we have never seen play. Ours

# Stage 12
MOST = 30                       # points of lead, either way, after which more doesn't count
CLOSE = 5                       # a close score: at most this many points either way

# Stage 13, big leads
WAIT = 100                      # games from FRESH on before the first reading

# Stage 14
MARGIN = 13.5                   # how far final margins stray from their forecast, for the chance that a lead holds

# Stage 16
WANE = (5, 10, 20, 40, 1000)    # half-lives of minutes to choose from, in his own games
AHEAD = (1, 2, 4, 8, 16, 32, 64)    # team games from now. In between, by the logarithm

# Stages 17 and 18
SEASON_FROM = (2, 6, 10, 15)    # weeks into the season
SIMS = 2000
LASTING = (.8, .9, .95, .98)    # to choose from: how much of a man's luck carries over to the next game
OFF_BY = (0., 1., 2., 3., 4.)   # to choose from: how far off a team can be all season, in points per game

# Stage 19
YARDSTICK = 3                   # the usual miss comes from this many seasons
SETTLE = 28                     # days at the start of a season that scoring is measured against
SLACK = {"misses": .125, "home": .075, "bold": .06, "scoring": .12}     # what each sum forgives per game: half of the change it should find
FAKE_SEASONS = 4000
PLANTED = {"misses": 1.15, "home": -3., "bold": .7, "scoring": -3.}     # faults the alarms have to find

# Stage 20
REPORTED = range(2019, 2023)    # the seasons with reports to judge on, before the exam's
CUTOFF = 11                     # o'clock in New York, the latest a report may be stamped
SEEN = 50                       # times a group has to be seen before it says anything
RETEST_FROM = "2026-12-24"      # the retest counts games from this day on
