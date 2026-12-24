# Spec: an NBA forecast of next season, in points per 100 possessions

Goal: for target seasons T = 2023 and T = 2025, produce (a) for every player who appears in season T's usable possessions, an
offense and a defense number, and (b) the forecast points for every usable possession of season T.
Seasons are named by start year; data starts in 2012. Nothing from season T itself may be used except: who was on the floor in
each possession, who had the ball, who was home, and players' bio facts (birthdate, height, draft slot).

## Inputs, under `data/`
- built/{y}/possessions.parquet: one row per possession (the row number is the possession id). game, off, def (team ids), pts, tech,
  garbage, heave (true/false), o1..o5 and d1..d5 (player ids on offense and defense).
- built/{y}/games.parquet: game, home, away.
- built/{y}/plays.parquet: possession, kind, player, good. Kinds: R rim shot, M other two, 3 three, F free throw, O offensive
  rebound, T turnover. In the order they happened.
- raw/{y}/box.csv: the league's player box scores, one row per player and game. Regular season is season_type_id == 2.
- raw/{y}/roster.csv: player_id, birth_date like "OCT 01, 1990". raw/{y}/bio.parquet: player_id, season_type, age,
  player_height_inches, draft_number.
- raw/{y}/matchups/matchups.parquet (2017 on): game_id, person_id (the scorer), matchups_person_id (the defender),
  partial_possessions, player_points.

## Usable possessions
Not tech, not garbage, not heave. Points are times 100. "Home" is +1 if the team with the ball is at home, else -1.
Halves: number the season's games (those with a usable possession) 0,1,2.. by sorted game id; even = half 0, odd = half 1.

## Step 1: facts per player, for a full season or for one half of it
a) 13 box-score stats: twos made, twos missed, threes made, threes missed, free throws made, free throws missed, offensive rebounds,
   defensive rebounds, assists, steals, blocks, turnovers, personal fouls. Totals over the games in that half (or both). Possessions for these: every
   non-tech possession (garbage and heaves included) he was on the floor for, offense plus defense, divided by 2. Take away what the
   league's average rate that season (or half) would give him in his possessions, then divide by (possessions + 300), times 100.
b) 5 on-court defense numbers. For each usable possession count R, 3, F, T, O (all F attempts, made or not), times 100. For each of the five, ridge regression over usable
   possessions on: a constant, home, +1 for each offensive player, -1 for each defender. Constant and home are not penalized; every
   player column has penalty 32000 (16000 when using half a season). Keep each player's defense coefficient.
c) 2 matchup numbers, from matchup rows whose game is in the season's game list (and half). A scorer's usual rate = (his points + 300 x league points per
   matchup possession) / (his possessions + 300) x 100, all within the same rows. For a defender: expect = sum over his rows of scorer's usual rate x possessions / 100; level = total expect / total possessions over all rows. tough = (expect - level x his possessions) / (his possessions + 300) x 100.
   saved = (expect - points he allowed) / (his possessions + 300) x 100. 0 for seasons without the file, and for players not in it.
So 20 facts.

## Step 2: shooting luck, per possession
For threes and for free throws separately, using all plays of that kind in the season (or half; plays in unusable possessions count too): a shooter's
usual accuracy = (made + pad x league accuracy) / (tried + pad), where made/tried add up all EARLIER seasons in the data in full plus the
season (or half) at hand, the league accuracy is over that same pool, and pad is 300 for threes, 25 for free throws. Each attempt shifts its possession's points by
(usual accuracy - made or not) x value, where value for a free throw is 1, and for a three is 3 minus the average points scored later in the same possession after a missed three
(over that same season or half). Times 100. Points worth: R and M 2, 3 is 3, F is 1.
Two adjusted targets: for offense, points + 0.5 x luck. For defense, points + 1.0 x luck.

## Step 3: what each fact is worth, as known after season S
For every season t <= S and each half h: explain half h's possessions by the facts computed from the OTHER half. Columns: the sum of each fact
over the five offensive players (20), and minus the sum over the five defenders (20). Remove a constant and home, separately for each season-half. Pool all
season-halves into one ridge regression with penalty 1 on every column. Do it for both targets: keep the 20 offense worths from the offense target's
regression and the 20 defense worths from the defense target's.

## Step 4: ratings after season S
Part one, "stats": his 13 box-score stats over seasons t <= S, each season's totals against that season's league, weighted 0.2^(S-t), divided by (possessions weighted the same way + 300), times 100.
The other 7 facts are averaged over seasons with weights 0.2^(S-t) x his possessions in (a), with no padding. Times the worths of step 3 (as known after S).
Part two, "extra": one regression over all seasons t <= S, one offense and one defense number per player (the same in every season),
each season's usable possessions weighted 0.8^(S-t), constant and home removed season by season. The target is what is left after taking out the
prediction of that season's own full-season facts times the worths (as known after S) for all ten players. Pulled toward 0 with penalty 8000 on offense and 4000 on defense. Solve for both targets; keep offense from the offense target and defense from the defense target.
Rating = part one + part two. A player with no season before is "new": rating 0.

## Step 5: next season
For any season N, describe each player with what was known after N-1:
- his rating (offense, defense)
- new: 1 if he had no usable possession in the data before N
- years under 27 and years over 27 on February 1 of year N+1 (0 for new players; unknown birthdate counts as 27)
- three facts, slot, age, height, each multiplied by left = 500 / (500 + usable possessions before N, offense plus defense), plus a fourth column: left itself if he isn't new, 0 if new
  slot = 1 - ln(pick)/ln(61), 0 if undrafted or unknown (pick capped at 61). age = (exact age on Feb 1 - 22)/2, limited to -2..4, from birthdate; if there is none, the bio's whole-number age counted forward from the season he was first listed. height = (inches - 79)/3.5.
  Draft slot, height and bio age come from the first season (up to N) he appears in the bio file (regular-season rows). Unknown = 0.
Each has its own worth on offense (summed over five offensive players) and on defense (minus the sum over five defenders), plus one worth for home. 17 columns in all.
Learn the worths by regressing real points (x100, no luck adjustment) on these columns for every season N from 2013 to T-1 pooled, each season's columns and points centered on their own means. Penalty 30000 on the slot, age, height and "left" columns
only, none on the rest.
Forecast for T: the average points of season T-1's usable possessions + columns x worths.
A player's offense number = his row times the offense worths; defense likewise.

# Spec: the rest of a season

Goal: from the start of a week of season y, how many of its remaining games each team wins, and how often and how long each player plays.
Weeks start on Monday and week 0 holds the first regular-season game. "Before" means in games of earlier weeks. Only regular-season games count
(game ids 002...), and only games that were in fact played (both scores filled in). Given: every player's rating (points per 100 possessions) as
of that moment, the home edge, and numbers learned from earlier seasons.

## Inputs
- raw/{y}/schedule.parquet: game_id, game_date, home_team_id, away_team_id, home_pts, away_pts.
- raw/{y}/box.csv: everyone listed for a game: game_id, team_id, person_id, minutes ("34:12", blank or 0 if he didn't play), comment, season_type_id (2 is the regular season).
- Learned: the half-life H of minutes; for 1, 2, 4, 8, 16, 32 and 64 games ahead, 16 weights; L (how long absences last), Q (how far off a team can be), D (how far games stray).

## Who can play
A team's men are everyone it has had in a box score before whose latest box score (by day) was with this team.

## Usual minutes
Over the games a player got into this season, any team: (sum of minutes x 0.5^(k/H) + 5 x last) / (sum of 0.5^(k/H) + 5), where k counts back his own games
(0 for the latest) and `last` is his average minutes per game played last season, or 10 if he didn't play. With no games this season it's `last`. Only earlier days count.

## Chance to play
Go through the team's games before, in order, starting with the first that listed him, leaving out those that didn't list him while he belonged to another team. x is 1 if he played, else 0. There are c of them.
1. one: 1.  2. played: x in the latest.  3. few: average of x, weighted 0.8^(games back).  4. many: the same with 0.95 (both divided by the sum of the weights).  5. season: plain average of x.
6. run: ln(1 + games missed in a row up to now).  7-9. hurt, rest, away: 1 if he missed the latest and that is why. The reason comes from the
comment in capitals: coach if it has COACH or is empty; else away if it has SUSPEN, PERSONAL, TRADE, NOT WITH TEAM or G LEAGUE; else rest if it has REST; else hurt.
Away too if he isn't in the box score at all. Coach sets none of the three.
10. minutes: usual minutes / 48.  11. minutes x played.  12. new: 1 / (1 + c).  13. tired: 1 if the team played the day before the game asked about.
14. tired x minutes.  15. late: games the team has played before the game asked about / 82.  16. late x minutes.
z = facts x weights, for the number of team games ahead (1 is the next one), in a straight line between the two nearest columns of weights by the logarithm of games ahead, going no further than 64. The chance is the normal curve at z.

## One run
- Each player has luck u, a standard normal draw. From one team game to the next it becomes L u + sqrt(1 - L^2) x a new draw. He plays if u < z.
- Those who play get their usual minutes, scaled so the team's add up to 240. The team's strength is the sum of minutes / 48 x rating.
- Each team is off by one draw from a normal with spread Q for the whole run.
- Home wins if home strength - away strength + 2 x home edge + home off - away off + noise > 0. The noise is normal with variance D^2 - 2 Q^2 - (the variance over
  all runs of home strength - away strength in that game), and at least D^2 / 2.

## The season being played
- Games without a score are still to come. One dated before the latest result was postponed: it counts as played the day after that result. A finished game with no box score yet is left out of the playing times.
- Seeds go by share of games won, ties by lot. The first six of each conference are in. Seventh hosts eighth and the winner is in; the loser hosts the winner of ninth against tenth, and the winner is in.
  These games use the team's strength in its last game, the home edge and noise with spread D. A team with no games left is as strong as the men of its last game at their average minutes.
