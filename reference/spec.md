# Spec: an NBA forecast of next season, in points per 100 possessions

Goal: for target seasons T = 2023 and T = 2025, produce (a) for every player who appears in season T's usable possessions, an
offense and a defense number, and (b) the forecast points for every usable possession of season T.
Seasons are named by start year; data starts in 2012. Nothing from season T itself may be used except: who was on the floor in
each possession, who had the ball, who was home, and players' bio facts (birthdate, height, draft slot).

## Inputs, under /Users/jeffreysu/Code/nba-model/data
- built/{y}/possessions.parquet: one row per possession (the row number is the possession id). game, off, def (team ids), pts, tech,
  garbage, heave (true/false), o1..o5 and d1..d5 (player ids on offense and defense).
- built/{y}/games.parquet: game, home, away.
- built/{y}/plays.parquet: possession, kind, player, good. Kinds: R rim shot, M other two, 3 three, F free throw, O offensive
  rebound, T turnover. In the order they happened.
- raw/{y}/box.csv: the league's player box scores, one row per player and game. Regular season is season_type_id == 2.
- raw/{y}/roster.csv: player_id, birth_date like "OCT 01, 1990". raw/{y}/bio.parquet: player_id, season_type, age,
  player_height_inches, draft_number.
- raw/{y}/matchups/matchups.csv (2017 on): game_id, person_id (the scorer), matchups_person_id (the defender),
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
