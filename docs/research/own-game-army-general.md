# Can the general learn when to commit the army?

**Given the same inputs, `army_general_v6` always makes the same plan.**
Copying its wins supplies no comparison with another choice in the same
situation. **Three earlier trials found no reliable improvement from varying
army orders.** None tested sustained changes late in a full game against stock
BARb with commander deaths in the score.

*Try one controlled comparison before training.* For four minutes at a time,
randomly shift the plan for some players and record the draw. First check that
the army actually moves. Then check that the shift predicts a better result on
games the analysis has never seen. **V1 is a proposal.** Its first 96 games
would cost about five hours on the game host. A negative result could end the
experiment there.

## What placement might fix

The [v6 training audit](model-architecture-review.md) found **little further
improvement on early play and no independent score for late positions**. The
general learned late play only from winners. It predicts what share of each
class's metal belongs in each of 144 cells. Every 30 seconds and after events,
the player uses the 60-second prediction to assign units to cells. The order
budget can delay the move. **The 48 saved games logged inputs for 89,189
decisions, but no alternative plans.** The v6 trainer also lacks a way to
start from an earlier model and keep its answers close to that model's.

**In a 12-start audit, seven of ten draws held an army lead at 30:00. Four of
those seven lost it.** Third-tier units accounted for 77% of the final army
deficit in those four. In the three that kept a lead, artillery and defences
caused 80.7% of army losses. *Test when to commit against defences. Placement
alone cannot fix late production or delayed retreats.* Keep one build,
including the builder and retreat behaviour, throughout.

**Three earlier tests explain the choice of a longer, local comparison.**

- In 1,500 scenarios the older threat responder varied only its first answer.
  Players reversed 33% to 40% of unit orders within seven seconds. Holding
  orders for 15 seconds stopped reversals but left losses at twice BARb's.
- In 300 games against `BARbLimited`, pushing forward raised the share of the
  army on enemy ground from 15.1% to 17.6%. Fighting rose 19% at the same 0.63
  metal destroyed per metal lost. The shift cost 302 metal per block.
- In 48 games, varying one unit's decision gave a best estimated gain of 0.052
  with an interval from -0.029 to +0.135. It included no effect.

## Give the player time to carry out a different plan

*Enable the proposed `general_explore=blocks` only for data collection.* Keep
the opening unchanged for a 10:00 comparison. From 12:00 to 44:00, draw once
per player per four-minute block. Eight regular ticks allow time to cross
ground and fight. Apply the same draw after events too. Give each block a 50%
chance of keeping the unchanged plan as a control.

In each explored block draw five independent numbers from a bell curve centred
on zero with a standard deviation of one. Clip each to the range -2 to +2. Use
the same five shifts for raiders, assault units, artillery, anti-air, support
and naval units. Leave aircraft and scouts alone.

1. Move forward or back relative to the front.
2. Favour or avoid uncleared enemy starts and their neighbouring cells.
3. Move into or out of known tower range.
4. Approach or avoid the larger of the visible and remembered enemy forces in
   each cell.
5. Concentrate the existing plan in fewer cells or spread it out.

For the first four, scale the map values to a common spread and add each
weighted shift to the logarithm of each cell's share. A uniform map adds
nothing. The fifth scales the original log shares. Convert back to shares that
sum to one. *On saved inputs, set each strength so a one-unit shift moves the
prediction half a cell (512 map units) on average.*

**The strengths are set, and the shifts are less even than their average.**
The table gives how far each draw moves the 60-second prediction, in map
units, on 7,220 plans from 2,302 decisions of the 48 saved games between 12:00
and 44:00. Each number is the mean of the six classes' means.

| shift            | strength |    -2 |  -1 |  +1 |    +2 |
| ---------------- | -------: | ----: | --: | --: | ----: |
| forward          |     2.07 |   952 | 526 | 496 | 1,300 |
| uncleared starts |     2.43 |    74 |  76 | 513 | 2,147 |
| tower reach      |     1.53 |   416 | 300 | 721 | 1,546 |
| enemy force      |     1.04 |   332 | 267 | 757 | 1,479 |
| concentration    |    0.712 | 1,823 | 667 | 357 |   570 |

- *The plan rarely places anything near uncleared enemy starts.* A draw that
  avoids them changes nothing for 71% of the plans. The strength is therefore
  set by a draw of +1 alone. Averaging +1 with -1 gave 3.36, at which a draw
  of +2 moved the plan 3,449 map units. At 2.43 a draw of +2 still changes the
  largest cell in 58% of the plans.
- All five shifts together move the plan 1,308 map units on average, 1.3
  cells, and more than 3,137 for one plan in ten.
- The enemy starts and the enemy army fill few cells. Scaled to a common
  spread, those cells stand far above the rest, so a strong draw favours them
  steeply.

Record the seed, strengths and block length once. Log the block, control flag,
draw, inputs and resulting shares at every decision. In two test games,
reproduce each draw from seed, team and block. Require Python and the library
to agree within 0.0001, unchanged checks with exploration off, matching live
inputs and decisions within 50 ms.

## Score the fight and its effect on the game

Use [DuckDB SQL](../decisions/0022-compute-what-teams-knew-with-duckdb-sql.md)
to join ownership, deaths, extractor income and positions into one row per
player and block. Count fights near the player's army at five-second intervals
and around its structures anywhere through 60 seconds after the block. Keep
the three proposed score components separate.

Local fighting
: Subtract the player's metal lost from enemy metal destroyed by the side in
  that area. Give a finished extractor its cost plus two minutes of income.
  Divide by the player's starting army metal plus 2,000 and limit the result
  to -3 through +3 so large late fights cannot dominate.

Commanders
: Add one per enemy commander killed there and subtract one for losing the
  player's own. *This values a commander about as highly as a whole army.*

Team result
: Add twice the change in a forecast from the start to the end of the block.
  Score wins +1 and losses -1. At the time limit use the balance of surviving
  commanders between those extremes. Fit the forecast from time, map, faction,
  commanders, armies, third-tier units, extractors and income.

Subtract what the starting position alone predicts for that sum. Fit both
predictions on other starts so they cannot learn the result they score. On
explored blocks, estimate how each random shift changes the remainder with the
lead, tower coverage, uncleared bases and time. Limit the suggested shift to
1.5 in either direction, inside the range the player tried.

## How many games can distinguish a gain from luck?

**Eight players times eight blocks give at most 64 observations per game.**
For 96 complete games, expect 3,072 explored blocks. Players share battles, so
those blocks carry about as much information as 3,072 / 1.6 = 1,920
independent draws. Earlier trials measured factors of 1.3 to 1.7.

*For one direction, 96 games could detect about 0.067 standard deviations of
the block score, and 192 about 0.047.* These estimates assume 95% confidence
and an 80% chance of detecting an effect that large. They allow for clipping
the draws. Early endings reduce the sample. The earlier 302-metal cost was
about 0.18 standard deviations on its own measure.

*Before new games, assign pretend draws to the 48 saved games and recompute
the spread, dependence and game count.* Require metal totals within 2% of
`eval scoreboard` and a forecast that beats time, map and faction alone on
unseen starts. If either fails, repair scoring first.

## When to train and when to stop

1. **Test movement and score.** Play eight fresh seeds across three maps, two
   starting slots and both faction orders against stock BARb. Compare with
   control blocks. Measure how far army metal would have to move to match the
   control placement at block end. If the average is below a quarter cell,
   investigate how orders reach units before testing more plans.
2. **Check the estimated improvement on unseen seeds.** Require at least 0.05
   standard deviations per block when the draw agrees with the proposed shift,
   with the lower 95% bound above zero. Resample whole starts. If the interval
   lies within 0.03 of zero, stop and investigate survival in fights. If it
   crosses zero and extends above 0.05, add 96 starts once. Without a pass,
   leave v6 unchanged.
3. **Copy the improvement once.** Move v6's predictions a quarter cell on
   average in the estimated directions. Train only the 3,483 weights in the
   placement head, the output layer that predicts those revised 60-second
   shares for the six classes. This is distillation. Keep the rest fixed so
   team pings stay identical. Mix equal batches of human and bot positions.
   Penalize changes from v6 across all classes and times with the builder's
   starting penalty of 0.05 (a KL anchor).
4. **Check what changed.** Require identical ping outputs, passing library
   test vectors, at most 2% worse loss and distance on human games and a
   different top cell in at most 30% of bot decisions. If the model learns
   less than half the intended movement on unseen games, test training the
   last two processing blocks separately with a penalty on ping changes.

*Interleave 24 starts per model against stock BARb with exploration off.*
Require more commander kills, no fewer wins and at least 0.10 more metal
destroyed per metal lost with a positive lower 95% bound. Require no extra
extractor losses per threat, at least 95% of v6's standing metal at 20:00 and
decisions within 50 ms. If trade improves but commander kills or standing
metal fall, stop. The player may simply have avoided fights.

Only a pass warrants 48 stock starts (17 wins for the next milestone) and 24
against `BARbLimited` to check for regressions. At about 20 games an hour, up
to 192 collection and 48 comparison games cost about 12.5 hours before
confirmation, plus under 30 minutes on one GPU. *A 24-start comparison cannot
establish a win rate.*

## Why keep the experiment this small?

*Varying hundreds of cell scores independently would dilute the same small
movement across many directions.* A single style per game hides when a push
works. Trying several plans live risks the 50 ms limit. Repeated updates need
fresh games each time, and self-play removes the benchmark opponent.
[AlphaStar Unplugged](replay-learning.md) found gains from a single update
with a fixed judge. The [Apex trials](related-work.md) show how easily a whole
game's result can hide the effect of one order.
