# Objectives per player

## Summary

**In short: a negative result.** At a fixed minute, the team's economy tells
who wins, and no measure of one player that we computed tells much more. The
milestones that BAR's end-of-game charts mark (first tech 2 unit, fusion,
strikes, ...) can be computed from our state tables close to the game's own
rules. But at every minute from 5:00 to 15:00, adding one of them, or one of
our measures by role, to a model of the win on the team's economy changes
held-out log-loss by about a thousandth of a nat. The many measures that tell
the winner on their own (trading, losses, enemy army in a player's area) do so
because they come with winning: they add nothing to the economy at the same
minute. The example that prompted the study does not hold up: **among front
positions that fell, holding longer does not go with the team winning more**,
at equal team economy. Their teams win 38 to 41% of games whether the front
fell at 6:00 or at 17:00, 8 to 10 points fewer than the economy at 5:00
predicts, and the odds ratio per minute held is 1.003 (0.992 to 1.015). Fronts
that never fell won 4.8 points more than predicted.
[Machine-learning terms](../reference/architecture.md#the-terms).

What can be used:

- **The team's economy is the objective to beat.** A logistic model on the log
  ratios of the two teams' finished unit value and metal and energy income
  tells the winner on held-out games with an AUC of 0.65 at 5:00, 0.78 at
  8:00, 0.83 at 10:00 and 0.90 at 15:00. A value model or a reward for a
  player can start from its team's share of this, at every minute.
- **The few measures that add something are small and early.** At 5:00, a
  front's trade (enemy value destroyed less own value lost) and whether enemy
  army has stood in its area yet add 1.6 to 1.9 milli-nats with intervals that
  clear zero; from 8:00 on, they add nothing. Among some 500 comparisons a few
  dozen clear zero by chance alone, so single cells are not evidence.
- **`reason8 analysis player-objectives`** computes, for every player of every
  re-simulated game, the game's milestones and strikes and the measures below
  at every minute, in 8 minutes for 2,991 games; `--report` prints the tables.
- **Not usable as objectives:** the milestones as such (when tech 2, fusion or
  a radar came says nothing beyond the economy), strikes, damage, the
  resources sent to allies by hand, and how long a position held.

## The data

The 2,991 games of `data/state-v7` (state format 7, the first 20 minutes; no
longer kept: the command now reads the whole games of `data/state-v8`): 1,346
Supreme Isthmus, 1,346 All That Glitters and 299 Rosetta games, all ranked
8v8. The winner, each player's start position and role (front, tech, air, sea;
a "front/tech" position counts as front) and the split come from the opening
dataset `openings_v2`
([ADR 0014](../decisions/0014-take-positions-from-the-map-metadata.md),
[ADR 0016](../decisions/0016-evaluate-on-held-out-games.md)); the explicit
resource and unit shares and the `team_died` and `resign` messages from the
replay tables.

| games                           |             count |
| ------------------------------- | ----------------: |
| in all                          |             2,991 |
| ended before 20:00 in the state |               944 |
| still running at 10:00          |             2,981 |
| still running at 12:00          |             2,834 |
| still running at 15:00          |             2,581 |
| train / validation / test       | 2,407 / 299 / 285 |

The result is the replay's, so for the 2,047 games that run past 20:00 it is
decided after the state ends. Every measure at a minute uses only the state up
to that minute, and a game counts at a minute only while it still runs.

## What the game marks

BAR's team stats gadget (`luarules/gadgets/api_teamstats.lua`, read at commit
`347a2958` of 2026-11-29) keeps, per team, the moments its charts mark
(`MILESTONES`): the first unit of tech 2 and of tech 3, the first advanced
extractor (`moho`), converter, advanced converter, fusion (a tech 2 plant
making 500 energy or more) and advanced fusion (2,500), geothermal plant,
radar tower, construction turret (`nano`), aircraft, ship, nuke silo,
antinuke, long-range cannon; the first kill and the first loss; every enemy
commander killed and every own commander lost; nukes launched and landed;
strikes; and the team's death. The player card
(`luaui/Include/teamstats_model.lua`) lists them with their game time, leaving
out the economy's smaller steps and strikes that cost less than a quarter of
what they hit.

A **strike** is an enemy's kills on a team no more than 20 s apart. A side of
the team, its economy (economy buildings, labs, builders and utilities,
commanders left out) or its military, has a milestone (`eco_strike`,
`army_loss`) once the strike cost it 300 and a tenth of what that side was
worth before, or 4,000 outright. The team that dealt the most of it gets a
`raid`, with the cause (aircraft, long-range cannons or the rest, "ground")
that dealt most. A unit's value is its metal cost plus a sixtieth of its
energy cost; an unfinished one is worth that times its build progress. The
gadget also keeps losses by cause (enemies, own side, water, self-destruction,
reclaim or a cancelled build, the rest) and the value of each team's units in
buckets (army, air, sea, defence, strategic, factories, builders, economy,
utility).

The `allyRank` and `allyScore` the gadget samples come from the ally team
ranking gadget (`luarules/gadgets/game_allyteam_ranking.lua`), which runs only
in free-for-all games: in an 8v8 they are 0. Its score is an ally team's
finished units at metal plus energy / 65, plus its stored metal and energy at
the same rate and the built part of what is under construction: almost the
team's unit value that the economy model here uses.

### As our tables give it

`reason8.analysis.player_objectives` applies the gadget's rules to the
`events`, `units`, `hits`, `damage` and `resources` tables, with the unit
types' costs, tech levels and custom parameters read from the unit files of
each game version. Where it differs:

- **Costs and types come from the unit files as written**, not as the game
  loaded them; the 16 of 938 types per version whose file builds its table
  with code (in the version checked: geothermal plants under water, drones, a
  few ships and Legion units) have no cost.
- **Unfinished units:** the progress is that of the last snapshot (every 5 s);
  a unit made and lost between two snapshots is worth nothing.
- **Crashed aircraft** go to the enemy team that first hit them (the `hits`
  table keeps only each team's first hit of a unit); the gadget takes the last
  hitter.
- **Causes of a loss** come from the engine's damage type, the negated weapon
  of the `destroyed` line. Self-destruction that the game carries out at once
  and an extractor built over are both "removed by a gadget" (damage type 21)
  and are counted as `other`; the gadget tells them apart.
- **Strikes** are marked by their final losses, at their start, as the gadget
  does; the raid goes to the team that dealt the most over the whole strike,
  where the gadget keeps the one that led when the bar was passed. In the
  tables of this document a strike counts at a minute only once it is over.
- **Nukes launched and landed** are not computed: the state has no stockpile
  events, and within 20 minutes 1% of players built a silo.
- **The team's death and resignations** come from the replay's own messages,
  over the whole game.

Not checked against the game itself: the replays' end-of-game team statistics
had no rows for the games we tried, and the gadget's own history is not in the
replay.

### How often, by role

Share of player-games that reached each milestone in the state (20 minutes or
the game's end), how many per player-game, and the median time of the first:

| milestone          | players | per player | median first | front | tech |  air |  sea |
| ------------------ | ------: | ---------: | -----------: | ----: | ---: | ---: | ---: |
| `tech2`            |     94% |       0.94 |         8:42 |   93% |  99% |  98% |  95% |
| `tech3`            |      4% |       0.04 |        18:05 |    4% |  14% |   0% |   2% |
| `nuke`             |      1% |       0.01 |        15:49 |    1% |   4% |   1% |   0% |
| `antinuke`         |     22% |       0.22 |        16:03 |   16% |  64% |  17% |  22% |
| `lrpc`             |      0% |       0.00 |        17:36 |    0% |   0% |   0% |   0% |
| `moho`             |     93% |       0.93 |         9:23 |   90% |  98% |  97% |  94% |
| `converter`        |     81% |       0.81 |         5:51 |   75% |  96% |  95% |  86% |
| `adv_converter`    |     34% |       0.34 |        15:40 |   27% |  64% |  61% |  17% |
| `fusion`           |     52% |       0.52 |        14:46 |   46% |  80% |  81% |  25% |
| `afus`             |      9% |       0.09 |        17:42 |    4% |  38% |  15% |   2% |
| `geo`              |     21% |       0.21 |         6:05 |   23% |   1% |  10% |  44% |
| `radar`            |     61% |       0.61 |         4:35 |   73% |  10% |  13% |  96% |
| `nano`             |     98% |       0.98 |         4:24 |   97% |  99% |  99% |  97% |
| `air`              |     32% |       0.32 |         2:59 |   11% |  57% |  99% |  52% |
| `naval`            |     12% |       0.12 |         3:37 |    1% |   1% |   1% |  95% |
| `first_kill`       |     96% |       0.96 |         3:57 |   99% |  72% |  97% | 100% |
| `first_loss`       |    100% |       1.00 |         3:14 |  100% | 100% | 100% | 100% |
| `first_enemy_loss` |     97% |       0.97 |         4:00 |   99% |  76% |  99% | 100% |
| `commander_kill`   |     24% |       0.28 |        10:02 |   30% |   7% |   5% |  26% |
| `commander_lost`   |     53% |       0.55 |         8:28 |   52% |  89% |  32% |  49% |
| `eco_strike`       |     40% |       0.63 |         9:11 |   48% |   7% |  13% |  57% |
| `army_loss`        |     90% |       3.82 |         6:39 |   98% |  42% |  92% |  95% |
| `raid`             |     86% |       3.95 |         6:34 |   94% |  37% |  84% |  95% |
| `team_died`        |      5% |       0.05 |        31:19 |    5% |   4% |   5% |   5% |
| `resign`           |     47% |       0.47 |        22:59 |   47% |  46% |  46% |  47% |

`first_enemy_loss` is ours: the first unit lost to an enemy (the game's
`first_loss` counts any loss, a cancelled build too). A commander lost is
often not a death in battle: of 2,685 commanders lost in every tenth game, 51%
were killed by an enemy, 33% self-destructed and 16% were removed by a gadget.
Most tech players lose theirs (89%).

Strikes come often, because early in the game a tenth of a side is little:

| strike       | per game | shown on the card (share ≥ 0.25) | median value | median share | cause              |
| ------------ | -------: | -------------------------------: | -----------: | -----------: | ------------------ |
| `eco_strike` |     10.0 |                              4.0 |        1,232 |         0.21 | ground 95%, air 5% |
| `army_loss`  |     61.1 |                             44.2 |        1,237 |         0.42 | ground 94%, air 6% |

## Measures of our own

Per player, at every minute, from the state up to that minute:

`held`, `held_minutes`
: A position **falls** at the first of: its commander killed by an enemy, or
  the enemy having destroyed at least 1,000 of its structures and at least as
  much as it still has standing. `held` is 1 while it has not fallen,
  `held_minutes` the minutes until it fell, up to the minute.

`unbreached`
: 1 until enemy land and sea army worth 1,000 or more stands in the player's
  area at a snapshot. A player's **area** is the part of the map nearer to
  their start than to any other start, allied or enemy, so a front's area
  reaches halfway to the enemy front.

`trade`, `killed`, `lost`, `structures_lost`
: Enemy value destroyed by the player's units, own value lost to enemies,
  their difference, and own structures lost to enemies, in thousands.

`enemy_tied`, `enemy_tied_share`
: The mean value of enemy land and sea army standing in the player's area,
  over the snapshots so far, in thousands, and as a share of the enemy's whole
  land and sea army: how much of the enemy a position draws.

`damage_dealt_10k`, `damage_taken_10k`
: Damage dealt to and taken from enemies (the `damage` table), in 10,000s.

`value_share`, `sent`
: The player's share of the team's unit value, and the metal plus energy / 60
  they gave allies by hand (the replay's `share` messages), in thousands.
  Overflow passed on by the game is not recorded anywhere.

`tech2_minute`, `has_<milestone>`
: The minute of the first tech 2 unit (the minute + 1 while there is none),
  and whether a milestone was reached.

`eco_strikes`, `army_losses`, `raids`
: The game's strikes on the player and by the player, once over.

## Which of them tell the result beyond the economy

### Method

For each minute and role: one row per game and place in the sides' lists (both
sides list the same roles in the same order,
[ADR 0014](../decisions/0014-take-positions-from-the-map-metadata.md)), with
the player of side 0 less the player at the same place of side 1, so that the
position drops out; and the team economy, the log ratios of side 0's team to
side 1's finished unit value, metal income and energy income (mean of the 30 s
before the minute). Two logistic models of side 0 winning are fitted on the
training games: on the economy alone, and on the economy and one measure,
standardised. Both are scored on the 584 held-out games (validation and test
together: no model is chosen on them, so pooling the two splits does not
select). The **gain** is the drop in mean log-loss per row in milli-nats, with
a 95% interval from 1,000 resamples of held-out games; the odds ratio per
standard deviation has cluster-robust intervals over games. A measure is left
out where the two players differ in fewer than 5% of the rows (a milestone
everyone or no one has by then).

### The economy alone

| minute | held-out games | AUC, value | AUC, metal income | AUC, energy income | AUC, model | log-loss |
| ------ | -------------: | ---------: | ----------------: | -----------------: | ---------: | -------: |
| 5:00   |            584 |      0.588 |             0.646 |              0.557 |      0.649 |    0.657 |
| 8:00   |            583 |      0.767 |             0.710 |              0.602 |      0.780 |    0.559 |
| 10:00  |            583 |      0.827 |             0.737 |              0.652 |      0.832 |    0.501 |
| 12:00  |            556 |      0.847 |             0.786 |              0.696 |      0.854 |    0.471 |
| 15:00  |            515 |      0.895 |             0.821 |              0.784 |      0.896 |    0.408 |

### One measure more

Gain in milli-nats per row with its 95% interval (bold: the interval clears
zero), at 5:00 and 10:00. For scale, the economy itself improves the log-loss
from 0.693 (a coin) to 0.657 at 5:00, by 36 milli-nats, and to 0.501 at 10:00,
by 192.

| measure            | front, 5:00             | front, 10:00        | tech, 10:00             | air, 10:00          | sea, 10:00              |
| ------------------ | ----------------------- | ------------------- | ----------------------- | ------------------- | ----------------------- |
| `held`             | +0.1 (−0.1 to +0.2)     | +0.0 (−0.4 to +0.4) |                         |                     | +0.6 (−0.3 to +1.4)     |
| `unbreached`       | **+1.6 (+0.1 to +3.1)** | +0.5 (−0.2 to +1.3) |                         |                     | −0.0 (−8.0 to +7.9)     |
| `held_minutes`     | **+0.1 (+0.0 to +0.1)** | +0.1 (−0.6 to +0.7) |                         |                     | **+0.5 (+0.0 to +1.0)** |
| `trade`            | **+1.9 (+0.3 to +3.4)** | −0.2 (−0.5 to +0.0) | +0.5 (−1.8 to +2.7)     | +0.2 (−0.1 to +0.4) | +5.5 (−6.7 to +18.2)    |
| `killed`           | **+0.6 (+0.1 to +1.1)** | −0.3 (−0.6 to −0.0) | −0.6 (−2.8 to +1.4)     | +0.0 (−0.2 to +0.2) | +0.3 (−6.3 to +6.6)     |
| `lost`             | **+0.6 (+0.0 to +1.1)** | +0.1 (−0.1 to +0.2) | −0.2 (−0.6 to +0.1)     | +0.1 (−0.1 to +0.2) | +2.4 (−1.0 to +5.9)     |
| `structures_lost`  | +1.5 (−0.7 to +3.8)     | +0.2 (−1.5 to +1.9) | −0.5 (−1.1 to +0.2)     | −0.1 (−0.4 to +0.1) | +10.0 (−2.3 to +22.5)   |
| `enemy_tied`       | +1.2 (−0.4 to +2.7)     | +0.1 (−0.2 to +0.3) | **+0.6 (+0.2 to +1.0)** | −0.1 (−0.6 to +0.2) | −0.4 (−9.8 to +9.3)     |
| `damage_dealt_10k` | −0.0 (−0.1 to +0.0)     | +0.0 (−0.2 to +0.2) | +0.1 (−0.6 to +1.0)     | +0.5 (−1.3 to +2.4) | −0.7 (−1.8 to +0.2)     |
| `value_share`      | +0.3 (−0.1 to +0.7)     | −0.0 (−0.1 to +0.1) | +0.2 (−0.2 to +0.7)     | +2.8 (−0.6 to +6.3) | +6.2 (−1.5 to +13.8)    |
| `sent`             | +0.8 (−0.3 to +1.9)     | +0.1 (−0.1 to +0.3) | +1.0 (−0.5 to +2.9)     | +0.2 (−0.8 to +1.1) | −0.4 (−2.5 to +1.7)     |
| `tech2_minute`     |                         | −0.1 (−0.5 to +0.3) | +1.2 (−1.9 to +4.1)     | +1.7 (−0.2 to +3.9) | +0.1 (−0.7 to +1.1)     |
| `has_moho`         |                         | −0.2 (−0.5 to +0.2) | −1.1 (−2.1 to −0.2)     | +1.6 (−2.5 to +5.7) | +1.1 (−2.3 to +4.6)     |
| `has_radar`        | −0.0 (−0.3 to +0.2)     | +0.1 (−0.1 to +0.4) | −0.1 (−0.8 to +0.6)     | +2.6 (−0.3 to +5.3) | +2.3 (−5.3 to +9.3)     |
| `eco_strikes`      | +1.1 (−0.3 to +2.4)     | −0.0 (−0.5 to +0.4) |                         | −0.3 (−0.8 to +0.2) | +0.4 (−7.5 to +7.7)     |
| `army_losses`      | −0.0 (−0.0 to +0.0)     | −0.1 (−0.5 to +0.2) | −1.3 (−3.8 to +1.0)     | −0.0 (−1.2 to +1.2) | −0.1 (−2.1 to +1.8)     |
| `raids`            | +0.0 (−0.2 to +0.3)     | −0.3 (−0.8 to +0.1) | −0.5 (−2.5 to +1.5)     | −0.6 (−5.4 to +3.6) | −2.3 (−7.9 to +3.2)     |

`reason8 analysis player-objectives --report` prints every measure at 5:00,
8:00, 10:00, 12:00 and 15:00. What the full tables show:

- **The front, early.** At 5:00 the front's trade, kills, losses and an area
  not yet breached add 0.6 to 1.9 milli-nats; the trade's odds ratio is 1.09
  per standard deviation. From 8:00 on, when the economy has taken in the
  first fights, every front measure is within a milli-nat of zero.
- **Enemy army in a tech position's area** adds 0.3 to 1.4 milli-nats from
  8:00 to 12:00, with odds ratios of 0.77 to 0.95: an enemy army deep in the
  back of a side is worse than the economy shows yet. It is gone by 15:00.
- **A sea position that holds** adds 0.5 to 2.6 milli-nats at 10:00 to 15:00
  (`held_minutes`, odds ratio 1.01 to 1.07).
- **Everything else** is within its noise at every minute: the milestones,
  tech 2 timing, strikes, damage, value share and what was sent to allies.
- About 25 of the some 500 cells would clear zero by chance at 95%; the three
  above are the ones that repeat over neighbouring minutes.

### Effects of winning

Many measures tell the winner on their own, and none of them adds to the
economy at the same minute. Held-out AUC of the measure's difference alone, at
10:00 and 15:00:

| measure           | front, 10:00 | front, 15:00 | sea, 15:00 |
| ----------------- | -----------: | -----------: | ---------: |
| `trade`           |         0.65 |         0.67 |       0.66 |
| `killed`          |         0.59 |         0.60 |       0.58 |
| `lost`            |         0.40 |         0.39 |       0.40 |
| `structures_lost` |         0.37 |         0.34 |       0.36 |
| `enemy_tied`      |         0.37 |         0.32 |       0.39 |
| `unbreached`      |         0.60 |         0.61 |       0.59 |
| `held`            |         0.58 |         0.60 |       0.60 |

A front that trades well, keeps its base and has no enemy army in its area is
on the winning side, but the economy at the same minute already says so: the
fights it won are in its team's extractors and army. As objectives these would
reward what comes with winning, not what makes a team win.

## Does a front that holds longer and falls help its team win?

The claim tested: a front position that holds long enough before it falls can
be why its team's economy grew and the team won. The sample: the 10,152 front
players whose position fell after 5:00 and by 19:00, in games that ran on for
at least two minutes after the fall, against the 12,854 whose position never
fell in games that reached 20:00. "Expected" is a logistic model of the win on
the team economy at 5:00 (before every fall of the sample), fitted on all
front players; "excess" is the observed less the expected win rate, with a 95%
interval over games.

| front positions          | players | team won | expected from the economy at 5:00 | excess, points        |
| ------------------------ | ------: | -------: | --------------------------------: | --------------------- |
| fell 5:00 to 8:00        |   2,971 |    38.4% |                             48.4% | −10.0 (−11.6 to −8.5) |
| fell 8:00 to 11:00       |   3,079 |    38.5% |                             49.0% | −10.5 (−12.0 to −9.0) |
| fell 11:00 to 14:00      |   2,105 |    41.2% |                             49.3% | −8.1 (−10.0 to −5.9)  |
| fell 14:00 to 19:00      |   1,997 |    38.7% |                             48.6% | −9.9 (−12.0 to −7.8)  |
| never fell in 20 minutes |  12,854 |    55.7% |                             50.9% | +4.8 (+4.3 to +5.3)   |

A front that falls goes with its team losing about 10 points more than the
economy at 5:00 predicts, and it barely matters when it falls. Among those
that fell, the odds of winning per minute held:

| fronts that fell     | players | economy at 5:00        | economy at the minute of the fall |
| -------------------- | ------: | ---------------------- | --------------------------------- |
| all                  |  10,152 | 1.003 (0.992 to 1.015) | 1.005 (0.992 to 1.019)            |
| commander killed     |   8,261 | 1.019 (1.007 to 1.032) | 1.016 (1.001 to 1.031)            |
| structures destroyed |   1,891 | 0.963 (0.932 to 0.995) | 0.968 (0.934 to 1.004)            |

With the economy at the fall held equal, holding longer would show what the
hold did beyond the economy it bought; with the economy at 5:00 held equal, it
includes that. Neither shows an effect over all falls. A front whose commander
dies later goes with a slightly better result (2% better odds per minute, 20%
over ten minutes); one whose base is destroyed later with a slightly worse
one. And the team's value against the enemy's does not grow while a front
holds: from 5:00 to the fall the log ratio changes by −0.003 per minute held.
**The data do not support the claim**: what matters for the team is whether
its front falls, not how long it held before.

Limits of this test: the fall is our definition (commander killed, or the base
mostly destroyed), and most falls are commander deaths; a front that pulls
back on purpose and keeps its commander does not fall here. Requiring two
minutes of game after the fall leaves out falls that ended the game. The
expected rates are fitted on the same players (in-sample), which is fine for
describing them and not a held-out score.

## Objectives a value model could use

In order of evidence:

1. **The team's share of the economy, at every minute.** The log ratios of
   finished unit value and of metal and energy income tell the result best and
   are available in our state, in the live game, and to the bot through the AI
   interface. A value model of the team from them is the baseline any
   per-player objective must beat; it reached an AUC of 0.83 at 10:00 with
   three numbers.
2. **A player's change of that share.** Since nothing per player adds to the
   team's economy, the natural credit for a player is how much of the team's
   change in value and income they made or prevented: own value and income,
   and the enemy value they destroyed, against the mirror player. Not tested
   here as a credit; it needs a model of how the team's value turns into wins
   first, and then a test of whether credit by it predicts other games.
3. **Early fights at the front (5:00).** The front's trade and whether its
   area has been breached add a little at 5:00. A reward for them only makes
   sense before the economy shows the result, and would be small.
4. **Enemy army deep in the back (tech positions, 8:00 to 12:00).** Small, few
   rows; worth checking again on more games before use.

What the state export lacks for better ones:

- **Resources passed on by overflow and the game's own share settings** are
  not recorded; only shares by hand are, in the replay. Energy and metal fed
  to allies, which is what an eco position does for its team, cannot be
  measured. The engine's team statistics (`metal_sent`, `energy_sent`) would
  give it if sampled over time.
- **The health of finished structures**, to tell a base under siege from one
  untouched; and where units were between snapshots (5 s), for areas and
  fronts.
- **The game's own history of team statistics** (the gadget's samples every 15
  s: front line, vision, radar coverage, idle build power), which would check
  the numbers here against the game's and give the front line as the game
  computes it.
- **The whole game.** 2,047 of the 2,991 games are decided after the state
  ends at 20:00; measures later in the game, when tech 3 and nukes come, need
  longer re-simulations.
