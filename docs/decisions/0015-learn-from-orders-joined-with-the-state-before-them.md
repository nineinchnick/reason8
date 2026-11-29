# 0015. Learn from orders joined with the state just before them

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

A replay records the orders players gave
([ADR 0011](0011-parse-replays-into-tables.md)); re-simulating it gives the
game they were playing: every second each team's resources and the wind, and a
line for every unit created, finished, given, destroyed and gone idle, and,
from state format 7, what each ally team could see
([ADR 0012](0012-re-simulate-replays-headlessly-for-game-state.md)). The
commands also say which units each order went to, and the re-simulated game
says what those units were.

A model only helps the bot if the bot can read the same inputs while it plays,
and the bot plays only on what its side could see
([ADR 0004](0004-play-under-human-like-limits.md)).

Until a player meets the enemy, orders follow a plan; after it they answer
raids and losses. On 72 re-simulated slice games a player's units other than
scouts were first hit at a median of 3:20 to 4:40 depending on the map, 2 to
4.5 minutes at front positions, and most tech positions not within 8 minutes
([`first-contact.md`](../research/first-contact.md)). Other definitions of
contact moved the median by about a minute.

The state predicts the next order better than the order history alone: trees
on the history get 56.0% of held-out steps right, 60.5% when told which
builder the order is for, and 63.8% with the economy, own units, build power
and skill ([`context.md`](../research/context.md)).

## Decision

Models of builders' orders learn from and are scored on the **decision table**
(`reason8 context build`,
[`context-dataset.md`](../reference/context-dataset.md)):

- **The rows are the orders players gave their builders** in the first 20
  minutes of the re-simulated games, or until the game ended: build orders and
  jobs (guard, repair, reclaim, resurrect), with the unit or the job as the
  answer. Other commands, such as moves, are not answers.
- **Every order has the builders it went to**: the units the command reached
  that were the player's, alive and able to carry it out, one row per order
  and builder.
- **The state of an order is the one just before it**: what the game wrote at
  the end of the frame before the order's, so nothing the order caused is in
  its context.
- **Only the player's own side**: game time, the team's economy, the wind and
  the map's wind range, the team's units by type, finished and under
  construction, the allies' resources and units summed, the builder the order
  is for, build power, and the player's skill. No enemy units yet.
- **The context comes in named groups**, so that what each group adds is
  measured against the same model with the order history alone.
- **The time since the previous order is not an input**: it says how the order
  was clicked, not what the game looked like, and in the game the bot decides
  when a builder is idle.

The policy of [ADR 0006](0006-one-policy-decides-what-where-and-on-what.md)
decides places and targets too, and learns from the **policy table**
(`reason8 context policy`), which has the same rows, keys and splits:

- **Every order has its place or its target**: where a structure went and how
  it faced, the metal spot of an extractor, and the unit, feature or area a
  job was done on, found in the state just before the order.
- **The units and features are kept once per game, over time**, and a loader
  rebuilds what a team had at the frame of an order, with enemy units only
  while they were in its sight or radar. A copy per order is not stored.
- **A map's metal spots are found the way the game finds them**, by grouping
  the squares of its metal map; when the map lists its spots in a layout file,
  the list is used instead.
- **Orders are numbered by batch and by queue**, since half of them are not
  the first of the batch they were sent in.

The army model of [ADR 0017](0017-answer-threats-with-a-first-army-model.md)
learns from the **army table** (`reason8 context army`,
[`army-dataset.md`](../reference/army-dataset.md)), built on the same games,
splits and timelines:

- **A step is an army gesture** with its held-button repeats folded in, with
  the units it went to and its place or target found in the state just before
  it.
- **Threats and answers**: every threat to a player with its events, and what
  the player did by hand in the seconds after it and after a matched quiet
  moment.
- **Decision points** every 5 s while a threat is open, and one at each
  threat's quiet moment, labelled with what the player did in the next 5 s, so
  that doing nothing is learned with its true rate.

The decision table takes its players, their columns and the split of each game
from the opening dataset `openings_v2` (`reason8 dataset`), and marks the rows
in the opening (`in_opening`). There an **opening** is a player's build orders
up to their **first contact**, and at most those of the first 8 minutes. First
contact is the first frame in which a unit of the player, other than a scout,
is damaged by an enemy player's unit (`reason8.openings.contact`): measured
where the game was re-simulated, else the median measured for the map and
start position (`POSITION_CUTOFF_SECONDS`), else the 8-minute window. The
openings are used as data: for the counting baselines, for the players and
splits of the decision table, and for the usual order of metal spots per
position.

## Consequences

- The amount of training data is the number of games played again: 2,991 so
  far. The whole-game table has 35 million rows of 735 columns, about 100 GB
  as 32-bit numbers, so it is built and read a chunk of games at a time.
- Past first contact a model learns players' orders from its own side's state
  only. Adding the enemy as a player saw it needs the visibility of state
  format 7 as inputs.
- The bot must compute the same inputs from the live game; our library does,
  and checks them against the state export
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).
- The policy table is 2.4 GB for 2,991 games and is built in about 6 minutes.
  Rebuilding the units and features of an order takes about 0.5 ms, which a
  copy per order would save at 17 times the size.
- State format 7 leaves out the health of finished structures, where a builder
  was between two snapshots (up to 5 s) and what was in a builder's queue.
  Each needs a change of the export and a new re-simulation
  ([`policy-table.md`](../research/policy-table.md)).
- Openings mostly end at the usual contact of the position, not at the game's
  own: a cutoff by position keeps 8 to 11% of orders given after the player's
  contact. Every re-simulated game replaces the estimate with a measurement. A
  different definition is a new dataset version.
- What a builder type can do is read from the unit files as written; games of
  state format 7 carry the unit types as the game loaded them, which the table
  can switch to.
