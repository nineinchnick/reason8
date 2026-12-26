# The tables of whole games in state format 8

## Summary

**The decision, policy and army tables can be rebuilt from the whole games of
state format 8 with one command each, and in their first 20 minutes they hold
what the tables of format 7 hold, now with units placed each second,
structures' health and the outcome of every threat.** On 60 games built both
ways, the decision table's rows, orders, builders and state agree exactly in
the first 20 minutes; the policy table's builders are where they were in the
last second instead of up to 5 s before (31% of the rows move, 10.5% by more
than 100 map units); 99.5% of the army steps and 99.8% of the threats are the
same. Whole games hold 2.3 times the decisions and 1.6 times the army steps,
and one epoch of the neural policy and of the army model trains on their
samples.

For the 2,986 games the rebuild wrote 125 GB in 5.1 hours with 4 to 6
processes (28 CPU-hours), most of it the samples (81 GB for the policy, 22 GB
for the army). The units' queues of format 8 confirm the units the tables take
from the replay (91% of builder rows and 96% of army units at once, almost
none missed) but miss orders that leave a queue as it was, so the tables keep
the replay's units.

What can be used:

- The
  [rebuild workflow](../reference/workflows.md#rebuilding-the-tables-from-state-format-8)
  uses the measured memory needs to schedule its work. The full rebuild below
  measured `context_v4`, `policy_v2` and `army_v4`.
- The threats' outcome columns use the same measures as `reason8 eval fights`
  ([reference](../reference/army-dataset.md#threats-and-answers)).
- `reason8 context queues` compares the recorded queues with the replay orders
  in a rebuilt table.
- A model trained on these tables can be played: its exported file names state
  format 8, and the bot's library gives such a model units placed each second,
  structures' health and the forgetting of structures gone
  ([live entities](../reference/in-game.md#the-entities)).
- The list at the end of what format 8 records that no table uses yet, with
  what each would need.

## Sizes and time of the full rebuild

The rebuild of the 2,986 games (2,402 for training, 299 for validation, 285
for testing) with `reason8 context rebuild --memory 19 --workers 6`, and the
60 games of the sample it was estimated from (one or two processes, beside 5
to 7 game engines):

| step           |  sample | 2,986 games |    time | processes | peak per process |
| -------------- | ------: | ----------: | ------: | --------: | ---------------: |
| decision table |   48 MB |      2.2 GB |  26 min |         5 |           3.5 GB |
| policy table   |  307 MB |       14 GB |  15 min |         6 |  4.5 GB, 14 once |
| policy samples | 1.69 GB |       81 GB |  44 min |         6 |           1.6 GB |
| army table     |  124 MB |      5.7 GB |  72 min |         6 |           1.2 GB |
| army samples   |  468 MB |       22 GB | 146 min |         4 |           4.5 GB |
| all            |         |      125 GB |   5.1 h |           |                  |

The estimate from the sample, scaled by game minutes, was 133 GB and 26
worker-hours, about 6 hours: the sizes came out 6% to 8% below it, the time an
hour below. The processes took 28 CPU-hours together. The command now leaves
the army samples out unless asked for them with `--only army`.

**The army samples now take half the memory and three quarters of the time, so
the rebuild gives them 6 processes in 19 GB, not 4.** The table has the
rebuild as it ran; measured since on the same chunks of 25 training games, the
code of that run beside today's: the chunk with the most builder orders takes
376 s and 1.8 GB where it took 527 s and 4.8 GB, a usual chunk 258 s and 1.5
GB where it took 348 s and 3.0 GB, and the chunk with the most moments 2.0 GB.
The memory was the team's states read from the decision table, every order of
the chunk at 419 columns; they are now read a game and a state at a time. The
army table takes a sixth less time (26 s where it took 31 s for 4 games) and
the policy samples a sixteenth less (177 s where they took 189 s for 25
games); the files of each are the same as before.

**The army samples now take what the teams knew, and the entities they keep of
it, from DuckDB, in under half the time and a sixth more memory.** A usual
chunk of 25 validation games takes 89 s and 2.1 GB where today's code before
it took 198 s and 1.8 GB, with four threads and 1 GB for DuckDB in the
process; the training chunk with the most moments takes 2.2 GB, and the
rebuild counts 2.5 GB per process. The files are the same as before but for
which of the entities as near as each other a sample keeps
([`army-dataset.md`](../reference/army-dataset.md#the-entities-of-the-samples)).

**The policy samples take what the teams had from DuckDB as well, and are no
faster for it.** Their files are the same, byte for byte; a chunk of 25
validation games takes 65 s as before, with four threads where it had one core
and 2.9 GB where it took 1.8 GB, and a chunk of 25 training games 165 s and
3.7 GB where it took 124 s and 3.0 GB. The loader builds a view of about 700
units in a few array calls, which the queries' joins do not beat
([`context-dataset.md`](../reference/context-dataset.md#many-frames-of-some-games-at-once)).
The rebuild counts 3.7 GB per process for them.

Every step runs as many processes as `--memory` allows by its peak. Of the
decision table's 26 minutes, 19 are the join, 4 games at a time in each
process; the command's own process then writes the split files. The policy
table's join takes 10 minutes and its split files 5. The policy samples' main
process takes 4.7 GB while it scores the held-out steps with the trees, the
army table's 3.2 GB while it writes the split files; neither grows with the
number of games. While the policy table writes its split files its parts are
on disk too (14 GB more for a while), and the policy samples keep their steps
(about 0.5 GB) until they are done.

**The policy table's memory grows with the rows of a chunk, and one chunk is
far above the others.** A process joins 10 games at a time. Measured with each
chunk in a process of its own: the median chunk of the 299 (0.25 million rows)
takes 2.4 GB, the twelve heaviest but one (0.48 to 0.60 million rows) 4.0 to
4.5 GB, and the heaviest (1.34 million rows) 14 GB. The 3.1 GB measured on the
sample's 6 chunks missed both: with 6 processes under a limit of 24 GB the
step was killed when that chunk came, near the end, and under 36 GB it
finished (the limit was reached, with the files just written counted in it).
The rebuild now gives the policy table as many processes as fit with 4.5 GB
each and 14 GB for one of them: 2 in 19 GB, which makes its join about 25
minutes instead of 10.

The policy samples are most of it: 7 KB a step, 11.9 million steps. A third of
the training steps come after 20:00; `--late-share 0.5` keeps half of those
and saves about 8 GB. Every step is kept by default.

The tables of whole games hold: the decision and policy tables 81.7 million
rows, 57.6 million of them decisions, the army table 25.1 million steps, 1.04
million threats and 14.0 million moments, and the samples 11.9 million steps
for the policy and 18.1 million gestures for the army model. Estimated before
the build: the decision and policy tables 81 million rows (2.3 times those of
the first 20 minutes, `context_v3` has 35.5 million), the army table 26.8
million steps, 1.1 million threats and 15 million moments.

## Against the tables of format 7

Measured on 60 games of the sample (36 training, 12 validation, 12 test; 1,721
game minutes, 1,116 of them in the first 20), built both ways with the same
code before and after the format 8 change. The comparison joins each table row
by its key over the first 20 minutes.

The decision table
: In the first 20 minutes the two hold the same 702,317 rows with the same
  keys, orders, builders, resources, time and build power. Whole games hold
  2.29 times as many: 1,606,370. The only difference was 355 rows (0.05%)
  whose builder's previous order came from after minute 20 in the table of
  whole games: the previous order was looked up by player before time, so a
  builder given to another player, or a unit id used again, took a later order
  as its previous one; it is now looked up in time, which also changes those
  rows against the table of format 7.

The policy table
: The same rows, with the same targets (their status, the place of structures
  and the metal spot of extractors all agree). The builder's place differs at
  31% of the rows: the latest place of a builder is now at most a second old
  (median 18 frames, against 71 from the 5 s snapshots), and at 10.5% of the
  rows the builder was more than 100 map units from where the last snapshot
  had it. A target's place differs at 1.8% of the rows, the targets that move.
  The finished structures of the entities now have their health.

The army table
: In the first 20 minutes the table of format 8 has 326,990 steps against
  327,287, of which 326,925 match on their frame and stream place with the
  same command, target kind and, for 99.5%, the same units. The other 0.5%
  came from units given on twice in one frame, whose zero-length life with the
  middle owner was found or not depending on how a sort ordered equal keys;
  the timelines now leave such lives out. A step's place differs at 2.2% and
  what it lies at (`relative_to`) at 6%, and the distance to the nearest enemy
  at 48%: the enemy is where it was in the last second, not 5 s before. Of the
  14,675 threats of format 7, 14,643 begin at the same frame and kind; 32 are
  gone and 39 new, most of them `massing` and `sighted`, which depend on where
  the enemy army was. The moments and decision points of the first 20 minutes
  grow by 0.4% and 0.7% (moments only in format 8 lie after 18:00 in 55% of
  cases: the threats open at 20:00 no longer end with the span). Whole games
  hold 1.6 times the steps and 1.5 times the threats (529,963 and 21,963; a
  third of the threats begin after 20:00).

The threats' outcomes
: Every one of the 21,963 threats has its outcome columns, none null. On
  average a threat cost the player 7,100 of value and 4.3 structures, and the
  player's side destroyed 25,300 of the enemy's near it; the median damage
  taken ranges from 2,100 at a raid on the economy to 7,400 at enemy army
  massing, and the share of threats at which the player lost anything from 64%
  (economy, front) to 86% (army hurt away from home).

## Checking the game's inputs

In one 20-minute Supreme Isthmus game per setup, `bot check --state` compared
the units given to `neural_policy_v1_no_strategy` and `army_v2` with the state
export. With the same weights and the format 8 view, the places and health of
enemies in sight agreed 88% and 96% of the time, against 77% and 78% with
format 7. Before the library forgot enemies the team had seen destroyed, those
units made up 41% (17,715 of 43,052) of the remembered mobile enemies in the
format 7 game. After the fix, the library and state export agreed on 96% of
remembered enemies, up from 59%. This is evidence for checking the live inputs
before changing a model, as
[ADR 0020](../decisions/0020-look-for-the-cheapest-cause-before-changing-the-model.md)
requires.

## Queues

State format 8 writes each builder's and army unit's queue whenever it
changes. The tables take the units an order went to from the replay: the
player's selection when the command was given, less the units that could not
carry it out. `reason8 context queues` compares the two on 12 validation games
of the sample (265,368 builder rows of the policy table and 1,054,036 units of
army steps that queue):

| units of orders                            | builders | army units |
| ------------------------------------------ | -------: | ---------: |
| their queue took the order within 2 frames |    91.3% |      95.9% |
| their queue changed then at all            |    91.8% |      96.0% |
| took the same command within 10 s instead  |     4.9% |       3.0% |
| took it, but the table lacks the unit      |        4 |        787 |

The replay misses almost no unit that took an order (4 builders, 0.08% of the
army's units). Where a unit's queue shows nothing at the order, its queue
almost never changed at all then (8.2 of the 8.7% of builder rows): the export
writes a queue only when it changes, so an order that leaves it as it was,
such as a click on the order the unit already carries out, writes nothing,
which is the likely cause but was not checked order by order; 57% of those
builders and 72% of those army units take the same command within 10 s. By
kind, structures agree best (95.5%) and resurrect and guard orders least (75%
and 85%); among army orders, formation moves agree at 97.4% and clicked
attack-moves at 78.7%.

So the queues confirm the replay's units rather than correct them, and the
tables keep the units from the replay: switching to the queues would drop 8.7%
of the builder rows and 4.1% of the army's units, nearly all of them orders
the units did receive. What the queues add that the replay cannot say, an army
unit's current order after it arrived or a widget changed it, is listed below.

## What format 8 allows that the tables do not use

The tables use what format 8 adds only where it removes a known weakness of
format 7: places each second, structures' health, the coverage grid for
forgetting destroyed structures, and the damage per unit for the threats'
outcomes. The rest is recorded and waits for a model or a measurement that
needs it:

Damage per unit as the hurt events
: *What:* the hurt events that make the threats count a mobile unit as damaged
  when its health dropped by enough between two 5 s snapshots, put at the
  first second its team was damaged, and never count a structure damaged after
  its first hit. `unit_damage` says which unit was damaged in which second and
  by whom, structures included. *Needs:* a new definition of a hurt event and
  of the threats built on it, measured against the answers of
  [`answering-the-enemy.md`](answering-the-enemy.md), and the same definition
  in the bot's library; the threats of the army table and of
  `reason8 eval fights` change with it.

An army unit's current order from its queue
: *What:* the army model sees each unit's current order as the last gesture
  that went to it; `army_queues` says what the unit is doing, also after it
  arrived or when a widget or the engine changed its order. *Needs:* the
  library to read its units' queues from the engine for the same input, and a
  measurement of what the model gains.

The type of a radar blip once seen
: *What:* the engine shows the type of an enemy on radar that was in sight
  before and stayed on radar since; the tables give every radar-only blip no
  type. The `visibility` lines (format 7 too) say when that holds. *Needs:* a
  check of what the engine's AI interface gives the bot for such a blip, so
  that the table and the library agree.

Weapon targets and unit states
: *What:* `targets` (what each armed unit aims at, each second) and
  `unit_states` (fire and move state, cloak, being on, paralysis, transport).
  *Needs:* a model of orders to single units in a fight, which ADR 0006 leaves
  to BARb; the library can read both live.

Builders' queues as an input
: *What:* how many orders a builder still has, and which: the policy decides
  only for idle builders, but a builder's queue says what its team is about to
  build. *Needs:* an input of the policy, the same input in the library, and a
  measurement of what it adds.

The area a team has seen
: *What:* `coverage`, the squares of the map in each ally team's sight and
  radar every 5 s: where the team has not looked, for scouting. *Needs:* a
  model of scouting.

The economy in detail
: *What:* resources sent, received and wasted with full storage, what the
  team's spending asked for (a stall), share levels and metal makers' use.
  *Needs:* inputs of the policy for stalls and overflow, which the library can
  read through the AI interface, measured against the economy groups of the
  decision table.

The engine's team statistics and stockpiles
: *What:* `team_stats` every 15 s and nuke silos' stock. *Needs:* outcomes for
  learning from results by game phase, and a model of nukes; neither is
  planned yet.

The late game
: *What:* whole games: 32% of the game minutes of the 2,991 games lie after
  20:00, and the decision and army tables now hold them. *Needs:* models
  trained and scored by game minute on them; the scores by minute
  (`MINUTE_BUCKETS`) reach past 20:00 for that.
