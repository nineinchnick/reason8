# 0012. Re-simulate replays headlessly for game state

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

Replays record player commands, not the game state
([ADR 0011](0011-parse-replays-into-tables.md)). Learning decisions with their
context ([ADR 0006](0006-one-network-decides-building-and-the-army.md)),
finding first contact
([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)) and
measuring the bot ([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md))
all need to know what the game looked like: units, positions, resources, wind,
who hit whom, what each side could see. The only source of that is the engine
itself: play the replay again and write the state down while it runs.

[`state-extraction.md`](../research/state-extraction.md) measured this:

- The re-run is exact: no desyncs, the recorded winner and length, and
  byte-identical output across runs.
- It needs the exact engine and game version of each replay. A wrong engine
  refuses to load; a wrong game version loads and silently desyncs.
- A whole 8v8 replay takes 7 to 11 minutes of one core, its first 10 minutes
  about 65 s, and an engine needs 5 to 6 GB of RAM, so RAM limits how many run
  at once.
- A spectator widget can be told when a unit is created, finished, given,
  destroyed or goes idle, when a feature appears or goes, and when an enemy
  unit enters or leaves each ally team's sight or radar. What a builder works
  on has to be asked of each builder.

## Decision

Recover game state by re-running each replay in `spring-headless` with a
spectator widget that writes JSON lines
(`reason8/headless/widgets/reason8_state_export.lua`), and convert them to
Parquet tables right after the run, one file per game and table, in the date
partition of the replay ([ADR 0010](0010-download-and-store-the-data.md)).

The widget writes, in state format 8: every second each team's resources (with
what it sent, received, wasted and asked for) and the wind; every 5 seconds
the units that can move or are being built, and every second in between the
place and health of every finished unit that moves; a line per unit event; the
damage per damaged unit, attacker and second, and a structure's health
whenever it changes; the reclaimable features and what was reclaimed; what
every builder works on, asked every 5 frames, and every builder's and army
unit's queue when it changes; each enemy unit entering and leaving each ally
team's sight and radar, and every 5 seconds the squares of a grid over the map
each ally team sees; units' states and weapon targets; and every unit type as
the game loaded it. What stands at any frame follows from the unit lines. The
formats and the tables are in
[`state-extraction.md`](../research/state-extraction.md#4-state-snapshots).

Every run fetches the engine, game version and map named in the replay's
header, uses one engine per replay with its own write directory and a free
port, and is rejected on any desync warning, non-zero exit code or timeout.
Games are played whole, to the end of the replay, in `data/state-v8`; every
table built from them (the decision, policy and army tables of
[ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)) reads
them by default. The JSON lines are kept next to the tables, so a new table
layout is a conversion of seconds instead of playing the games again.

The evaluation games of builds before format 8 stay readable (the games
re-simulated in format 7, `data/state-v7`, are no longer kept): the state
reader gives a game of an older format the newest schema with the newer tables
empty, and every table built from it falls back to what format 7 holds (places
every 5 s, no structure health, no damage per unit).

## Consequences

- We keep several engines and many game versions on disk: about 0.4 GB for the
  top three engines of the slice and a few GB of game versions.
- Throughput is bounded by RAM, not cores, so games are re-simulated as a
  growing sample, in bulk on spot instances
  ([ADR 0013](0013-re-simulate-in-bulk-on-spot-instances.md)).
- The state is the spectator's full view. Training uses only what the player's
  side could see: its own and its allies' state, and enemy units while in an
  ally team's sight or radar
  ([ADR 0004](0004-play-under-human-like-limits.md)).
- Each addition to the format means playing the games again; static map data
  has room as a table of its own.
- Whole games make every table larger: about 81,900 game minutes for the 2,991
  games instead of 55,600 in their first 20 minutes, so the tables are built a
  few games at a time and the loaders read a game at a time.
- Revisit if a replay stops re-simulating exactly, or if the cost per game
  makes the needed part of 8v8 games too expensive even in the cloud.
