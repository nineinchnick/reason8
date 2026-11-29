# 0011. Parse replays into tables, the one copy every pass reads

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

A replay records the commands players gave, not the game they were playing
([`replay-format.md`](../reference/replay-format.md)). Every order is a
command, so what players ordered, where and when can be read straight from the
replay. BAR's own `sdfz-demo-parser` turns replays into JSON with build
commands resolved to unit names, but it drops the ids of BAR's custom commands
and misreads the command id of batched widget orders, losing about 7% of the
build orders of an 8v8 game.

A parsed document is about 17 MB of JSON, more than half of it move commands,
and decoding one took about a third of a second however little of it a pass
needed. Many passes read only a few columns of many games: the position check,
first contact, the opening dataset, the measurements of actions per minute and
reactions.

## Decision

- **Orders come from the replay's commands.** Replays are parsed with the
  pinned standalone `sdfz-demo-parser`, and the command packets are read again
  from the replay file by our own reader (`reason8.replays.sdfz`) to recover
  the correct command ids. A mismatch between the two is an error, not a
  guess.
- **The Parquet tables are the one copy of the parsed replays.**
  `reason8 parse` turns each replay into one document in memory and keeps it
  only as rows of tables: one row per command, selection, lifecycle event,
  chat message, map drawing, start pick, resource share, player and game, and
  per sample of the end-of-game statistics. They hold everything the document
  holds but the names of players and spectators; a field of the document
  without a column is an error, not a field dropped. The tables and their
  columns are in [`replay-format.md`](../reference/replay-format.md#tables).
- **Every pass over the parsed replays reads the tables, and only them.** Only
  `reason8 parse` writes them.

## Consequences

- Parsing is fast (about 1.6 s of wall time per replay with 8 jobs) and needs
  no engine, so every downloaded replay is parsed. A pass reads only the
  columns it needs: on two weeks of the slice the opening dataset takes 14 s
  in one process instead of 288 s with four.
- A field the parser output has and the tables do not keep, or one the parser
  does not emit yet, needs every replay parsed again: 88.5 hours of compute
  for the 42,931 replays of the slice, and the replays must be kept. This is
  accepted for one copy of about 64 GB instead of two. A new layout of the
  tables alone does not need the replays:
  `reason8.replays.tables.replay_documents` gives the documents back.
- The tables keep user ids, for the join with the match dumps, and chat text,
  so they must not be published
  ([ADR 0010](0010-download-and-store-the-data.md)).
- The commands do not show the game: resources, what stood where, what a
  player saw. That comes from re-simulating the replay
  ([ADR 0012](0012-re-simulate-replays-headlessly-for-game-state.md)).
