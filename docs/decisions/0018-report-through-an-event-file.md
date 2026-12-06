# 0018. Report what the bot did through an event file; keep the engine log for people

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

Everything we learn about what the bot did in a game, `reason8 bot check`,
`reason8 eval fights` and the comparisons of the model's inputs with the state
export, used to be parsed back out of free-text lines of the engine's log
(`infolog.txt`) with regular expressions. Every change of wording in the
library could break a parser without an error, numbers were rounded into
prose, the lines of several AIs and of the engine interleaved, and in a lobby
game the bot's lines were 90% of a 35 MB engine log, which a player sends when
something goes wrong.

## Decision

Our library writes its events to a file of its own, one JSON object per line
with a stated, versioned schema
([`event-file.md`](../reference/event-file.md)): one file per game for all its
AIs in the engine's writable data directory, next to the engine's log and
demos, written from a bounded buffer on a slow step and at release, capped in
size, and off with the AI option `event_file=off`. The Python side reads it
through one module (`reason8.bot.events`) into typed records; for a game
without a file it reads the same records from the engine log
(`reason8.bot.engine_log`), so old runs and games of other builds stay
readable.

The engine log keeps what a person reading it needs: errors, refusals, the
model files loaded, and one summary per team when the AI ends.

## Consequences

- A new measurement reads a field, not a sentence; the library can reword or
  drop a log line without breaking a reader, and adds a kind or a field
  without a reader's change. A changed meaning of a field bumps the schema
  version, which old readers skip.
- The library's list of kinds and the reader's are checked against each other
  by a test; a new kind needs both.
- The engine-log parsers stay for games without a file and must not be
  extended: new facts go into the event file only.
- A game's facts are in two places on a player's machine: a bug report needs
  the event file as well as the engine log.
