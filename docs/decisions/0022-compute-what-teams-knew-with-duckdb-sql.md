# 0022. Compute what teams knew at many moments with DuckDB SQL

- **Status:** Accepted
- **Date:** 2026-12-05

## Context

The samples a model learns from need, for every moment or order of a game,
what the team knew just before it: its units and their places, the enemy in
sight, the enemy it remembers
([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)). The
loaders rebuild that one moment at a time from the game's timelines
(`ArmyGame.at`, `GameEntities.at`), and the sample steps spent two thirds to
three quarters of their time there, in many small array calls per moment that
tuning could shorten but not remove
([`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild)).

The same views for all the moments of a game are joins: of the moments to the
stretches units live and are seen, and to the latest line before each moment.
Written as DuckDB queries they give `ArmyGame.at`'s rows exactly, 1.5 times
faster on one thread and 3.8 times on four, and the samples written from them
are the same files
([`army-dataset.md`](../reference/army-dataset.md#every-moment-of-some-games-at-once)).
The gain per thread is modest; what decides is that the queries use the
machine's other cores, which the sample steps left idle, and that a query
named for what it holds reads more easily than index arithmetic.

The policy samples do not gain: `GameEntities.at` builds a view of about 700
units in a few array calls, and the queries that give the same views take as
long on four threads as it does on one core, and a third longer on the longest
games
([`context-dataset.md`](../reference/context-dataset.md#many-frames-of-some-games-at-once)).

## Decision

What teams knew at the many moments of whole games is computed with **DuckDB
SQL over the games' Parquet files**, a few games to a run, not with a loop
over moments: for the army samples, which it makes twice as fast, and for the
policy samples too, which it does not, so that both sample steps make their
views one way and share the queries they have in common. The queries are plain
`.sql` files next to the module that runs them, run in order, each making
tables named for what they hold; settings and numberings come from the Python
constants as variables and small tables, so that they are defined once.

A change to such a step is checked by its output: the rows equal the loader's
at every moment of some games, and the files written are the same as before or
the differences are counted and explained. The loaders stay, for a view of one
moment (rollouts, baselines, the checks of the bot's inputs) and as what the
tests compare the queries with.

What a sample keeps of a view, the entities nearest to a place up to a limit,
is a query over the views too. Python keeps what is a sequence within one
moment or one file: a moment's gestures in order, the layout of the samples
and writing them.

## Consequences

- Each view has two implementations, kept equal by tests on a tiny game; a
  change to what a view holds is made in both.
- A worker of a sample step takes more memory (2.5 GB where the army samples
  took 2.1 GB, 3.7 GB where the policy samples took 3.0 GB on their longest
  games) and several threads; the rebuild sizes its processes by that peak.
- The policy samples pay for the one way with four threads a worker and that
  memory, for the time they took before; a faster way to make their views
  would be worth more there than it is for the army's.
- DuckDB's memory limit, threads and temporary directory are set explicitly in
  every process: left alone it takes most of the machine's memory.
- We would revisit this if the queries stopped matching the loaders in a way
  the tests cannot hold, or if a step's time moved to the Python that remains.
