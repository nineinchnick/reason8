# 0009. Learn from recent ranked 8v8 games on three maps, across patches

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

BAR's public match dumps hold over 1.5 million games
([`dataset.md`](../reference/dataset.md)). Two maps dominate ranked Large
Team, and a third is far ahead of the rest. Lobbies are mixed in skill:
requiring a top-500-level lobby average leaves under 4k games, and skill
levels differ between maps. Replays older than about 2023 no longer download.

BAR ships a new game version about every day and a balance patch every few
weeks: 13 in 12 months, 5 of which touch what players order in the first
minutes ([`game-versions.md`](../research/game-versions.md)). On 142 Supreme
Isthmus games from 12 months, no shift in first factory, opening shape or
first orders stood clear of sampling noise; a frequency model trained on games
from before a patch predicted today's orders as well as one trained on as many
current games (within half a point), and adding them to current games gained
about two thirds of a point. A cutoff at the last opening-changing patch would
keep 30% of the Isthmus slice. The sample would miss a shift of a few points.

Some BAR widgets give orders for the player, and the replay records them like
the player's own. On the slice, 1.2% of openings come from players with a user
widget that gives build orders on its own, 88% of those one that copies a
constructor's queue to its guards; widgets that decide what to build are under
0.1%. The lobby option that disallows such widgets is not a reliable filter
([`automation-widgets.md`](../research/automation-widgets.md)).

## Decision

**The slice** is the defaults of `reason8.data.matches.select_matches()`:

- ranked Large Team games with exactly two teams of 8;
- on Supreme Isthmus v2.1, All That Glitters v2.2.3 and Rosetta 1.4.4 (exact
  map versions);
- from the 182 days before the newest game of the dump, pinned for the current
  data to 2026-05-23 .. 2026-11-22;
- at least 10 minutes long, with nobody leaving in the first 10 minutes;
- lobby average skill at or above that map's median;
- with a replay file.

Strong players are picked out per player, by rating, for weighting or an
evaluation set, rather than by filtering whole lobbies.

**Across balance patches.** The data keeps the whole window: no cutoff at a
patch, no recency weights and no version input. Each game records what would
be needed to change that: the game version and its build number, the opening
era (the first build of the last patch that changes openings,
`BALANCE_PATCHES` in `reason8.game.versions`) and the balance-changing lobby
options that are on. Versions are ordered by build number, never by date;
games whose version is not a release, or that have custom unit tweaks or stat
multipliers, are left out. A unit is identified by its name, with renamed
units mapped (`UNIT_RENAMES`) and openings that order a removed unit dropped.
Models are retrained monthly on the moved window. After a patch that changes
openings, the current model is measured on games after it, and the data is cut
at the patch (`select_matches(min_build=...)`) only if accuracy there is 2
points or more lower
([`game-versions.md`](../research/game-versions.md#routine-after-a-patch)).

**Automation widgets** are kept and flagged: the opening dataset records each
player's enabled user widgets, those that automate build orders
(`reason8.replays.widgets.AUTOMATION_WIDGETS`) and whether the player sent a
widget list at all, and each game whether the lobby let user widgets give
orders. Models train on every player; the flag is for evaluation.

## Consequences

- About 43k games and 687k openings, spanning several engines and about 200
  game versions, which matters for re-simulation
  ([ADR 0012](0012-re-simulate-replays-headlessly-for-game-state.md)).
  Rosetta, with about 1.1k games, tests how far models carry.
- Selections are reproducible only with explicit `since` and `until`; the
  default window moves with each dump rebuild.
- `BALANCE_PATCHES` and the list of automation widgets are kept by hand.
- Because the era is a column, a cutoff, weights or a version input can be
  tried later without rebuilding the data. The counting baselines are saved
  with the builds and units they were trained on (`TrainedOn`), which a check
  compares with a game's version; nothing runs that check when the bot is
  built or plays, and the trees the bot played first carried no such record.
- The widget flag is a lower bound: it misses players who turned off BAR's
  analytics widget and widgets not known by name. Built-in widgets are not
  flagged; the replay marks their orders (`via`).
- Revisit when 1v1 or other maps are needed, when older eras turn out to cost
  more than a point or two, or when a widget that decides openings by itself
  spreads.
