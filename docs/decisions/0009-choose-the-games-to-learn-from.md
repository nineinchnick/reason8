# 0009. Learn from recent ranked 8v8 games on three maps, across patches

- **Status:** Accepted
- **Date:** 2026-12-14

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

Many games of the slice are poor examples of play for part of the game. In the
4,498 re-simulated games, 26 were played in a mode that changes play and 18
ended before 10:00 of game time. In 38% a player resigned or left before 20:00
while the game went on, in 11% a player sat 3 minutes or more without a
command, in 21% a player took over a stopped teammate's army, and in 7% a
player was 20 or more skill points below the lobby
([`clean-games.md`](../research/clean-games.md)). Units given between
teammates are in two thirds of the games and are normal team play.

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

**Clean games.** Models learn from clean games only, and a game that is not
clean is left out whole, not cut per player. A game is clean when, besides
passing the header rules below:

- no mode that changes play is on (`PLAY_CHANGING_MODES` in
  `reason8.game.versions`: evolving commanders, zombies, a death mode other
  than commanders, water is lava, the Extra Units Pack, proposed unit reworks,
  a faction limiter), kept apart from the balance options that games may
  differ in;
- the game time reaches 10:00;
- before 20:00 of game time no player resigned or left while the game went on
  for 2 or more minutes, sat 3 or more minutes in a row without a command,
  used a widget that decides what to build, was 20 or more skill points below
  the lobby's average, or sent widget orders at a fixed rhythm;
- no player took over 1,000 metal or more of army from a teammate who had
  stopped.

Units given between teammates do not make a game unclean, nor does one side
being far ahead; results are reported with and without lopsided games. The
rules that need only the replay are checked before a game is re-simulated, so
no engine time goes to games that will be left out; the takeover is checked in
the re-simulated state. One table, `reason8 clean-games`
(`reason8.openings.clean`), holds the verdict and its reasons for every game,
and every sample and re-simulation list reads it.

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

**Automation widgets** are flagged: the opening dataset records each player's
enabled user widgets, those that automate build orders
(`reason8.replays.widgets.AUTOMATION_WIDGETS`) and whether the player sent a
widget list at all, and each game whether the lobby let user widgets give
orders. A game with a widget that decides what to build is not clean; a widget
that only copies a constructor's queue to its guards is kept.

## Consequences

- About 43k games and 687k openings, spanning several engines and about 200
  game versions, which matters for re-simulation
  ([ADR 0012](0012-re-simulate-replays-headlessly-for-game-state.md)).
  Rosetta, with about 1.1k games, tests how far models carry.
- About half of them are clean: 22,203 of 42,095 before re-simulation, and
  2,174 of the 4,498 re-simulated ones. Rosetta keeps about a quarter, about
  300 games, which caps what can be learned on that map.
- Selections are reproducible only with explicit `since` and `until`; the
  default window moves with each dump rebuild.
- `BALANCE_PATCHES` and the list of automation widgets are kept by hand.
- Because the era is a column, a cutoff, weights or a version input can be
  tried later without rebuilding the data. The counting baselines are saved
  with the builds and units they were trained on (`TrainedOn`), which a check
  compares with a game's version; nothing runs that check when the bot is
  built or plays.
- The widget flag is a lower bound: it misses players who turned off BAR's
  analytics widget and widgets not known by name. Built-in widgets are not
  flagged; the replay marks their orders (`via`).
- The thresholds of the clean-games rules are picked from one scan and kept in
  `reason8.openings.clean`; changing one means building the table again and
  the samples made from it.
- Revisit when 1v1 or other maps are needed, when older eras turn out to cost
  more than a point or two, or when a widget that decides openings by itself
  spreads.
