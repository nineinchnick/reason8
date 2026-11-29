# Where players really start

## Summary

The start point a replay records is the player's last pick, and the game
refuses some picks, so it is not always where the commander started: in 2,996
re-simulated games 5% of commanders started more than 50 units from it and
1.9% of players at another position. The refusals follow BAR's spawn rules,
and most can be replayed only with the lock messages of the raw replay. An
opening built more than 700 units from its recorded start is in 73% of cases
one of these, and past 700 units the count per distance stays flat.

What to use: where a game was re-simulated, take the start from where the
commander was created; elsewhere drop an opening whose first buildings are
more than 700 units from the recorded start rather than give it another
position, as
[ADR 0014](../decisions/0014-take-positions-from-the-map-metadata.md) records.
The decision table takes the position from the commander
(`with_spawn_positions` in `reason8.context.table`), and the opening dataset
drops the openings built away (`BUILT_AWAY_DISTANCE` in
`reason8.openings.dataset`).

Data: the opening dataset `openings_v2` (670,814 openings of 42,095 games on
the three maps of the slice, built on 2026-11-24) and the 2,996 of its games
that were re-simulated by 2026-11-28
([ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md)),
47,617 players. The game's rules are those of `game_initial_spawn.lua` and
`game_draft_spawn_order.lua` in BAR's `luarules/gadgets/` (read in game
version test-32096).

## How a start is chosen

Before the game, each player clicks a start point. Every click is sent to all
players as a start position message (`STARTPOS`), and the replay keeps them
all: the start picks table of the parsed replays
([`replay-format.md`](../reference/replay-format.md#tables)). The start point
in the replay's header is the player's last pick: so it is for every one of
the 47,617 players.

The game does not take every pick. BAR's spawn gadget answers each one
(`AllowStartPosition`) and refuses it:

- once the player has locked their place: BAR's ready button sends the
  LuaRules message `locking_in_place`, and `unlocking_in_place` undoes it;
- when it is within 350 map units of another team's accepted start
  (`tooCloseToSpawn`);
- outside the player's start box, or where the commander cannot stand;
- in a draft lobby (`draft_mode`), when it is not the player's turn.

A refused pick stays in the replay, and the commander starts at the player's
last accepted pick.

## How often

In the re-simulated games the state records where each commander was created
at frame 0. Against the start in the replay's header:

| map                      | players | commander elsewhere | other position |
| ------------------------ | ------- | ------------------- | -------------- |
| All That Glitters v2.2.3 | 21,561  | 5.2%                | 1.9%           |
| Supreme Isthmus v2.1     | 21,498  | 5.1%                | 1.9%           |
| Rosetta 1.4.4            | 4,558   | 4.6%                | 1.8%           |

*Commander elsewhere*: created more than 50 units from the recorded start.
*Other position*: the spawn point nearest to the commander, on the player's
side, is not the recorded position.

Replaying the refusals on the picks alone, without the LuaRules messages,
finds the real start of 9% of the moved commanders: the 350-unit rule explains
few of them. With the lock messages from the raw replays, on 60 sampled games,
it finds 80% of them (78 of 98), and gets 22 of 851 others wrong; the rest
need the draft turns.

## What it does to the openings

The first buildings of an opening are placed near the commander. Measured by
the distance from the start to the nearest of the opening's first three
structures:

| from                    | players | further than 700, by map |
| ----------------------- | ------- | ------------------------ |
| the replay's start      | 47,617  | 2.4% to 2.6%             |
| where the commander was | 47,617  | 0.1% to 0.4%             |

Of the openings built more than 700 units from the recorded start, 73% are
those of players whose commander started at another position.

Over the whole dataset, by 100 units of that distance from the recorded start:

| from (units) | openings |
| ------------ | -------- |
| 0            | 100,026  |
| 100          | 538,243  |
| 200          | 9,127    |
| 300          | 3,182    |
| 400          | 1,784    |
| 500          | 1,355    |
| 600          | 1,096    |
| 700          | 924      |
| 800          | 851      |
| 900          | 779      |
| 1,000        | 823      |
| 1,100        | 803      |
| 1,200        | 799      |
| 1,300        | 650      |
| 1,400        | 589      |

95% of openings are within 200 units. The count falls steeply to about 1,000
per 100 units at 600, and from 700 on stays about flat: buildings at some
other place, not a start position's spread. Beyond 700 are 15,971 openings:
2.1% on All That Glitters, 2.6% on Supreme Isthmus and 2.9% on Rosetta.

The nearest of three, not the median, is the measure because at two positions
of Rosetta (P4 and P12) players build their first extractor at the start and
the next ones about 1,300 units away: the median of the first three places is
beyond 700 for 62% of their openings, the nearest for 6 to 8%.

Starts that are not on the spot of their position (`on_spot`, 1.5 to 2.4% of
openings) mostly build near their own start; they are not the cause.
