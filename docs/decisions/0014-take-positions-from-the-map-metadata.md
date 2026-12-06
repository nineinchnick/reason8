# 0014. Take positions from BAR's map metadata

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Players open differently by where they start, and team games are played on
maps with established start positions
([ADR 0006](0006-one-network-decides-building-and-the-army.md)), so "position"
needs one definition that the data, the measurements and the bot share.

BAR already defines start positions. Its
[maps-metadata](https://github.com/beyond-all-reason/maps-metadata) repository
(`map_list.yaml`) holds, per map and layout (number of teams and team size),
recommended start positions (spawn points `P1`, `P2`, …), each with a role
(front, tech, air, sea), and the default start boxes. The lobby sends this to
every game as lobby options, so a replay records what its own game used.

Measured on 315 games of the three slice maps
([`maps/`](../research/maps/README.md)): 97.1 to 98.6% of starts are nearer to
a recommended position than half the way to the next, and 310 games showed the
positions. The two sides of a map list the same roles in the same order and
open alike at the same place of the list. Clustering the start points of
replays found the same eight places per side.

The start a replay records is the player's last pick, which the game may have
refused. In 2,996 re-simulated games 5% of commanders started elsewhere and
1.9% of players at another position
([`start-positions.md`](../research/start-positions.md)).

## Decision

A player's position is the recommended start position of their team's side
nearest to their start (`reason8.game.positions.replay_positions()`):

- The positions come from the game's own `mapmetadata_startpos` option, and
  from the pinned map list when the game has none. The layout is the one for
  the game's number of teams and its largest team, matched exactly.
- A team's side is decided for the whole team, from the mean of its starts.
- Every spawn point is a position of its own, with BAR's role: an 8v8 map has
  sixteen. A start is "on the spot" when it is nearer than half the way to the
  next spawn point.
- Where the game was re-simulated, the start is where the commander was
  created; elsewhere it is the recorded pick, and an opening whose first
  buildings are more than 700 units from it is left out rather than labelled
  with another position.

The map list is fetched at a pinned commit into the data directory
(`reason8 maps fetch`). Community names for positions (pond, geo, …) are
labels in the documents, not keys.

## Consequences

- Any map with recommended positions has positions without a replay being
  looked at: 66 of the 228 maps in the pinned list.
- Spawn point names mean nothing across maps; roles are the same words on
  every map, so a model that should carry over to an unseen map uses the role
  and the terrain. Since the two sides open alike, a model can share what it
  learns between them through the role and the place in the side's list.
- Exact starts in every game need the game's rules replayed on the start picks
  and the lock and draft messages, which the parsed replays do not keep yet.
- The pin is moved on purpose; a game older than a change of the list is
  compared with data it did not use.
- Revisit if BAR stops sending the options or changes their format.
