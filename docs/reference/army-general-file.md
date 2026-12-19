# The army general's file

The files the bot's library reads the army's general from, the network that
places the army by class with `army_control=general`. What the general does in
a game is in [`in-game.md`](in-game.md#placing-the-army-by-class). The code is
`tools/export_army_general.py` and `ai/native/GeneralController.h`.

## Format 3

Besides the team's units, allies, recent events and contacts, a general of
format `reason8.army-general/3` reads what else the team knew
(`reason8/army/sql/general/08_knowledge.sql`): buildings by kind, the enemy it
remembers, which cells are in sight and how long others have been out of it,
enemy towers' and anti-air's reach (with the towers whose weapon strikes the
whole map, Juno and strategic missiles, also apart from the others), wrecks,
enemy commanders last seen, enemy starts not yet seen cleared, the armies'
damage and second-tier share, the incomes, and each cell's height, water and
passable ground. Fighters are a class of their own. A general whose manifest
gives `"starts": "map_spots"` places the enemy starts as its training did: the
map's recommended start spots on the side the ally team does not hold, from
the bundle's `maps.json`, with the spot across the front paired to the player
as `reason8.army.general.across_front` pairs it. Which spot each enemy took is
known only once seen. A general without the rule reads the enemy teams' starts
of the start script, as it trained. The manifest lists the channels the
network reads; the library computes them all and passes those. A general of a
model trained on whole games (`last_frame` null in its settings) reads the
game time as it is. This includes training with `--late-share` or
`--last-minute 0`. The default training stops at 18:00. Its model caps the
time input there unless `clamp_game_time=off`.

For export, pass `--unit-classes GAMES/unit_kinds.parquet` to
`tools.export_army_general`. This table includes the fighter class the general
learned. The
[training recipe](../research/learned-retreat.md#train-with-the-same-games-and-settings)
uses the same unit definitions for placement and retreat.
