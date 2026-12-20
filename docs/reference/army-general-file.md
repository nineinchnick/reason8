# The army general's file

The files the bot's library reads the army's general from, the network that
places the army by class with `army_control=general`. What the general does in
a game is in [`in-game.md`](in-game.md#placing-the-army-by-class). The code is
`tools/export_army_general.py`, `tools/export_army_orders.py`,
`ai/native/GeneralController.h` and `ai/native/ArmyOrders.h`.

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

## Format 4

The network that decides the player's orders to the army
(`reason8.army.general.ArmyOrders`, trained by `tools.army_orders_train`) is
exported by `tools.export_army_orders` in format `reason8.army-general/4`. It
gives three answers: whether the player gives the army new orders now, the
main target's cell, and, given a main target, each class's destinations. The
answers need two networks. `orders_body.onnx` gives the first two answers and
the features. `orders_destinations.onnx` turns the features and the main
target's cell into the destinations, so the player runs it only when it gives
new orders, at the target it chose. The manifest says `"answers": "orders"`
and names both networks under `networks`. It has no horizons, and its settings
give the step the network trained on, `step_frames`. With `"headed": true` the
body's `inputs` hold, after the channels, one plane per class: the shares of
the class's metal per cell where the player's orders send it at the step, as
the training's answers count a unit (the last place of its queue while it is
more than 300 map units away, else where it stands), and zero at a first step
or after a step without an army. The test vectors give the destinations twice:
at the plan's first choice, and at the likeliest cell at least 1,500 map units
from it.

The library reads format 4 with `ai/native/ArmyOrders.h`. It refuses a
manifest of another format or classes, graphs whose bytes are not the ones it
names, and graphs with other inputs or outputs than it names. It refuses
inputs that are not whole moments and a main target off its moment's map.
`ai/native/test_army_general.cpp` runs the body on the vectors' inputs and the
destinations on the body's own features, as the player will, at both targets.
The army's controller (`ai/native/GeneralController.cpp`) plays this format as
[`in-game.md`](in-game.md#giving-the-army-orders-at-steps) describes. When it
loads the manifest it refuses a channel the library does not compute, with
`general_unknown` in the event file.
