# The army general's file

The files the bot's library reads the army's general from, the network that
places the army by class with `army_control=general`. What the general does in
a game is in [`in-game.md`](in-game.md#placing-the-army-by-class). The code is
`tools/export_army_general.py`, `tools/export_army_general_push.py`,
`tools/export_army_orders.py`, `ai/native/GeneralController.h`,
`ai/native/GeneralNetwork.h` and `ai/native/ArmyOrders.h`. The ONNX files
carry none of the exporter's debug text (`doc_string`, `metadata_props`),
which holds paths of the exporting machine. `provenance.json` in the folder
says [how the general was made](shipped-models.md#how-a-model-was-made). The
manifest does not list it, and the library never gets it.

## Format 3

Besides the team's units, allies, recent events and contacts, a general of
format `reason8.army-general/3` reads what else the team knew
(`reason8/army/sql/general/08_knowledge.sql`): buildings by kind, the enemy it
remembers, which cells are in sight and how long others have been out of it,
enemy towers' and anti-air's reach (with the towers whose weapon strikes the
whole map, Juno and strategic missiles, also apart from the others), wrecks,
enemy commanders last seen (every enemy type counts as the one the engine
shows an opponent, so a decoy commander as a commander), enemy starts not yet
seen cleared, the armies' damage and second-tier share, the incomes, and each
cell's height, water and passable ground. Fighters are a class of their own. A
general whose manifest gives `"starts": "map_spots"` places the enemy starts
as its training did: the map's recommended start spots on the side the ally
team does not hold, from the bundle's `maps.json`, with the spot across the
front paired to the player as `reason8.army.general.across_front` pairs it.
Which spot each enemy took is known only once seen. A general without the rule
reads the enemy teams' starts of the start script, as it trained. The manifest
lists the channels the network reads; the library computes them all and passes
those.

Only a general trained on whole games plays: with `--late-share` or
`--last-minute 0`. Its settings give `last_frame` as null. The default
training stops at 18:00; the export refuses its model, and the library refuses
a manifest whose `last_frame` is missing or not null.

For export, pass `--unit-classes GAMES/unit_kinds.parquet` to
`tools.export_army_general`. This table includes the fighter class the general
learned. The
[training recipe](../research/learned-retreat.md#train-with-the-same-games-and-settings)
uses the same unit definitions for placement and retreat.

A format 3 general trained with `--pings` exports a second ONNX output
`ping_logits` of shape `(batch, 3, 144)` alongside `log_shares`, includes
`ping_logits` in `vectors.json`, and adds a `pings` object to `manifest.json`
listing `kinds`, `labels`, per-kind `thresholds` (each in `[0.5, 1.0)`),
`bot_cap_20m`, `bot_bucket_cap`, `bot_refill_frames`, `team_bucket_cap`, and
`team_refill_frames`. Models exported without `--pings` omit both the output
and the `pings` manifest key.

### Optional worker retreat predictions

The worker extension adds no files. The army keeps its original trees, unit
classes, and cut. With a builder policy, the general uses worker predictions
for [live retreats](in-game.md#commander-and-mobile-builder-retreats). The
exporter and promotion checks require all three additions together.

- In `retreat_trees.json`, `workers.commander` and `workers.builders` each
  hold a complete `reason8.army-trees/1` ensemble. Each has its own starting
  score, its key as its name and the army's 20 inputs in the same order.
- In `retreat_units.json`, `workers` maps each definition to `role`, `metal`,
  `health`, `speed` and `range`. The roles `commander`, `ground`, `rezbot` and
  `air` use class indices 7 through 10 respectively. Workers do not count as
  nearby army units.
- In `manifest.json`, `retreat.workers.format` is `reason8.worker-retreat/1`.
  Its `models` object maps `commander` to `commander` and each other role to
  `builders`. Its `cuts` object lists only enabled roles, each with a finite
  probability above zero and at most one. The army option
  `general_retreat_cut` does not override them.

### A general that decides pushes

A format 3 general can also decide when the player pushes and at which enemy
start. It is still one `general.onnx`. The manifest then has a `push` object
with the `cut`, the chance from which the player pushes. The network applies
the cut itself. The manifest repeats it so that the library can check it.

The network answers one moment at a time:

| tensor        | direction | type and shape           | holds                                                      |
| ------------- | --------- | ------------------------ | ---------------------------------------------------------- |
| `inputs`      | in        | float, 1 x 116 x 12 x 12 | every channel the library makes                            |
| `on_map`      | in        | float, 1 x 144           | 1 for a cell of the map, else 0                            |
| `last_target` | in        | int64, 1                 | the start pushed at the last tick, -1 for none             |
| `shares`      | out       | float, 1 x 9 x 3 x 144   | shares, not logarithms, of the push when the player pushes |
| `push_chance` | out       | float, 1                 | the chance that the player pushes                          |
| `push_target` | out       | int64, 1                 | the cell of the start pushed at, -1 for none               |
| `ping_logits` | out       | float, 1 x 3 x 144       | as for a plain general                                     |

The network works out what the whole side shares, such as the ratio of the
armies, from `inputs`. The library therefore adds nothing the team could not
see. A start is a cell of the player's own grid, which is turned so that the
player's start is in the low corner.

`last_target` is the push of the last 30-second tick, as in training. It is -1
at the start of a game and after a tick at which the player held. A decision
between two ticks, after a sighting or a loss, is told the same target and
does not change it. A tick without an army makes no decision and changes
nothing.

The library refuses such a general at the start of the game when:

- the manifest has a `push` and the network does not decide pushes, or the
  other way round;
- the cut is not a number between 0 and 1;
- an input or output has another name, type or shape than the table's;
- it does not answer this map without units on it.

During the game the general skips a decision when the network's answer is not
valid. Every such decision leaves a `general_failed` notice, which
`reason8 bot check` reports as an error. After three in a row the general
stops, and BARb commands the army from then on. An answer is not valid when:

- a share is negative, not a number or off the map, or a class's shares do not
  add up to one;
- the chance is not a number from 0 to 1;
- the push does not follow from the chance and the manifest's cut;
- the target is not a start still uncleared.

`tools.export_army_general_push` makes the folder from the network, the
answers PyTorch gave for some moments and the plain general it was trained on
top of. It takes that general's tables, retreat and ping settings, and checks
that the network answers the same as that general wherever the player holds.
It removes what the exporter noted of the exporting machine from the network,
and `general.source` keeps the SHA-256 of the file it was given.

The library cannot read the cut inside the network. The commands that export,
build with, promote or check such a general compare it with the manifest's,
and the network's inputs and outputs with the table's.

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
give the step the network trained on, `step_frames`. The test vectors give the
destinations twice: at the plan's first choice, and at the likeliest cell at
least 1,500 map units from it.

The library reads format 4 with `ai/native/ArmyOrders.h`. It refuses a
manifest of another format or classes, graphs whose bytes are not the ones it
names, and graphs with other inputs or outputs than it names. It refuses
inputs that are not whole moments and a main target off its moment's map.
`ai/native/test_army_general.cpp` runs the body on the vectors' inputs and the
destinations on the body's own features, as the player will, at both targets.
The army's controller does not play this format yet.
