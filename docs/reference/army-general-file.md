# The army general's file

The files the bot's library reads the army's general from, the network that
places the army by class with `army_control=general`. What the general does in
a game is in [`in-game.md`](in-game.md#placing-the-army-by-class). The code is
`tools/export_army_general.py`, `tools/export_army_orders.py`,
`ai/native/GeneralController.h` and `ai/native/ArmyOrders.h`. The ONNX files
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
enemy commanders last seen (an enemy decoy commander counts as one, as the
engine shows it to an opponent), enemy starts not yet seen cleared, the
armies' damage and second-tier share, the incomes, and each cell's height,
water and passable ground. Fighters are a class of their own. A general whose
manifest gives `"starts": "map_spots"` places the enemy starts as its training
did: the map's recommended start spots on the side the ally team does not
hold, from the bundle's `maps.json`, with the spot across the front paired to
the player as `reason8.army.general.across_front` pairs it. Which spot each
enemy took is known only once seen. A general without the rule reads the enemy
teams' starts of the start script, as it trained. The manifest lists the
channels the network reads; the library computes them all and passes those. A
general of a model trained on whole games (`last_frame` null in its settings)
reads the game time as it is. This includes training with `--late-share` or
`--last-minute 0`. The default training stops at 18:00. Its model caps the
time input there unless `clamp_game_time=off`.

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

### The focus

A general of format 3 may bring a second network that decides
[pushes at one place](in-game.md#pushing-at-one-place).
`reason8.army.focus.add_to_bundle` writes it into the general's folder as
`focus.onnx` and adds `focus` to the manifest. The general's own file does not
change, so two generals with the same `general.onnx` can play differently: the
SHA-256 of `manifest.json` tells them apart.

The network takes `inputs` (the channels the general reads, `cells`, `static`
and `global` in that order), `on_map` and `last_target` (one row per moment, 1
in the cell of the push until now, zeros for none). It answers `log_chances`,
one for no push and one for each cell, and `shifts`, what a push at the
likeliest cell adds to each class's log-shares. The shifts depend on that cell
alone.

`focus` in the manifest holds:

- `file` and `sha256` of the network, and the names of its `inputs` and
  `outputs`;
- `cut`, between 0 and 1: the player pushes when the cells' chances add up to
  it or more;
- `vectors`: the file with whole games played by PyTorch,
  `focus_vectors.json`, its `sha256` and the `tolerance`. An installed bot
  does not have this file;
- `provenance`: how the network was made and how well it trained. Nothing
  reads it in a game.

The library refuses a general whose focus has other names, bytes or sizes. It
also refuses an answer that is not finite where it has to be or whose chances
do not add up to one. `reason8.army.focus.check` plays the vectors again with
ONNX's own evaluator, and `ai/native/test_army_general.cpp` with the library's
code, both with the network's own memory of the last target.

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
