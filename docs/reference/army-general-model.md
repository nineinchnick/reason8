# The army general's files

The army's general is a small network that says how much of the player's army
each area of the map should hold 30, 60 and 120 s later, from what the
player's team knows now ([`army-general.md`](../research/army-general.md)).
This page is the form the bot's library reads it in and how the bot plays it
with `army_control=general`.
[Machine-learning terms](architecture.md#the-terms).

```sh
uv run python -m tools.export_army_general data/models/army_general_v1 \
    --run data/scratch/army-general/runs/home \
    --packed data/scratch/army-general/packed
# installs the files next to the policy
uv run reason8 bot build ... --army-general data/models/army_general_v1
```

The export checks the network against its test vectors and prints the largest
error; `ai/native/test_army_general.cpp` checks them again with the library's
code, on the small random network in `tests/models/army_general` at every
build and on a real export when given its folder.

## The files

Format `reason8.army-general/1`, in `reason8/army_general/` of the AI's
folder:

`general.onnx`
: The network (`reason8.army.general.General`): `inputs` (batch, 46 channels,
  12, 12) and `on_map` (batch, 144: the cells on the map) in, `log_shares`
  (batch, 3 horizons, 144) out, the logarithm of each cell's share of the
  army, minus infinity off the map.

`unit_classes.json`
: The class, metal and extractor flag of every unit type, as the training's
  queries counted them (the army table's `unit_classes.parquet`).

`maps.json`
: The metal spots of every map of the policy table, a channel of the inputs.

`vectors.json`
: Held-out moments' inputs and the outputs PyTorch gave for them, with the
  tolerance.

`manifest.json`
: The files with their SHA-256, the cell size (1024) and side (12), the
  horizons and the one played (60 s), the channels in order (`cells`,
  `static`, `global`), the settings of the moments and inputs
  (`tools.army_general_data.SETTINGS`), the moment kinds, `tilt_scale` and the
  training run's health. The library refuses a manifest whose channels or
  settings differ from its own.

## The inputs

The inputs are those the training's queries (`tools/sql/army_general`) build,
per cell of 1024 map units, in the player's frame: the map is flipped so the
player's start is in the low corner. `ai/native/GeneralInputs.h` builds them
from the library's own state, with the same names and order:

- **cells**: the player's army, scouts and structures, the allies' army,
  structures and extractors, the enemy army, structures, players and radar
  blips the team knows of, the team's units damaged in the last 30 s and metal
  lost in the last 60 s, the player's builders, commander and extractors, the
  player's share of its army, and the events of the last 90 s, each weighed by
  half every 30 s;
- **static**: on the map, the cell's place, its way towards the enemy
  (`front`), the starts (the player's, its allies', the enemy player across
  the front, the other enemies) and the metal spots;
- **global**: the game minute, the army's metal and units, the scouts' metal,
  whether a tick made the moment and the kinds of events that did, and
  `hidden` (0 in the game).

The library places units and counts them as the state export does (ADR 0022's
queries read the export): its own units at the export's 1-second samples, the
enemy where the engine shows it. The team's threats, hurt units and pings come
from the allied Reason8 AIs of the same process through a board per ally team
(`ai/native/TeamNews.h`); a teammate that is not a Reason8 AI in the process
gives none.

## When it decides

At the moments of its training: every 30 s from 0:30, while the player has
army, and when one of the events happens: a teammate's ping (`ping`, `help`
when it asks for help), the player's threat opening, a big one (2000 metal of
enemy army in sight within 1200 of it), an extractor or builder lost, enemy
army first seen in a cell, or the player's army arriving in a cell (15% of it,
and at least 300 metal, within 15 s). Events in the same 5 s stretch make one
moment at the first of them; in the stretch that starts at a tick they join
the tick. The library decides at the first trigger it knows of in a stretch,
with the kinds known by then.

## In the game

With `army_control=general` the library takes the army from BARb as with
`army_control=player` ([`in-game.md`](in-game.md#the-bots-own-army-control))
and, at every moment:

1. runs the network and takes the 60 s shares;
2. tilts them towards the enemy when asked: β times `tilt_scale` times each
   cell's way to the enemy is added to the cell's score before the shares are
   made again. The AI option `general_tilt` is `0` (no tilt, the default), a
   fixed β, or `explore`: β drawn uniformly from `general_tilt_levels` (by
   default `0,3`) for each 3-minute block from 1:30, from a stream seeded by
   the game and the team, its chance logged with the decision.
   `general_tilt_scale` overrides the manifest's scale, 2.40 by the
   calibration of the tilt;
3. moves the army towards the tilted shares with the **dispatcher, a labelled
   stopgap** standing in for the officer, the model that is to place the units
   from the general's map: a cell over its share by more than 10% of the army
   and 200 metal sends its nearest units, idle ones first, to the cell
   furthest under its share (the nearest cell under its share would be next to
   home for an army at home, and kept a tilted army there), as an attack-move
   to the cell's centre; at most 3 gestures a moment, each one action of the
   budget through the governor. A unit sent is not sent again for 30 s unless
   its destination's share halves. Scouts are left out.

A second stopgap, `clamp_game_time` (on by default), reads any time after
18:00, the training's last moment, as 18:00.

What the library logs ([`event-file.md`](event-file.md#the-kinds)): each
decision with its shares, β and its chance and the gestures
(`general_decision`), the governor's fate of held orders
(`general_gesture_resolved`), per minute where the army's metal stands
(`general_minute`), the decision times (`general_times`), and with
`log_inputs` on every input (`general_inputs`), which
`reason8 bot check --state` compares with the queries' over the state export
(`reason8.bot.general_inputs`).
