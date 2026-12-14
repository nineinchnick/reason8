# The player army models' files

The files of the four models that learned from players' army orders, in the
form the bot's library reads, and the inputs each needs, in order. The live
army controller builds these inputs from the game and runs the models:

```mermaid
flowchart LR
    interval["each 6-frame interval"] --> when{"first MOVE yet?"}
    when -->|no| first["first_move.onnx"]
    when -->|yes| clock["clock.onnx"]
    first --> which["selection trees"]
    clock -->|"MOVE, same or new group"| which
    which --> where["destination.onnx"]
    where --> move["MOVE to each unit's point"]
```

The models were trained offline on the player orders of 24 replays and scored
on 24 others: the `games.parquet` of the orders directory the export reads
lists them with their split
([`army-dataset.md`](army-dataset.md#player-orders)). None has played a game
yet. [Machine-learning terms](architecture.md#the-terms). The code is
`tools/export_army_control.py`, `ai/native/OnnxModel.h` and
`ai/native/ArmyTrees.h`.

```sh
uv run python -m tools.export_army_control data/models/army_control_v1 \
    --clock adjusted/memory.pt --clock-report adjusted/memory.json \
    --first-move first.json --windows with-units \
    --selection-orders orders \
    --map map/fits/previous.pt --map-report map/fits/previous.json \
    --map-orders orders --map-inputs map
# installs the files next to the policy
uv run reason8 bot build ... --army-control army_control_v1
```

The options name the outputs of the training commands in
[`army-dataset.md`](army-dataset.md) and of the map fit below. The selection
trees were never saved by their fit, so the export trains them again with the
same recipe on `--selection-orders`, which gives the same trees on the same
rows. The export then checks every file against its vectors and prints the
largest errors.

## The files

`reason8.army-control/1`, a folder:

`manifest.json`
: The format, the interval (6 frames) and the last frame the models were
  trained on (36,000, minute 20). For each model its file and SHA-256, its
  inputs by name in order, its outputs, the cutoffs, the checkpoint it came
  from and how its training went.

`clock.onnx`
: When the player acts after their first MOVE, one interval per call.

`first_move.onnx`
: When the player moves an army for the first time, one interval per call.

`selection_state.json`, `selection_replacement.json`
: Which units the player selects for a MOVE: decision trees, format
  `reason8.army-trees/1`.

`destination.onnx`
: Where the selected units go, one MOVE per batch row.

`vectors.json`
: Inputs from validation games (the destination's from one game) with the
  outputs PyTorch and XGBoost give for them. `bot build` leaves it out of the
  AI folder, so a loader there checks the models' hashes, not the vectors'.

Every tensor in `vectors.json` is `{"dtype", "shape", "values"}`, its values
flat in row-major order, `null` for a missing number. The ONNX graphs take any
batch size (and any number of units for the destination). ONNX Runtime must
give PyTorch's outputs within 1e-5, relative to values above one; the
destination's center and points within 1e-4, because sixteen reweightings of a
thousand candidate points add up single precision's rounding (1e-4 of a
6,000-unit map is under one map unit). The trees' margins must be XGBoost's to
the bit.

`ai/native/test_army_models.cpp` checks `tests/models/army_control`, small
random models of every kind, in every build of the library
(`ai/native/test.sh`); `python -m tools.export_army_control` writes the real
ones and `test_army_models <folder>` checks them through ONNX Runtime. The
small models come from the export's `write_synthetic`, and a Python test fails
when they differ from what it writes; after a change to the export, rewrite
them:

```sh
uv run python -c "from tools.export_army_control import write_synthetic; write_synthetic()"
```

## When to act

Both timing models take one row per player per interval: the interval that
starts at frame `start` (a multiple of 6) sees only what happened before
`start`. `history` has 26 numbers, in this order. A missing value is 0.

- `start`: `start / 36000`.
- `moved`, `fought`, `attacked`: 1 when the last army command before this
  interval was a MOVE, FIGHT or ATTACK.
- `formation`, `queued`: the last army gesture was a formation drag, was
  queued with shift.
- `same`, `shared`: the last gesture's units were the same as, or shared a
  unit with, the gesture before it.
- `updates`, `orders`: log1p of the gestures and of the new orders (steps) in
  the last interval that had army commands.
- `size`: log1p of the units of the last gesture.
- `spacing`: log1p of the frames between the last gesture and the one before
  it.
- `last_size`: log1p of the units of the last MOVE.
- `last_frame`, `last_move_frame`: log1p of `start` minus the frame of the
  last command, of the last MOVE.
- `dx`, `dz`: `asinh(d / 256)` of the last gesture's MOVE point minus the
  previous gesture's.
- `no_command`, `no_move`: 1 when the player has given no army command, no
  MOVE.
- `finished`, `unfinished`: log1p of the mobile army units (classes of
  `reason8.analysis.unit_classes.ARMY`) the player owns, finished or still
  being built.
- `arrivals`, `departures`, `completions`: log1p of the army units that came
  into the player's hands, left them or were finished in the six frames before
  `start`.
- `since_arrival`, `since_completion`: log1p of the frames since the last
  arrival and completion.

The clock (`tools/forecast_army_clock.py`, `RosterClock`) carries a memory of
32 numbers: `state` starts at zeros at frame 0, and each call's `next_state`
is the next call's `state`. It is called every interval, acting or not. Its
four classes:

- 0 `nothing`: no new army order;
- 1 `other_command`: a command other than MOVE;
- 2 `move_same_group`: a MOVE with a unit of the last MOVE;
- 3 `move_new_group`: a MOVE with none of the last MOVE's units.

Offline the clock proposed a MOVE when `p2 + p3` reached the manifest's
`cutoffs.move` and a new group when `p3` reached `cutoffs.switch` times
`p2 + p3`. Both were set on the training games.

The first MOVE model (`tools/first_army_move.py`) reads only `start` and the
last seven numbers. `probability` is the chance the first MOVE comes in this
interval, given it has not come yet; it is 0 when the player owns no army
unit. It has no cutoff: offline it was only scored as a chance (how well the
chances of each interval add up to when players start), so the controller
chooses how to act on it.

## Which units

At a MOVE, one row of 38 numbers for every mobile army unit the player owned
one frame before, finished or not (`tools/army_selection.py`,
`tools/sql/army_selection/`). "The last MOVE" is the player's last MOVE
gesture before this frame; a unit's last MOVE is the last one it received in
its current life. A missing value is NaN, never 0: the trees send missing
values their own way.

- `frame`: the frame of the MOVE.
- `gap`: frames since the last MOVE.
- `previous_size`, `shift`, `formation`: the units of the last MOVE, whether
  it was queued, whether it was a formation.
- `roster`: how many candidates this MOVE has.
- `moves`: how many MOVEs the player gave through the last one.
- `group_size`, `age`, `moves_since`, `orders`: the units of this unit's last
  MOVE, frames since it, the player's MOVEs since it, the MOVEs this unit
  received.
- `repeat`: 1 when this unit was in the last MOVE.
- `radius`: distance of this unit's last point from its MOVE's center.
- `group_distance`: distance of the last MOVE's center from the center of this
  unit's last MOVE.
- `finished_age`: frames since the unit was finished, 0 while being built.
- `health`: percent, at the last position sample before the MOVE.
- `speed`, `range`, `metal`: of the unit type.
- `x`, `z`: the last position sample, or where the unit was made.
- `distance`, `to_point`: from the last MOVE's center, from the unit's last
  point; `offset_x`, `offset_z`: from the unit's last point.
- `same_type`, `fresh_type`: candidates of this unit type, and of those the
  ones never given a MOVE; `unmoved`: candidates never given a MOVE.
- `motion`, `damage`: distance moved and health lost since the position one
  second earlier.
- `scout` ... `naval`: 1 for the unit's class.

Use `selection_replacement` when the clock says `move_new_group`, otherwise
`selection_state`, as the offline comparison of whole orders (time, units and
points) did. The separate switch model of `tools/forecast_army.py` is not
exported. A unit is selected when its probability reaches the manifest's
`cutoff` (0.5); when none does, the most probable one, the lowest unit ID
among ties.

A trees file holds `inputs`, `base_margin` and `trees`. A tree is six arrays
over its nodes: `feature` (-1 for a leaf), `threshold`, `left`, `right`,
`default_left` and `leaf`. A split goes left when its input is below the
threshold, or is missing and `default_left` is set. The margin is the base
margin plus each tree's leaf in order, in single precision; the probability is
`1 / (1 + exp(-margin))`.

## Where to

One batch row per MOVE, with the selected units as its units
(`tools/army_map_data.py` `pack`, `tools/army_map_model.py`,
`tools/sql/army_selection/map_orders.sql`). Map positions are in map units.
Here a MOVE counts only when its points are known
([`army-dataset.md`](army-dataset.md)); in training an unclear gesture was
skipped, so "the last MOVE" can be an older one. A unit's earlier point is its
own last MOVE point in this life, or else the center of the player's last
MOVE, or else its position.

`grid`
: uint8 `[batch, 11, 32, 32]`, channel, row (z), column (x), the cell of a
  point `floor(32 * x / map width)`. Counts up to 255: own, allied and
  directly seen enemy units, mobile then static, one frame before the MOVE,
  unfinished ones too; then the selected units' positions and their earlier
  points; then 1 at the own start, the allied starts and the map's public
  start positions known by then.

`group`
: float `[batch, 10]`: the cell's width and depth (map size / 32); the mean of
  the units' earlier points (`anchor`); the mean of their positions
  (`current`); the own start (`home`, 0, 0 while unknown); the center of the
  player's last MOVE (`previous`, `current` when there is none), each as x, z.

`features`
: float `[batch, units, 25]`, per unit: `frame / 36000`, `log1p(gap) / 6`,
  `log1p(recipients) / 4`, `log1p(previous_size) / 4`, `shift`, `formation`,
  `log1p(orders) / 5`, `repeat`, `health / 100`, `log1p(finished_age) / 9`,
  `speed / 100`, `range / 500`, `log1p(metal) / 7`, `log1p(elapsed) / 6` and
  whether `elapsed` is missing, where `recipients` is the number of selected
  units and `elapsed` the frames since the unit's earlier point (missing
  values 0); then `asinh(d / 256)` of a difference `d`, x then z: position
  minus `current`, earlier point minus `anchor`, the movement over the last
  second, earlier point minus position, `previous` minus `current`.

`offset`
: float `[batch, units, 2]`: the earlier point minus `anchor`, divided by 256.

`valid`
: bool `[batch, units]`: the slot holds a unit. A row needs at least one: the
  unit inputs are averaged over the valid slots, so a row with none gives NaN
  in every output of that row (the other rows are not affected).

The outputs: `logits` over the 1,024 cells (`row * 32 + column`), `correction`
the point within each cell, `layout` each unit's place in the formation,
`center` the point that minimizes the expected distance over the cells, and
`points`, each unit's destination: `center + 256 * layout`.

The map fit, whose `previous` model (with starts and the last group's point,
eight passes) is the one exported:

```sh
uv run python -m tools.army_starts orders map/starts.parquet
uv run python -m tools.army_visibility orders map/visibility
uv run python -m tools.army_map_orders orders map/points
uv run python -m tools.forecast_army_map orders map map/fits --previous
```
