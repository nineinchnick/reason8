# The decision table (`context_v4`)

The orders players gave their builders in their whole games, build orders and
jobs, with the builders that got them and the game state just before each. It
is built from the games of the context sample that have been re-simulated
([ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md)),
and it is what the builders' model, which decides the next order for an idle
builder
([ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)),
learns from and is scored on
([ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)).
What the builders, the jobs and the context add to prediction is measured in
[`context.md`](../research/context.md), the model trained on this table in
[`whole-game-model.md`](../research/whole-game-model.md). Code:
`reason8/context/`.

```sh
uv run reason8 context sample                  # once: which games
uv run reason8 context rebuild --only policy   # all of it, then the policy table and samples
uv run reason8 context build --keep-roles-of data/models/whole_game/builder_v2.json
                                               # data/state-v8 -> data/datasets/context_v4/
uv run reason8 context check --table data/datasets/context_v4   # the join, on 20 games
uv run reason8 context build --span opening --state-dir data/state \
    --out data/datasets/context_v2               # openings only, from the earlier state
uv run reason8 context measure --split test    # on context_v2: docs/research/context.md
```

`--span` says how far into each game the table goes: `whole` by default, to
the end of each game's state; 1200 seconds, the span the games of state format
7 were re-simulated for, builds the earlier `context_v3` from `data/state-v7`;
or `opening` for each player's opening only, up to their first contact.
`--keep-roles-of` keeps a count column for every unit role a trees' file
reads, which the neural policy's samples take from the table, besides the
roles of the table's own games. The openings-only table, `context_v2`, built
from the 10-minute format 5 games in `data/state`, is what
[`context.md`](../research/context.md) measured; `reason8 context measure`,
which holds every step in memory, reads it by default. The whole-game table's
opening part (`in_opening`) holds the same orders with the same builders and
state, but for the start positions, which `context_v3` and `context_v4` take
from where the commander was created. In their first 20 minutes `context_v4`
and `context_v3` hold the same rows with the same state
([`tables-of-format-8.md`](../research/tables-of-format-8.md)).

## What goes in

```mermaid
flowchart LR
    sample[("context-sample.parquet<br/>3,000 games")]
    openings[("openings_v2<br/>build orders")]
    tables[("replay tables<br/>job orders, selections")]
    state[("state tables<br/>game, resources, events")]
    units[("unit files<br/>in data/bar")]
    table[("context_v4<br/>decision table")]
    build["reason8 context build"]
    draw["reason8 context sample"]
    draw --> sample
    sample -- "reason8 headless list,<br/>headless batch" --> state
    openings --> draw
    sample & openings & tables & state & units --> build
    build --> table
```

The sample
: `data/logs/context-sample.parquet`: 3,000 games drawn by
  `reason8 context sample` with seed 48 from the `ok` games of `openings_v2`
  (1,350 Supreme Isthmus, 1,350 All That Glitters, 300 Rosetta), leaving out
  the games earlier batches had re-simulated, with `match_id`,
  `replay_file_name`, `map` and `split`. `context-sample.json` next to it says
  how a sample was drawn (the rule is in `reason8 context sample --help`).
  `reason8 headless list` writes their replays for `reason8 headless batch`,
  which re-simulates them: in state format 8 (`data/state-v8`) whole, in
  format 7 (`data/state-v7`) the first 20 minutes of each, in format 5
  (`data/state`) the first 10.

The players and the build orders
: The opening dataset (`openings_v2`,
  [`openings-dataset.md`](openings-dataset.md)) gives the players of the
  sample's games, their columns (map, faction, position, skill, where their
  opening ends) and the split of each game; a player whose opening the dataset
  dropped, or who gave no build order in it, is not in the table. Its rows are
  the build orders up to each opening's end. The build orders after it come
  from the commands of the replay tables (`data/tables`), numbered and named
  by the same code (`reason8.openings.dataset.numbered_orders`); those up to
  the opening's end must be the dataset's rows, or the build stops. A game is
  used once its state is there in format 5 or later (resources every second),
  reaches past the last order of its openings, and its replay is in the replay
  tables, whose commands and selections say which units each order went to.

The span
: A player's decisions end at their `until_frame`: the end of the game's state
  (of the span, with `--span` in seconds, if that comes first), or with
  `--span opening` the end of their opening (`cutoff_frame` of `openings_v2`).
  The games last 27.3 minutes on average, 81,900 game minutes for the 3,000 of
  the sample; 944 of the 2,991 of `context_v3` ended before 20 minutes.

The job orders
: The commands that give builders a job, up to the player's `until_frame`,
  from the replay tables: `GUARD`, `REPAIR`, `RECLAIM` and `RESURRECT`,
  clicked or sent by a widget.

The state
: The Parquet tables next to each state file in the state directory
  (`reason8/headless/tables.py`): `game` (teams, wind range, game version),
  `resources` (every second) and `events` (units created, finished, given and
  destroyed, and builders going idle). The snapshots, hits and damage are not
  used, nor what formats 7 and 8 add
  ([below](#what-the-state-has-that-the-table-does-not-read)).

The unit types
: The unit files of each game version, installed in `data/bar` by
  `reason8 headless setup` (`reason8/game/unitdefs.py`): the build power
  (`workertime`) of each unit, its build list and the jobs it can do. They are
  read as written; what the game changes when it loads them is not applied.

## Builders

A `COMMAND` packet goes to the player's selection, the last `select` event of
the player before it in the replay's stream; an `AICOMMAND` or `AICOMMANDS`
packet goes to the units it lists (`reason8.context.builders.command_units`).
The re-simulated game says what each of those unit ids was in the order's
frame: its type, its team, whether it was alive and finished. A unit id used
again after its unit died names the new unit from then on.

The builders of an order are the units it went to that were the player's,
alive, and can carry it out: a build order the units whose build list has the
unit, a job the units that can do the job. Units in the selection that cannot
carry it out ignore it, as they do in the game. Each builder has a kind:

commander
: A unit with `customparams.iscommander`.

factory
: A structure with a build list.

construction
: A mobile unit with a build list (construction bots, vehicles, aircraft,
  ships, combat engineers).

tower
: A structure with build power and no build list (construction turrets).
  Players leave them on fight: in the first 150 games of the validation split
  of the decision table, 29,143 of the 31,228 construction turrets finished
  (93%) got a fight command, a patrol almost never (107 commands), and fight
  was 40% of all commands to turrets. Nearly all of them come from players'
  widgets (`AICOMMAND`), BAR's own for immobile builders first, which give a
  turret fight again whenever it falls idle: a median of 8 a turret, the first
  a median 10 s after it is finished. The first command almost every turret
  gets (30,915 of 31,228) is the low build priority BAR's builder priority
  widget gives it. By hand players give turrets reclaim (51% of their
  commands), repair (28%) and guard (10%), fight 1%. A fight is not an order
  of the table: the turret is busy on it, and the repair and reclaim commands
  the widgets give it in between become its rows, so turrets are 17% of the
  table's rows, most of them assists from `AICOMMAND`. The bot gives its
  turrets the same fight as that widget and takes no decisions for them
  ([`in-game.md`](in-game.md#when-the-model-decides)).

other
: A mobile unit with build power and no build list (resurrection bots).

The jobs each kind can do follow the engine's defaults for the `can*` fields
of the unit files: a builder can assist, reclaim and repair unless its file
says otherwise, only units whose file says so can resurrect, and factories do
no jobs.

## Rows

One row per order and builder that got it. An order given to several builders
at once is one decision of the player, while in the bot the model decides for
each of those builders on its own; the table keeps both views:

- `decision_index` numbers a player's orders, build orders and jobs together,
  in the order of the replay's stream. Every row of one order has the same
  `decision_index`.
- `builder_index` numbers the builders of an order by build power, most first,
  then by unit id. The row with `builder_index` 0 stands for the order (the
  order view); all rows together are the asks (the ask view).
- `builders` is how many builders got the order, `targets` how many units the
  command went to, `other_units` how many of those had no build power.

An order that reached no builder keeps one row with the builder's columns
null. That happens to build orders only: a job that reached no builder went to
army units only and is not in the table.

### Answers and steps

`answer` is what the model predicts: the unit a build order adds, or the job
(`assist`, `reclaim`, `repair`, `resurrect`); null for orders that take units
out of a factory queue. The job of a command:

`GUARD`
: assist.

`REPAIR`
: assist when its one target is a unit still being built (helping to build
  it); repair otherwise, a finished unit or an area.

`RECLAIM`
: reclaim, of a feature, a unit or an area.

`RESURRECT`
: resurrect, of a feature or an area.

`job_command` keeps the command, and `job_target` says what it pointed at:
`unit`, `feature` or `area`. Other commands, such as move, fight, patrol,
attack or capture, are not answers of the model and are not rows; they still
count for whether a builder is idle (below).

Which orders start a step is not a column: `reason8 context measure` and
`reason8 context check` number the steps of each player when they load the
rows, by the rule of the opening models
([ADR 0016](../decisions/0016-evaluate-on-held-out-games.md),
`reason8.openings.dataset.step_index`) with the answer in place of the unit:
an order with the answer of the decision before it at most 6 frames later is
part of its step. A job between two orders of one unit breaks their run, and a
widget's reclaim of an area, sent as one reclaim per feature in one frame, is
one step. The scored steps are those numbered below 30.

## When the state is taken

An order in frame F gets the state written at the end of frame F − 1 (the
`state_frame`, 0 for orders of frame 0): the world as it was when the command
arrived, before anything the command itself did. The resources are those of
the last line up to that frame, at most a second old (`resources_frame`); the
units are those standing after the events of that frame, as
`reason8.headless.standing.standing_units()` rebuilds them; the build power
sums are taken the same way. Every builder of an order has the same state.

## Columns

Every column of the opening dataset's rows
([`openings-dataset.md`](openings-dataset.md); null in job rows for the
columns of a build order: `order_index`, `seq_idx`, `unit`, `count`), and:

`start_x`, `start_z`, `position`, `role`, `position_index`, `on_spot`
: Unlike in the opening dataset, where the player's commander was created in
  the re-simulated game, and the position of that point on the side of the
  player's recorded position. The replay's start is the player's last start
  pick, which the game may have refused
  ([ADR 0014](../decisions/0014-take-positions-from-the-map-metadata.md)); in
  1.9% of the players the two give different positions.

`replay`
: The replay's name without `.sdfz`: the name the state tables use.

`decision_index`, `builder_index`, `answer`, `builders`, `targets`, `other_units`
: See above. `kind` is `structure`, `factory` or `job`.

`in_opening`
: Whether the order is in the player's opening: its frame is at most the
  opening's `cutoff_frame`.

`until_frame`
: The last frame of the player's decisions in the table (see the span above).

`job`, `job_command`, `job_target`
: For job rows: the job, the command and what it pointed at.

`builder_id`, `builder_unit`
: The builder's unit id, and its type under today's name.

`builder_idle`
: Whether the builder was idle at `state_frame`: it had written an idle line
  and got no command that gives it something to do since (`BUILD`, `MOVE`,
  `FIGHT`, `PATROL`, `ATTACK`, `GUARD`, `REPAIR`, `RECLAIM`, `RESURRECT` and
  the like; state toggles do not count). Null when the builder had not gone
  idle before (most often a builder that is new). The bot asks when a builder
  is idle; this column finds the rows in the same situation. It describes the
  player's timing and is not an input of the models.

`state_frame`, `resources_frame`
: The frame whose state the row has, and the frame of its resources line.

The context columns come in groups, listed with their columns in the manifest,
so that a model can take any of them:

time
: `time_s`: game time of the order in seconds.

pace
: `since_previous_s`: seconds since the player's last order in an earlier
  frame (null before there is one). It describes how the order being predicted
  was given more than the game, and the measurement keeps it out of the models
  ([`context.md`](../research/context.md)).

economy
: The team's `metal` and `energy`: stored, `_storage`, `_income` and
  `_expense`, as the engine reports them for the team.

wind
: `wind`: the current wind speed. `wind_min`, `wind_max`: the map's range.

own_units
: `own_done_<type>` and `own_building_<type>`: the team's units of each type,
  finished and under construction. A type is a unit name without its faction
  prefix (`armmex` and `cormex` are both `mex`). The types are those that make
  up 99% of the added orders of `openings_v2`'s training split (79 types),
  then those that make up 99% of the added orders of the table's training
  games over the whole span (80 more), plus `com` (the commander): 161 in all.
  Every other type is counted as `other`. Keeping the opening's types first
  lets a model trained on the opening dataset be scored on this one, its other
  types folded into `other`.

allies
: `allies_<economy column>` and `allies_done_<type>`,
  `allies_building_<type>`: the same summed over the other teams of the
  player's ally team.

builder
: `builder_kind`, `builder_role` (its type without the faction prefix),
  `builder_moves`, and `builder_previous`: the answer of the order before this
  one that went to the same builder (`<start>` for its first).

build_power
: `builder_build_power`: that of the builder the order is for.
  `team_build_power` and `team_build_power_<kind>`: the build power of the
  team's finished builders, in all and by kind. `idle_build_power` and
  `idle_build_power_<kind>`: the same of the builders that were idle (as
  `builder_idle`), so a builder that has not gone idle yet counts as busy.

skill
: `skill`: the player's rating before the game, the column of the opening
  dataset.

Nothing about the enemy and nothing about what any team could see is in the
table: everything in it is the player's own team or its allies, which the bot
can read through the engine's AI interface
([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)).

## What the state has that the table does not read

The games re-simulated in formats 7 and 8 have tables the build does not read;
the policy table ([below](#the-policy-table-policy_v2)) reads these, and what
format 8 adds besides is listed in
[`tables-of-format-8.md`](../research/tables-of-format-8.md#what-format-8-allows-that-the-tables-do-not-use):

`visibility`
: Each enemy unit entering and leaving each ally team's sight and radar, with
  where it was: the enemy units a player could see, by type and place, at any
  frame. This is what a model needs to react to the enemy after first contact.

`work`
: What each builder worked on, sampled: build, assist, repair, reclaim,
  resurrect or nothing. It says exactly whether a builder was idle, where the
  table now infers it from the idle lines and the commands after them.

`features` and `reclaim`
: The reclaimable features (wrecks, rocks, trees) with their metal and energy,
  and what each team reclaimed: the metal on the ground near a builder, for
  the reclaim and resurrect answers and their targets.

The unit types as loaded
: The `game` table lists each unit type's build power, build options and jobs
  as the game loaded them, which the bot also reads; the table reads the unit
  files as written.

## Files

In `data/datasets/context_v4/`:

`train.parquet`, `validation.parquet`, `test.parquet`
: The rows of each split, by player, `decision_index` and `builder_index`.

`builder_types.parquet`
: One row per game version and unit type with build power: `game`, `unit_def`
  (the name in that version), `builder_unit` (today's name), `builder_kind`,
  `builder_moves`, `build_power`, `can_assist`, `can_reclaim`, `can_repair`,
  `can_resurrect` and `build_options` (today's names). The answers a builder
  can give, which the models' mask keeps
  ([ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)),
  are its build options and its jobs.

`games.parquet`
: One row per game of the sample: `match_id`, `replay_file_name`, `map`,
  `split`, `status` (`ok`, `not re-simulated yet`, `state before format 5`,
  `state ends before the opening does`, `no openings in the opening dataset`,
  `replay not in the replay tables`), the state's format `version`,
  `last_frame`, `end_reason`, the game's `until_frame` (empty for an opening
  table) and the game version `game`.

`splits/<split>.txt`
: The match ids of each split that are in the table.

`manifest.json`
: When and from which code it was built, the source dataset (name, build time,
  commit), the sample file and its SHA-256 and how it was drawn (`drawn`, when
  `context sample` drew it), the split rule, when the state is taken, the
  span, the unit types (with those kept, `kept`), the answers (jobs, job
  commands, builder kinds), the groups with their columns, the columns that
  hold names, and the counts of games, openings, decisions by kind and by
  number of builders, rows, steps and the games that ended before the span
  did.

`README.md`
: The counts, for a reader of the data directory.

A build of the 2,991 games of the sample in format 7 took 10 minutes with up
to 32 threads, in chunks of 50 games, and the table is 916 MB with 735
columns. It has 35.5 million rows, about 11,900 per game: 9,000 decisions, of
which 4,900 build orders and the rest jobs, most of them reclaims of single
features and repairs sent by widgets; they make 8.0 million steps, 2,700 per
game. 30% of the decisions are in the openings.

`context_v4`, the whole games, is 2.2 GB and 81.7 million rows of about 860
columns for the 2,986 games (2.3 times as many as the first 20 minutes), built
in 26 minutes with 5 processes: each process joins 4 games at a time, at most
3.5 GB, the build keeps each chunk until all are joined and then appends the
chunks to the split files, one at a time and each read once
([`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild)).

The openings-only table `context_v2` has about 3,000 rows per game: 2,700
decisions, of which 1,400 build orders and the rest jobs.

## Checking the join

`reason8 context check --games N` picks N games of the table at random
(`--seed`) and compares the rows of their build orders with the state tables
directly: the resources line is the one of the order's second and has the same
values, and the units of the team and of its allies equal what
`standing_units()` gives for `state_frame`, counted by type. It matches each
structure order with a unit of the same type that the team created on the same
spot (within 16 map units) after the order, and counts the units created of
each type the players ordered from factories.

For the builders, it asks whether the unit that then built the thing is one of
the order's builders: for a structure, the unit named in the `created` line of
the unit made on the spot; for a factory order, whether the factory created a
unit of that type after it. The results are in
[`context.md`](../research/context.md#the-join).

## The policy table (`policy_v2`)

The orders of `context_v4` with what the policy of
[ADR 0006](../decisions/0006-one-policy-decides-what-where-and-on-what.md)
decides besides the answer: where a structure goes, what a job is done on, and
the entities of the game just before the order. Same games, splits, orders and
builders, with the same keys (`match_id`, `player_slot`, `decision_index`,
`builder_index`). What it holds is measured in
[`policy-table.md`](../research/policy-table.md). Code:
`reason8/context/policy.py`, `entities.py`, `strategy.py`, `policy_loader.py`
and `reason8/game/metal_spots.py`.

```sh
uv run reason8 context policy          # context_v4 + data/state-v8 -> data/datasets/policy_v2/
uv run reason8 context policy --limit 3 --out data/datasets/policy_try   # a quick try
```

The build takes the decision table's games, finds each game's orders again the
way `reason8 context build` does (the same decisions, keeping each one's place
in the replay's stream), joins each with its command, resolves its target in
the state tables at its `state_frame`, and writes each game's entity
timelines. It needs the replay tables, the state tables (format 8; a game of
format 7 lacks the positions, health and coverage timelines), and the maps and
game versions in `data/bar` (`7z` reads the map archives). `policy_v1` is the
same table of `context_v3`, the first 20 minutes of format 7, which took 6
minutes for the 2,991 games with 8 processes of 50 games each. `policy_v2` is
14 GB for the 2,986 games, most of it the positions, built in 15 minutes with
6 processes, 10 games at a time in each (`--games-per-chunk`). A chunk's
memory grows with its rows: 2.4 GB for the median chunk, at most 4.5 GB for
all but one, and 14 GB for the heaviest
([`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild));
the chunks are kept until the build is done.

### Rows

`train.parquet`, `validation.parquet`, `test.parquet` have one row per order
and builder, as `context_v4`, with its columns about the order and the builder
(not the context groups: join `context_v4` on the keys for those) and:

`seq`, `state_frame`
: The command's place in the replay's stream, and the frame whose state the
  row has (the frame before the order's).

`command`, `options`, `shift`, `ctrl`, `alt`, `meta`, `right`, `params`, `facing`
: The command as recorded: its name, its option bits and the main ones by
  name, its parameters and, for a structure, its facing (0 to 3).

`place_x`, `place_z`, `area_radius`
: Where a structure goes, or the centre and radius of a job on an area.

`spot`, `spot_distance`
: For an order to build an extractor (`extractors` in the manifest), the
  nearest metal spot (its index in `metal_spots.parquet`) and how far the
  place is from its middle; `spot` is null farther than 80 map units.

`target_unit`, `target_feature`
: The unit id or feature id a job names (a command's feature ids are offset by
  32,000; here they are the feature's own).

`target_status`, `target_resolved`
: What the job pointed at in the state at `state_frame`: a unit of the team
  (`own`), of an ally (`ally`), of the enemy (`enemy`), of Gaia (`gaia`), a
  feature that was there (`feature`), an `area`; or not resolved: a unit
  already destroyed (`dead`), an id of no unit (`no such unit`), a feature
  already gone (`feature gone`) or not there yet (`feature not there yet`), an
  id of no feature (`no such feature`), a `point`. Null for build orders.

`target_def`, `target_team`, `target_finished`, `target_x`, `target_z`
: The target unit's type (today's name), team, whether it was finished, and
  its last known place; for a feature its place.

`feature_def`, `feature_metal`, `feature_energy`
: A target feature's type and its metal and energy when it appeared.

`builder_x`, `builder_z`, `builder_place_age`
: The builder's last known place up to `state_frame`, and how many frames old
  it is: at most a second (30 frames) in games of format 8, which write the
  place of every unit that moves each second, and at most a snapshot interval
  (150 frames) in format 7.

`batch_index`, `batch_size`, `in_batch`, `queue_index`
: A batch is the orders of one frame that went to the same units, numbered per
  player in stream order, with its size and the order's place in it. A queue
  is a batch given without shift and the shift-queued batches to the same
  units after it.

### Entities

`timelines/<table>/<split>.parquet` hold each game's entities once, with when
they existed (`reason8.context.entities`, sorted by game):

`units`
: One row per unit and owner: `unit_id`, `unit_def` (today's name), `team`,
  the place it was created at, `from_frame` (created, or given to the team),
  `finished_frame`, `until_frame` (destroyed or given away) and `moves`. A
  unit is there from `from_frame` to the frame before `until_frame`.

`places`
: Where the units that move, and structures being built, were: every snapshot
  (with `health_pct` and `build_pct`) and every unit line with a place (health
  unknown).

`positions`
: From state format 8, where every finished unit that moves was each second
  between the snapshots, with `health_pct`. A unit's place is the latest of
  its places and positions.

`health`
: From state format 8, a finished structure's `health_pct` each second it
  changed, and 100 at the frame it was finished.

`coverage`
: From state format 8, the squares of a grid over the map each ally team had
  in sight every 5 s (`cell`, the square's size, `columns`, and `los`, a bit
  per square, row by row, four to a hex digit).

`features`, `reclaim`
: The reclaimable features with place, metal and energy when they appeared,
  `created_frame`, `destroyed_frame` and the unit a wreck can be resurrected
  as; the metal and energy each team took from them, per stretch of
  reclaiming.

`sight`
: The stretches each unit spent in an ally team's sight (`los`) or radar,
  `from_frame` to `until_frame` (null: until its end).

`work`
: What each builder worked on from each frame (`task`, `target_unit`,
  `target_feature`).

`metal_spots.parquet`
: The spots of each map (`map`, `spot`, `x`, `z`, `squares`, `metal`), found
  as the game finds them (`reason8.game.metal_spots`).

`teams.parquet`, `unit_types.parquet`
: Every team of each game with its ally team and the map's size; the unit
  types of the timelines, numbered (`type`), with `<radar>` last for an enemy
  seen on radar only, and which ones extract metal.

### Loader

`reason8.context.policy_loader` reads a split and rebuilds the entities a team
had at any frame:

```python
import polars as pl

from reason8.context.policy_loader import PolicyDataset, pad

dataset = PolicyDataset("data/datasets/policy_v2", "validation")
match_id = dataset.match_ids[0]
rows = dataset.decisions(match_id).filter(pl.col("builder_index") == 0)
game = dataset.game(match_id)
views = [
    game.at(frame, team)
    for frame, team in rows.select("state_frame", "player_slot").iter_rows()
]
batch = pad(views, centres=list(zip(rows["builder_x"], rows["builder_z"])))
```

`GameEntities.at(frame, team)` gives three groups of NumPy arrays, one entry
per entity:

units
: The team's own and its allies' units, and the enemy units in its ally team's
  sight or radar: `unit_id`, `type` (`<radar>` for an enemy on radar only),
  `side` (0 own, 1 ally, 2 enemy), `x`, `z`, `health` (0 to 1; NaN when
  unknown, as for every finished structure of a game of format 7), `build` (0
  to 1), `finished`, `in_sight`, `place_age` (frames) and `task` (what a
  builder works on, an index of `WORK_TASKS`; -1 for units without work
  lines).

features
: `feature_id`, `x`, `z`, `metal` and `energy` left (after the stretches of
  reclaiming that ended by then), `wreck_of` (a type, -1 for features that are
  not wrecks). Every feature, whether the team had seen it or not.

spots
: `spot`, `x`, `z`, `metal`, and `state`: 0 free, 1 the team's extractor on
  it, 2 an ally's, 3 an enemy's the team has seen (an extractor within 80 map
  units of the spot's middle, finished or not).

`pad` makes arrays of shape (orders, entities) with a `<group>_mask`, keeping
up to 512 units and 256 features per order, those nearest to the given centre
first. A game takes 0.05 s to load and 0.5 ms per order to rebuild.

#### Many frames of some games at once

`reason8.context.team_views_sql` gives the same three groups for many frames
of one game or several from DuckDB queries over the games' timelines
([ADR 0023](../decisions/0023-compute-what-teams-knew-with-duckdb-sql.md)):

```python
from reason8.context import team_views_sql, views_sql

connection = views_sql.connect(threads=4, memory_limit="1GB")
# moments: a data frame of match_id, state_frame and team
team_views_sql.load_games(
    connection,
    dataset.directory,
    dataset.split,
    match_ids,
    moments,
    dataset.vocabulary,
    dataset.extractors,
)
team_views_sql.run_queries(connection)
game = team_views_sql.GameViews(connection, match_id)
view = game.at(frame, team)  # a TeamView
```

The queries are files of `reason8/context/sql` run in order
(`team_views_sql.QUERY_FILES`): those of `shared`, which the army's views are
made of as well (the lives of units, the stretches the enemy is seen, where
each unit of a view is and how healthy), and those of `team_views`. The units
are a row per frame, team and unit; the metal spots a row per frame, team and
spot someone has; the features are kept as stretches of frames each is there
with the same metal and energy left, and a frame's features are the stretches
it falls in, because a map has thousands of features and few ever change. The
views equal `GameEntities.at`'s field by field, types and order included (a
test on a tiny game), and the policy samples made from them are the same
files, byte for byte, on 25 validation and 25 training games.

They are no faster than the loader, which builds a view of about 700 units in
a few array calls. The policy samples of 25 validation games (67,605 samples),
one process, the times of two runs each:

| views from                     | seconds | peak memory |
| ------------------------------ | ------- | ----------- |
| `GameEntities.at`              | 66      | 1.8 GB      |
| SQL, 1 thread, 1 GB for DuckDB | 172     | 2.9 GB      |
| SQL, 2 threads, 1 GB           | 111     | 2.9 GB      |
| SQL, 4 threads, 1 GB           | 65      | 2.9 GB      |

A chunk of 25 training games, which are longer (101,947 samples), takes 165 s
and 3.7 GB where the loader takes 124 s and 3.0 GB. The queries run two games
at a time: five at a time do not fit 1 GB and take longer (72 s and more for
the validation chunk).

#### The danger at a spot

The SQL views also give the danger at each metal spot (`TeamView.danger`, one
array per field in the order of `view.spots`; `GameEntities.at` has none).
Everything in it is what the team knows (`team_views/spot_danger.sql`):

`enemies`
: Enemy units that move, in the team's sight or on its radar, within
  `DANGER_RADIUS` (1,000 map units) of the spot.

`remembered`
: Enemy units that move and that the team saw within `DANGER_MEMORY` (two
  minutes) but does not see now, within the radius of where it last saw them.
  A unit the team once had in sight and that does not move is not counted.

`allies`
: The finished units that move of the team and its allies within the radius.

`enemy_land`, `own_land`
: How far the spot lies from the nearest spot the team takes to be an enemy's
  (`state` 3) and from the nearest of its own side's (1 or 2, itself
  included). NaN when there is none.

Gaia's units are not counted. The radius and the memory were chosen on
players' extractor orders in 40 validation games. A conditional logit over
each order's spots of the map gains most with these settings: of 6,958
second-tier extractor orders, the held-out log-likelihood per order goes from
-3.300 to -3.228, and the two distances carry most of that.

### Strategies

`strategies.parquet` has one row per player: `opening` (the first ten units
their build orders added, as types without the faction prefix), `factories`
(the factory types the team started, in order) and `counts_5`, `counts_10`,
`counts_15`, `counts_20` (the team's finished units of each of the manifest's
`strategy.roles` at that minute; null when the game was over by then).

### Manifest

`manifest.json` has the decision table it was built from, the span, the spot
radius, the extractor types, the strategy settings, the target statuses and
which count as resolved, the counts (rows and decisions by split, structures
with a place and extractors on a spot, builders with a place, jobs by command,
target and status), the size of every file and the build time. `games.parquet`
and `builder_types.parquet` are those of the decision table's games.
