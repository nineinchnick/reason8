# The decision table (`context_v3`)

The orders players gave their builders in the first 20 minutes of their games,
build orders and jobs, with the builders that got them and the game state just
before each. It is built from the games of the context sample that have been
re-simulated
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
uv run reason8 context build                   # data/state-v7 -> data/datasets/context_v3/
uv run reason8 context check --table data/datasets/context_v3   # the join, on 20 games
uv run reason8 context build --span opening --state-dir data/state \
    --out data/datasets/context_v2               # openings only, from the earlier state
uv run reason8 context measure --split test    # on context_v2: docs/research/context.md
```

`--span` says how far into each game the table goes: 1200 seconds by default,
the span the games are re-simulated for in state format 7, or `opening` for
each player's opening only, up to their first contact. The opening table,
`context_v2`, is what [`context.md`](../research/context.md) measured and the
first model, `builder_v1`, was trained on; `reason8 context measure`, which
holds every step in memory, reads it by default. The whole-game table's
opening part (`in_opening`) holds the same orders with the same builders and
state as `context_v2`, which was built from the format 5 games (compared on
every row of the validation split), but for the start positions: `context_v2`
was built before they were taken from where the commander was created.

The first version, `context_v1`, held the build orders only, one row per
order, without builders, jobs, build power or skill. `reason8 context check`
and `reason8 context measure --table data/datasets/context_v1` still read it;
building it again needs the code of its build (see its manifest).

## What goes in

```mermaid
flowchart LR
    sample[("context-sample.parquet<br/>3,000 games")]
    openings[("openings_v2<br/>build orders")]
    tables[("replay tables<br/>job orders, selections")]
    state[("state tables<br/>game, resources, events")]
    units[("unit files<br/>in data/bar")]
    table[("context_v3<br/>decision table")]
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
  which re-simulates them: in state format 7 (`data/state-v7`) the first 20
  minutes of each, in format 5 (`data/state`) the first 10.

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
: A player's decisions end at their `until_frame`: the end of the span (20
  minutes) or of the game's state, whichever comes first, or with
  `--span opening` the end of their opening (`cutoff_frame` of `openings_v2`).
  Of the 2,991 games, 944 ended before 20 minutes; the median state reaches 20
  minutes.

The job orders
: The commands that give builders a job, up to the player's `until_frame`,
  from the replay tables: `GUARD`, `REPAIR`, `RECLAIM` and `RESURRECT`,
  clicked or sent by a widget.

The state
: The Parquet tables next to each state file in the state directory
  (`reason8/headless/tables.py`): `game` (teams, wind range, game version),
  `resources` (every second) and `events` (units created, finished, given and
  destroyed, and builders going idle). The snapshots, hits and damage are not
  used, nor what format 7 adds ([below](#what-state-format-7-would-add)).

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

other
: A mobile unit with build power and no build list (resurrection bots).

The jobs each kind can do follow the engine's defaults for the `can*` fields
of the unit files: a builder can assist, reclaim and repair unless its file
says otherwise, only units whose file says so can resurrect, and factories do
no jobs.

## Rows

One row per order and builder that got it. An order given to several builders
at once is one decision of the player, and in the bot each of those builders
asks the model on its own; the table keeps both views:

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
  lets a model of the opening table be scored on this one, its other types
  folded into `other`.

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

## What state format 7 would add

The games re-simulated in format 7 have tables the build does not read yet:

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

In `data/datasets/context_v3/`:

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
  span, the unit types, the answers (jobs, job commands, builder kinds), the
  groups with their columns, the columns that hold names, and the counts of
  games, openings, decisions by kind and by number of builders, rows, steps
  and the games that ended before the span did.

`README.md`
: The counts, for a reader of the data directory.

A build of the 2,991 games of the sample in format 7 took 10 minutes with up
to 32 threads, in chunks of 50 games, and the table is 916 MB with 735
columns. It has 35.5 million rows, about 11,900 per game: 9,000 decisions, of
which 4,900 build orders and the rest jobs, most of them reclaims of single
features and repairs sent by widgets; they make 8.0 million steps, 2,700 per
game. 30% of the decisions are in the openings. The split files are written by
a child process with 4 Polars threads: streaming the 700 columns with 32 took
more than 24 GB.

The opening table `context_v2`, built from the format 5 games in 7 minutes,
has about 3,000 rows per game: 2,700 decisions, of which 1,400 build orders
and the rest jobs.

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
