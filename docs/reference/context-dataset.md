# The decision table (`context_v4`)

The orders players gave their builders in their whole games, build orders and
jobs, with the builders that got them and the game state just before each. It
is built from the games of the context sample that have been re-simulated
([ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md)),
and it is what the neural policy, which decides the next order for an idle
builder
([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)),
learns from and is scored on
([ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)).
What the builders, the jobs and the context add to prediction is measured in
[`context.md`](../research/context.md), the first models trained on it in
[`whole-game-model.md`](../research/whole-game-model.md). Code:
`reason8/context/`. [Machine-learning terms](architecture.md#the-terms).

```sh
uv run reason8 context sample                  # once: which games
uv run reason8 context rebuild --only policy   # all of it, then the policy table and samples
uv run reason8 context build --keep-roles-of data/models/whole_game/inputs_and_answers_v2.json
                                               # data/state-v8 -> data/datasets/context_v4/
uv run reason8 context check --table data/datasets/context_v4   # the join, on 20 games
```

`--span` says how far into each game the table goes: `whole` by default, to
the end of each game's state; a number of seconds; or `opening` for each
player's opening only, up to their first contact. `--keep-roles-of` keeps a
count column for every unit role in the definition of the inputs and answers
([below](#the-inputs-and-answers-the-models-share)), besides the roles of the
table's own games. Start positions come from where the commander was created.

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
  which re-simulates them in state format 8 (`data/state-v8`).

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
  The 3,000 games sampled last 27.3 minutes on average.

The job orders
: The commands that give builders a job, up to the player's `until_frame`,
  from the replay tables: `GUARD`, `REPAIR`, `RECLAIM` and `RESURRECT`,
  clicked or sent by a widget.

The state
: The Parquet tables next to each state file in the state directory
  (`reason8/headless/tables.py`): `game` (teams, wind range, game version),
  `resources` (every second) and `events` (units created, finished, given and
  destroyed, and builders going idle). Other state tables are used farther
  down the pipeline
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
  idle before (most often a builder that is new). The bot decides when a
  builder is idle; this column finds the rows in the same situation. It
  describes the player's timing and is not an input of the models.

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

The decision table does not read the tables below. The policy table
([below](#the-policy-table-policy_v2)) uses them. Other tables available from
state format 8 are listed in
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
  ([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)),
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

`context_v4`, the whole games, is 2.2 GB and 81.7 million rows of about 860
columns for the 2,986 games, built in 26 minutes with 5 processes. Each
process joins 4 games at a time, at most 3.5 GB, the build keeps each chunk
until all are joined and then appends the chunks to the split files, one at a
time and each read once
([`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild)).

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

## The inputs and answers the models share

The neural policy and the army model read one vector of the decision table's
inputs, and the policy chooses among one list of answers. A file defines both,
`inputs_and_answers_v2.json` in the data directory's `models/whole_game/`
(format `reason8.inputs-and-answers/1`, code:
`reason8/context/inputs_and_answers.py`):

`answers`
: The 561 answers in order, `<unknown>` last: what an answer's index means in
  the policy's samples, its file and the library.

`inputs`
: The 510 inputs in order, each with its `name`, `group` and `type` (`numeric`
  or `categorical`), and for a categorical input its `categories` in the order
  of their codes. Its `own_done_<role>` inputs are the unit roles the table
  keeps (`--keep-roles-of`).

`builders`
: Per builder type: its `kind`, whether it `moves`, its `build_power` and the
  indices of the `answers` it can give, from the newest game version that has
  it.

`skill_quantiles`
: The 0.1, 0.5, 0.9 and 0.99 quantiles of the players' skill on the training
  rows it was measured on; the bot plays with the 0.9 quantile, 45.5, when no
  skill is chosen.

`measured_on`
: Where its values were measured: the decision table `context_v3` and when it
  was built, the training rows and games (1,200 games of the training split),
  and the game version whose builders it holds. The answers are those players
  gave often enough in those games, the inputs those of the groups the models
  read.

The file is the source of truth for every model trained on this vector, kept
in the data directory as the tables are; no command writes it.
`policy prepare`, the policy's and the army model's exports, `context rebuild`
and `bot check` read it (`--inputs` names another). It is built from players'
data and stays private like the other model files. A table with another
vector, other answers or inputs, needs a new definition measured on that
table, and the code that measures it, then new samples and models.

### The inputs

What the library computes for every input when it decides the next order of an
idle builder, and from where, for the policy's vector of these inputs. "The
team" is the AI's own team, "the builder" the builder the order is for. The
table takes the state at the end of the frame before the order; the library
reads it when it decides, which is the same moment for the bot.

Each entry gives what the input is in the table, how the library computes it,
and whether that is exactly what the models were trained on.

#### The order history (one step)

`faction`
: *Table:* the player's faction: `Armada`, `Cortex` or `Legion`.
: *Library:* from the prefix of the team's commander's unit name at frame 0
  (`UnitDef_getName`).
: *Exact:* yes.

`map`
: *Table:* the map's name with its version, e.g. `Supreme Isthmus v2.1`.
: *Library:* `Map_getName`. Any map not in `categories` is missing.
: *Exact:* yes.

`position`, `role`
: *Table:* the start position (the nearest spawn point of the map's metadata,
  `P1` …) and its role, from the opening dataset.
: *Library:* the position whose usual metal spots start nearest to the
  commander (`next_order.as`, from the table `reason8 bot build` writes from
  `ai/Reason8/next_order.json`), and its role in the map list's layout for two
  teams of eight, which `reason8 bot build` adds to the usual spots.
: *Exact:* yes for the maps and positions of the metadata; elsewhere missing.

`step_idx`
: *Table:* how many steps the player had made before this one: their build
  orders and jobs, a run of orders of one answer at most 6 frames apart being
  one step ([ADR 0016](../decisions/0016-evaluate-on-held-out-games.md)).
: *Library:* the number of steps of the bot's earlier orders by the same rule:
  the model's orders that were carried out (their task lasted a second, or
  finished a build sooner; [`in-game.md`](in-game.md#when-the-model-decides)),
  at the frame they were, and BARb's orders to the builders left to it.
: *Exact:* the same rule, but on the bot's decisions, not a player's. Over the
  whole game it grows to about 170 steps per player in 20 minutes (up to
  1,250), and a player's widgets add steps of their own; it is kept because it
  is worth 0.1 point of top-1
  ([`whole-game-model.md`](../research/whole-game-model.md#the-inputs)).

`decision_index` (not in the definition)
: *Table:* how many orders the player had given before this one, build orders
  and jobs: each building of a drag and each reclaim of a feature a widget
  sends counts.
: *Library:* the number of the bot's earlier orders.
: *Exact:* **no**; see below.

`previous_1`
: *Table:* the answer of the player's previous step, `<start>` before the
  first.
: *Library:* the answer of the bot's previous step; for an order of BARb, the
  unit its task builds or the job it does (a guard task is `assist`).
: *Exact:* yes when BARb's orders are named as answers.

`ordered_<type>`, one per unit type of the table (`mex`, `win`, … `other`)
: *Table:* how many earlier orders of the player added units of that type (the
  unit name without the faction prefix; types not listed count as `other`); a
  drag counts each building, a factory order counts once.
: *Library:* the number of the bot's earlier build decisions per type.
: *Exact:* yes for the bot's own decisions.

`ordered_assist`, `ordered_reclaim`, `ordered_repair`, `ordered_resurrect` (not in the definition)
: *Table:* how many earlier job orders of the player were of that job; a
  widget's reclaim of an area counts once per feature.
: *Library:* the number of the bot's earlier job decisions.
: *Exact:* **no** for reclaim; see below.

#### The builder

`builder_kind`
: *Table:* `commander` (`customparams.iscommander`), `factory` (does not move,
  has a build list), `construction` (moves, has a build list), `tower` (does
  not move, no build list), `other` (moves, no build list).
: *Library:* from the builder's unit definition as BARb reads it: the
  commander role, its build options and whether it moves.
: *Exact:* yes; the table reads the unit files as written, the library as the
  game loaded them, which differ for a few build lists.

`builder_role`
: *Table:* the builder's unit name without the faction prefix (`com`, `ck`,
  `lab`, …).
: *Library:* `UnitDef_getName` of the builder, prefix removed.
: *Exact:* yes.

`builder_moves`
: *Table:* whether the builder's type moves (speed above 0), 1 or 0.
: *Library:* `UnitDef_getSpeed` above 0, or `moves` in `builders`.
: *Exact:* yes.

`builder_previous`
: *Table:* the answer of the previous order that went to this builder,
  `<start>` for its first.
: *Library:* kept per unit: the model's last answer to it, or the unit or job
  of BARb's last order to it.
: *Exact:* yes when BARb's orders are named as answers.

#### Time

`time_s`
: *Table:* the game time of the order in seconds.
: *Library:* the current frame divided by 30.
: *Exact:* yes.

#### Economy

`metal`, `metal_storage`, `metal_income`, `metal_expense`, `energy`, `energy_storage`, `energy_income`, `energy_expense`
: *Table:* the team's stored resource, storage, income and expense, as
  `Spring.GetTeamResources` gives them, from the last line of the state
  export, written every 30 frames: stored and storage rounded to whole
  numbers, metal income and expense to one decimal, energy income and expense
  to whole numbers.
: *Library:* `Economy_getCurrent`, `Economy_getStorage`, `Economy_getIncome`,
  `Economy_getUsage` (the live state of our library reads the same) of the
  last whole second: read at the start of the frame after it, which is the
  state the export writes at the end of that second's frame, and cut or
  rounded as its format does (`%d` cuts stored and storage to whole numbers).
  Read in the second's own frame, before the team's resources are updated,
  income and expense were those of the second before.
: *Exact:* yes: in two 8v8 games one value of 431 logged decisions differed,
  an energy income by 1.

#### Own units

`own_done_<type>`, `own_building_<type>`
: *Table:* the team's units of each type (as `ordered_<type>`, with `com` for
  the commander), finished and under construction: 161 types and `other` in
  the definition. The library takes the types from the policy file's
  `own_done_<type>` inputs, which are the definition's.
: *Library:* `getTeamUnits`, `Unit_getDef`, `UnitDef_getName` and
  `Unit_isBeingBuilt`, as the live state's `Reason8Standing` does, counting
  the units being built too.
: *Exact:* yes.

#### Build power

`builder_build_power`
: *Table:* the builder's build power (`workertime`).
: *Library:* `UnitDef_getBuildSpeed`, or `build_power` in `builders`.
: *Exact:* yes.

`team_build_power`, `team_build_power_<kind>`
: *Table:* the build power of the team's finished builders, in all and by kind
  (as `builder_kind`).
: *Library:* the same sum over `getTeamUnits` without the units being built.
: *Exact:* yes.

`idle_build_power`, `idle_build_power_<kind>` (not in the definition)
: *Table:* the same over the builders that were idle: that went idle (an
  `UnitIdle` line of the state export) and got no order since that gives them
  work. A builder that has not gone idle yet counts as busy, however new.
: *Library:* the same rule from the `UnitIdle` events the AI gets and the
  orders it gives, a builder counting as idle until the frame after its next
  order, as the table reads the state of the frame before.
: *Exact:* the rule can be followed, but the builder the order is for is idle
  at every decision of the bot and at few of the table's rows; see below.

#### Skill

`skill`
: *Table:* the player's rating before the game.
: *Library:* the AI option `skill`; when it is empty, the 0.9 quantile of the
  definition's `skill_quantiles`, which the policy's file holds: high, but
  inside the range seen in training.
: *Exact:* not a measurement; chosen.

#### Inputs the library cannot compute exactly

Three inputs mean something else for the bot than for a player, so the library
cannot give the value a model would learn from:

- `decision_index` and the four `ordered_<job>` counts grow with every
  building of a drag and every reclaim of a feature that a player's widget
  sends; the bot gives one order per decision.
- `idle_build_power` and its kinds follow a rule the library can apply, but
  the builder the order is for is idle at every decision of the bot and at 7%
  of the table's rows.

So the definition leaves them out. On the openings leaving all three out cost
0.1 point of top-1 (0.0 to 0.2) and 0.006 nats on validation
([`context.md`](../research/context.md#inputs-the-game-cannot-give-exactly)).
Over the whole game it costs 0.7 points (0.6 to 0.8) and 0.024 nats, but none
of it on the orders players clicked (+0.0, −0.1 to +0.1): what the three hold
is how many orders a player's widgets sent, which tells the model when the
widgets send the next one
([`whole-game-model.md`](../research/whole-game-model.md#the-inputs)).

## The policy table (`policy_v2`)

The orders of `context_v4` with what the policy of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
decides besides the answer: where a structure goes, what a job is done on, and
the entities of the game just before the order. Same games, splits, orders and
builders, with the same keys (`match_id`, `player_slot`, `decision_index`,
`builder_index`). What it holds is measured in
[`policy-table.md`](../research/policy-table.md). Code:
`reason8/context/policy.py`, `entities.py`, `strategy.py`, `policy_loader.py`
and `reason8/game/metal_spots.py`. Here `player_slot` is the game engine's
team ID. The replay also has a participant slot, which includes spectators and
uses a different numbering.

```sh
uv run reason8 context policy          # context_v4 + data/state-v8 -> data/datasets/policy_v2/
uv run reason8 context policy --limit 3 --out data/datasets/policy_try   # a quick try
```

The build takes the decision table's games, finds each game's orders again the
way `reason8 context build` does (the same decisions, keeping each one's place
in the replay's stream), joins each with its command, resolves its target in
the state tables at its `state_frame`, and writes each game's entity
timelines. It needs the replay tables, the format 8 state tables, and the maps
and game versions in `data/bar` (`7z` reads the map archives). `policy_v2` is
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
  it is: at most a second (30 frames) for units that move.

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
: Snapshots (with `health_pct` and `build_pct`) and event coordinates (health
  unknown) for unit IDs that moved in at least one life. A snapshot wins when
  both occur on the same frame. IDs used only by stationary structures have no
  rows here, even during construction.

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
    game.at(frame, team) for frame, team in rows.select("state_frame", "player_slot").iter_rows()
]
batch = pad(views, centres=list(zip(rows["builder_x"], rows["builder_z"])))
```

`GameEntities.at(frame, team)` gives three groups of NumPy arrays, one entry
per entity:

units
: The team's own and its allies' units, and the enemy units in its ally team's
  sight or radar: `unit_id`, `type` (`<radar>` for an enemy on radar only),
  `side` (0 own, 1 ally, 2 enemy), `x`, `z`, `health` (0 to 1; NaN when
  unknown), `build` (0 to 1), `finished`, `in_sight`, `place_age` (frames) and
  `task` (what a builder works on, an index of `WORK_TASKS`; -1 for units
  without work lines).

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
([ADR 0022](../decisions/0022-compute-what-teams-knew-with-duckdb-sql.md)):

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

A unit's observations are put in time order once per game. For each unit a
view sees, it looks up the latest observation, which carries the frame of the
last health reading and of the last build reading, and it discards readings
from an earlier life of the same unit ID. The queries run two games at a time.

#### Build progress of structures under construction

The `places` keep no rows of structures, so a structure under construction
would be at 0 until it is finished. The bot's library sees the progress of the
team's and its allies' structures, so the views take it from a table beside
the timelines, `builds` (`entities.BUILD_SCHEMA`: `unit_id`, `frame`,
`build_pct`), which the policy table does not keep. `policy prepare` reads it
from the snapshots of the games' state tables (`--state-dir`, those the policy
table was built from; `samples.game_builds`), and `GameEntities` takes it as
`tables["builds"]`.

Each own or allied structure under construction then has the last whole
percentage of its current life (the engine records one every 150 frames, about
five seconds, rounded down): 0 before the first reading, 1 once finished.
Enemy structures keep 0, and the health and the age of the place of any
structure under construction still differ from the library's, which reads them
from the same snapshots. Without `builds` the views are as before, which the
army's views still are.

The samples written this way (format `reason8.policy-samples/3`,
`settings.friendly_build_progress` in the manifest) match an independent
rebuild from the replays on the 50 games of the first two validation chunks. A
network trained on them had a held-out loss of 7.90 against 7.97 for the same
samples without the progress, and played the same.

#### How many units a factory order queued, and repeat

A player's click in a factory queues one unit, 5 with shift, 20 with ctrl and
100 with both, quick clicks of the same unit add up, and a factory switched to
repeat cycles its queue for as long as it is left on
([`replay-format.md`](replay-format.md)). So that the bot can keep a factory
as busy from one decision as a player's click does, each factory order of the
samples has two more targets beside its answer
(`reason8.policy.factory_queue`), `orders_quantity` and `orders_repeat`, -1
for every other order:

`orders_quantity`
: The units the order queued, as a bucket of `factory_queue.BOUNDS`: 1, 2, 3
  to 4, 5 to 9, 10 to 14, 15 to 19, 20 to 49, 50 or more (`UNITS`, the value
  the library queues for each: 1, 2, 3, 5, 10, 15, 20, 100). One engine
  command queues 1, 5, 20 or 100; the buckets between are the quick clicks and
  repeated shift and ctrl clicks players give. Each counts the order's own
  units; the last order of a step's first batch also gets the units the same
  player's later clicks of that unit to that factory added within the step (a
  step folds quick clicks of one answer together, so they are no sample's
  orders), less those of that unit taken off the factory again within 2 s of
  the step's last click (`REMOVAL_FRAMES`). So each unit is counted once over
  the orders of a batch. An order left with no unit has none (-1).

`orders_repeat`
: Whether the factory was on repeat after the order: its setting after the
  last `REPEAT` command it got up to 5 s after the order (`REPEAT_FRAMES`),
  since it was created or given to the team; off without one. The command goes
  to the player's selection, resolved as every command of the decision table
  is (`builders.command_units`), so the replay tables are read again
  (`--replay-tables`).

In the 161,220 factory steps of the validation games:

| units its clicks added | share |
| ---------------------- | ----: |
| 1                      |   62% |
| 2                      |   10% |
| 3 to 4                 |    7% |
| 5 to 9                 |   12% |
| 10 to 14               |    4% |
| 15 to 19               |    1% |
| 20 to 49               |    2% |
| 50 or more             |  1.5% |

A step's clicks span less than a second in 99% of them. Of the 13,416 removals
of a step's unit from its factory before the player's next step, 7,674 came
within 2 s of the step's last click; the later ones change the queue for
another reason and are left out. Of the 9,157 `REPEAT` on commands to
factories, 76% came within 5 s after a step of that factory and 77% within 10
s; 20% came before one. With 5 s the share of steps with the factory on repeat
grows from 7.6% in minutes 0 to 5 to 19%, 28% and 31% in the next three
five-minute windows; 10 s adds at most 0.6 points.

#### Coming back to a busy factory

A factory keeps working through its queue, or around it on repeat, after the
player's click, and players come back to it now and then to add, take units
off, clear it or switch repeat off. So that the bot decides when to come back
too, and what to do there, the samples teach it from the players
(`reason8.policy.factory_visits`).

Each factory's queue is played back from the player's orders, the `REPEAT`
commands, the units it built and when it was destroyed or given away, as the
engine keeps it: a unit built on repeat goes to the back of the queue; a
factory starts empty after it changes hands. A visit is a run of the player's
touches of one factory less than 10 s apart (`VISIT_FRAMES`). Every 10 s after
the last order while the queue is not empty (`POLL_FRAMES`) is a poll: the
moment the bot asks the factory "act now or not". One poll in 10 without a
visit is kept, the same each time (a hash of game, factory and frame), with
weight 10 (`KEEP_ONE_IN`). The weight keeps the network's act-now probability
at the players' rate while the samples grow by about a tenth of the polls.

Every sample has the factory's queue before it, empty for other builders:

`queue_what`, `queue_units`
: Up to 8 unit types of the queue (`QUEUE_SLOTS`), in the order each first
  comes: the type's answer and how many units of it the queue holds; -1 after
  the last. Units of a type are counted together wherever they are in the
  queue, since the engine takes units off by type, from the back. The unit
  under construction is not counted: it leaves the queue when the factory
  starts it.

`factory_repeat`
: Whether the factory was on repeat.

`factory_since`
: Seconds since the player's last order to the factory, rounded up to the 10 s
  grid of the polls so that a visit looks like the poll whose window it falls
  in; -1 with none since it changed hands.

And the targets, -1 where they do not apply:

`act`, `act_weight`
: Whether the player came back at this moment (1 at the first sample of a
  visit to a busy factory, 0 at a kept poll) and its weight (1 or 10).

`adds`
: Whether the visit queued a unit.

`remove`
: For each slot of the queue, the units the visit took off it: 0 none, 1 to 8
  the bucket of `factory_queue.BOUNDS` of the units, 9 every unit of it. Units
  queued and taken off within the visit cancel out.

`visit_repeat`
: Whether the factory was on repeat when the visit ended, so that a visit that
  only switches repeat off, without an order, teaches it too.

`moment`
: What the sample is: 0 a step, 1 a visit without an order, 2 a kept poll.

A visit that queued a unit is the step of its first order. A visit without one
and a kept poll are samples of their own, with no orders: their vector is the
one of the player's last step at or before the moment, their builder inputs,
last answer and entities those of the factory's last step, at the moment's
frame. Taking the player's next step instead left 59% of the polls without one
within 5 s. `policy score` reports the heads on held-out games: the act-now
rate by minute against the policy's, the log-loss against always saying the
players' rate, how often a moment players came back at ranks above one they
did not, and a calibration table by the policy's probability.

In the 299 validation games, 34,845 visits came to a busy factory (28,799 with
an order, 6,046 without) against 681,960 polls: players come back at about
4.9% of the 10 s moments. Of the visits to a factory on repeat, 54% added a
type not in the queue, 32% one already in it, 44% took units off, 8.5% cleared
it and 4.9% switched repeat off. The samples grow by 74,242 (+6%), about 5 GB.

A visit is also one batch. In the policy table a factory's batch is one click:
each click is its own frame. Players queue several orders in one visit to an
idle factory, though. Of the 44,223 visits that queue units at an idle factory
in the validation games, 29% queue more than one unit type, the median visit
queues 3 units (90%: 24), and the first click holds 58% of the visit's units.
So a factory sample's orders are its visit's steps from its own on, one order
per step (a step's quick clicks are its quantity), up to 16, and `stop` is set
at the visit's last step (`samples.with_visits`, `sample_batch`). Every step
stays a sample of its own, as a builder's later steps are. On the first
validation chunk, factory samples have 3.25 orders on average, 52% more than
one and 11% eight or more.

`policy prepare` writes them (format `reason8.policy-samples/4`,
`settings.factory_visits` in the manifest) to `policy_samples_v6`, what
`policy train`, `score`, `export`, `vectors`, `rollout` and `draws` read by
default. `rollout` and `draws` keep to the steps (`moment` 0).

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
