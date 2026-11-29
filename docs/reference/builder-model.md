# The builder model's file

The builders' model decides, during the game, the next order for an idle
builder, any unit with build power: a unit to build or a job
([ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)).
It is gradient-boosted trees trained on the decision table `context_v3`, every
order of the first 20 minutes ([`context-dataset.md`](context-dataset.md)),
and written to a plain JSON file that the game library evaluates with its own
code, without XGBoost. The first version, `builder_v1`, was trained on the
openings only (`context_v2`); `builder_v2` is trained on the whole game
([`whole-game-model.md`](../research/whole-game-model.md)). This document is
the contract between the two: what the file holds, how a decision is
evaluated, and what the library has to compute for every input. Code:
`reason8/models/builder.py` (training, export, scoring) and
`reason8/models/trees.py` (the reference evaluator).

```sh
uv run reason8 model train --out data/models/whole_game   # -> builder_v2.json, builder_v2_no_skill.json
uv run reason8 model score data/models/builder_v1.json data/models/whole_game/builder_v2.json \
    data/models/whole_game/builder_v2_no_skill.json --split test --reference builder_v1
uv run reason8 model vectors                # -> tests/models/builder_vectors.json
uv run reason8 model vectors --model data/models/whole_game/builder_v2.json
```

## Training

`reason8 model train` trains two models with the same settings, one with the
player's skill as an input (`builder_v2`) and one without
(`builder_v2_no_skill`); the in-game measures choose between them (ADR 0007).
For each it writes:

`<name>.json`
: The model file below.

`<name>.xgb.ubj`
: XGBoost's own model, to check the file against; the game never reads it.

The settings are a `Config` (`--config` takes one as JSON; `--max-depth`,
`--max-rounds`, `--min-class-steps`, `--training-games`, `--step-share`,
`--drop` and `--keep` change one setting), written into the file with the
seed, the rounds kept and the table's manifest. The defaults are the model
measured in [`context.md`](../research/context.md), without the inputs the
game cannot give, on part of the whole-game table:

- **Rows:** the order view of the table's steps: one row per step, the builder
  of most build power standing for the builders the order went to (the builder
  view has one row per builder). Trained on 1,200 of the 2,407 training games,
  drawn with the seed (`--training-games`, 0 for all; a smaller draw is part
  of every larger one), and stopped on the validation split. A multi-class
  model keeps a gradient for every row and class: 1,200 games, 3.2 million
  steps and 489 classes, take 23.6 GB of the GPU's 24; the learning curve
  gains 0.4 points of top-1 from 600 games to 1,200
  ([`whole-game-model.md`](../research/whole-game-model.md#more-games)). The
  steps are written to files 50 games at a time in a child process before
  training, and each model reads only its columns of them.
- **Inputs:** the order history of one step, the builder, the game time, the
  team's economy, its own units, build power, and skill (below). Not the pace
  of the orders and not whether the builder was idle: they describe the
  player's timing, not the game. Not the three inputs the bot cannot give as
  players did (`NOT_IN_THE_GAME`,
  [below](#inputs-the-library-cannot-compute-exactly)); `--keep` puts them
  back.
- **Answers:** one class per answer seen at least 20 times in training; the
  rarer answers share one class.
- **Trees:** XGBoost `multi:softprob`, depth 6, learning rate 0.15, 64 bins, a
  leaf weight of at least 50 rows, subsampling 0.8 of the rows and of the
  inputs per node, seed 0, 100 rounds (a smaller file than the 400 the
  measurement allows; see [size](#size)), stopped earlier only after 20 rounds
  without a better validation log-loss.

Before the file is kept, the probabilities it gives through the reference
evaluator are compared with XGBoost's on every tenth step of the test split,
from the first steps to the twentieth minute; a difference above 10⁻⁴ stops
the training. The largest difference is recorded in the file
(`training.check`). `reason8 model score` then takes the probabilities from
XGBoost's model saved next to each file, which is checked to give the same:
through the reference evaluator, scoring every step of the held-out games
would take half an hour per model (`--reference-evaluator` does it).

## The file

One JSON object, format `reason8.builder-trees/1`. A change that a reader of
this version cannot evaluate gets a new format name. Abridged:

```json
{
  "format": "reason8.builder-trees/1",
  "name": "builder_v1",
  "answers": ["assist", "armwin", "...", "reclaim", "<unknown>"],
  "features": [
    {
      "name": "faction",
      "group": "history",
      "type": "categorical",
      "categories": ["Armada", "Cortex", "Legion"]
    },
    {
      "name": "time_s",
      "group": "time",
      "type": "numeric"
    }
  ],
  "classes": [
    {
      "answers": [0],
      "weights": [1.0]
    },
    {
      "answers": [7, 12, 40],
      "weights": [0.5, 0.3, 0.2]
    }
  ],
  "base_score": [0.12, -0.4],
  "trees": [
    {
      "class": 0,
      "feature": [3, 0, -1, -1, -1],
      "threshold": [120.5, 0.0, 0.0, 0.0, 0.0],
      "left": [1, 3, 0, 0, 0],
      "right": [2, 4, 0, 0, 0],
      "default_left": [1, 0, 0, 0, 0],
      "value": [0.0, 0.0, -0.21, 0.45, -0.21],
      "categories": [[1, [0, 2]]]
    }
  ],
  "builders": {
    "armcom": {
      "kind": "commander",
      "moves": true,
      "build_power": 300.0,
      "answers": [0, 1, 2]
    }
  },
  "choice": {
    "threshold": 0.1,
    "unknown": "<unknown>"
  },
  "training": {
    "config": {},
    "seed": 0,
    "rounds": 100,
    "dataset": {},
    "check": {},
    "size": {}
  }
}
```

`answers`
: Every answer the model can give, by index: unit names of today's game (with
  the faction prefix) and the four jobs `assist`, `reclaim`, `repair`,
  `resurrect`. The last is `choice.unknown`, the share of answers never seen
  in training; it cannot be carried out.

`features`
: The inputs in the order the trees index them (`trees[].feature`), with the
  group they come from and their type. A `numeric` input is a 32-bit float; a
  `categorical` one is the index of its value in `categories`. Their meaning
  and where the library gets them: [the inputs](#the-inputs).

`classes`
: What each class of the trees stands for: the answers (indices into
  `answers`) and the share of the class's probability each gets. Most classes
  are one answer with weight 1; the last holds the rare answers and the
  unknown one, each weighted by its training count plus one.

`base_score`
: One number per class: where its margin starts.

`trees`
: The trees, each for one `class`, as parallel arrays over its nodes, node 0
  the root. A node with `feature` −1 is a leaf, with `value` its leaf value. A
  split node sends the row to `left` or `right`: a missing input goes left
  when `default_left` is 1; a categorical node (listed in `categories` as
  `[node, [codes]]`) sends the codes of its set right and every other code
  left; a numeric node sends a value below `threshold` left and the rest
  right. Thresholds and leaf values are 32-bit floats, written as the shortest
  decimal that reads back to the same float; a threshold can be `-Infinity`,
  as Python's JSON writes it, which sends every number right.

`builders`
: Per builder type (today's unit name): its kind, whether it moves, its build
  power and the answers it can give (indices into `answers`): its build list
  and the jobs it can do, from the unit files of the newest game version in
  the table (`training.mask_game_version`), as written.

`choice`
: The threshold of ADR 0007's choice and the name of the unknown answer.

`training`
: When, from which code and with which XGBoost the model was trained, its
  `config`, `seed`, the `rounds` kept, the training rows and games, the 10th,
  50th, 90th and 99th percentile of skill in training (`skill_quantiles`), the
  table's manifest (`dataset`), the check against XGBoost (`check`) and the
  size (`size`: bytes, trees, nodes, leaves, classes, answers, inputs).

## Deciding an order

`TreeFile.decide` in `reason8/models/trees.py` is the reference. Steps 1 to 4
are the model's part, what replaces the stand-in behind `AnswerModel` in
`ai/native/Model.h`; steps 5 and 6 are the bot's mask and choice, `Mask` and
`Choose` in `ai/native/Choice.h`, which the reference does the same way so
that the test vectors cover a whole decision.

1. **Encode** each input of `features`: a number as a 32-bit float, true and
   false as 1 and 0, a name as its index in `categories`. A name not in
   `categories` and an input the library does not have are missing (NaN).
2. **Margins:** each class starts at its `base_score`; walk each tree from
   node 0 to a leaf as above and add the leaf's value to the margin of the
   tree's class. Compare as 32-bit floats; the reference sums in 64 bits and
   XGBoost in 32, which differ by about 10⁻⁷ in the probabilities.
3. **Class probabilities:** the softmax of the margins.
4. **Answer probabilities:** each class's probability split over its answers
   by `classes`. `Predict` returns these, one `Answer` per entry of `answers`
   with its name.
5. **Mask:** remove the answers the builder the order is for cannot give and
   those of probability zero, rescale the rest to sum to one, most likely
   first. In the game the bot reads the unit definitions as the game loaded
   them (`CanGive` in `ai/native/NextOrder.cpp`); the unknown answer is no
   unit, so it is always removed. The reference takes the builder's answers
   from `builders`, the unit files the model was trained with.
6. **Choose:** the candidates are the possible answers of at least
   `choice.threshold`; with none, BARb decides. Otherwise a uniform number u
   in \[0, 1) times the candidates' total picks the first candidate, most
   likely first, at which their running sum exceeds it.

The scores of [`context.md`](../research/context.md#the-first-model) mask by
each game's own unit files and keep the unknown answer, so that an answer no
model has seen still has a probability.

### Test vectors

`tests/models/builder_vectors.json` holds a small model trained on synthetic
rows (`model`, a complete file of this format with categorical and numeric
inputs, missing values, a class shared by rare answers and two builder types
to mask) and 40 `decisions`, each with:

`inputs`
: By name; `builder_unit` names the builder's type. A value may be `null`, a
  name never seen, or exactly on a threshold.

`encoded`
: The row the trees read, `null` for missing.

`probabilities`
: What `Predict` returns: the probability of every entry of `answers`, in its
  order.

`can_give`
: The answers the builder can give, for the mask (`CanGive`).

`possible`
: The answers after the mask, most likely first, as `[answer, probability]`.

`uniform`, `answer`
: The number of the draw and the answer `Choose` draws with it (`null`: BARb
  decides). The draws are at least 10⁻⁴ from where the answer changes, so 32-
  and 64-bit sums draw the same.

The library must reproduce the numbers to within `tolerance`.
`reason8 model vectors` writes them again, the same every time; with `--model`
it writes 100 synthetic decisions of a trained model next to it, to test the
library against the file it plays. The tests check that the evaluator still
gives the committed vectors and that it matches XGBoost.

## In the bot

The bot decides the next order of an idle builder through `AnswerModel`
(`ai/native/Model.h`). With this file in the AI folder
(`reason8/builder_model.json`, copied there by `reason8 bot build`, by default
the whole-game model `whole_game/builder_v2`, a name under the data
directory's `models/`; `--model builder_v1` for the openings' model), the
learned trees answer for the whole game, also past the 20 minutes they were
trained on:

- `ai/native/Trees.h` reads the file with BARb's jsoncpp, keeps only the
  arrays and gives the probability of every answer, steps 1 to 4 above;
- `ai/native/NextOrder.cpp` computes the inputs below for the builder the
  order is for, with the bookkeeping of `ai/native/ModelInputs.h`;
- the mask and the choice stay as they are (`ai/native/Choice.h`).

`test_trees.cpp` checks every decision of the test vectors, from the model
parsed whole and read from a file, on every build of the library, for Linux
and Windows; given the vectors of a trained model
(`reason8 model vectors --model`) it checks those too and reports what loading
and deciding take: for `builder_v2` 7.3 s to read the file, 28.5 MB of arrays
and 1.7 ms a decision, against 2.8 s, 13.7 MB and 0.9 ms for `builder_v1`,
both measured on a machine running two engines. In a game, the library logs
the inputs of every fourth decision, and `reason8 bot check --model` compares
them with the inputs computed again from the state export
([`in-game.md`](in-game.md#the-models-inputs)). Without the file the stand-in
answers (`StandIn.h`, `ai/Reason8/stand_in.json`), a fixed table per builder
unit and minute of the first 20.

The library reads `builder_v2` as it is: it takes the unit types to count from
the file's `own_done_<type>` inputs, sets the inputs by name, and the inputs
`builder_v2` no longer has are ignored. The bot plays the model for the whole
game, past first contact and past the 20 minutes it was trained on
(`next_order.as`) ([`in-game.md`](in-game.md#the-whole-game-models-orders)).

## Size

`builder_v2` is 221.2 MB of JSON: 489 classes, 100 rounds, 48,900 trees and
868,692 nodes, of which 458,796 leaves, for 510 inputs; `builder_v2_no_skill`
is 221.2 MB with 864,822 nodes. The whole game has more answers seen often
enough to be a class, and more rows fill the trees: on 150 training games the
same model is 81 MB, on 600 166 MB
([`whole-game-model.md`](../research/whole-game-model.md#more-games)). The
library has not loaded it yet; at three times the nodes of `builder_v1`,
loading and deciding should take about three times as long.

`builder_v1` is 73.5 MB of JSON (6.3 MB gzipped): 289 classes, 100 rounds,
28,900 trees and 489,020 nodes, of which 258,960 leaves; `builder_v1_no_skill`
is 73.3 MB with 484,522 nodes. A decision walks every tree once: about 55,000
split nodes (at most 60,400 on 20 synthetic decisions), 1.7 ms in the library
on a machine running six game engines (1.9 ms on Windows). Held as arrays of
20 bytes a node (a 16-bit input index, a 32-bit threshold or leaf value, two
32-bit children, the missing side and the categorical set), the trees take
13.7 MB per process.

Trained for the 400 rounds the measurement allows, without stopping by itself,
the model is 293 MB of JSON with 2.1 million nodes, too large to load in the
game. Cutting rounds costs the least accuracy for the size: the shipped 100
rounds cost 1.3 points of top-1 and 0.043 nats on validation against 400,
while fewer classes or shallower trees of the same size cost more
([`context.md`](../research/context.md#the-size-of-the-model)).

The file is plain JSON so that the library reads it with the JSON parser BARb
already has (jsoncpp, in BARb's `src/lib/json`). Parsed whole by jsoncpp,
`builder_v1` took 1.9 GB, so the library parses the file without its trees and
then each tree alone, which leaves 25 MB more resident memory after reading.
It reads the file once per process, when the first AI starts, and the other
AIs of the process share it: 2.8 s in an 8v8 game. It is not committed: it is
built from data that stays private and it is larger than anything in the
repository. `reason8 bot build` copies it from `data/models/` into the AI
folder.

## The inputs

What the library computes for every input when it decides the next order of an
idle builder, and from where. "The team" is the AI's own team, "the builder"
the builder the order is for. The table takes the state at the end of the
frame before the order; the library reads it when it decides, which is the
same moment for the bot.

Each entry gives what the input is in the table, how the library computes it,
and whether that is exactly what the model was trained on.

### The order history (one step)

`faction`
: *Table:* the player's faction: `Armada`, `Cortex` or `Legion`.
: *Library:* from the prefix of the team's commander's unit name at frame 0
  (`UnitDef_getName`).
: *Exact:* yes.

`map`
: *Table:* the map's name with its version, e.g. `Supreme Isthmus v2.1`.
: *Library:* `Map_getName` (as the opening script reads it). Any map not in
  `categories` is missing.
: *Exact:* yes.

`position`, `role`
: *Table:* the start position (the nearest spawn point of the map's metadata,
  `P1` …) and its role, from the opening dataset.
: *Library:* the position whose usual metal spots start nearest to the
  commander (`next_order.as`, from `next_order.json`), and its role in the map
  list's layout for two teams of eight, which `reason8 bot build` adds to the
  usual spots.
: *Exact:* yes for the maps and positions of the metadata; elsewhere missing.

`step_idx`
: *Table:* how many steps the player had made before this one: their build
  orders and jobs, a run of orders of one answer at most 6 frames apart being
  one step ([ADR 0016](../decisions/0016-evaluate-on-held-out-games.md)).
: *Library:* the number of steps of the bot's earlier orders by the same rule:
  the model's orders that were carried out (their task lasted a second, or
  finished a build sooner; [`in-game.md`](in-game.md#when-the-model-decides)),
  at the frame they were, and BARb's orders to the builders left to it.
: *Exact:* the same rule, but on the bot's decisions, not a player's; see
  [below](#inputs-the-library-cannot-compute-exactly). Over the whole game it
  grows to about 170 steps per player in 20 minutes (up to 1,250), and a
  player's widgets add steps of their own; `builder_v2` keeps it because it is
  worth 0.1 point of top-1 and the library computes it already
  ([`whole-game-model.md`](../research/whole-game-model.md#the-inputs)).

`decision_index` (`builder_v1` only)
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

`ordered_assist`, `ordered_reclaim`, `ordered_repair`, `ordered_resurrect` (`builder_v1` only)
: *Table:* how many earlier job orders of the player were of that job; a
  widget's reclaim of an area counts once per feature.
: *Library:* the number of the bot's earlier job decisions.
: *Exact:* **no** for reclaim; see below.

### The builder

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

### Time

`time_s`
: *Table:* the game time of the order in seconds.
: *Library:* the current frame divided by 30.
: *Exact:* yes.

### Economy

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

### Own units

`own_done_<type>`, `own_building_<type>`
: *Table:* the team's units of each type (as `ordered_<type>`, with `com` for
  the commander), finished and under construction: 79 types and `other` in
  `builder_v1`, 161 and `other` in `builder_v2`. The library takes the types
  from the file's `own_done_<type>` inputs.
: *Library:* `getTeamUnits`, `Unit_getDef`, `UnitDef_getName` and
  `Unit_isBeingBuilt`, as the live state's `Reason8Standing` does, counting
  the units being built too.
: *Exact:* yes.

### Build power

`builder_build_power`
: *Table:* the builder's build power (`workertime`).
: *Library:* `UnitDef_getBuildSpeed`, or `build_power` in `builders`.
: *Exact:* yes.

`team_build_power`, `team_build_power_<kind>`
: *Table:* the build power of the team's finished builders, in all and by kind
  (as `builder_kind`).
: *Library:* the same sum over `getTeamUnits` without the units being built.
: *Exact:* yes.

`idle_build_power`, `idle_build_power_<kind>` (`builder_v1` only)
: *Table:* the same over the builders that were idle: that went idle (an
  `UnitIdle` line of the state export) and got no order since that gives them
  work. A builder that has not gone idle yet counts as busy, however new.
: *Library:* the same rule from the `UnitIdle` events the AI gets and the
  orders it gives, a builder counting as idle until the frame after its next
  order, as the table reads the state of the frame before.
: *Exact:* the rule can be followed, but the builder the order is for is idle
  at every decision of the bot and at few of the table's rows; see below.

### Skill

`skill`
: *Table:* the player's rating before the game.
: *Library:* the AI option `skill`; when it is empty, the 0.9 quantile of
  `training.skill_quantiles` (43.9 for `builder_v1`): high, but inside the
  range seen in training, as ADR 0007 asks. Absent from `builder_v1_no_skill`.
: *Exact:* not a measurement; chosen.

### Inputs the library cannot compute exactly

Three inputs mean something else for the bot than for a player, so the library
cannot give the value the model learned from:

- `decision_index` and the four `ordered_<job>` counts grow with every
  building of a drag and every reclaim of a feature that a player's widget
  sends; the bot gives one order per decision.
- `idle_build_power` and its kinds follow a rule the library can apply, but
  the builder the order is for is idle at every decision of the bot and at 7%
  of the table's rows.

They are inputs of the first version only: `builder_v1` and
`builder_v1_no_skill` have them, and the library gives its best approximation
of each as described above. `builder_v2` leaves them out
([ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)).
On the openings leaving all three out cost 0.1 point of top-1 (0.0 to 0.2) and
0.006 nats on validation
([`context.md`](../research/context.md#inputs-the-game-cannot-give-exactly)).
Over the whole game it costs 0.7 points (0.6 to 0.8) and 0.024 nats, but none
of it on the orders players clicked (+0.0, −0.1 to +0.1): what the three hold
is how many orders a player's widgets sent, which tells the model when the
widgets send the next one
([`whole-game-model.md`](../research/whole-game-model.md#the-inputs)).
