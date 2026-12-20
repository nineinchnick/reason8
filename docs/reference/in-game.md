# How a trained model controls a bot in BAR

A model that predicts what a good player does next is only useful if its
predictions reach a running game. This document compares the ways to do that,
describes the one we built, and gives the measurements behind the choice. The
decision itself is
[ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md).

Read [`barb.md`](../research/barb.md) first: it explains BARb, the AI that
ships with BAR, and the scripts mentioned here.

## Summary

- **A BARb variant under its own short name works.** We build BARb's library
  ourselves, add the game's BARb scripts with hooks in two of them, and
  install it as the Skirmish AI `Reason8`. It loads next to stock BARb and
  plays against it headlessly. The engine's own library can load the scripts
  for comparison, with BARb deciding the orders.
- **The model decides each builder's next order, and where and on what.** For
  the whole game the bot, as one player, decides the next order for every unit
  with build power that has nothing to do, by consulting one model, and our
  library gives the engine's commands for it
  ([When the model decides](#when-the-model-decides)). The model is the neural
  policy of
  [ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md),
  which decides the answer, its target, metal spot or place and facing, and
  whether another order of the batch follows; the library evaluates it in
  plain C++ from a policy file, with inputs gathered from the live game as its
  samples hold them and checked against the state export. Stock BARb's
  military manager controls the army in the default build. The separate army
  model is available for experiments
  ([Answering threats](#answering-threats)). The latest comparison is in
  [The shipped policy against BARb](evaluation.md#the-shipped-policy-against-barb).
- **Failures are silent.** A missing AI or a script error leaves the team
  standing still while the game runs on and exits normally. Every result has
  to be checked against the log and the replay, and there is a tool for it.
- **BARb is not human-like in how often it gives orders**: 40 to 700 commands
  a minute in the first five minutes, peaks of 1,100 to 3,200 a minute later,
  and up to 125 in one second. The scripts cannot change that; our build of
  its library can.
- **Our build of BARb's library keeps the bot within a strong player's action
  budget and lets the scripts read the game as it is.** A command governor
  holds the commands that do not fit the budget of
  [ADR 0004](../decisions/0004-play-under-human-like-limits.md) and sends them
  when the budget allows. The event file records commands replaced or dropped.
  The scripts read the current wind, the team's economy and its standing
  units. See [Our BARb library](#our-barb-library).
  [Machine-learning terms](architecture.md#the-terms).

## Options tested before the policy

The integration tests showed that a separate Skirmish AI could load modified
BARb scripts from its own folder and play beside stock BARb without changing
the game archive. A probe used a spectator widget to read the wind. Its
outside process supplied answers at the next script update and had no way to
govern the library's orders. Building BARb's library gives direct access to
state and commands. The alternatives and deployment trade-offs are in
[ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md).

## What we built

The AI lives in [`ai/Reason8`](../../ai/Reason8):

`AIInfo.lua`, `AIOptions.lua`
: The AI's identity (short name `Reason8`, version `0.1`) and its options. Two
  defaults differ from BARb's: `game_config` is off, because the game archive
  has no scripts for this AI, and the only profile is `hard`.

`reactions.json`
: The reaction delays and batches of
  [ADR 0004](../decisions/0004-play-under-human-like-limits.md), written by
  `reason8 bot export-reactions` from the idle events of
  `reason8 analysis reactions`: per kind of unit and phase of the game, 19
  quantiles of how long players of the 30-40 band took to give an idle unit
  its next order, and how many units one look started on average.

`factory_counts.json`
: How many units a player's factory order makes, written by
  `reason8 bot export-factory-counts`: per unit type and phase of the game (to
  5, 10, 15 and 20 minutes), the mean units a row of the decision table made,
  measured in the re-simulated games by replaying each factory's queue: a unit
  belongs to the row whose click queued it, so a row is never credited more
  than its click queued, a burst of clicks shares its units, and a factory
  destroyed or given away takes its queue with it. Units started with nothing
  of their type queued (a factory on repeat, an order missing from the table:
  16% of the units before 10:00) belong to no row. A unit type with fewer than
  200 rows in a phase takes its class's (builder, fighter or scout; land, air
  or sea); no mean is above 100. On held-out games, drawing the table's count
  for the players' own factory rows before 10:00 gives 22% construction units,
  67% fighters and 12% scouts, where the players' factories made 19%, 68% and
  13% (their orders: 35%, 56% and 9%).

`script/hard/reason8/reaction.as`
: The reaction delays: an idle factory or builder waits as long as a player
  takes to notice it ([How the hooks work](#how-the-hooks-work)).

`script/hard/reason8/state.as`
: The live state, written to the event file every 30 s of game time while
  units go idle.

`script/hard/reason8/common.as`
: What the other scripts share: reading the generated tables and the log.

`next_order.json`
: What the bot uses when the model decides builders' next orders
  ([When the model decides](#when-the-model-decides)), written by
  `reason8 bot export-next-order`: the usual order of metal spots per map and
  start position, and the kind of every structure by the BARb task that would
  build it, which `reason8 bot check` uses to tell answers apart.

`script/hard/reason8/next_order.as`
: The script side of the model's orders: it finds the start position and its
  usual metal spots for our library and calls it when a builder goes idle. The
  model decides and the library gives the order
  ([When the model decides](#when-the-model-decides)).

`script/hard/manager/builder.as`, `factory.as`
: Copies of BARb's two scripts with added calls into `reaction.as` and
  `next_order.as`, marked `Reason8:`.

`script/hard/main.as`
: A copy of BARb's main script with one call into `next_order.as` once a
  second: the state log and the team's first contact.

`base.json`
: The SHA-256 of the stock scripts those copies were made from.

`reason8 bot build` puts the AI folder together from these sources:

1. the engine's own `AI/Skirmish/BARb/stable/`: the files that come with
   BARb's library;
2. our build of BARb's library in place of the engine's (see
   [Our BARb library](#our-barb-library));
3. the installed game's `luarules/configs/BARb/stable/`: BARb's scripts and
   configs for the `hard` profile, read from the game package;
4. `ai/Reason8`, on top, with `reactions.json` turned into
   `script/hard/reason8/reaction_table.as` and `next_order.json` into
   `script/hard/reason8/next_order_table.as`, with the role of each start
   position from the map list. `script/hard/reason8/live_state.as` is
   generated for the library installed;
5. the neural policy (`--policy`: a file `reason8 policy export` writes, or
   its name in the data directory's `models/`, by default
   `neural_policy_v4_attention_stage2_opt1_v4`), copied to
   `reason8/policy.r8onnx`. It is built from players' data and never
   committed; `reason8_build.json` records its name, size and SHA-256. Without
   it the build stops; only `--limits-only` builds BARbLimited without one;
6. an optional experimental army model (`--army-model`), copied to
   `reason8/army.r8army`. The AI option `army_control=threats` enables it in a
   game;
7. an optional army general (`--army-general`), copied to
   `reason8/army_general/` with its manifest, unit-class and map tables, and
   optional learned retreat trees. The AI option `army_control=general`
   enables it in a game.

The generated tables are rows of strings that the scripts split on read.

It stops when a stock script that we replace no longer has the recorded hash,
because our copy would silently drop the game's change.

### Our BARb library

The library is CircuitAI at the commit the engine pins for BARb, with our
files in [`ai/native`](../../ai/native), built by
[`ai/native/build.sh`](../../ai/native/build.sh).

Building it

: `reason8 bot build` runs `build.sh` for the tag and platform of the engine
  it installs into, in `<data dir>/native/<tag>/` for Linux and
  `<data dir>/native/<tag>-windows/` for Windows (`--library-cache` for
  another place). The first build takes 5 to 7 minutes on four cores (`JOBS`,
  default 4); after that the build is reused until a file in `ai/native`
  changes, and a change rebuilds in seconds. `build.sh` writes
  `reason8_library.json` next to the library: the platform, the engine tag and
  commit, and the SHA-256 of the library and of `ai/native`.
  `--library <folder>` takes a build made elsewhere (the folder, or the
  `libSkirmishAI.so` or `SkirmishAI.dll` in it); it must be for the engine's
  tag and platform.

Platforms

: Linux x86-64 (`libSkirmishAI.so`) and Windows x86-64 (`SkirmishAI.dll`). The
  platform is the engine's: an engine whose BARb has `SkirmishAI.dll` gets the
  Windows library. Both are built on Linux x86-64: Linux with the pinned Linux
  toolchain, Windows with `build.sh --platform windows`, which cross-compiles
  in BAR's own pinned build image with podman or docker and no container
  network. Where neither can be built, `--library stock` installs the engine's
  own library: the model cannot decide and BARb plays every order, under the
  reaction delays but without the command budget, and the live state reads as
  unknown (-1).

Engine version

: The library is built for one engine tag. `reason8 bot build` stops when the
  build it would use is for another tag, and the library logs, when it starts,
  the engine it was built for and the one it runs in
  (`Reason8 library: team 0: built for engine 2026.09.03, running in engine 2026.09.03`),
  and an `engine mismatch` line when they differ. `build.sh` knows the commit
  of one tag; another needs `--engine-commit`.

Pinned downloads

: The engine's commit pins its BARb submodule. The build script checks the
  toolchain packages against `ai/native/toolchain.lock` and the Windows build
  image against the engine release's digest. Linux uses the glibc 2.17 sysroot
  so the AI can load in the engine.

The tests

: [CMake](../../ai/native/tests/CMakeLists.txt) lists the tests, their
  dependencies and the model examples they read. Before every build,
  `build.sh` runs [`test.sh`](../../ai/native/test.sh) with the library's
  compiler. Windows programs run only where the host supports them, such as
  under WSL.

  The default suite needs no engine headers. To include the governor,
  empty-wait and enemy-unit tests, run
  `TEST_RECOIL_DIR=~/native/recoil ai/native/build.sh ~/native` on Linux. The
  build stages the engine headers and generates the build tag before these
  tests run. They do not start a game.

In CI

: Every pull request and every push to `main` runs `test.sh` with the runner's
  g++, and again under the address and undefined behaviour sanitizers
  ([`ci.yml`](../../.github/workflows/ci.yml)). When a file under `ai/` or
  `.github/` changed, it also builds the whole library with `build.sh`, for
  Linux and for Windows. The Linux build includes the tests with engine
  headers. Otherwise CI skips both builds. A run started by hand builds both.

  On a cold build the runner spends most of its time compiling BARb. Each
  native job keeps a separate `ccache` of compiler outputs. When files in
  `ai/native` change, CI restores the latest cache for that job and toolchain
  when available. `ccache` checks the compiler, flags, source and headers
  before reusing an object. CI still links the programs and runs the tests.
  The Windows build shares the cache through its mounted work directory. The
  runner compiles the Windows tests but cannot run them.

  CI caches the engine sources separately, including BARb's jsoncpp for the
  tests. It saves them after `build.sh --sources-only`, before adding our
  files, and fetches them again when `build.sh` changes. CI downloads the
  toolchain and Windows image on each build. The Python tests check that the
  committed vectors match the exports. CI plays no games, so it cannot check
  how well the library plays ([`evaluation.md`](evaluation.md)).

The command governor

: Every command the library sends goes through one engine callback
  (`Engine_handleCommand`). The governor counts each unit command as an action
  the way a player's is counted
  ([ADR 0004](../decisions/0004-play-under-human-like-limits.md)), and holds a
  command that would take an action the 30-40 band's budget has no room for.
  On every frame, before the AI's own commands, it sends what fits, oldest
  first: once an action of one kind of order fits, every held command of that
  kind goes in the same frame, which by the counting rule is the same action;
  each other kind needs an action of its own. Commands to a unit in the frame
  it was finished (the settings BARb gives a new unit) take no action, as in
  BAR's own APM gadget. A unit with a held command has its later commands held
  behind it. A new order to a mobile unit given without shift replaces the
  held orders to that unit, as it would replace them a moment after they
  arrived (a factory's orders add to its queue, so they never replace each
  other). In `defer` mode, the player discards a direct army move without
  Shift if its deadline has passed before dispatch. The deadline frame itself
  is valid. Discarding the move preserves the route already in the game and
  costs no action. A move can still expire in transit. When a unit dies or
  leaves the team, the governor withdraws its unsent commands, including
  settings BARb submits while cleaning up the old task. It accepts orders
  again when the team receives the unit or creates a new one with that id. A
  newly created unit cannot inherit held commands from a previous unit with
  the same id. A held order to another unit that is aimed at a unit, such as a
  repair, guard, attack or reclaim, is withdrawn at its turn when its target
  is no longer the unit it was given for: one the team saw die, or whose id a
  new unit took, or an allied unit an allied Reason8 reported lost; a reclaim
  is also withdrawn once its target left the team. An enemy that died out of
  sight is not known to be gone, and the order is sent. A large formation can
  exceed 1,024 units even though it takes just one action. The governor keeps
  all pending orders, with a list per priority and an index for each unit. A
  new move replaces only that unit's pending orders that it supersedes.
  Spending is paced: each window also has a bucket of a quarter of its cap
  that refills at the rate that spends the rest evenly, so a busy AI acts
  every second or two instead of spending a window's cap at once and then
  waiting. The logic is in `Budget.h`, which knows nothing of the engine;
  `test_budget.cpp` tests it and `build.sh` runs the test with the same
  compiler before every build.

What it reports

: Its mode (`governor_mode`), one `governor_minute` event per team and minute
  with that minute's tally and action frames, and the totals when the AI ends
  (`governor_total`), in the event file ([`event-file.md`](event-file.md)).
  The engine log gets the totals only:

  ```
  Reason8 governor: team 0: total to frame 9000: seen 877, sent at once 241, sent later 533, deferred 636, collapsed 97, withdrawn 0, expired 0, dropped 0, failed 10, actions 234, worst delay 59 frames, held 6
  ```

  `collapsed` commands were replaced by a newer order while held. `withdrawn`
  counts unsent commands removed on the loss, id reuse or new owner of the
  unit they go to, or of the unit they are aimed at. `expired` counts direct
  army moves discarded after their deadline. These cost no action. `dropped`
  records evictions in older logs and stays zero with the growing queue.
  `failed` counts held commands the engine refused at dispatch. Any action
  charged for the attempt still counts. `held` is what was still waiting when
  the game ended. The AI option `command_budget` (in the start script's
  `[OPTIONS]` of the AI) switches it to `count` (log only) or `off`; `defer`
  is the default.

The live state

: Functions for the scripts, read from the engine when called:
  `Reason8CurrentWind()`, `Reason8Resource(resource, what)` with `metal` or
  `energy` and `current`, `storage`, `income`, `expense` or `pull`,
  `Reason8UnitCount(name)` (the team's finished units of that name) and
  `Reason8Standing()` (all of them by name). Two more report the team's first
  contact, kept from the engine's unit-damaged events as they arrive:
  `Reason8FirstContactFrame()`, the frame a unit of the team other than a
  scout was first damaged by an enemy unit (-1 before that), and
  `Reason8FirstContact()`, what was hit by what (`armck by corak`). A hit
  counts when the attacker is an enemy unit, or a weapon whose unit the AI
  cannot see (an ally's it always sees); damage with no unit behind it
  (debris, falling) does not. The scouts are those of
  [ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md).
  The scripts call them through `live_state.as`, which `reason8 bot build`
  generates for the library it installs: with the stock library they return -1
  and an empty string, so the same scripts compile with either. `state.as`
  writes them every 30 s as a `state` event, through `Reason8LogState()`.

The next order

: Functions for the scripts with which the bot decides the next order of an
  idle builder and gives it
  ([When the model decides](#when-the-model-decides)): `Reason8ModelOrders()`
  (the AI's folder has the policy and it can be read;
  `reason8 bot build --limits-only` installs none),
  `Reason8GiveOrder(builder)`, which consults the model, masks, chooses, logs
  the decision, chooses the place or target, and returns the task that gives
  the engine's commands for the order and follows it to its end (null when the
  model has no answers for the unit), `Reason8UsualSpot(x, z)` (a usual metal
  spot of the AI's position, in order), `Reason8BarbOrdered(builder, task)`
  (BARb gave a unit left to it a task: an order for the model's history),
  `Reason8SetStart(position, role)` and `Reason8Seat(position, x, z, role)`
  (every start position of the map, for
  [Sharing second-tier builders](#sharing-second-tier-builders)). What became
  of each order is kept in `OrderBook.h`. The model sits behind one interface
  (`AnswerModel` in `Model.h`): given the builder the order is for, a
  probability per answer. The place or target sits behind another
  (`PlacesAndTargets` in `PlacesAndTargets.h`): given the order and the
  candidates the game allows, the one chosen. The bookkeeping of the orders
  the bot gives (places and targets taken, a builder stuck, an order placed
  again) is in `OwnOrders.h`. The policy is read and evaluated by `Policy.h`,
  the decision table's inputs it reads computed in `NextOrder.cpp` with the
  rules of `ModelInputs.h`, its entities in `LiveEntities.h`; the mask and the
  choice are in `Choice.h`. The parts without the engine have tests that
  `build.sh` runs before every build: `test_next_order.cpp` (mask, choice,
  order history, the export's rounding, orders carried out and held back),
  `test_own_orders.cpp` (the nearest candidate for places and targets, a stuck
  builder, places and targets taken and refused) and `test_policy.cpp` (every
  decision of the policy's test vectors, [`policy-file.md`](policy-file.md)).

The event file

: Everything the library and the scripts report, the governor's minutes, the
  live state, the reaction delays, every decision and order, the army's
  threats and answers, the model files read with their SHA-256, goes as one
  JSON line each into a file of the game in the engine's writable data
  directory, `reason8/events/` next to its log and demos
  ([`event-file.md`](event-file.md),
  [ADR 0018](../decisions/0018-report-through-an-event-file.md)); the AI
  option `event_file=off` writes none.

Our changes to BARb's own files

: A few lines in `AIExport.cpp` (install and release the governor, call it on
  every update and unit-finished event; pass each unit-damaged event to the
  live state; pass every update and each idle event to the next order, for the
  model's inputs, each unit-created event, for what the bot's own build orders
  started, and each command-finished event, for the commands that reached
  their units). `InitScript.cpp` registers the live state and the next order.
  `OrderEvents.patch` passes structure finishes and player commands from
  `CircuitAI.cpp` and intercepts movement recovery in `UnitTask.cpp`.
  `Cheating.patch` has `CircuitAI.cpp` take BARb's AI option `cheating`, which
  shows the AI every unit of the map, only when the governor says so: in a
  folder with the marker `reason8/honours_cheating`, which only
  `bot build --limits-only` installs, so that BARbLimited plays as BARb plays.
  Reason8, and any folder without a readable marker (an empty one counts as
  none), ignores the option and writes the notice `cheating_ignored`. Only
  BARbLimited's menu offers it. These patches live in `ai/native`.

[Governor measurements](../research/command-governor.md).

### How the hooks work

What happens when a builder or factory has nothing to do, in the order the
hooks ask (`builder.as`; `factory.as` is the same for a factory):

```mermaid
sequenceDiagram
    participant Engine as Recoil engine
    participant Library as our BARb library
    participant Managers as builder.as, factory.as
    participant Reaction as reaction.as
    participant NextOrder as next_order.as
    Engine->>Library: a unit has nothing to do
    Library->>Managers: AiMakeTask(unit)
    Managers->>Reaction: ReactionWait
    Reaction-->>Managers: a wait task, until a player would notice
    Managers->>NextOrder: NextOrderFor
    NextOrder->>Library: Reason8GiveOrder(builder)
    Library-->>NextOrder: our task for the order, or none
    NextOrder-->>Managers: the task
    Managers->>Managers: BARb's DefaultMakeTask, when none
    Managers-->>Library: the task starts
    Library->>Engine: its commands, through the command governor
```

Builders and factories
: `Builder::AiMakeTask` and `Factory::AiMakeTask` are called whenever a
  builder or factory has nothing to do. `next_order.as` returns the task our
  library made for the order the model chose: a task of BARb's own
  player-controlled type, which BARb's managers leave alone (they do not
  reevaluate it, run no actions of theirs on the unit and pass its idle and
  damage events to the task). When it starts, the library gives the engine's
  commands; when the order ends, the library tells the scripts through
  `AiTaskRemoved` and puts the unit back among its manager's idle units, whose
  next `AiMakeTask` decides again. Only for a unit the model has no answers
  for does BARb's default decide. See
  [When the model decides](#when-the-model-decides).

Reaction delays
: Every factory and builder of the AI waits before its next task as long as a
  player of the 30-40 band takes to notice it
  ([ADR 0004](../decisions/0004-play-under-human-like-limits.md),
  [`reactions.md`](../research/reactions.md)). The hooks in `builder.as` and
  `factory.as` ask `reaction.as` first: when a unit's batch of tasks is used
  up, it draws a delay for its kind (factory, builder, construction turret)
  and phase of the game from the table `reason8 bot export-reactions` writes,
  and gives the unit a wait task; past the last phase, 10 minutes, it keeps
  the last one. A batch is how many tasks one look gives a unit, drawn around
  what players start between two idle events: about six units for a factory,
  one or two structures for a builder. If a builder finishes only part of a
  construction queue, only the finished sites count towards its next delay. A
  retreat or the loss of the builder schedules no wait. A unit whose idle the
  policy times itself, one it may leave idle with its `leave` output, draws no
  delay: the library holds it until its first look, 1 s after it went idle,
  and its "leave it" answers hold it idle from there. The look is decided
  within 8 frames of its frame, when BARb's manager next updates the unit. The
  AI option `reaction_delays=off` gives idle units their next task at once.
  `reason8 bot build --limits-only` builds `BARbLimited`, stock BARb under the
  same limits: it has no model in its folder, so BARb decides every order.

Hidden timers
: BARb's configs hold some units back (`since` in `behaviour.json`): the radar
  until 120 s, the light laser tower until 70 s. They gate BARb's own tasks
  only; the bot's own orders ignore them, as they ignore BARb's limits per
  unit type.

A new factory
: `Factory::AiUnitAdded` is called when a factory is finished. When the model
  decides, BARb's own opener does not queue the factory's first units: the
  model decides them at the factory's first idle.

Once a second
: `Main::AiUpdate`, which BARb calls once a second, lets `next_order.as` log
  the live state every 30 s and the team's first contact. A commander stuck on
  a task is never idle, so this cannot wait for the builder hooks.

Events
: The scripts report the reaction delays (`reaction_wait`), the state
  (`state`), the start position (`start_position`) and the first contact
  (`contact`) through functions of our library, which writes them to the event
  file with the team's id ([`event-file.md`](event-file.md)); nothing of them
  goes to the engine log.

### When the model decides

The default v4 bot consults one model of the team's state when the commander,
a factory or another construction unit has nothing to do. The player can give
several orders in one batch. The engine can carry those out across multiple
completions without another model call. A finished construction turret gets
one fight order near its position (Construction turrets, below).

[ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)
records the next design under test. It learns when the player issues
construction commands across the team, including additions to busy queues. The
rest of this section describes the shipped behaviour. Our library uses the
model in the AI folder. With the engine's own library or in `BARbLimited`,
which has no model, BARb decides every order.

The model

: The neural policy of
  [ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md),
  `reason8/policy.r8onnx` in the AI folder
  ([`policy-file.md`](policy-file.md)):
  `neural_policy_v4_attention_stage2_opt1_v4`, Stage 2 outcome- and
  action-weighted fine-tuning (0.05 forward KL anchor) on top of
  `neural_policy_v4_attention_seed1`, trained without the strategy summary on
  whole games of state format 8, its 96 entities nearest to the builder
  attending to each other
  ([`neural-policy.md`](../research/neural-policy.md#attention-between-nearby-entities)),
  which `bot build` installs by default. It decides the answer, and for it the
  target, the metal spot or the place and facing, and whether another order of
  the batch follows. The library reads the [policy file](policy-file.md) once
  per process and logs the policy it read when the AI starts. When the AI's
  folder has no policy, or one it cannot read, it logs why
  (`no policy in the AI's folder ...` or
  `cannot read reason8/policy.r8onnx: ...`, and the notices `no_model` and
  `policy_unreadable` in the event file) and leaves every order to BARb.

The inputs

: Computed from the live game for every decision, as the decision table
  defines them ([The model's inputs](#the-models-inputs)), and for the policy
  the units, features and metal spots the team has, as its samples hold them
  ([The entities](#the-entities)). The AI option `skill` sets the skill the
  model is told; empty, it is the 90th percentile of the training players'
  skill (45.5, from the definition of the inputs and answers the policy was
  exported with,
  [`context-dataset.md`](context-dataset.md#the-inputs-and-answers-the-models-share)),
  high but inside the range seen in training, as ADR 0007 asks.

The answer

: A unit to build, or a job without a target: `assist`, `reclaim`, `repair` or
  `resurrect`, as the decision table names them.

The mask and the choice

: The library removes the answers the idle builder can never carry out, by its
  unit definition as the game loaded it: units outside its build list, jobs
  its definition does not allow, every job for a factory, and a structure that
  can stand nowhere on the map (a tidal generator or a shipyard on a map
  without water: BARb's terrain has no sector for it), found the first time a
  builder that can build it is decided for. It also holds back every answer
  this builder could not carry out lately (below). It rescales the rest to sum
  to one and draws among those of at least 5%, in proportion to their
  probabilities. What the team cannot afford stays possible.

Carrying it out

: The bot gives the engine's commands itself
  ([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)):
  the model decides what, and where or on what is chosen among the candidates
  the game allows. Our library gathers the candidates, BARb's library
  answering only questions (can this site be built on, can the builder get
  there safely, which metal spots are free, which features the team sees).
  With the policy, the candidate it finds most likely is taken
  ([Places and targets from the policy](#places-and-targets-from-the-policy));
  where the policy sees none of the candidates, `NearestCandidate` chooses:
  for an extractor the metal spot its position's players usually take first
  among those left, otherwise the nearest candidate. What a player means by
  the order, which the library adds:

  - a unit, by a factory: build as many as players' orders of that unit type
    make at that time of the game (`factory_counts.json`), a whole number
    drawn with their mean, queued as a player clicks them: a ctrl-click for
    each 20, a shift-click for each 5, a click for each unit left (players
    click a few of one unit as plain clicks about 5 frames apart, a multiple
    of 5 with shift), at most 100. The clicks go out in one frame; the
    governor counts one action per kind of click, as many as a player's burst
    counts or more (a burst's later clicks fall within 7 frames of the one
    before and do not count, ADR 0004). The order history records one order,
    as the decision table does. A factory's reaction batch counts the units
    the order queued;
  - a structure of a type the team is building already (with the table model):
    help build it (repair the unfinished structure) instead of starting
    another, a factory wherever it is, any other structure within 600 of the
    builder (the distance within which BARb's builders assist a factory);
  - an extractor: build it on a metal spot without an extractor of the team's
    side, or with one finished extractor of a lower tier, the team's own or an
    ally's, which the new one upgrades. An upgrade is ordered exactly on the
    place the old extractor was built on, a few map units off the spot's own
    place, where the engine set it down: the game takes an extractor ordered
    exactly where one of the side stands for its upgrade and removes the old
    one when the new one is finished, and refuses one ordered anywhere else on
    that spot. An extractor built on an ally's is the ally's from its start,
    as the game hands a player's over; the order counts as done when it stands
    there, though the team is not told of its creation. A spot whose extractor
    is no worse than the new one, unfinished, or not the only one on it is not
    offered. The spot is also not taken by another order of the bot or refused
    by the engine in the last 30 s, one the game lets the extractor be built
    on, and one the builder can reach safely. The usual spots of its position
    come first (`metal_spots` in `next_order.json`, those no further from the
    AI's own start than the farthest usual spot is from its position's start:
    a lobby game with fewer players than positions starts a team hundreds of
    units from the nearest position), then the nearest;
  - a geothermal plant: build it on the nearest free vent, likewise;
  - any other structure: build it on the site BARb's site finder gives near
    the builder (within 1,600, facing the middle of the map, not overlapping a
    site another order of the bot plans, reachable safely); when there is
    none, a site where the structure can stand (below);
  - a job, on the nearest target within 1,500 that the builder can reach. To
    repair, a damaged finished unit of the team or an ally; to assist, a unit
    under construction (help build it) or a factory of the team that is the
    bottleneck (guard it, below); to reclaim, a feature with metal or energy
    in it (a rock, a wreck or a tree); to reclaim a unit (`reclaim_unit`,
    neural policy only, every builder but a factory that can reclaim, as the
    samples allow it), the own reclaimable structure (never a mobile unit,
    commander, or ally/enemy unit) the policy's pointer scores highest among
    those it sees; one it does not see is never reclaimed. It is drawn as any
    answer is, at any order of a batch, and orders may follow it; only the
    fallback below the threshold never tries it, since a structure reclaimed
    cannot be had back. The governor sends a reclaim it held back only while
    its target is still the team's same unit, not one given away or whose id
    another unit took since; it withdraws any other without spending an
    action. To resurrect, a wreck. A feature is reclaimed or resurrected by
    one order at a time. When the player orders a specific wreck revived, the
    bot adds the game's unit limit to the wreck ID as it sends the order.
    Recoil adds that offset itself for reclaim. Target selection, reservations
    and logs all use the original wreck ID. With a policy that has area heads,
    the player gives a mobile builder's reclaim, repair or resurrection on an
    area when it draws one from the area head, with its probability as the
    stop answer is drawn: the area's middle is the place the anchor and cell
    heads find most likely, as for a structure, and its radius the middle of
    the bin drawn from the radius head (the policy file's `area_radii`). No
    radius is fixed by the library. The engine goes from target to target in
    the area by itself and the order is done when none is left; the builder is
    at work anywhere within the area. An area holding no target the engine's
    area command would take, looked for in the area itself at any distance
    from the builder, cannot be given, and the choice is drawn again. A target
    is in the area as Recoil finds one: within the radius plus its own radius,
    measured on the ground. A repair on an area also takes what is under
    construction, to help build it, as the engine's does: an ally's only for a
    builder that roams, and a factory's new unit not for one that holds its
    position. A repair on an area is the engine's repair command with a place
    and a radius (a custom command, held by the governor as any other). Orders
    of the batch may follow it. The player may also leave the builder idle
    (`stay_idle`): a factory, and with a policy file of format 2 a commander,
    a construction builder or a resurrection bot, as the samples ask it of
    those. A policy with the `leave` output decides it before the first order
    of the batch, drawn with its probability, and its answers never give
    `stay_idle`; an older policy gives it as one answer of the first order.
    Nothing enters the order history. The player is asked, either way, only
    when the samples ask, on the grid of the file's `looks` (`stay_idle` in
    format 2) from the moment the builder went idle: every 2 s from 1 s to 30
    s, then every 10 s. A player who gets to a builder before its first look
    orders it without being asked, and one who gets to it later, after the
    reaction delay, is asked then. With the `leave` output the unit draws no
    reaction delay, and the library holds it until its first look. A builder
    left idle is looked at again in the frame its next look is due. When the
    player does not leave it, the time of the order is drawn from players'
    times after the same look for the same kind of builder (`ordered_after`):
    the builder waits until then, and the order is decided with the state as
    it is then, without asking "leave it" again. A file of format 2 has no
    times, and the order is decided at the look. At most 2 builders waiting
    for a look are looked at in one frame, those due longest first and then by
    unit id: a limit on a frame's work, not on when the player looks, whose
    held looks the decision times count (`looks_held`, with the frames from
    each look to its decision, [`event-file.md`](event-file.md)).

  Guarding a factory makes sense, as a player judges it, only when there is
  too little build power: the factory is the bottleneck (`FactoryHelp.h`). It
  is so when

  - it is building something: the last unit it started is still under
    construction;
  - the team stalls on neither metal nor energy. It stalls on a resource when
    less than a fifth of its storage is left (BARb's own "empty") and it pulls
    more than it earns;
  - and both resources last with the helper: what is stored, plus 10 s of
    income less the team's pull and less what the helper would spend on that
    unit (its cost times the helper's build power over the unit's build time),
    stays above zero. The time is BARb's own when it sends a builder to assist
    a factory (8 to 10 s).

  The engine gives each number at once: a resource's stored amount, storage,
  income and pull. A factory that is not the bottleneck is no target for
  `assist`; when it was the only one, the order cannot be given with the
  reason `no factory needs help and nothing is under construction`, and the
  choice is drawn again. A running guard is checked every 3 s and ends
  `not needed` once two checks in a row find the factory building nothing or
  the team stalling (not between two of its units, nor for one second's
  income), so that the builder is decided for again. That the stores last is
  asked only to start one: a guard is meant to spend them down, and ending it
  when they would not last 10 s more starts and ends guards over and over. A
  factory whose guard ended `not needed` is no target for a guard for 30 s, so
  that an economy that dips and recovers does not start and end guards on it
  every few seconds; otherwise it ends after a minute, as before. Helping
  build a structure under construction is not checked: it ends when the
  structure is done.

  A site where the structure can stand, when none is near the place or the
  builder: the sector of BARb's terrain nearest the place where that kind of
  structure can stand (water for a shipyard or anything else that floats).
  When it is within 1,200 of the place, the site BARb's site finder gives
  nearest the place itself, reaching that sector; when it is further, the site
  nearest the sector's centre, and the log says how far it is. When the place
  is in such a sector already, its searches have run and there is none.

  Every site search runs out in rings from the centre (400, 800, 1,600), and
  BARb's site finder may examine at most 60,000 places for one decision (or
  one order placed again) and 80,000 in one frame: a whole search within 1,600
  that finds nothing takes 52,500, and a place costs about 0.06 µs in such a
  search, so a frame's search stays near 5 ms. A search of 400 or more that
  found no site is remembered for 10 s with its centre and radius, unless its
  result was one order's own (places refused for that order, sites its batch
  took): a search for the same type from within 64 of that centre skips what
  was searched, and a wider one runs only beyond it (water for a shipyard
  further than the policy's place). An order whose search the budget refused
  is logged with that reason, held back only for the rest of the frame, and a
  builder left with nothing waits 1 s instead of 5 s; an order placed again
  whose search was refused keeps its attempt and is placed again the next
  frame, for up to a second; `reason8 bot check` counts those refusals by team
  and minute.

  A structure's site, while it is planned, is marked on BARb's blocking map,
  as BARb's builder tasks mark theirs, so that BARb's block masks keep their
  gap around it before it exists: around a metal maker 4 squares of 16 on each
  side, a wind turbine or a light defence a circle of 4 or 5 squares against
  those of its kind, and none between walls, so dragged lines of dragon's
  teeth stay closed. When construction starts, the player removes that site's
  planned marker just before BARb marks the real building. Ending or
  interrupting a batch clears only the remaining plans. Completed buildings
  still count when the player looks for space for a factory exit.

  While the team stalls (metal or energy nearly gone), a structure that is not
  an extractor, a geothermal or another energy building is built at BAR's low
  build priority, so that the economy is built first. The priority is one
  state of the builder, not of an order, so the first structure of a batch
  sets it for the batch, also when a job comes before it.

#### Places and targets from the policy

The policy chooses among these candidates:

- a job: the target the policy's pointer scores highest among the targets the
  game allows; when it sees none of them (they are beyond the 128 units or 256
  features nearest to the builder), the nearest;
- an extractor: the free metal spot it scores highest;
- a geothermal plant: the free vent nearest to the place it finds most likely;
- any other structure: the policy's facing, and the first cell around its
  three most likely anchors, in the order of the joint probability of anchor
  and cell, where BARb's site finder finds a site within 16 of the cell's
  centre (inside the map, free for BARb and the engine with that facing, with
  the gap BARb's block masks keep around it, not overlapping a site another
  order of the bot plans, reachable safely), at most 64 tried; when none can,
  the site BARb's site finder gives within 400 of the most likely one, and
  when there is none, a site where the structure can stand (below): a
  shipyard's cells around a builder on land are all on land, which is where
  every one of the policy's shipyard orders failed before. A place the engine
  refuses is not tried again for the order, and placing again goes on down the
  same list; an order without such a list (a geothermal plant, an extractor
  whose spots the policy did not see) is placed again by the nearest
  candidate, since the policy's last decision is by then usually another
  builder's;
- a structure of a type the team is already building is not redirected to
  help-build (including factories): the policy places its own structures,
  points at a structure to help build with the answer `assist`, and a build
  order on an unfinished structure's place helps build it.

Batches

: With the policy, an order can be the first of a batch, as a player's drag or
  queue. The policy draws whether the order is the last of its batch with the
  probability its stop answer gives; while it is not, the next order is
  decided from the one before it (the policy's answers for that order of the
  batch, masked and drawn as the first, and its place or target), up to 16
  orders; the AI option `batch_cap` sets another most, 1 for one order a
  decision. A later order that cannot be given ends the batch, and one does
  not take a spot, target or site an earlier one took. A guard ends it too: it
  never finishes by itself, so nothing is queued after one, and one is not
  queued after another order, where its minute could not be followed. The
  batch's orders are sent in one frame, the later ones queued with shift (a
  factory queues without it), so the governor counts one action per kind of
  order, as for a drag. The order ends when the builder is idle after the
  last; it is stuck only when it is far from every place of the batch. All
  orders of a batch that were sent enter the order history when the first is
  carried out; one left out because its target went, or a batch dropped
  because the builder had nothing queued when its first build started nothing,
  does not.

Following it

: The order's task is of BARb's player-controlled type: BARb's managers leave
  the unit alone until the order ends. It ends when the builder is idle again
  (built, the target repaired, reclaimed, resurrected or gone), when a guard
  has lasted a minute or its factory is no longer the bottleneck, or when the
  builder has neither moved 32 nor been within reach of its place or target
  for 20 s: stuck, it is stopped. A build that started nothing (a site or spot
  the engine refused, or an order it dropped) is placed again without that
  place, up to three times. An order's command reaches its builder some frames
  after it is given: the governor may hold it for seconds, and the engine
  applies an AI's command some frames after it gets it, 25 to 34 in the
  evaluation's games, which run as fast as the machine plays them. So the
  library follows the command: an idle event ends the order only once its
  command was seen in the builder's queue, or the engine said it finished it;
  before that the event is from before the command. A command the game denies
  never shows (the game's Lua denies an extractor on a spot where another
  stands elsewhere): a builder with no command 3 s after the governor let its
  commands go is idle all the same. An idle event between deferred commands
  does not end a batch.

Movement recovery during construction

: If a route fails, the player can take a short detour while keeping the
  construction queue. The library matches the active build site or job target
  to the current batch. It can insert a waypoint before that command by its
  engine tag. If the command is gone by delivery, the insert has no target.
  Shift on the insert keeps an unrelated build running.

  The request waits with the task for up to the original second. It needs the
  same command at the front, no earlier orders waiting for that unit and room
  under the usual action limits. A late request costs nothing. The engine
  gives the waypoint itself no timeout, so the distance is limited to one
  second of travel at the unit's maximum speed. The actual trip can take
  longer. Each tagged command gets at most one such detour, since finishing a
  move resets the engine's count of failed build attempts.

Interrupted construction

: The library matches build commands and new structures by type and site,
  allowing for the engine snapping the site to the build grid. It follows each
  new unit to its finish. If a lone move replaces queued sites, the library
  frees the builder's claims immediately and lets the move run. It records the
  source when it can identify a player command. The builder goes idle with the
  batch interrupted, without retrying the cancelled sites. A temporary move
  ahead of the same builds leaves the queue intact. The order history still
  records the orders sent.

Carried out

: An order is carried out once it has lasted a second, or once the builder is
  idle again after a build it finished sooner; only then does it enter the
  model's order history. One that ended within a second (nothing started, or a
  job done with nothing to do) was not: its answer is held back for the
  builder for 30 s, so that the model does not choose it again while nothing
  changed, and the model decides again for the builder.

Drawn again

: An order that cannot be given (no target for the job, no free metal spot or
  site) sent no command; it is held back for the builder until its next
  decision, 5 s on, when a target may have come, and the choice is drawn again
  at once from the same answers without it, rescaled, as if the mask had
  removed it: the model is not consulted again. This goes on until an order
  can be given or no answer of 5% is left, at most 10 times.

Waiting, and BARb

: When no possible answer reaches 5%, or none is left after those that cannot
  be given, the most likely answers the mask leaves, below 5% too, are tried
  in their order, at most five: the first that can be given is the order, as a
  player whose first idea does not work does the next best thing that does.
  When none can, the builder waits 5 s and the model decides again. A rezbot,
  which only does jobs, can do something new only when a target enters its
  reach, the 1,500 around it: each time in a row it can do nothing it waits
  twice as long, 5, 10, 20, 40 and then 60 s at most, and is decided for again
  at once when a target it did not have when it began to wait (a unit to help
  build or repair, a feature to reclaim or resurrect) enters its reach, looked
  for every 6 s; a factory that is the bottleneck or not between two of its
  units does not count as entering it. The wait ends without a stop command:
  the rezbot has none to stop. The jobs that have a new target are then no
  longer held back, and the count of waits goes on until it is given work, so
  that a place where targets keep coming does not wake it more often than once
  per target. Only a unit the model has no answers for at all is left to BARb,
  until BARb gives it something to do; BARb's orders to it enter the model's
  order history.

```mermaid
flowchart TD
    idle["a builder is idle"] --> model["the model decides,<br/>without the answers held back"]
    model -->|"no answer of 5%"| fallback
    wait --> idle
    model --> place["place or target<br/>(PlacesAndTargets)"]
    place -->|"none"| again["held back 5 s,<br/>drawn again without it"]
    again --> place
    again -->|"none left"| fallback["the most likely<br/>that can be given"]
    fallback --> order
    fallback -->|"none"| wait["waits 5 s"]
    place --> order["the bot's commands"]
    order -->|"nothing started"| placed["placed again,<br/>up to 3 times"]
    placed --> order
    order -->|"ends within 1 s"| held["held back 30 s"]
    order -->|"lasts 1 s"| history["carried out:<br/>in the order history"]
    held --> idle
    history -->|"idle, stuck, timed out"| idle
```

Construction turrets

: A construction turret takes no decisions. When it is finished and idle,
  after its reaction delay, the bot gives it one fight command, and that is
  its order for the rest of the game. On a fight, a builder finds work in its
  reach by itself: it helps build or repairs a unit there, then reclaims a
  feature (with the meta option, enemy units too). That is how players play
  turrets: in the held-out games of the decision table 93% of construction
  turrets get a fight ([`context-dataset.md`](context-dataset.md#builders)),
  almost all from BAR's own widget for immobile builders (`ImmobileBuilder`,
  on by default), which gives a turret, when it is created and whenever it
  falls idle, a fight with the meta option to a place 50 from it on each axis
  towards the middle of the map. The bot gives the same command, and puts the
  turret on low build priority, as BAR's builder priority widget (on by
  default) puts players' turrets: a turret on low priority spends only the
  metal and energy that the other builders and the factories leave, so that
  helping every build in its reach does not take the economy from them. A
  fight ends once its builder is within 64 of its place, and a turret cannot
  move, so a fight to a place about 70 away never ends: the turret looks for
  work again every slow update and is never idle, with one command. A fight to
  its own place would end each time it found nothing, and a turret cannot take
  the repeat state (`canrepeat` is false in every faction's turret file). The
  move state is left as the unit file gives it, maneuver, as the widget sets
  it: on hold position a turret would not help its factories build units, on
  roam it would help allies build too. BARb gives a finished turret its low
  build priority and then leaves it to the idle hook, which gives the fight;
  the order is a task of ours, which BARb's managers leave alone, and the
  turret no longer counts as idle build power. Should the turret be found with
  an empty queue (BARb or an event cleared it), the bot's check of builders
  with nothing to do, once a second, ends the order and the turret is given
  its fight again.

Until when

: The whole game, first contact or not. BARb never takes the builders over;
  past the 20 minutes the model was trained on, it decides with what it
  learned from them. The team's first contact is logged and does not end the
  model's orders. The reaction delays and the command budget apply to every
  builder.

The usual order of metal spots

: For each map and position, the spots taken in at least a quarter of its
  training openings, in the order of the median rank at which an opening took
  each (rank 1 is the first spot it put an extractor on), from the extractor
  orders of `openings_v2`. Orders within 64 of each other are one spot. On the
  three maps of the slice, all 48 positions have one, with 4 to 25 spots.

Events

: Every decision is an event in the event file
  ([`event-file.md`](event-file.md)), and so is what came of it: the model
  read (`model`, with the SHA-256 of its file; `read_seconds` is null for an
  AI that shares the file another AI of the process read), the start position
  (`start_position`), each decision (`decision`, with the five most likely
  answers it could give and those held back), each order given or queued
  (`order`, with how its place or target was chosen), what could not be given
  (`not_carried_out`, `fell_back`), the orders carried out (`carried_out`) and
  how they ended (`order_ended`: `done`, `unfinished`, the builder idle and
  what it started still under construction, `nothing_started`, `stuck`,
  `timed_out`, a guard of a minute, `not_needed`, `destroyed` or `given`),
  waits (`order_wait`), BARb's orders to units left to it (`barb_ordered`) and
  the team's first contact (`contact`). An order the policy placed says so in
  its `place`:

  ```json
  {
   "v": 1,
   "frame": 3081,
   "team": 0,
   "ai": 0,
   "kind": "order",
   "unit": 9533,
   "unit_def": "armrectr",
   "builder_kind": "other",
   "answer": "reclaim",
   "position": 1,
   "command": "reclaim",
   "x": 1658,
   "z": 8494,
   "target": 12447,
   "place": {
    "pick": "target",
    "what": "feature",
    "by": "policy",
    "rank": 62,
    "p": 0.0012,
    "seen": 2,
    "candidates": 2
   }
  }
  ```

  `rank` 62 is the rank of the target taken among every unit or feature the
  policy sees: here its 61 more likely targets were none the game allows (no
  metal in them, out of reach). For a place (`policy_cell`) it is the rank of
  the cell taken among those tried; `p` is the policy's probability of that
  target, spot or anchor and cell. The inputs of every fourth decision of a
  team (`inputs`: every name, every number but zero, null for a missing one)
  and the policy's entities of every 32nd (`entities`) are written, from the
  first, for the check below; for those decisions also what each later order
  of the batch is decided from and the stop answer computed (`batch_follows`),
  which `reason8 bot check --policy FILE` computes again in PyTorch
  (`policy_stops_by_team`). The time decisions take goes out every 512
  decisions of a team and at its end (`decision_times`), the policy's every
  256th (`policy_times`).

  The engine log names the model read, or why there is none, and gives a
  summary per team when the AI ends. The event file holds the details.

  With the AI option `log_inputs` on, the inputs of every fourth decision of a
  team (`inputs`) and the policy's entities of every 32nd (`entities`), with
  what each later order of their batch is decided from (`batch_follows`), are
  written for the comparisons with a state export; the option is off by
  default, as in a lobby game, and evaluation games and `reason8 bot game`
  turn it on. A `notice` at the start says which (`inputs_off`, `inputs_on`);
  `reason8 bot check` with `--state` or `--policy` of a game without inputs
  says so in `notes` and compares nothing.

  An order ends `done`, `unfinished` (the builder is idle and what it started
  is still under construction), `nothing_started`, `stuck`, `timed_out` (a
  guard of a minute), `not_needed` (a guard of a factory that is no longer the
  bottleneck), `destroyed` or `given` (the builder went to a teammate)
  (`order_ended`). A wait has its length (`order_wait`); when something enters
  a waiting rezbot's reach, a `rezbot_woken` follows. A construction turret
  put on fight next to its own place is a `tower_on_fight`, which
  `reason8 bot check` counts as `towers_on_fight`, the end of that order not
  among the own orders' ends; a turret takes no decisions, so `by_kind` has
  none for `tower`.

  `reason8 bot check` counts them per team (`next_order_by_team`): how often
  an idle builder needed an order, what came of each, the orders the model
  chose, how often the order was decided by the model, how often it waited
  (`without_order`) and how often it was left to BARb (only the units the
  model has no answers for), how many ended at once (`ended_at_once`: given,
  and the builder idle again or decided for again within a second), how many
  choices were drawn again; by kind of answer (`by_answer`: each job,
  extractor, factory, other structure, unit) how many were chosen, could not
  be given, ended at once and were carried out; by kind of builder (`by_kind`)
  and by game minute (`by_minute`) how many decisions there were, how many the
  model chose an order for, carried out, ended at once and waited; the orders
  carried out and those that helped build, where the extractors went, how long
  the first AI took to read the model, the team's first contact, the orders
  BARb gave the units left to it (`barb_orders`) and the decisions whose
  inputs were logged. With the policy, `policy` counts the batches (how many
  decisions queued later orders, how many orders were queued, by answer and by
  their place in the batch, how many were carried out, how many batches ended
  on an order that could not be given), how targets and metal spots were
  chosen (the policy's pick, how often its first, and the nearest when it saw
  none of the candidates), how places were chosen (a cell it scored, how often
  its first, the median rank of the cell taken, and BARb's site finder when
  none could be built on) and the time a decision took. Under `own_orders` it
  counts the bot's own orders per game minute (`by_minute`) and per builder
  unit (`by_builder`): given, carried out, refused (no place or target),
  redrawn, ended at once, placed again and waits, and how they ended
  (`ended`). `guards` counts, per kind of builder, the guards of a factory
  that ended, the seconds they lasted, those of the first three minutes
  (`early_seconds`) and how they ended. Outside `next_order_by_team`,
  `log_size_by_team` gives each team's lines in the engine log, their bytes
  and the bytes per game minute. A choice drawn again belongs to its decision,
  whose outcome is its last choice's. The share ended at once is read from the
  decisions alone, so it works for the logs of earlier builds too; those,
  whose orders were BARb's tasks, have no `own_orders` and count a decision
  without an order as left to BARb. A team passes when the model decided some
  of its orders. An AI built under another short name (`--short-name`) writes
  under that name; one built before that logs as Reason8, and
  `reason8 bot check --ai NAME` reads its records for the teams the replay
  gives it.

### The model's inputs

The library computes the inputs the policy reads when it decides, so it sees
in the game what it saw in training. In the default data directory,
`data/models/whole_game/inputs_and_answers_v2.json` defines their order and
encoding. The export copies that information into the policy file, and
`reason8.context.inputs_and_answers` reads the definition for preparation and
checks.
[Inputs and answers](context-dataset.md#the-inputs-and-answers-the-models-share).

```mermaid
flowchart LR
    engine["the engine:<br/>units, economy, map"]
    events["idle events,<br/>every frame"]
    script["next_order.as:<br/>start position and role,<br/>BARb's orders"]
    history["the bot's orders:<br/>the model's carried out,<br/>and BARb's"]
    inputs["the decision table's inputs"]
    policy["the policy<br/>(Policy.h)"]
    choice["mask and choice<br/>(Choice.h)"]
    engine --> inputs
    events --> inputs
    script --> history --> inputs
    script --> inputs
    inputs --> policy --> choice
```

The order history
: Counted from the bot's orders, the model's and BARb's, as the table counts a
  player's: a run of orders of one answer at most 6 frames apart is one step.
  BARb's order is the unit its task builds or the job it does, unless BARb
  only reevaluates the task the builder is on; a model order counts once it is
  carried out, at that frame, and one not carried out is no order. Each
  decision is one order, the approximation the reference gives for
  `decision_index` and the job counts. The position and its role come from the
  script, which finds the position from the usual metal spots; `bot build`
  adds each position's role from the map list's layout for two teams of eight.

The economy
: The values of the last whole second as the state export writes them: read at
  the start of the frame after it, which is the state the export writes at the
  end of that second's frame, and cut or rounded as its format does. Read in
  the second's own frame, before the team's resources are updated, income and
  expense were those of the second before.

Units and build power
: The team's units by type, finished and under construction, and the build
  power of its finished builders by kind, from the engine. A builder is idle
  from its idle event until the frame after its next order given, carried out
  or not, as the table reads the state of the frame before the order.

Checked against training
: `reason8 bot check` with `--infolog` and `--state`
  (`reason8/bot/model_inputs.py`) computes the inputs of every logged decision
  again from the state export of the same game, the way the table does, and
  lists every input that differs (`model_inputs_by_team`). The definition of
  the inputs and answers
  ([`context-dataset.md`](context-dataset.md#the-inputs-and-answers-the-models-share),
  `--inputs` names another) names the inputs and the builders' kinds and build
  power, and both rows are encoded as it encodes them.

#### The entities

The policy also reads the units, features and metal spots the team has, as
`reason8 policy prepare` takes them from a re-simulated replay
(`reason8.context.entities`, `reason8.policy.samples`), in `LiveEntities.h`
and `NextOrder.cpp`. The state is that of the frame before the decision's,
around the builder:

Units
: The team's own and its allies' (`getFriendlyUnits`), and the enemy units in
  its sight or on its radar (`getEnemyUnits`); an enemy is in sight when the
  engine tells its health. The 128 nearest to the builder, with their type
  (the radar blip's for an enemy on radar only), side, what a builder of the
  team works on (from its first command; -1 for one that never had work, and
  for allies and enemies, whose commands the library does not see), place,
  health, build progress, how long ago its place was seen, and whether it is
  finished, in sight and of a type that moves. An unfinished unit gets its
  place and progress from the last snapshot, at most 150 frames old.

Places
: The engine's interface for AIs gives a unit's place as the middle of its
  body, where the export has its base. A structure in sight is put back on its
  base with the offset of its type, turned by its facing
  (`StructureMiddles.h`). The table,
  `ai/Reason8/reason8/structure_middles.txt`, comes from
  `tools/structure_middles.py`, which places every structure type in the four
  facings in one headless game: 39 of the 306 types stand off their middle, by
  up to 16 map units. Measure it again after a game version that changes
  models or collision volumes. A unit that moves keeps its middle: it leans
  with the ground in a way the interface does not tell, 3 map units or less
  off for nine in ten. A structure on radar only is where radar puts it. The
  builder a decision is for is placed the same way, so that a factory's own
  place, the entities' offsets from it and the places the policy answers with
  are all from its base, as in the samples. So is the target of a job, which
  the order history keeps as the previous order's place; whether a builder can
  reach it is still judged from its middle.

By the model's state format
: A model's file names the state format of the entities it was trained on
  (`state_format` in its settings, [`policy-file.md`](policy-file.md)), and
  the library gives each model the entities of its format (`LiveEntities.h`).
  The shipped policy uses format 8, trained on whole games
  ([`context-dataset.md`](context-dataset.md#the-policy-table-policy_v2)). A
  finished unit that moves is where the export's last position line saw it
  (every 30 frames between the snapshots: the library takes the same), with
  that line's health, and a finished structure has the health the export's
  health lines leave known (the library reads it every 30 frames). A structure
  with no line yet has full health when it is the team's or an ally's, as the
  table has it from when it is finished, and the health the engine tells when
  it is an enemy's that came into sight since. The library keeps the position
  and health lines beside the snapshots. A file without a state format uses
  the snapshot-based view (format 7).

Features
: The player sees up to 256 nearby objects from `getFeatures`. Before
  selecting the nearest, the library keeps objects whose definition allows
  reclaim and lists metal or energy. A depleted wreck can still appear. Inputs
  include the remaining resources and the unit a wreck can be resurrected as.
  The replay exporter checks the actual resources on creation. The native
  interface provides the definition amounts and the fraction left, so a script
  overriding one object's resources can cause a difference.

Metal spots
: Every spot of BARb's metal manager, with its worth divided by 255 (the
  game's spot finder sums the metal map's bytes, the map metadata the samples
  use scales a byte of 255 to 1) and who has an extractor within 80 of it: the
  team, an ally, or an enemy, once the team has seen it and while BARb's enemy
  manager knows it.

Larger maps
: The library reads at most 30,000 features (the buffer of `getFeatures`)
  before it takes the 256 nearest, and the first 160 metal spots in BARb's
  order (the samples' most; their maps have 90 to 152). On a map with more of
  either, features beyond the first 30,000 the engine lists are never among
  the nearest, and spots past the 160th are neither seen nor chosen, so the
  inputs differ from training's there. Supreme Isthmus has 90 spots.

Checked against training
: `reason8 bot check --state` (`reason8/bot/policy_inputs.py`) makes the
  team's entities at every logged decision's state frame from the state export
  of the same game, the way the policy table and `policy prepare` do, around
  the same place, and counts per team (`policy_inputs_by_team`) how many of
  the units and features logged are in the expected slots, how often each of
  their fields and each metal spot's state and worth agree.

#### Checking the asked builder's idle

A policy that reads `builder_idle` and `builder_idle_seconds` gets them from
the idle stretches the library follows as the samples have them
(`IdleStretches.h`): a builder is idle from its idle event, from its whole
queue emptying, or from its arrival with an empty queue when another team
gives it finished (one given unfinished is idle only after its finish), until
its queue holds a command the player gave, which the library looks at every
frame. An order rejected before it stood in the queue, and a second idle event
while it stands idle, leave the stretch as it was. The queue is the one the
state export last wrote: the export reads it when a command is given to the
unit or done and when the unit is finished, idle or given, so a move the
engine queues itself without any of these, such as the one that takes a unit
out of a factory's blocked exit, counts only from the next of them. A mobile
builder's queue that fills counts only when the player filled it: with one of
the latest commands the library sent it, as the governor records each that
goes into a queue, when that command first stands first or last in the queue
within five seconds of sending it, or with the orders it came with when it was
finished or given, in the frame it arrived or the next. Each command the
library sent counts once, in the first queue that holds it, whether the queue
counted already or not. A queue changes when its length, the command at either
end or that command's tag does, so a move that replaces another of the same
kind is a change, as the export tells them by their parameters. Within a
frame, the queue's change comes after the idle event, as the samples order
them: a queue filled from empty in the frame of the idle event leaves the
builder busy. The engine carries out the library's command when the server
sends it back, up to 30 frames later and more the faster the game runs, and
the demo has the frame it was carried out in; meanwhile the engine can put a
move of its own in the queue, which is not the player's. A move no player
gave, the engine's own or one of synced Lua such as BAR's "Builder buggeroff",
leaves the builder idle, and so do the commands after it until the player
gives one or the queue empties. An idle event in the frame a factory finished
the unit begins its stretch a frame later when the factory gave it orders,
since the export writes them in its queue in that frame; the library sees them
at its look in the next frame, and a unit given none, such as an air
constructor without a rally point, is idle from its idle event. These
stretches are apart from the idle build power of the decision table's inputs,
which a player's order ends as the decision table has it. A factory is idle
from the frame it finished its last unit, a frame before its idle event, from
its own finish, or from its arrival when another team gives it finished with
nothing queued. They count for factories, commanders, construction builders
and resurrection bots, as in the samples. The check runs the samples' own
queries on the state export (`idle_builders.sql`, `idle_scalars.sql`, a
factory's idle from its played-back queue), with the commands of the game's
demo, at every logged decision's state frame and reports per team
(`idle_inputs`) how often each agrees. It checks every team whose policy reads
these inputs, as the policy file's inputs say when no line logs one: a line
leaves zeros out. A decision that differs, or a missing value, fails the
check; `first_mismatches` lists the first of them.

#### Checking map inputs

For policies with map awareness the check also compares all twelve map inputs
at every logged decision. An omitted number means zero. A mismatch fails the
check. See `global_awareness_scalars.first_mismatch` for the state frame,
deciding unit and both values.

Map counts follow player ownership from creation to destruction. BAR
temporarily marks some player units neutral, including aircraft under
construction and crashing planes. The map counts include them from the
separate list of neutral units the team can sense. They are never added to
order targets by this count. Radar alone gives no unit type. An enemy decoy
contributes the type and cost Recoil shows to an opponent. Allies see the
actual unit. When preparing training samples, use a fresh output directory if
the existing chunks predate this disguise rule.

### Answering threats

With `bot build --army-model` and the AI option `army_control=threats`, the
bot answers threats to it with the army model of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
(`ai/native/ArmyAnswers.cpp`), all its open threats together, while BARb's
military manager keeps the army otherwise. Without the file, or with the
option at `barb` (the default), BARb's manager keeps the whole army.

The model
: `reason8/army.r8army` in the AI folder
  ([`army-model-file.md`](army-model-file.md)), from `--army-model`: now
  `army_v6`, the model of moments that follow events. The library reads the
  file once per process and evaluates it in plain C++. If a file is unreadable
  or uses an unsupported format, the library logs the failure and BARb's
  military manager keeps the whole army.

Threats
: The library sees the threats the army table defines
  ([`army-dataset.md`](army-dataset.md#threats-and-answers)), from what the
  team sees, with the same thresholds (`ArmyState.h`): its own units hurt by
  an enemy (a unit's first hit by each enemy team, a mobile unit's health
  falling 3 points between two 5 s snapshots while an enemy damaged the team,
  a loss) make economy, front, away and commander threats by the unit's class
  and how far it is from the team's nearest finished structure; enemy army
  entering sight within 1,200 of a structure makes a sighting (on radar the
  team does not know it is army); enemy army in sight worth 1,500 metal within
  2,500 of the structures, looked at every 5 s, is massing. An event within a
  minute of the last of its kind continues that threat. A threat is open from
  its first event to 30 s after its latest, at most 2 minutes.

When it decides
: At a moment, from the state of the frame before, while any threat is open:
  when something happens, and 5 s after the last moment otherwise. What
  happens is a threat opening (or opening again with a new event), enemy army
  sighted or a unit or structure lost in an open threat, and an answering
  group's own event: the units of one of its gestures going idle (the first,
  as units do when they arrive at their place) or one of them lost, within 2
  minutes of the gesture. A moment comes no sooner than 1 s after the last, so
  a burst of events makes one. Every open threat is decided at once: those
  whose latest events lie within 800 of each other (linked one to the next)
  are joined into one, the most recent first, at most 8. A threat that opens
  after the frame's update is decided one frame late; one whose first event is
  known late (a health drop, seen at the next snapshot) when it is known.

The inputs
: Built as `reason8 army prepare` builds a sample (`ArmyState.h`): the
  moment's features (gestures before, the joined threats, the threats open and
  the seconds since the last moment, at most 60), the minute and the team's
  start against the most recent threat; every joined threat (its place, kinds,
  members, age, events so far and since the latest, the enemy army in sight
  and on radar within 1,200 of it, the own army within 1,000, and whether a
  gesture of the moment answered it); the team vector of the builders' last
  decision, with its age; and the entities nearest any of the threats: the own
  army with each unit's current order (the team's last step to it, from every
  command the governor sends, folded into steps as the table folds a player's
  gestures) and kept group, the enemy in sight or radar, own units hurt in the
  last 30 s, the enemy seen before and not now at its last seen place
  (structures always, mobile units for 2 minutes, with the type the engine
  gave in the team's last contact with the unit: in sight, and on radar while
  contact is unbroken since a sighting. A mobile unit found again on radar
  after it left both sight and radar is a blip of no type, as the engine shows
  it; the table keeps a type for the unit's whole life once in sight. A
  structure keeps the type it was once seen with, also once its place is
  forgotten, as a player sees its ghost, which the engine does not show an AI;
  a structure that dies unseen passes its type on to a new enemy unit under
  its id, and one an enemy gives another enemy out of sight keeps its type,
  which the table, starting a new life at the change of owner, does not; not
  one the team saw destroyed, which the engine tells it of an enemy in its
  sight or on its radar, and which the table does not remember either), and
  the allies' army. Places are those of the state export's snapshots, as for
  the policy; an enemy on radar only has no type, no health, and the place
  radar shows. For a model of state format 8
  ([By the model's state format](#the-entities)) units are placed each second,
  structures in sight have their health, the enemy is followed each second
  (where radar shows a blip and where a remembered enemy was last seen), and a
  remembered structure is forgotten once the team sees its place without it.
  The table forgets a structure destroyed out of sight at the first 5 s sample
  of the export's coverage grid after its death that has its square in sight,
  and the library looks at the same samples and squares, read from the
  engine's sight map. The library cannot know of that death, only that the
  structure is not where it stood, so it forgets one only when the engine's
  sight map also shows all the ground it could stand on: its footprint, by its
  longer side, around the place the library knows. A square's middle in sight
  does not show the whole square, and the engine gives an AI a structure's
  middle where the table places it at its base. A destroyed structure by the
  edge of a square or of what the team sees can therefore be forgotten later
  than the table forgets it. When the game requires sonar under water, as BAR
  does, the engine shows a structure under water only where sonar covers it
  too: its middle plus its radius below the water, with the radius of the
  unit's model, which a script can change for the engine and not for the
  library. The library then forgets one it saw under water only when the
  team's sonar map also covers its footprint. A standing one is still
  forgotten when it stands there cloaked, stealthy to sonar or under a sonar
  jammer. The general's table follows the same rule: it puts a structure under
  water from the map's heights and the model's middle and radius, and forgets
  one there only at a sample whose coverage grid has its square on radar as
  well, which near the ground under water is sonar. The army table forgets by
  sight alone, and under water it can forget a destroyed structure earlier
  than the library does.

The answer
: Gestures, one after the other, each one action: an answer drawn from the
  model's probabilities (send, pull back, move in place, another order or
  nothing; the last two end the moment), then for one that moves units the
  most likely threat, the units the model gives more than an even chance (at
  least the most likely one; none a gesture of the moment already gave an
  order), the most likely anchor and cell, and move or attack-move, whichever
  is more likely. The next gesture sees those units with their new order and
  the threat answered; a moment has at most 3. A place no chosen unit can
  reach becomes, for each unit, the nearest place it can (BARb's terrain
  manager).

Taking units and handing them back
: A gesture's units are taken from BARb's military manager into a task of
  BARb's player-controlled type for its threat (the joined threat's member
  with the latest event), as BARb's own `UnitControl` does, so BARb's manager
  leaves them alone, and get the move or attack-move in one frame: one action
  of the budget, through the governor, as a player's click on a selection. A
  unit being built, retreating to repair, or not in BARb's army is not taken;
  one already in another answer moves to the latest, and one BARb has
  defending near the threat is taken too (leaving those to BARb did no
  better). The units stay with their threat until a gesture moves them. When
  the threat closes, at most 2 minutes after it began, they go to an open
  threat joined with it if there is one, else back to BARb's manager's idle
  units, which give them BARb's next task; a bound of 150 s from when the
  units were first taken backs that up. A unit that dies or is captured leaves
  its answer then. By the time the AI is released, BARb has let go of the
  team's units; a unit still in an answer then counts as held at the end.

Reaction delay
: The first answer to a threat waits until a delay drawn from players' times
  has passed since its first event (for a joined threat, the earliest of its
  members' delays): one of 19 quantiles of the seconds to a player's first
  answer by hand, by the threat's kind and the skill band the bot plays at
  (`army_reactions.json`, `reason8 army reactions`; medians of 4.7 s for the
  front and 4.1 s for the commander at 30-40). The moment's later gestures do
  not wait for it. With the AI option `reaction_delays` off there is none.

What it reports
: Every threat when it begins and when it is over (`threat_begins`,
  `threat_over`), every gesture decided with its probabilities (`gesture`),
  each moment's inputs with the AI option `log_inputs` on (`army_inputs`),
  every answer given (`answer_given`), every hand over and hand back
  (`hand_over`, `hand_back`) and the totals when the AI is released
  (`army_totals`), in the event file ([`event-file.md`](event-file.md)); the
  engine log keeps the model read, or why there is none, and the totals.
  `reason8 bot check` counts them (`reason8/bot/army_answers.py`): threats by
  kind, moments, gestures and answers by kind, units sent, the time to the
  first answer, the shares of threats sent to (a gesture answers every threat
  joined into the one it answers) and pulled back, units taken from another
  answer, handed over and handed back, and units never returned, which is an
  error. With `--state` it compares the threats and inputs with the army table
  built from the state export and the replay of the same game
  (`reason8/bot/army_inputs.py`).

### The bot's own army control

With `army_control=player` or `army_control=general` the library takes the
whole army from BARb's military manager for the bot's own controller
(`ai/native/ArmyControl.cpp`): every mobile unit whose BARb manager is the
military manager, scouts and Fleas included, but not the commander, builders,
factories or static weapons. They go into one task of BARb's player-controlled
type, which BARb's managers skip when they reconsider tasks and its military
manager's watchdog skips when it looks for idle units. The army model's
answers to threats are off in this mode; the pings to the team are not.

- **When a unit is taken.** BARb gives a finished unit its idle task, and the
  idle task gives it a fighting one 20 frames later at the earliest. The
  library takes a unit on its next update after the idle task, before that. An
  order the governor still holds for it is withdrawn; its settings (fire
  state, stockpile) stay held and go out. A unit given by an ally is taken by
  a sweep over the team's units every 10 frames, half the idle task's wait. A
  unit BARb gave another task first (a resurrected one, sent to repair) keeps
  the order that task sent (`control_taken_late`). A unit whose AI control the
  game turned off, which BARb puts in a player-controlled task of its own, is
  left alone.
- **What stays with BARb.** The units keep the military manager as their
  manager, so BARb still counts their cost and threat, which its builders ask
  for defences by. BARb is not told when one of them fails to move: its
  answer, for any task, is a one-second move to a random place nearby, or a
  STOP and a builder sent to reclaim the unit. The controller is told instead.
  BARb still sends the units settings: the ones it gives every finished unit,
  when the governor held them past the takeover, and a mobile stockpiler's
  stockpile; they count as `foreign_settings`, not as errors.
- **What they do.** The controller's interface (`ArmyControl`,
  `ArmyController`) gives the owned units and sends a gesture, one kind of
  order to many units in one frame, through the governor. In `player` mode the
  army keeps its factory orders. In `general` mode the network below decides
  where each class should go.
- **What is checked.** Every update the library checks that each unit taken is
  still in the task, and the governor's observer counts commands to them that
  the controller did not give: the governor marks the controller's own
  (`MarkCommands`), so that one it holds and sends later is still told apart.
  They make `control_left` and `control_foreign` events, and the counts per
  minute and at the end (`control_minute`, `control_totals`);
  `reason8 bot check` reports a unit that left, an order from elsewhere, and
  an AI that took the army but wrote no totals (it did not end cleanly) as
  errors.

### Placing the army by class

With `bot build --army-general MODEL` and `army_control=general`, the network
predicts where each class will stand in 60 seconds. Eight-class models leave
scouts alone. With `pack --placed-classes 9`, the network also places scouts
once the player holds at least one non-scout army unit. Both layouts count
scouts separately from the player's army in the inputs and the combined army
score. The retreat trees do not rate scouts. Every 30 seconds and after events
such as a ping, a sighting or a loss, it divides each class's metal among
1024-unit cells. It reads the team's units, allies, recent events and visible
or radar contacts. What a general's file holds and what the library reads from
it is in [`army-general-file.md`](army-general-file.md).

`reason8 bot check --state STATE --general FOLDER` compares the live inputs
with those the training queries make from the game's state export, channel by
channel, for the channels the folder's network reads. A mobile unit's health
comes from the export's position lines, every second, as the training reads
it. When an enemy enters sight, the general starts with the entry position and
full health until it has a reading from this stretch of sight. The frame when
a commander leaves sight determines the age of its last sighting. The position
on that frame is already hidden.

The check fails when a channel differs beyond its group's limit, in metal or
counts, not in the logarithms the network reads. The export holds own and
allied units and buildings as the library sees them, so they may differ by at
most 10% of a channel's values. What the export rebuilds from its 5 s samples
(the enemy seen and remembered, hurt units, damage, wrecks and the events) may
differ by 80%, the flags of one moment in 15% of the moments. A channel must
differ in more than 5% of the moments to fail by its values. If the queries
leave a channel empty, any difference fails, but for the kinds judged over the
game below. The check also fails for a non-finite reading or a team with
logged grids but no matching moments.

The original comparison of four confirmation games and one smoke game used the
queries from the frozen model's training. The largest sampled differences were
71% for remembered radar contacts, 58% for damage to the player's army and 21%
for lost metal. The library held 17% to 60% fewer remembered contacts per
game. Training used the hidden type of a radar-only structure to keep it in
memory. New examples forget every contact of unknown type after two minutes,
as the library does. The limit on the sampled channels catches most of them
doubled (85% or more), but not tower and anti-air reach or remembered towers
and anti-air doubled (64% to 70%), nor any channel 70% too high: it guards
against a change that parts the two further, and is to be tightened once the
library reads the same 5 s samples. Three of the 40 teams failed: one on its
losses, two on a fusion reactor on a cell's edge (its own energy buildings
43%, an ally's 11%).

The two sides read different points of a unit. The library reads the middle of
its body, the only point the engine's interface for AIs gives, and the export
and the training read its base. A unit near a cell's edge can then count in
the next cell. When a channel's total stays the same, the check counts the
moment as a unit position, accepted in up to 25% of the game's team-moments
and printed. A total that changes is judged by the channel's own limit.

A threat that only one side opens differs whole for as long as it lasts. So
the threat channels are judged over the whole game too: they fail when they
differ in more than 20% of the game's team-moments, or 65% for
`event_ally_threat`. The notes count the moments each accepted kind of
difference differs in.

To judge a new kind of difference, run the network on both versions of the
logged moments and count the moments whose main target changes. Accept the
kind when that stays under 1%. For scale: all known differences together
change it in 2.5% of moments, and two seeds of one network in 27.7%.

A unit destroyed without a named attacker, such as a shot-down aircraft that
crashes, counts as lost in the library as in the training: when an enemy hurt
it in the 30 seconds before. Until it hits the ground, such an aircraft of the
player or a teammate still counts in the general's view of its side, at
negative health, since the training keeps a unit until its destroyed event.
The library tells it from a unit in its death sequence, which the engine also
still lists at no health, by the neutral mark BAR gives a falling aircraft.
The mark stays through the aircraft's own death sequence after it hits the
ground, so the library may count it for those few frames after the training
stopped.

BAR makes some units neutral that the team still sees: a nanoframe until 5% of
its build, an aircraft while its plant builds it, a crashing aircraft and
walls. The engine's enemy list leaves them out, so the general also reads the
engine's list of neutral units the team has in sight or on radar, without its
allies' and Gaia's. It takes from a unit's owner whether the unit is in sight,
as the engine names the owner only then: a crashing aircraft in sight has
negative health, like a blip on radar. That list holds what the team senses
only when every alliance of the game goes both ways, as BAR's fixed teams do;
otherwise the general reads no neutral units and says so in the engine log.

One record decides which units are the enemy the general knows of
(`EnemySightings.h`): the engine's events of sight, its listings, the look for
sightings, the places of lines and snapshots and what the general reads of the
army's memory all go through it. It refuses a unit the team saw destroyed, for
ten seconds, though the engine lists it for some frames more and it may leave
the team's sight and come back meanwhile, and a unit the team or its allies
own. The ten seconds are an approximation: the engine does not promise to give
the id to no other unit that soon. A new unit under it that stays in sight is
entered at the first look after they pass. A unit leaves the record when the
team sees it destroyed or when the team or an ally gains it, whether the
engine tells the gain or the look at the friendly units finds it, up to a
second late: its stretch of sight ends then, what was seen before stays, it
counts as no sighting, and its place goes. A commander the team saw die, or
that the team or an ally gained, is forgotten. When the army's memory hears
that an enemy entered sight or radar, it forgets one the team sees to be
Gaia's; it forgets a gained unit with the record. One the team gives back is
entered again, at the place the team sees it. The retreat's inputs count a
finished aircraft until its destruction, the team's own and the enemy's in
sight, as the training does; an ally's only while its health is above zero,
since the AI is not told of its allies' losses, so a falling allied aircraft
counts in training only.

The general and the army's memory see only what the team sees when BARb's
`cheating` option is off, which is the default. With it on, the engine lists
every unit of the map and names every owner, so they see the whole map.

Build examples from saved state in a fresh directory with
`tools.army_general_data`. Use `--from-state DIR` to choose a frozen
clean-games table. Each game records its extraction window, unit definitions,
calculation and output sizes. To detect replacements without scanning the full
history, resume checks input paths, sizes and modification times. Run
extraction again before packing to check those files. Packing also checks for
incomplete games, changed calculations and overlap between training and
validation. A checkpoint belongs to its pack of games.

The controller rounds each class's shares to whole units by largest remainder.
It uses the Hungarian algorithm to assign units to those places with the least
total travel. It leaves units already in place and units still following their
order to the same cell alone. The rest get one group of attack-moves to cell
centres through the command governor.

Every half second the retreat trees rate ground and naval units hit in the
last second. With the default `general_retreat=learned`, a risk of at least
`general_retreat_cut=0.80` sends the unit to BARb's closest haven or the base.
Only accepted orders take units out of matching. They rejoin above 98% health.
If the move fails after dispatch, the controller retries once at base. If the
engine rejects a deferred order or the retry fails, the unit rejoins matching
immediately. It stays eligible for placement for 30 seconds before another
retreat can start. Use `general_retreat=off` to play without retreat,
including with a general-only export. See the
[training commands and evidence](../research/learned-retreat.md).

### Pinging the team

Each bot marks its big fights on the map for its allies
([ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md)), with the
army model on or off; the AI option `team_pings` off turns it off. The rule,
its thresholds and the limits are in `ai/native/TeamPings.h`, the game's side
in `ai/native/ArmyAnswers.cpp`; why these numbers is in
[`team-pings.md`](../research/team-pings.md).

Fights
: The events of a threat of [Answering threats](#answering-threats) at one
  place: an event joins the threat's fight that has an event within 1,000 of
  it and is not over, or begins another. A threat goes on while events of its
  kind come within a minute, anywhere on the map; a fight is over 30 s after
  its latest event (however long it lasted), and a later event of the threat
  there begins another. What the team knows of it: every 5 s, the enemy army
  in sight within 1,200 of its latest event and the bot's own army within
  1,000 (the most enemy seen, and the own army then); the value of the bot's
  finished units the enemy destroyed within 1,000 of any of its events, and
  how many were structures; the value of enemy units destroyed there while in
  its sight or radar, of a type it knew then: the type the engine gave it, or
  a structure's once seen ([the army's memory](#answering-threats)). A loss
  counts for every fight it lies in. Without the army model the unit classes
  come from the engine's unit defs (commander, builders, factories, defences
  and other structures; every other mobile unit is army, scouts by a category
  named with "scout", weapons that only aim or show a range left out).

When it pings
: "Bot: Need help", checked every 5 s while the fight goes on (its latest
  event at most 10 s old): the enemy in sight now at least twice the own army
  near it, at least 500 lost there, and the fight on course to be big (3,000
  metal of enemy army in sight now) or big (the most enemy seen, the value
  lost and the enemy's value lost add up to 5,000 metal) with the bot losing
  more there than the enemy. "Bot: Held here" when a big fight is over and the
  enemy lost at least 1,500 and twice what the bot lost; "Bot: Lost here" when
  it lost at least 2,500 and twice what it saw the enemy lose. The marker goes
  at the fight's latest event.

Limits
: At most one "Need help" and one closing ping a fight; 30 s between two pings
  of a bot, but for how a fight ended after the bot asked for help with it;
  two pings in any minute of game time for an ally team; no ping of the same
  sort (help, or how a fight ended) within 1,500 map units and 2 minutes of a
  teammate's; none before 2:00. The bots of an ally team in one process share
  these (the first wins); bots in other processes do not see each other's
  pings. A "Need help" held back is tried again every 5 s while the fight
  qualifies; a closing ping held back is dropped.

Who sees them
: The engine sends an AI's marker as its host's, the player who runs it (in
  the start script, `Host` of the AI's section): it shows under that player's
  name, to that player's allies, and to spectators only when the host
  spectates. The bot reads its host from the start script at the start and
  pings only when the host plays on its ally team or spectates; when the host
  plays for the enemy, or the script does not say, it does not ping. In the
  evaluation's games the host spectates: the markers are in the replay, and
  only spectators would see them.

What it logs
: With the prefix `Reason8 pings: team <id>:`, whether it pings and who sees
  the markers; every fight when it is over, with what the team knew of it;
  every ping, and every ping the rule wanted and a limit held back, with the
  limit; the totals when the AI is released. `reason8 bot check` counts them
  (`reason8/bot/team_pings.py`): pings by kind, per game minute and in the
  busiest minute, the pings held back by kind and by limit, and the fights
  over and big; a team that pinged with the option off is an error.

### Sharing second-tier builders

Each bot gives second-tier builders to its team, pays for its own and takes
the tech role of a side that has no teammate in its tech seat
([ADR 0021](../decisions/0021-share-second-tier-builders-and-pay-for-them.md));
the AI option `share_builders` off turns all of it off. The rule and its
numbers are in `ai/native/Sharing.h`, the game's side in
`ai/native/SharingLive.cpp`; why these numbers is in
[`sharing-second-tier-builders.md`](../research/sharing-second-tier-builders.md).
The model still decides the factory: the sharing starts with a builder that a
second-tier factory of the bot finished. A bot without a model, which BARb
plays, does not share.

What counts
: A second-tier builder is a unit that moves, is no commander and builds a
  metal extractor of the game's `techlevel` 2 or more; a second-tier factory
  is a structure that builds one. The bot reads its teammates' units from the
  engine once a second when it has a builder to give or metal to pay with, and
  again when a waiting gift can go through. A teammate holds a builder when it
  has a finished one, and techs when it has a second-tier factory, built or
  being built.

Seats
: The script passes every start position of the map with its role
  (`Reason8Seat`). A teammate's seat is the position nearest to where its
  commander stands five seconds into the game; its role orders the gifts and
  says which payee is the tech seat's.

Giving
: A builder the bot's factory finished goes to the next teammate that holds
  none, does not tech and has had none from this bot: those that paid first,
  then the back seats (air, tech, front/tech), then the nearest start. The bot
  gives the first four it makes and keeps the fifth; while it holds one it
  gives every following one that a teammate waits for. It sends one gift at a
  time with the engine's send-units command and checks ownership on the next
  whole second. A gift not carried out in 5 s goes to the next teammate, and
  the refused one is tried again after a minute. After three gifts in a row
  that the game did not carry out the bot gives no more in that game: the game
  does not allow it, and each try stops the builder. Two bots of a process do
  not give to the same teammate within 5 s.

Counting the gift
: The engine sends a STOP when it accepts a unit for transfer. If that STOP
  would cost an action the player cannot yet spend, the gift waits outside the
  ordinary queue. Each frame the governor checks the gift first. Once it fits,
  the player checks ownership, payments and recipient priority again. The
  engine log records `transfer STOP` with the unit, recipient, dispatch frame
  and whether it counted. The governor records this STOP as sent at once
  because it comes into existence at dispatch. A request rejected before the
  STOP costs nothing. A later refusal leaves the charge in place. The
  `unit_given` event records confirmation, which can come several frames after
  dispatch.

Paying
: A bot without a second-tier builder or factory, that never had a builder,
  pays once a teammate that techs (the tech seat's first, then the nearest).
  It sends the price of the builder that teammate's factories make: the metal
  cost in the game's unit definition, read while the bot plays, of the
  cheapest second-tier builder among the build options of that teammate's
  second-tier factories. It pays when it holds that price and 200 metal more
  and the receiver's storage has room for the price below its share level,
  counting the payments of the side's other bots still on their way. The
  payment counts when the bot's stored metal has dropped by half of it 3 s
  later; else the game refused it, and that teammate is not paid for a minute.

Seeing a payment
: The bots of a process tell each other who paid whom. A teammate that is no
  bot of the process has paid when, in one second of the engine's counters,
  the bot received at least 0.45 of its builder's price and that teammate sent
  at least as much; its builder's price is that of the cheapest builder its
  own second-tier factories make, built or being built, and without one that
  of the game's cheapest second-tier builder. The counters hold only what the
  engine moved itself: in a game with a tax on sharing the game moves the
  metal, and a player's payment is not seen.

The tech role
: Five seconds into the game, when every bot of the side knows its start (or
  after 30 s with those that do), the bots of a process decide once: if no
  team of the side starts nearest to the side's tech seat, the bot nearest to
  that seat sets its position and role as the model's inputs. The side's tech
  seat is the position of role `tech` nearest to the middle of the side's
  starts.

What it logs
: With the prefix `Reason8 sharing: team <id>:`, each gift, each gift the game
  did not carry out, the payment sent, each payment seen and a tech role
  taken; the same as events (`tech_role`, `unit_given`, `unit_not_given`,
  `payment_sent`, `payment_not_sent`, `payment_seen`,
  [`event-file.md`](event-file.md)).

### What a script can see and do

Read from CircuitAI's script bindings (`src/circuit/script/*.cpp`).

Can see
: Frame number, team and ally team, side name, map name (`ai.GetMapName()`),
  any unit's position, own metal and energy (stored, income, pull, storage),
  how many of each unit type the team has, game and team rules parameters, and
  sums about the enemy: threat by role, cost by role, mobile threat.

Can do
: Create build tasks and factory tasks for a named unit, change a unit type's
  timer, limit and role, pick the next factory, call Lua (`ai.CallUI`,
  `ai.CallRules`) and receive a Lua message (`AiLuaMessage`).

With our library
: The current wind, the team's resources as the engine reports them (stored,
  storage, income, expense, pull), its finished units by name and when it was
  first hit by the enemy (see [Our BARb library](#our-barb-library)).

Cannot
: Read files, open sockets, read a clock, list enemy units, read line of
  sight, or send or limit unit commands except through BARb's tasks. Metal
  spots are readable only because BAR publishes them as game rules
  (`mex_count`, `mex_x1`, ...). With the engine's own library, the wind only
  as the map's average, in the energy BARb expects from a wind generator
  (`aiEconomyMgr.GetEnergyMake`).

*So the start position is available: the map name and the commander's position
at frame 0. `next_order.as` uses both to find the usual metal spots and the
position's role.*

## How to run it

All paths are arguments; nothing under `data/` is committed. `data/bar` is the
content folder made by `reason8 headless setup`
([`state-extraction.md`](../research/state-extraction.md)).

```sh
# 0. what the bot uses besides the model: the reaction delays
#    (ai/Reason8/reactions.json, from `reason8 analysis reactions`), the usual
#    metal spots and the kind of each structure (ai/Reason8/next_order.json);
#    the model itself is data/models/neural_policy_v4_attention_stage2_opt1_v4.r8onnx,
#    from `reason8 policy export`
uv run reason8 bot export-reactions
uv run reason8 bot export-factory-counts
uv run reason8 bot export-next-order --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9"

# 1. build the AI into the folder the game will run in (the first time this
#    also builds our BARb library, 5 to 7 minutes), with the policy
#    data/models/neural_policy_v4_attention_stage2_opt1_v4.r8onnx, which must
#    be there (--policy to pick another)
uv run reason8 bot build --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --skirmish-dir data/runs/reason8/AI/Skirmish

# 2. Reason8 (Armada) against stock BARb (Cortex), 5 game minutes, its
#    inputs logged for step 4 (the AI option log_inputs)
uv run reason8 headless run --data-dir data/bar --threads 1 \
    --run-dir data/runs/reason8 --timeout 300 \
    --var "MAP=Supreme Isthmus v2.1" \
    --var "GAME=Beyond All Reason test-32018-ad135b9" \
    --var SEED=1 --var FRAMES=9000 \
    --var "AI0=ShortName=Reason8; [OPTIONS] { log_inputs=on; }" \
    --var "AI1=ShortName=BARb; Version=stable;" \
    reason8/headless/startscripts/ai_vs_ai.txt

# 3. optional: play the recorded game again and keep the state, to compare
#    the live state and the model's inputs with it
uv run reason8 headless run --data-dir data/bar --threads 1 --snapshots \
    --out data/runs/reason8.state.jsonl \
    data/runs/reason8/demos/*.sdfz

# 4. check the game: the model decided, no script errors, the budget kept
#    (from the event file in data/runs/reason8/reason8/events/ and the log);
#    the inputs against the state export, named by the definition of the
#    inputs and answers and the policy table the policy was trained on
uv run reason8 bot check data/runs/reason8/demos/*.sdfz \
    --infolog data/runs/reason8/infolog.txt \
    --state data/runs/reason8.state.jsonl \
    --policy-table data/datasets/policy_v2 \
    --policy data/models/neural_policy_v4_attention_stage2_opt1_v4.r8onnx
```

For a team game on the map's recommended positions, `reason8 bot game` writes
the start script in place of step 2's `ai_vs_ai.txt`: eight Reason8 teams of
one side against eight stock BARb teams of the other. `--ai-option KEY=VALUE`
gives the Reason8 teams an AI option, such as `reaction_delays=off` or
`skill=30`.

```sh
uv run reason8 bot game --map "Supreme Isthmus v2.1" \
    --game "Beyond All Reason test-32018-ad135b9" --minutes 10 \
    --out data/runs/team-isthmus/script.txt
uv run reason8 headless run --data-dir data/bar --threads 2 \
    --engine-dir data/bar/engine-variants/reason8 \
    --run-dir data/runs/team-isthmus --timeout 1500 \
    data/runs/team-isthmus/script.txt
```

Step 1 can instead make a copy of the engine with the AI inside
(`--engine-copy data/bar/engine-variants/reason8`, then
`--engine-dir data/bar/engine-variants/reason8` in step 2). The shared engine
folder is never changed.

`AI0` and `AI1` hold everything that identifies an AI in the start script.
Leaving `Version` out is what a lobby does.

`reason8 bot check` reads what the library did from the game's event file
([`event-file.md`](event-file.md)), found next to the engine log (`--infolog`,
required; `--events` names the files), or, for a game without one, from the
engine log itself (`log.source` says which; `--engine-log` reads the engine
log even when there is a file). The engine log alone gives the scripts loaded
and their errors. Per team it reports what came of the model's decisions
(`next_order_by_team`, see [When the model decides](#when-the-model-decides)).
It also checks each team's command governor (`governor_by_team`): the library
ran in the engine it was built for, every command the AI gave was sent,
replaced by a newer order to the same unit, withdrawn on the loss or id reuse
of its unit or its target, expired before dispatch, or still held at the end
(none dropped), the minutes add up, and the logged actions kept every window
of the budget. With `--state` too it compares the live state the script logged
with the export (`live_state_by_team`). `reaction_waits_by_team` tells how
often each team's idle factories and builders waited out a reaction delay, for
how long in all and at most: a bot whose units stand idle shows there. Each
team also gets `replay_budget`: its commands in the replay counted as actions,
and the most in each window, a cross-check that is not part of the verdict
(see
[`command-governor.md`](../research/command-governor.md#the-replay-as-a-check)).

When two AIs built by `reason8 bot build` play in one game, the engine logs
the scripts and lines of both under the name of the first one loaded. The
lines carry their team, so they stay apart; checking the second AI by its name
finds no scripts loaded.

`reason8 bot check` exits non-zero unless the AI loaded without errors, its
governor kept the budget and lost nothing, and the model decided orders for
every team it played. Its output has the `teams`, each with its `next_order`
summary and `replay_budget` (from the replay's commands, read with
`reason8.replays.parse`), and the `log`.

### On Windows, from WSL

The same steps run a Windows engine from WSL, which starts Windows programs
directly. `reason8 headless run` gives `spring-headless.exe` Windows paths and
passes `SPRING_DATADIR` on through `WSLENV`; keep its run folder on the
Windows drive. A content folder of our own on the Windows drive keeps BAR's
install untouched: a copy of the engine folder from the install
(`<BAR install>/data/engine/recoil_<tag>`) under `engine/`, and the game's
`rapid/`, `packages/` and `pool/` files and the map, copied from `data/bar`.
The engine runs with `--isolation` and its own write folder, so it reads
nothing else.

```sh
# the AI with our SkirmishAI.dll (built the first time, about 6 minutes)
uv run reason8 bot build --data-dir /mnt/c/<folder>/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --skirmish-dir /mnt/c/<folder>/bar/engine/recoil_2026.09.03/AI/Skirmish

# steps 2 to 4 as above, with --data-dir /mnt/c/<folder>/bar,
# --engine-dir /mnt/c/<folder>/bar/engine/recoil_2026.09.03 and run
# folders under /mnt/c/<folder>
```

The engine's CPU time and memory are not measured on Windows: WSL sees only
the process that relays to it.

## What failure looks like

Check the log and replay with `reason8 bot check`. A script compilation
failure (look for `Script: Fix compilation errors!`) or a library load failure
(`FetchSkirmishAILibrary`) can leave a team idle while the game runs to the
end and the engine exits with code zero. The check also reports a team that
issued no model orders.

## Installing it in a real game

How it is installed and checked:

- Point `reason8 bot build` at a separate test folder. Set `--data-dir` and
  `--skirmish-dir` to the corresponding paths in a test copy of the game's
  data, with the same engine and game version as the install. The built
  `Reason8` folder is then copied by hand into the install's
  `engine/<engine>/AI/Skirmish/`. The library has to match the engine, and an
  engine update replaces the engine folder with the AI in it (Apex's README
  says the same), so build and copy again after an update.
- In the lobby the AI is added as `Reason8`, like any skirmish AI.
- After the game, `reason8 bot check` reads the replay in the install's
  `data/demos/`, the bot's event file in `data/reason8/events/` and the log
  `data/infolog.txt`: what came of each team's decisions by the model, the
  reaction waits and the governor's budget.
- BAR's lobby lists every AI the engine finds (`VFS.GetAvailableAIs`), but its
  "Simple AI list" setting, on by default, shows only AIs it knows by name.
  Apex's installer turns the setting off for that reason.
- The lobby sends the short name and no version, so the engine loads the
  highest installed version. Keep one installed.
- The lobby sends AI options to the host only when they are set, and fills in
  a default profile only for the name `BARb`. Our `AIOptions.lua` defaults
  make that unnecessary.
- On Windows the library is `SkirmishAI.dll`. `reason8 bot build` builds ours
  when the engine folder it installs into is a Windows one, for example from
  WSL with `--data-dir "/mnt/c/<test copy>/data"` and `--skirmish-dir`
  pointing at that engine's `AI/Skirmish`.

## Not covered

- The shipped policy's comparisons are headless. They cover Supreme Isthmus,
  All That Glitters and Rosetta
  ([`policy-on-whole-games.md`](../research/policy-on-whole-games.md)).
- The command budget in a game played in real time: in headless games the
  replay records the bot's commands up to a second late, so only the
  governor's own log shows the budget exactly
  ([`command-governor.md`](../research/command-governor.md#the-replay-as-a-check)).
- Saving and loading a game in the middle.
- Human command rates come from a separate replay study
  ([`apm.md`](../research/apm.md)).

## Sources

- CircuitAI, branch `barbarian`, commit `e3bebd3`:
  `src/circuit/setup/SetupManager.cpp` and `script/ScriptManager.cpp` (game
  archive first, then the AI's own folder), `util/FileSystem.h` (the game-side
  path is `LuaRules/Configs/<shortName>/<version>/`), `script/*.cpp` (what
  scripts can call), `module/BuilderManager.cpp`, `module/FactoryManager.cpp`,
  `module/EconomyManager.cpp`, `task/builder/MexTask.cpp`
- Beyond All Reason `test-32018-ad135b9`: `luarules/configs/BARb/stable/`,
  `luaai.lua`, `luarules/gadgets/ai_simpleai.lua`, `luaui/barwidgets.lua`
  (widget sandbox, `RecvSkirmishAIMessage`), `modoptions.lua`
- BYAR-Chobby (the lobby), commit `214cb3f`:
  `LuaMenu/widgets/chobby/components/ai_list_window.lua`, `configuration.lua`
- Apex, commit `927ff16c`: `README.md` (installing), `tools/deploy_ai.py`
  (header). Read for ideas; no code copied
- Engine `recoil_2026.09.03`: `AI/Skirmish/BARb/stable/`,
  `AI/Skirmish/NullAI/`
- RecoilEngine, tag `2026.09.03`: `.gitmodules` and the BARb submodule commit,
  `CMakeLists.txt`, `docker-build-v2/` (BAR's build images),
  `rts/ExternalAI/Interface/` (`SSkirmishAICallback.h`, `AISCommands.h`); the
  generated `AI/Wrappers/Cpp/src-generated/CombinedCallbackBridge.c`
- CircuitAI, commit `f4a6ca3`: `src/AIExport.cpp`,
  `src/circuit/CircuitAI.cpp`, `unit/CircuitUnit.h`,
  `module/EconomyManager.cpp` (wind), `script/*.cpp`
- BAR's `spring-static-libs`, branch `18.04`
- Our runs: engine logs and replays of the games described above
