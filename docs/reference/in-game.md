# How a trained model controls a bot in BAR

How Reason8 is put together, how it decides during a game and how to check
what it did. It is a copy of BARb, the AI that ships with BAR, with our own
build of BARb's library and a model that decides what to build.
[`barb.md`](../research/barb.md) explains BARb and its scripts.

| to learn                              | read                                                                                                 |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| what is installed and how it is built | [What we built](#what-we-built), [Our BARb library](#our-barb-library)                               |
| what happens when a builder goes idle | [How the hooks work](#how-the-hooks-work), [When the model decides](#when-the-model-decides)         |
| what the model sees                   | [The model's inputs](#the-models-inputs)                                                             |
| who commands the army                 | [The bot's own army control](#the-bots-own-army-control)                                             |
| how it works with its team            | [Pinging the team](#pinging-the-team), [Sharing second-tier builders](#sharing-second-tier-builders) |
| how to run, check and install it      | [How to run it](#how-to-run-it), [Installing it in a real game](#installing-it-in-a-real-game)       |

## Summary

- **Reason8 is a BARb variant under its own name.** We build BARb's library
  ourselves, add the game's BARb scripts with hooks in two of them, and
  install it as the Skirmish AI `Reason8`. It loads next to stock BARb and
  plays against it.
- **The model decides each builder's next order, and where and on what.** When
  a unit with build power has nothing to do, the bot, as one player, consults
  one model, and our library gives the engine's commands
  ([When the model decides](#when-the-model-decides)). The model is the neural
  policy of
  [ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md).
  Its inputs are gathered from the live game as its training samples hold
  them, and checked against a recording of the game.
- **Our own general commands the army in the default build.** A
  [network](#placing-the-army-by-class) places it on the map and decides when
  to push. The AI option `army_control=barb` gives the army back to BARb's
  military manager. The latest results are in
  [`evaluation.md`](evaluation.md).
- **Failures are silent.** A missing AI or a script error leaves the team
  standing still while the game runs on and exits normally. Check every game
  with [`reason8 bot check`](#what-bot-check-reads).
- **The bot acts no more often than a strong player.** BARb gives 40 to 700
  commands a minute in the first five minutes, peaks of 1,100 to 3,200 a
  minute later, and up to 125 in one second. Our library holds back the
  commands that do not fit the action budget of
  [ADR 0004](../decisions/0004-play-under-human-like-limits.md) and sends them
  when it allows.

[Machine-learning terms](architecture.md#the-terms).

## Options tested before the policy

A separate Skirmish AI can load modified BARb scripts from its own folder and
play beside stock BARb without changing the game archive. That alone was not
enough: a test with a widget and an outside process could answer only at the
next script update and could not govern the library's orders. Building BARb's
library gives direct access to state and commands. The alternatives and
deployment trade-offs are in
[ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md).

## What we built

The AI lives in [`ai/Reason8`](../../ai/Reason8):

`AIInfo.lua`, `AIOptions.lua`
: The AI's identity (short name `Reason8`, version `0.1`) and its options. The
  only profile is `hard`. BARb's `game_config` is not offered and counts as
  off, because the game archive has no scripts for this AI.

`reactions.json`
: The reaction delays and batches of
  [ADR 0004](../decisions/0004-play-under-human-like-limits.md), written by
  `reason8 bot export-reactions` from the idle events of
  `reason8 analysis reactions`. Per kind of unit and phase of the game it
  holds 19 quantiles of how long players of the 30-40 skill band took to give
  an idle unit its next order, and per kind how much work one look gave on
  average: the units started, or one job. The kinds are factory, commander,
  builder and construction turret. A file without commanders gives them the
  builders' delays and batches.

`factory_counts.json`
: How many units a player's factory order makes, written by
  `reason8 bot export-factory-counts`: the mean per unit type and phase of the
  game (to 5, 10, 15 and 20 minutes), measured by replaying each factory's
  queue in the re-simulated games.
: A unit belongs to the order whose click queued it. Units started with
  nothing of their type queued (a factory on repeat, an order missing from the
  table: 16% of the units before 10:00) belong to none. A unit type with fewer
  than 200 orders in a phase takes the mean of its class (builder, fighter or
  scout; land, air or sea). No mean is above 100.
: Check on held-out games: drawing the table's count for the players' own
  factory orders before 10:00 gives 22% construction units, 67% fighters and
  12% scouts, where the players' factories made 19%, 68% and 13% (their
  orders: 35%, 56% and 9%).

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
5. the neural policy, copied to `reason8/policy.r8onnx`. `--policy` takes a
   file `reason8 policy export` writes, or its name in the data directory's
   `models/`, by default the [shipped choice](shipped-models.md). It is built
   from players' data and never committed. `reason8_build.json` records its
   name, size and SHA-256. Without it the build stops, unless `--limits-only`
   builds BARbLimited or `--unified-player` is given;
6. an optional experimental army model (`--army-model`), copied to
   `reason8/army.r8army`. The AI option `army_control=threats` enables it in a
   game;
7. an optional army general (`--army-general`), copied to
   `reason8/army_general/` with its manifest, unit-class and map tables, and
   optional learned retreat trees. In a build that holds one, `general` is the
   default of the AI option `army_control`. Any other build keeps `barb`.
   Learned retreat is on by default only when the general has the trees;
8. the [unified player](#the-unified-player) (`--unified-player MANIFEST`),
   its manifest copied to `reason8/unified_player.json` and its graph beside
   it. The models of steps 5 to 7 then go in only when they are named.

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
  default 4). After that the build is reused until a file in `ai/native`
  changes, and a change rebuilds in seconds.

  `build.sh` writes `reason8_library.json` next to the library: the platform,
  the engine tag and commit, and the SHA-256 of the library and of
  `ai/native`. `--library <folder>` takes a build made elsewhere (the folder,
  or the `libSkirmishAI.so` or `SkirmishAI.dll` in it). It must be for the
  engine's tag and platform.

Platforms

: Linux x86-64 (`libSkirmishAI.so`) and Windows x86-64 (`SkirmishAI.dll`). The
  platform is the engine's: an engine whose BARb has `SkirmishAI.dll` gets the
  Windows library. Both are built on Linux x86-64: Linux with the pinned Linux
  toolchain, Windows with `build.sh --platform windows`, which cross-compiles
  in BAR's own pinned build image with podman or docker and no container
  network.

  Where neither can be built, `--library stock` installs the engine's own
  library. The model cannot decide then: BARb plays every order, under the
  reaction delays but without the command budget, and the live state reads as
  unknown (-1).

Engine version

: The library is built for one engine tag. `reason8 bot build` stops when the
  build it would use is for another tag. When the library starts, it logs the
  engine it was built for and the one it runs in, and an `engine mismatch`
  line when they differ:

  ```
  Reason8 library: team 0: built for engine 2026.09.03, running in engine 2026.09.03
  ```

  `build.sh` knows the commit of one tag. Another needs `--engine-commit`.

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
  empty-wait, enemy-unit and friendly-frame tests, run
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

  Each native job keeps a `ccache` of compiler outputs, keyed by its pinned
  engine and toolchain (`ai/native/engine.sh` and `ai/native/toolchain.lock`,
  or `g++` for `library-tests`). `main` saves updated caches. A pull request
  reuses `main`'s and saves its own only when no cache matched its toolchain.
  CI still links the programs and runs the tests. The runner compiles the
  Windows tests but cannot run them.

  CI caches the engine sources separately, including BARb's jsoncpp for the
  tests, and fetches them again when `ai/native/engine.sh` changes. It
  downloads the toolchain and the Windows image on each build. When a
  same-repo pull request closes, CI tries to remove the caches scoped to it
  ([`cleanup-pr-caches.yml`](../../.github/workflows/cleanup-pr-caches.yml)).

  The Python tests check that the committed vectors match the exports. CI
  plays no games, so it cannot check how well the library plays
  ([`evaluation.md`](evaluation.md)).

The command governor

: Holds the bot to a player's action budget. Every command the library sends
  goes through one engine callback (`Engine_handleCommand`). The governor
  counts it as an action the way a player's is counted
  ([ADR 0004](../decisions/0004-play-under-human-like-limits.md)), and holds a
  command that would take an action the 30-40 band's budget has no room for.
  It keeps every pending order, however large the formation.

  On every frame, before the AI's own commands, it sends what fits, oldest
  first. Once an action of one kind of order fits, every held command of that
  kind goes in the same frame, which by the counting rule is the same action.
  Each other kind needs an action of its own.

  Two groups of commands take no action and go out at once, unless their unit
  has an earlier order waiting: the upkeep that people leave to widgets, a
  closed list in ADR 0004, and commands to a unit that is still being built or
  was finished in this frame.

  Spending is paced. Besides its cap, each window of the budget has a small
  allowance of at most 5 actions (a quarter of the cap when that is smaller)
  that refills evenly. So a busy AI acts about once a second instead of
  spending a window's cap at once and then waiting. It also never reaches the
  caps of the short windows
  ([the bursts](../research/command-governor.md#the-bursts-the-pacing-lets-through)).

What happens to a held command

: A unit with a held command has its later commands held behind it, except
  that:

  - a new order to a mobile unit given without shift replaces the held orders
    to that unit which it supersedes. A factory's orders add to its queue, so
    they never replace each other;
  - in `defer` mode, a direct army move without shift is discarded when its
    deadline has passed before dispatch. The deadline frame itself is valid.
    Discarding it keeps the route already in the game and costs no action. A
    move can still expire in transit;
  - when a unit dies or leaves the team, its unsent commands are withdrawn,
    including settings BARb submits while cleaning up the old task. A new unit
    with the same id does not inherit them. Orders to other units stay queued,
    even when they target the lost unit;
  - when one of the bot's own orders to a mobile unit ends, for example
    because the unit retreats, its unsent orders are withdrawn. Nothing else
    would replace them until the unit gets its next command, which can take
    seconds. The unit's settings stay held and go out. So does the stop of an
    earlier order when the one that ended gave no command, as a wait does.

  The logic is in `Budget.h`, which knows nothing of the engine, and
  `test_budget.cpp` tests it before every build. The caps are in
  `UnifiedDifficulty.h`.

What it keeps from costing actions

: BARb's code gives some commands that change nothing. In `defer` mode the
  governor handles three kinds itself:

  - it keeps a new unit's fire and move state from the start of its
    construction until the frame it is finished. Only the last of each is
    sent, and none if the unit is lost first. When an earlier order to the
    unit is still held at the finish, the setting waits behind it and can miss
    the free frame;
  - it drops the removal of a wait from a factory, a turret or another
    building whose queue holds none;
  - it drops a request for more missiles while at least five are still to be
    made. Taking missiles off the queue always goes through.

  When it cannot rule out a wait, for example in a building another team gave,
  the removal goes the usual way. The tallies leave out a dropped command.
  They count a kept one from the finish of its unit, when it is submitted like
  any other command, even if it then has to wait.

  BARbLimited gets none of this: it plays as BARb does, under the same budget
  and counting as Reason8. Results against it compare only between builds with
  the same budget. For both, the governor drops the removal of a wait from a
  mobile unit whose queue is empty.

What it reports

: Its mode (`governor_mode`), one `governor_minute` event per team and minute
  with that minute's tally and action frames, and the totals when the AI ends
  (`governor_total`), in the event file ([`event-file.md`](event-file.md)).
  The engine log gets the totals only:

  ```
  Reason8 governor: team 0: total to frame 9000: seen 877, sent at once 241, sent later 533, deferred 636, collapsed 97, withdrawn 0, expired 0, dropped 0, failed 10, actions 234, worst delay 59 frames, held 6
  ```

  `collapsed`
  : Replaced by a newer order while held.

  `withdrawn`
  : Removed unsent because the unit was lost, its id reused or its order
    ended, or because the bot's army control took the unit from BARb.

  `expired`
  : Direct army moves discarded after their deadline. Like the two above, they
    cost no action.

  `dropped`
  : Evictions in older logs. It stays zero with the growing queue.

  `failed`
  : Held commands the engine refused at dispatch. Any action charged for the
    attempt still counts.

  `held`
  : Still waiting when the game ended.

  The AI option `command_budget` (in the start script's `[OPTIONS]` of the AI)
  switches it to `count` (log only) or `off`. `defer` is the default. An
  unknown value plays as `defer` and writes a `command_budget_unknown` notice.

The live state

: Functions for the scripts, read from the engine when called:

  - `Reason8FirstContactFrame()`: the frame a unit of the team other than a
    scout was first damaged by an enemy unit (-1 before that);
  - `Reason8ReactionDelays()`: whether idle units wait a reaction delay;
  - `Reason8LogState()`, `Reason8LogWait(unit, frames)` and
    `Reason8LogContact()`: write the state, a unit's wait and the first
    contact, with what was hit by what (`armck by corak`), as events.

  A hit counts when the attacker is an enemy unit, or a weapon whose unit the
  AI cannot see (an ally's it always sees). Damage with no unit behind it
  (debris, falling) does not. The scouts are those of
  [ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md).

  The scripts call them through `live_state.as`, which `reason8 bot build`
  generates for the library it installs. With the stock library they do
  nothing and report no contact, so the same scripts compile with either.
  `state.as` calls `Reason8LogState()` every 30 s: the event has the wind, the
  team's metal and energy and its finished units by name.

The next order

: Functions for the scripts with which the bot decides the next order of an
  idle builder and gives it
  ([When the model decides](#when-the-model-decides)):

  - `Reason8ModelOrders()`: the AI's folder has a policy that can be read;
  - `Reason8GiveOrder(builder)`: consult the model, choose the order and its
    place or target, and return the task that carries it out. Null when the
    model has no answers for the unit;
  - `Reason8UsualSpot(x, z)`: a usual metal spot of the AI's position, in
    order;
  - `Reason8BarbOrdered(builder, task)`: BARb gave a unit left to it a task,
    an order for the model's history;
  - `Reason8SetStart(position, role)` and `Reason8Seat(position, x, z, role)`:
    every start position of the map, for
    [Sharing second-tier builders](#sharing-second-tier-builders).

  Where the code is, in `ai/native`:

  - `Model.h` (`AnswerModel`: a probability per answer), `Policy.h` (reads and
    evaluates the policy) and `Choice.h` (the mask and the choice);
  - `NextOrder.cpp` and `ModelInputs.h` (the decision table's inputs),
    `LiveEntities.h` (the entities) and `WorkTask.h` (what each builder works
    on);
  - `PlacesAndTargets.h` (`PlacesAndTargets`: one place or target among the
    candidates), `OwnOrders.h` (places and targets taken, stuck builders,
    orders placed again), `WayOutOrder.h` (which way out to try first for a
    builder that got stuck) and `OrderBook.h` (what became of each order).

  The parts without the engine have tests that `build.sh` runs before every
  build: `test_next_order.cpp`, `test_way_out_order.cpp`,
  `test_own_orders.cpp`, `test_factory_exit.cpp` and `test_policy.cpp`, which
  repeats every decision of the policy's test vectors
  ([`policy-file.md`](policy-file.md)).

The event file

: Everything the library and the scripts report goes as one JSON line each
  into a file of the game in the engine's writable data directory,
  `reason8/events/` next to its log and demos
  ([`event-file.md`](event-file.md),
  [ADR 0018](../decisions/0018-report-through-an-event-file.md)). The AI
  option `event_file=off` writes none.

Our changes to BARb's own files

: These patches live in `ai/native`:

  - `AIExport.cpp`, a few lines: install and release the governor, call it on
    every update and unit-finished event, and pass the engine's events to the
    live state, the next order and the army, or to the
    [unified player](#the-unified-player) alone. An AI that resigned gets only
    the governor's calls and its teammates' map markers. At the end it frees
    what the library keeps of the AI;
  - `InitScript.cpp`: register the live state and the next order;
  - `OrderEvents.patch`: pass structure finishes and player commands from
    `CircuitAI.cpp`, and intercept movement recovery in `UnitTask.cpp`;
  - `FriendlyFrames.patch`: add the side's new construction frames to the list
    of friendly units in `AllyTeam.cpp` while the policy decides, and leave
    them out of the ally strength that `InfluenceMap.cpp` adds up;
  - `Cheating.patch`: honour BARb's AI option `cheating`, which shows the AI
    every unit of the map, only in a folder with the marker
    `reason8/honours_cheating`.

  Only `bot build --limits-only` installs that marker, so that BARbLimited
  plays as BARb plays, and only its menu offers the option. Reason8, and any
  folder without a readable marker (an empty one counts as none), ignores the
  option and writes the notice `cheating_ignored`.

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
  library made for the order the model chose. It is of BARb's own
  player-controlled type, which BARb's managers leave alone.
: When the task starts, the library gives the engine's commands. When the
  order ends, the library tells the scripts through `AiTaskRemoved` and puts
  the unit back among its manager's idle units, whose next `AiMakeTask`
  decides again. BARb's default decides only for a unit the model has no
  answers for ([When the model decides](#when-the-model-decides)).

Reaction delays
: Every factory and builder of the AI waits before its next task as long as a
  player of the 30-40 band takes to notice it
  ([ADR 0004](../decisions/0004-play-under-human-like-limits.md),
  [`reactions.md`](../research/reactions.md)). When a unit's batch of tasks is
  used up, `reaction.as` draws a delay for its kind (factory, commander,
  builder, construction turret) and phase of the game from `reactions.json`,
  and gives the unit a wait task. Past the last phase, 10 minutes, it keeps
  the last one.
: The delay runs from the moment the unit's order ended. BARb looks at an idle
  unit no sooner than 20 frames after its last task, and again after the wait
  task. The wait is shorter by both, so the unit gets its next order within a
  few frames of the drawn delay, but never before it. A drawn delay shorter
  than BARb's own pause adds no wait. When a unit is lost, the scripts forget
  its wait and its batch, since a later unit can get its id.
: A batch is how many tasks one look gives a unit, drawn around what players
  give between two idle events: about six units for a factory, three orders
  for a commander, two for another builder. A finished job, such as a repair,
  takes one from a builder's batch, as each structure does. A factory's order
  takes one whatever number of units it queues. If a builder finishes only
  part of a construction queue, only the finished sites count towards its next
  delay. A retreat or the loss of the builder schedules no wait.
: The AI option `reaction_delays=off` gives idle units their next task at
  once. `reason8 bot build --limits-only` builds `BARbLimited`, stock BARb
  under the same limits: it has no model in its folder, so BARb decides every
  order.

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

: The neural policy, `reason8/policy.r8onnx` in the AI folder
  ([`policy-file.md`](policy-file.md)). It decides the answer, and for it the
  target, the metal spot or the place and facing, and whether another order of
  the batch follows. By default `bot build` installs
  `neural_policy_v4_attention_stage2_outcomes533_v4_t2only`, trained in two
  stages on whole games ([`neural-policy.md`](../research/neural-policy.md),
  [the result](evaluation.md#phase-3-against-stock-barb)).

  The library reads the file once per process and logs the policy it read when
  the AI starts. When the AI's folder has no policy, or one it cannot read,
  the bot leaves every order to BARb. The log then says
  `no policy in the AI's folder ...` or
  `cannot read reason8/policy.r8onnx: ...`, and the event file has the notice
  `no_model` or `policy_unreadable`.

The inputs

: Computed from the live game for every decision, as the decision table
  defines them ([The model's inputs](#the-models-inputs)), with the units,
  features and metal spots the team has ([The entities](#the-entities)).

  The AI option `skill` sets the skill the model is told. Left empty, it is
  the 90th percentile of the training players' skill (45.5, from the
  [definition of the inputs and answers](context-dataset.md#the-inputs-and-answers-the-models-share)
  the policy was exported with): high but inside the range seen in training,
  as ADR 0007 asks.

The answer

: A unit to build, or a job without a target: `assist`, `reclaim`, `repair` or
  `resurrect`, as the decision table names them.

The mask and the choice

: The library removes the answers the idle builder can never carry out, by its
  unit definition as the game loaded it:

  - units outside its build list;
  - jobs its definition does not allow, and every job for a factory;
  - a structure that can stand nowhere on the map, such as a tidal generator
    on a map without water.

  It also holds back every answer this builder could not carry out lately
  (below). It rescales the rest to sum to one and draws among those of at
  least 5%, in proportion to their probabilities. What the team cannot afford
  stays possible.

Carrying it out

: The bot gives the engine's commands itself
  ([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)).
  The model decides what, and the place or target is chosen among the
  candidates the game allows. Our library gathers the candidates. BARb's
  library only answers questions: can this site be built on, can the builder
  get there safely, which metal spots are free, which features the team sees.

  The candidate the policy finds most likely is taken
  ([Places and targets from the policy](#places-and-targets-from-the-policy)).
  Where the policy sees none of the candidates, an extractor goes to the metal
  spot its position's players usually take first among those left, and
  everything else to the nearest candidate.

A factory's order

: Build as many units as players' orders of that unit type make at that time
  of the game (`factory_counts.json`): a whole number drawn with their mean,
  at most 100. It is queued as a player clicks: a ctrl-click for each 20, a
  shift-click for each 5, a click for each unit left. The clicks go out in one
  frame, and the governor counts one action per kind of click, at least as
  many as a player's burst counts.

  The order history records one order, as the decision table does. A factory's
  reaction batch counts the order as one too, however many units it queued.

An extractor

: Build it on the best free metal spot that the builder can reach safely. A
  spot is offered when it has no extractor of the team's side, or one finished
  extractor of a lower tier, the team's own or an ally's, which the new one
  upgrades. It is not offered when another order of the bot has taken it, when
  the engine refused it in the last 30 s, or when the game does not let the
  extractor be built there.

  When the policy sees none of the free spots, the usual spots of the start
  position come first (`metal_spots` in `next_order.json`), then the nearest.
  A usual spot farther from the AI's own start than the farthest usual spot is
  from the position's start is left out: a lobby game with fewer players than
  positions starts a team hundreds of units from the nearest position.

  An upgrade is ordered exactly where the old extractor stands, a few map
  units off the spot's own place. The game takes an extractor ordered there
  for an upgrade, removes the old one when the new one is finished, and
  refuses one ordered anywhere else on that spot. An extractor built on an
  ally's is the ally's from its start, and the order counts as done when it
  stands there.

Other structures

: A geothermal plant goes on the nearest free vent. Any other structure goes
  on the site BARb's site finder gives near the builder: facing the middle of
  the map, not overlapping a site another order of the bot plans, and
  reachable safely. When there is none, the search widens (below).

  With the older table model, a structure of a type the team is already
  building is helped along instead of started again: a factory wherever it is,
  any other structure within 600 of the builder.

A job

: On the nearest target within 1,500 that the builder can reach:

  - `repair`: a damaged finished unit of the team or an ally;
  - `assist`: a unit under construction, from the moment it is started, or a
    factory of the team that is the bottleneck (below);
  - `reclaim`: a feature with metal or energy in it (a rock, a wreck or a
    tree);
  - `reclaim_unit`: an own reclaimable structure that the policy sees, never a
    mobile unit or an ally's or enemy's. Only commanders and construction
    units do it, and only when it was the policy's most likely answer before
    any was held back. It is never queued in a batch or drawn as a second
    choice;
  - `resurrect`: a wreck.

  One order at a time reclaims or resurrects a feature. When the player orders
  a specific wreck revived, the bot adds the game's unit limit to the wreck ID
  as it sends the order. Recoil adds that offset itself for reclaim. Target
  selection, reservations and logs all use the original wreck ID.

  A T1 factory (cost below 1,500 metal) may also choose `stay_idle`. It then
  waits 30 s before deciding again, and the history records no order.

Guarding a factory

: Makes sense, as a player judges it, only when there is too little build
  power: the factory is the bottleneck (`FactoryHelp.h`). It is so when

  - it is building something: the last unit it started is still under
    construction;
  - the team stalls on neither metal nor energy. It stalls on a resource when
    less than a fifth of its storage is left (BARb's own "empty") and it pulls
    more than it earns;
  - and both resources last with the helper: what is stored, plus 10 s of
    income less the team's pull and less what the helper would spend on that
    unit (its cost times the helper's build power over the unit's build time),
    stays above zero.

  A factory that is not the bottleneck is no target for `assist`. When it was
  the only one, the order cannot be given (reason
  `no factory needs help and nothing is under construction`), and the choice
  is drawn again.

  A running guard is checked every 3 s. It ends `not needed` once two checks
  in a row find the factory building nothing or the team stalling, and
  otherwise after a minute. A factory whose guard ended `not needed` is no
  target for a guard for 30 s, so that an economy that dips and recovers does
  not start and end guards every few seconds. Whether the stores last is asked
  only at the start, since a guard is meant to spend them down.

  Helping build a structure is not checked: it ends when the structure is
  done.

Looking for a site

: When no ranked cell works, the player starts from the most likely place. The
  table model starts from the builder. On unsuitable terrain, the player moves
  the search centre to the nearest sector where the structure can stand, such
  as water for a shipyard.

  BARb searches within 400 of that centre first. When the centre moved more
  than 1,200, the search stops there. Otherwise it checks patches in order of
  distance out to 1,600. For structures at least six footprint cells wide and
  deep, including advanced fusion plants and experimental gantries, it doubles
  the spacing and reaches 3,200. The search can miss gaps between patches.
  BARb and the engine still check each proposed site.

  A factory also needs a way out over the ground, wherever its site comes from
  (`FactoryExit.h`). Every type of unit it makes has to get about 400 map
  units away from it, past the factory's own walls and over the slopes, water
  and terrain types the engine lets that type cross. Types that cannot stand
  on the ground of the yard at all, such as boats on land, do not count. When
  the policy's facing is blocked, as by a cliff, the player turns the factory
  on the same site to the next facing the policy prefers that is free and lets
  the units out. When no facing does, the player moves on to the next site.
  Aircraft plants need no way out. Other structures in front of the exit are
  left to BARb's block masks.

  BARb's site finder may examine at most 60,000 places for one decision
  (including redraws and batch orders) or one order placed again, and 80,000
  in one frame. Each of the policy's ten draws can search its ranked cells and
  widen the search for less than a tenth of the decision budget. A frame
  shared with other decisions can still run out.

  The player remembers unsuccessful searches of 400 or more for 10 s, except
  when the order has refused places or its batch has reserved sites. For the
  same structure type and builder mobility class, a search from within 64 of
  that centre skips the area already checked. When the budget runs out, the
  player logs the refusal and holds the order back for the rest of the frame.
  A builder left with nothing waits 1 s instead of 5 s. For an order placed
  again, the player keeps the attempt and retries the next frame for up to a
  second. `reason8 bot check` counts those refusals by team and minute.

  A structure's planned site is marked on BARb's blocking map, as BARb's
  builder tasks mark theirs, so that BARb's block masks keep their gap around
  it before it exists: 4 squares of 16 on each side around a metal maker, a
  circle of 4 or 5 squares around a wind turbine or a light defence against
  those of its kind, and none between walls, so dragged lines of dragon's
  teeth stay closed.

  When construction starts, the player removes that site's planned marker just
  before BARb marks the real building. Ending or interrupting a batch clears
  only the remaining plans. Completed buildings still count when the player
  looks for space for a factory exit.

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
- any other structure: the policy's facing, unless a factory's units could not
  leave that way (above), and the first cell around its three most likely
  anchors where the structure can stand, most likely first and at most 64
  tried. BARb's site finder must find a site within 16 of the cell's centre
  that BARb and the engine allow with that facing, that overlaps no other
  planned site and that the builder can reach safely. When none works, the
  player searches for a site as described above.

A place the engine refuses is not tried again for the order, and placing again
goes on down the same list. An order without such a list (a geothermal plant,
an extractor whose spots the policy did not see) is placed again by the
nearest candidate.

A structure of a type the team is already building is not turned into helping
with that one. The policy places its own structures, and it helps by pointing
at a structure with the answer `assist`. A build order on an unfinished
structure's place helps build it.

#### Batches, and following an order

Batches

: With the policy, an order can be the first of a batch, as a player's drag or
  queue. The policy's stop answer gives the probability that an order is the
  last of its batch, and the bot draws from it. While it is not the last, the
  next order is decided from the one before it, masked and drawn as the first,
  up to 16 orders. The AI option `batch_cap` sets another most, 1 for one
  order a decision.

  A later order does not take a spot, target or site an earlier one took. The
  batch ends when a later order cannot be given. It also ends at a guard,
  which never finishes by itself, and a guard is never queued after another
  order.

  The batch's orders are sent in one frame, the later ones queued with shift
  (a factory queues without it), so the governor counts one action per kind of
  order, as for a drag. The batch ends when the builder is idle after the last
  order. It is stuck when the order the builder is on is stuck, even when the
  builder stands near the place of a later one.

  Every order of a batch enters the order history as it is sent. An order left
  out because its target went does not.

Following it

: BARb's managers leave the unit alone until the order ends. It ends when:

  - the builder is idle again: built, or the target repaired, reclaimed,
    resurrected or gone;
  - a guard has lasted a minute, or its factory is no longer the bottleneck;
  - for 20 s, the builder has neither moved 32 nor worked on the order it is
    on. It is stuck, and the bot stops it. Within reach of a job's target it
    counts as working. At a site it does so only while it clears a feature off
    it, or while a structure of the ordered type there is unfinished or
    damaged and within its build range.

  A build that started nothing (a site or spot the engine refused, or an order
  it dropped) is placed again without that place, up to three times.

  A command reaches its builder some frames after it is given: the governor
  may hold it for seconds, and the engine applies an AI's command some frames
  later, 25 to 34 in the evaluation's games, which run as fast as the machine
  plays them. So an idle event ends the order only once its command was seen
  in the builder's queue, or the engine said it finished it. Before that the
  event is older than the command.

  A command the game denies never shows, such as an extractor on a spot where
  another stands elsewhere. A builder with no command 3 s after the governor
  let its commands go therefore counts as idle. An idle event between deferred
  commands does not end a batch.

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
  idle again after a build it finished sooner. One that ended within a second
  (nothing started, or a job done with nothing to do) was not: its answer is
  held back for the builder for 30 s, so that the model does not choose it
  again while nothing changed, and the model decides again for the builder.
  The order history has the order either way.

Drawn again

: An order that cannot be given (no target for the job, no free metal spot or
  site) sent no command; it is held back for the builder until its next
  decision, 5 s on, when a target may have come, and the choice is drawn again
  at once from the same answers without it, rescaled, as if the mask had
  removed it: the model is not consulted again. This goes on until an order
  can be given or no answer of 5% is left, at most 10 times.

When nothing can be given

: When no possible answer reaches 5%, or none is left after those that cannot
  be given, the bot tries the most likely answers the mask leaves, below 5%
  too, at most five in their order. The first that can be given is the order,
  as a player whose first idea does not work does the next best thing that
  does. When none can, the builder waits 5 s and the model decides again.

  A rezbot, which only does jobs, can do something new only when a target
  enters the 1,500 around it. Each time in a row that it can do nothing it
  waits twice as long: 5, 10, 20, 40 and then 60 s at most. It is decided for
  again at once when a new target enters its reach, looked for every 6 s: a
  unit to help build or repair, or a feature to reclaim or resurrect. A
  factory becoming the bottleneck does not count.

  The jobs with a new target are then no longer held back. The count of waits
  goes on until the rezbot is given work, so that a place where targets keep
  coming does not wake it more often than once per target.

  Only a unit the model has no answers for at all is left to BARb. BARb's
  orders to it enter the model's order history.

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
    place --> order["the bot's commands,<br/>in the order history"]
    order -->|"nothing started"| placed["placed again,<br/>up to 3 times"]
    placed --> order
    order -->|"ends within 1 s"| held["held back 30 s"]
    order -->|"lasts 1 s"| carried["carried out"]
    held --> idle
    carried -->|"idle, stuck, timed out"| idle
```

#### Construction turrets and the rest

Construction turrets

: A construction turret takes no decisions. When it is finished and idle, the
  bot waits its reaction delay and gives it one fight command to a place about
  70 away. That is its order for the rest of the game. On a fight, a builder
  finds work in its reach by itself: it helps build or repairs a unit there,
  then reclaims a feature (with the meta option, enemy units too).

  This is how players play turrets. In the held-out games of the decision
  table 93% of construction turrets get a fight
  ([`context-dataset.md`](context-dataset.md#builders)), almost all from BAR's
  own widget for immobile builders (`ImmobileBuilder`, on by default). It
  gives the same command: a fight with the meta option to a place 50 away on
  each axis towards the middle of the map.

  A fight ends once its builder is within 64 of its place. A turret cannot
  move, so this one never ends, and the turret keeps looking for work with one
  command. A fight to its own place would end each time it found nothing, and
  a turret cannot take the repeat state (`canrepeat` is false in every
  faction's turret file).

  The turret is on low build priority, as BAR's builder priority widget (on by
  default) puts players' turrets. It spends only the metal and energy that the
  other builders and the factories leave. Its move state stays maneuver, as
  the unit file and the widget have it: on hold position a turret would not
  help its factories build units, on roam it would help allies build too.

  BARb's managers leave the order alone, and the turret no longer counts as
  idle build power. Once a second the bot looks for turrets with an empty
  queue (BARb or an event cleared it) and gives them their fight again.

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

: Every decision and what came of it is in the event file
  ([the kinds](event-file.md#the-kinds)): the decision with its most likely
  answers, the order given and how its place or target was chosen, orders that
  could not be given, orders carried out and how they ended, and waits. The
  engine log names the model read, or why there is none, and gives a summary
  per team when the AI ends. An order looks like this:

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
  policy sees: here the game allowed none of its 61 more likely targets (no
  metal in them, out of reach). For a place (`policy_cell`) it is the rank of
  the cell taken among those tried. `p` is the policy's probability of that
  target, spot or anchor and cell.

  With the AI option `log_inputs` on, the event file also holds what the model
  read, for the comparisons with a state export: the inputs of every fourth
  decision of a team, and of every 32nd the policy's entities and what each
  later order of the batch is decided from. The option is off by default, as
  in a lobby game. Evaluation games and `reason8 bot game` turn it on.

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
    history["the bot's orders:<br/>the model's and BARb's"]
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
  A model order counts from when it is given, whatever becomes of it, as a
  player's does in a replay: the next builder decided for in the same frame
  sees it. BARb's order is the unit its task builds or the job it does, unless
  BARb only reevaluates the task the builder is on.
: Each decision is one order, the approximation the reference gives for
  `decision_index` and the job counts. The start position comes from the
  script, which finds it from the usual metal spots. Its role comes from the
  map list's layout for two teams of eight.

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
and `NextOrder.cpp`. The state is that of the frame before the decision's. All
places are measured from the builder's own place among the units, which is up
to a second old for one that moves. Where the bot looks for the nearest site
or target itself, it starts from where the builder is now.

Units
: The 128 nearest to the builder: the team's own, its allies'
  (`getFriendlyUnits`), and the enemy units in its sight or on its radar
  (`getEnemyUnits`). BAR keeps a new construction frame neutral until shortly
  after it reaches 5%, and an aircraft until its plant has finished it.
  `getFriendlyUnits` leaves out neutral units. The library adds the side's
  frames from `getNeutralUnits`, as the samples have them. An enemy is in
  sight when the engine tells its health.
: Each comes with its type (the radar blip's for an enemy on radar only),
  side, place, health, build progress, how long ago its place was seen, and
  whether it is finished, in sight and of a type that moves. A builder of the
  team also has what it works on, from its first command once the target is
  within its build range. On the way there, it works on nothing. Nor does one
  whose guard helps to reclaim, resurrect or terraform: the engine then puts
  no command of its own in front of the guard. Repairing a unit under
  construction is building it. The value is -1 for one that never worked, for
  factories, which have no work lines in the samples, and for allies and
  enemies, whose commands the library does not see.
: An unfinished unit gets its progress from the last snapshot, at most 150
  frames old. One of a type that moves gets its place and health from there
  too. An unfinished structure is where it stands, with its health unknown,
  because the samples hold neither for it. An enemy's unfinished structure has
  no progress either.

By the model's state format
: A model's file names the state format of the entities it was trained on
  (`state_format` in its settings, [`policy-file.md`](policy-file.md)), and
  the library gives each model the entities of its format. The shipped policy
  uses format 8, trained on whole games
  ([`context-dataset.md`](context-dataset.md#the-policy-table-policy_v2)). A
  file without a state format uses the snapshot-based view (format 7).
: In format 8, a finished unit that moves is where the export's last position
  line saw it, with that line's health. The library takes the same positions
  every 30 frames between the snapshots. A finished structure has the health
  the export's health lines leave known, which the library reads every 30
  frames.
: A structure with no line yet has full health when it is the team's or an
  ally's, as the table has it from when it is finished. An enemy's that came
  into sight since has the health the engine tells.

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
  team, an ally or an enemy. Reason8 remembers an enemy extractor from the
  ally team's first direct sight of it. A death in sight or on radar clears
  the mark immediately. So does a capture or recognising the id on another
  unit. Every 150 frames the library checks extractors that left sight at
  least 150 frames ago. If BARb's sight map shows the place in sight without
  the extractor, the library forgets it. The
  [training samples](context-dataset.md#entities) approximate this check with
  a coarser grid and can keep a mark longer, especially for a cloaked unit.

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

#### Checking map inputs

For policies with map awareness the check also compares all twelve map inputs
at every logged decision. An omitted number means zero. A mismatch fails the
check. See `global_awareness_scalars.first_mismatch` for the state frame,
deciding unit and both values.

The check accepts a difference when one or two units explain all twelve inputs
together, counts and metal alike. `explained_decisions` counts these decisions
by reason:

`just_destroyed`
: The library still counts an ally or an enemy destroyed in the state frame or
  the frame before. The engine can list a crashing plane or a building that
  long.

`sight_after_capture`
: BAR gives an extractor built over an enemy's to that enemy at once. The
  export then keeps it in sight although the builder's side may have lost it,
  as happens to one under water. Until the export's next line about its sight,
  the check accepts that the library does not see it.

Radar contacts can flicker for a few frames. One decision of each team may
therefore be off by one contact with no unit to explain it, which
`radar_flicker_decisions` counts. A second one fails the check.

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
option at `barb`, BARb's manager keeps the whole army.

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
  team sees, with the same thresholds:

  - an own unit hurt by an enemy: a unit's first hit by each enemy team, a
    loss, or a mobile unit's health falling 3 points between two 5 s snapshots
    while an enemy damaged the team. It is an economy, front, away or
    commander threat, by the unit's class and how far it is from the team's
    nearest finished structure;
  - a sighting: enemy army entering sight within 1,200 of a structure. On
    radar the team does not know it is army;
  - massing: enemy army in sight worth 1,500 metal within 2,500 of the
    structures, looked at every 5 s.

: An event within a minute of the last of its kind continues that threat. A
  threat is open from its first event to 30 s after its latest, at most 2
  minutes.

When it decides

: While any threat is open: when something happens, and 5 s after the last
  moment otherwise. A moment comes no sooner than 1 s after the last, so a
  burst of events makes one. What happens is:

  - a threat opens, or opens again with a new event;
  - enemy army is sighted, or a unit or structure lost, in an open threat;
  - the units of a gesture of the last 2 minutes go idle (the first of them,
    as units do when they arrive), or one of them is lost.

: Every open threat is decided at once, from the state of the frame before.
  Those whose latest events lie within 800 of each other are joined into one,
  the most recent first, at most 8. A threat that opens after the frame's
  update is decided one frame late. One whose first event is known late (a
  health drop, seen at the next snapshot) is decided when it is known.

The inputs

: Built as `reason8 army prepare` builds a sample (`ArmyState.h`):

  - the moment: gestures before, the joined threats, the threats open, the
    seconds since the last moment (at most 60), the minute, and the team's
    start against the most recent threat;
  - every joined threat: its place, kinds, members, age, events so far and
    since the latest, the enemy army in sight and on radar within 1,200 of it,
    the own army within 1,000, and whether a gesture of the moment answered
    it;
  - the team vector of the builders' last decision, with its age;
  - the entities nearest any of the threats: the own army with each unit's
    current order and kept group, the enemy in sight or on radar, own units
    hurt in the last 30 s, the enemy remembered, and the allies' army.

: Places are those of the state export's snapshots, as for the policy. An
  enemy on radar only has no type, no health, and the place radar shows. For a
  model of state format 8 ([by the model's state format](#the-entities)) units
  and enemies are followed each second, and structures in sight have their
  health.

The enemy it remembers

: An enemy seen before and not now stays at its last seen place: a structure
  until the team sees its place without it, a mobile unit for 2 minutes. A
  mobile unit keeps its type on radar while contact is unbroken since it was
  in sight. One found again on radar after it left both sight and radar is a
  blip of no type, as the engine shows it.

: A structure keeps the type it was once seen with, as a player sees its
  ghost, which the engine does not show an AI. When it dies unseen, its type
  passes to a new enemy unit under its id. One the team saw destroyed is not
  remembered.

Where the memory differs from the training table

: The table keeps a mobile unit's type for its whole life once it was in
  sight. For a structure that one enemy gives another out of sight, the table
  starts a new life and the library keeps the type.

: The library cannot know that a structure died out of sight, only that it is
  not where it stood. It looks at the same 5 s samples of the coverage grid as
  the table, but forgets a structure only when the engine's sight map also
  shows all the ground it could stand on: its footprint, by its longer side,
  around the place the library knows. By the edge of a square or of what the
  team sees, it can therefore forget later than the table.

: Under water, where the game requires sonar as BAR does, the engine shows a
  structure only where sonar covers it too. The library then forgets one only
  when the team's sonar map also covers its footprint. A standing one is still
  forgotten when it stands there cloaked, stealthy to sonar or under a sonar
  jammer. The general's table follows the same rule. The army table forgets by
  sight alone, so under water it can forget a destroyed structure earlier than
  the library does.

The answer

: At most 3 gestures a moment, each one action, decided one after the other:

  1. an answer drawn from the model's probabilities: send, pull back, move in
     place, another order or nothing. The last two end the moment;
  2. for one that moves units, the most likely threat;
  3. the units the model gives more than an even chance, or else the most
     likely one, but none a gesture of the moment already gave an order;
  4. the most likely anchor and cell, and move or attack-move, whichever is
     more likely.

: The next gesture sees those units with their new order and the threat
  answered. A place a chosen unit cannot reach becomes the nearest place it
  can (BARb's terrain manager).

Taking units

: A gesture's units go from BARb's military manager into a task of BARb's
  player-controlled type for its threat, so that BARb leaves them alone. They
  get the move or attack-move in one frame, through the governor: one action,
  as a player's click on a selection.

: A unit being built, retreating to repair, or not in BARb's army is not
  taken. One already in another answer moves to the latest. One BARb has
  defending near the threat is taken too: leaving those to BARb did no better.

Handing them back

: The units stay with their threat until a gesture moves them. When the threat
  closes, at most 2 minutes after it began, they go to an open threat joined
  with it if there is one, else back to BARb's idle units, which give them
  BARb's next task. No unit is kept longer than 150 s after it was first
  taken. A unit that dies or is captured leaves its answer then. One still in
  an answer when the AI is released counts as held at the end.

Reaction delay

: The first answer to a threat waits until a delay drawn from players' times
  has passed since its first event (for a joined threat, the earliest of its
  members' delays): one of 19 quantiles of the seconds to a player's first
  answer by hand, by the threat's kind and the skill band the bot plays at
  (`army_reactions.json`, `reason8 army reactions`; medians of 4.7 s for the
  front and 4.1 s for the commander at 30-40). The moment's later gestures do
  not wait for it. With the AI option `reaction_delays` off there is none.

What it reports

: In the event file ([`event-file.md`](event-file.md)): every threat, gesture
  and answer, every unit handed over and back, the totals, and each moment's
  inputs with the AI option `log_inputs` on. The engine log keeps the model
  read, or why there is none, and the totals.

: `reason8 bot check` counts them (`reason8/bot/army_answers.py`): threats by
  kind, moments, gestures and answers by kind, units sent, the time to the
  first answer, the shares of threats sent to and pulled back, and units
  handed over and back. A gesture answers every threat joined into the one it
  answers. Units never returned are an error.

: With `--state` it compares the threats and inputs with the army table built
  from the state export and the replay of the same game
  (`reason8/bot/army_inputs.py`).

### The bot's own army control

With `army_control=general` the library takes the whole army from BARb's
military manager for the bot's own controller (`ai/native/ArmyControl.cpp`).
That is every mobile unit whose BARb manager is the military manager, scouts
and Fleas included, but not the commander, builders, factories or static
weapons.

The units go into one task of BARb's player-controlled type, which BARb's
managers and its military manager's watchdog skip. The army model's answers to
threats are off in this mode. Team pings need a ping-enabled general.

- **When a unit is taken.** On the library's next update after BARb gives a
  finished unit its idle task, before BARb gives it a fighting one (20 frames
  later at the earliest). An order the governor still holds for it is
  withdrawn. Its settings (fire state, stockpile) stay held and go out.
- **Units that come another way.** A unit given by an ally is found by a sweep
  over the team's units every 10 frames. A unit BARb gave another task first
  (a resurrected one, sent to repair) keeps the order that task sent
  (`control_taken_late`). A unit whose AI control the game turned off is left
  alone.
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
  order to many units in one frame, through the governor. The network below
  decides where each class should go.
- **What is checked.** Every update the library checks that each unit taken is
  still in the task, and counts commands to it that the controller did not
  give (`control_left`, `control_foreign`, with counts in `control_minute` and
  `control_totals`). `reason8 bot check` reports a unit that left, an order
  from elsewhere, and an AI that took the army but wrote no totals (it did not
  end cleanly) as errors.
- **When the general cannot play.** A general exported with start spots knows
  only the maps in its `maps.json`, with the numbers of players listed there.
  On another map, in a game of another size or with files it cannot read, the
  library takes no unit and BARb commands the army for the whole game. The
  event file then has the reason, such as `general_no_start_spots`, and
  `army_off`. `reason8 bot check` and `eval scenario` fail such a game,
  because the army was not commanded by what the options asked for. Set
  `army_control=barb` to have BARb command it on purpose.
- **When the general fails during the game.** When an answer is not valid, the
  general skips that decision, the army keeps its orders and the general tries
  again at the next. A valid answer starts the count again. After three failed
  decisions in a row it stops for good. The library then withdraws the orders
  the governor still holds for its units and gives them back to BARb's
  military manager, which commands the army for the rest of the game. Every
  failed decision leaves the notice `general_failed`, so `reason8 bot check`
  fails such a game even when the general recovered.

### Placing the army by class

In a build with an army general (`bot build --army-general MODEL`), a network
decides where the army goes unless the AI option `army_control` says
otherwise. It predicts where each class of unit will stand in 60 seconds.
Every 30 seconds, and after events such as a ping, a sighting or a loss, it
divides each class's metal among 1024-unit cells of the map. It reads the
team's units, allies, recent events and visible or radar contacts.
[`army-general-file.md`](army-general-file.md) says what a general's file
holds and what the library reads from it.

Eight-class models leave scouts alone. With `pack --placed-classes 9`, the
network also places scouts once the player holds at least one non-scout army
unit. Both layouts count scouts separately from the player's army in the
inputs and the combined army score. The retreat trees do not rate scouts.

#### From shares to orders

The controller rounds each class's shares to whole units by largest remainder.
A unit keeps its current cell while those counts have a place for it. The
Hungarian algorithm, a method for the cheapest one-to-one matching, assigns
the remaining units to the places left with the least total travel. The
controller leaves units already in place and units still following their order
to the same cell alone. The rest get one group of attack-moves to cell centres
through the command governor.

Every half second the retreat trees rate ground and naval units hit in the
last second. With the default `general_retreat=learned`, a risk of at least
`general_retreat_cut=0.50` sends the unit to BARb's closest haven or the base.
The option's default wins over the cut in the general's manifest. An empty
value takes the manifest's. A retreating unit rejoins above 98% health. Use
`general_retreat=off` to play without retreat, including with a general-only
export. See the
[training commands and evidence](../research/learned-retreat.md).

Only accepted orders take units out of matching. If the move fails after
dispatch, the controller retries once at base. If the engine rejects a
deferred order or the retry fails, the unit rejoins matching immediately. It
stays eligible for placement for 30 seconds before another retreat can start.

#### Pushing at an enemy start

A general can also decide when the player pushes and at which enemy start
([`army-general-file.md`](army-general-file.md#a-general-that-decides-pushes)).
Then the same network answers both questions, and in a push its shares put the
army at that start. The controller turns them into orders as it does any
others.

At each decision the player remembers the start it pushed at the last
30-second tick. Teammates send each other nothing about a push. They agree
because each network judges by what the whole side knows.

`reason8 bot check --general FOLDER` runs the network's file again on every
decision with logged inputs. It fails when:

- the chance, the target or a share differs from the library's;
- a decision was told another last target than the last tick's;
- a team played another general or cut than its teammates or FOLDER;
- a decision is missing, or lacks its inputs although the game logs them;
- the best place or chance for a kind of team ping differs, or the kind the
  player chose does not follow from them and FOLDER's thresholds;
- a decision has no `general_ping_eval` or more than one, or one belongs to no
  decision. The library writes them with `team_pings=off` too.

A general without pushes has no such answers to compare. The check still fails
when a team played other files than FOLDER's, by the hashes in its log, or did
not give the general command of its army.

The check does not repeat the ping limits, which decide whether a chosen ping
is sent. It also reports each team's pushes and, in `general_push_agreement`,
how they went together. `at_the_same_start` is a share of
`pushes_where_two_pushed`: the pushes at the 30-second ticks where two or more
teammates pushed. It says nothing of teammates who held at those ticks or of
decisions between ticks. `decisions_where_two_pushed` counts every teammate
who decided at those ticks, holding or not.

#### Trying other plans

The AI option `general_explore=blocks` is for collecting games that compare
plans, not for play. It is off by default, and the player then acts on the
general's plan as it is. From 12:00 to 44:00 it cuts the game into blocks of
four minutes. Half of them, drawn at random, are controls and keep the plan.
In the others one draw of five numbers shifts the plan at every decision of
the block:

- forward or back;
- towards or away from the enemy starts not yet cleared and the cells around
  them;
- into or out of the reach of known enemy towers;
- towards or away from the larger of the enemy army in sight and remembered;
- into fewer cells or over more.

Raiders, assault units, artillery, anti-air, support and naval units share the
draw. Aircraft, fighters and scouts keep the plan. Pings and retreats do not
change. The [study](../research/own-game-army-general.md) says why, and how
far each shift moves the army.

The draw depends only on the game's seed, the player's team and the block. The
seed is a hash of the start script, so games that differ in the map, the
factions, the sides or the engine's seed draw differently, and a game played
again draws the same. The event file holds the seed, every draw and the plan
before and after it. `reason8 bot check` makes each draw and each shifted plan
again with `reason8.army.general_explore` and fails when one differs by more
than 0.0001 or the teams' seeds differ. It compares the plans only with
`log_inputs=on`, and then every decision in a block must have its inputs.

#### Checking its inputs

`reason8 bot check --state STATE --general FOLDER` compares the live inputs
with those the training queries make from the game's state export, channel by
channel, for the channels the folder's network reads. A mobile unit's health
comes from the export's position lines, every second, as the training reads
it. When an enemy enters sight, the general starts with the entry position and
full health until it has a reading from this stretch of sight. The frame when
a commander leaves sight determines the age of its last sighting. The position
on that frame is already hidden.

The check fails when a channel differs beyond its group's limit, in metal or
counts, not in the logarithms the network reads. A channel must differ in more
than 5% of the moments to fail by its values. The limits:

- **At most 10% of a channel's values** for own and allied units and
  buildings, which the export holds as the library sees them.
- **At most 80%** for what the export rebuilds from its 5 s samples: the enemy
  seen and remembered, hurt units, damage, wrecks and the events.
- **At most 15% of the moments** for the flags of one moment.
- **No difference** where the queries leave a channel empty, but for the kinds
  judged over the game below.

The check also fails for a non-finite reading or a team with logged grids but
no matching moments.

The 80% limit is loose. It guards against a change that parts the two sides
further, and is to be tightened once the library reads the same 5 s samples.
It catches most of the sampled channels doubled (85% or more), but not tower
and anti-air reach or remembered towers and anti-air doubled (64% to 70%), nor
any channel 70% too high.

The limits come from four confirmation games and one smoke game, compared with
the queries of the frozen model's training. The largest sampled differences
were 71% for remembered radar contacts, 58% for damage to the player's army
and 21% for lost metal. Three of the 40 teams failed: one on its losses, two
on a fusion reactor on a cell's edge (its own energy buildings 43%, an ally's
11%), which the check no longer takes for an error.

In those games the library held 17% to 60% fewer remembered contacts, because
training used the hidden type of a radar-only structure to keep it in memory.
New examples forget every contact of unknown type after two minutes, as the
library does.

The two sides read different points of a unit. The library reads the middle of
its body, the only point the engine's interface for AIs gives, and the export
and the training read its base. A unit near a cell's edge can then count in
the next cell. A building placed right on an edge does so for the whole game:
a Cortex bot lab's middle is 3 map units beside its base, and even a building
with both in one place can be read a hair before the edge.

The check takes the size of that offset from each unit's model and works out
the cells the middle can fall in. A difference that such units explain, with
the channel's total kept, is no error. The notes count it as
`units at a cell's edge`. A unit in any other cell counts as a wrong unit
position, and the check fails when those reach more than 5% of the game's
team-moments. A total that changes is judged by the channel's own limit.

**Inputs that lean one way.** The limits above say how much single cells may
differ, not in which direction. An enemy whose towers always count for a
little less passes them, yet the general sees a weaker enemy at every
decision. So the check also sums the inputs over the game with their signs. It
needs 200 team-moments, and a game of 10 minutes has about 290. It fails when:

- the library's total of a channel in metal is more than 2.5% above or below
  the queries';
- a fact leans by more than 0.03 on average. The facts are the 28 sums and
  ratios of the two sides that the network makes of its inputs. One is as much
  as the fact varies in the training. The check computes them with the
  network's own file. A network without them is judged by its channels alone.

Some inputs are known to lean further and have wider limits:

| what                                            | allowed        | most seen |
| ----------------------------------------------- | -------------- | --------- |
| remembered enemy extractors and anti-air        | -50% to +2.5%  | -28%      |
| reach of enemy anti-air                         | -50% to +2.5%  | -26%      |
| metal in wrecks                                 | -5% to +5%     | +3.7%     |
| own extractors and anti-air against the enemy's | -0.03 to +0.20 | +0.10     |
| own buildings against the enemy's               | -0.03 to +0.05 | +0.02     |
| age and number of remembered contacts           | -0.08 to +0.08 | +0.06     |

The first two rows and the facts on buildings have one cause: buildings that
can cloak, such as the pop-up anti-air tower `armferret` and the extractor
`armamex`. The library forgets a building it does not see on ground in sight,
as a player would. The queries remember it as long as the export says it
stands. So the library counts less, never more, and the check cannot see a
library that misses up to half of the remembered anti-air.

The limits come from 18 saved full games, whole and cut at 10, 15 and 20
minutes. Six other games kept within them.

The check also compares how both sides class each enemy they hold: whether it
moves, whether its type is known and whether it is army. It fails when they
disagree on more than 0.1% of a game's enemies. The most seen was 0.03%. The
library does not log an enemy's type, so a wrong type shows only in the
channels it changes.

A threat that only one side opens differs whole for as long as it lasts. So
the threat channels are judged over the whole game too: the player's own fail
when they differ in more than 20% of the game's team-moments, its allies' in
more than 65%. The notes count the moments each accepted kind of difference
differs in.

In two cases the library knows what the export cannot tell. The check then
gives the queries what the library knows and compares the rest in full:

- **A dead building.** The queries forget it when the middle of its map square
  is in sight, the library when all the ground it stood on is. It counts for
  both until the library forgets it. The check fails when the library still
  remembers such buildings for more than 60% of the moments since, on average
  over the buildings, and keeps at least three. A library that only forgets
  somewhat late passes.
- **A unit shot by an enemy that died first.** The export names no destroyer.
  The check counts the unit as lost to the enemy, as the library does, unless
  the weapon is a building's or unit's own explosion. It reads that from the
  game version's weapon table (`tools/own_games_weapons.py`). Without the
  table it leaves the unit out, says so in its notes and can fail a team that
  lost nothing else.

The notes count both. They also say how much the library's memory of buildings
changed each channel of the queries, since the comparison no longer shows it.
The training still reads the export's side.

The big threats (`event_big`, 2,000 metal and more) reach every teammate, and
the library sizes one as it opens while the queries use what came later. They
fail when they differ in more than 75% of the team-moments in which either
side has one, so that a long game is judged like a short one. This catches a
library that never reports a big threat or reports every threat as big. It
does not catch a size that is only somewhat off. A game of about 10 minutes
has few big threats and can fail by chance.

To judge a new kind of difference, run the network on both versions of the
logged moments and count the moments whose main target changes. Accept the
kind when that stays under 1%. For scale: all known differences together
change it in 2.5% of moments, and two seeds of one network in 27.7%.

#### What the general counts

The engine shows an enemy some types as another: a pop-up tower as a piece of
wall, an armed extractor as a plain one, a decoy commander or fusion reactor
as a real one. An enemy's unit counts as what the engine shows, in the game
and in the training. The own side sees the true type.

A unit destroyed without a named attacker, such as a shot-down aircraft that
crashes, counts as lost when an enemy hurt it in the 30 seconds before, as in
the training. Until it hits the ground, such an aircraft of the player or a
teammate still counts in the general's view of its side, at negative health,
since the training keeps a unit until its destroyed event. The library tells
it from a unit in its death sequence by the neutral mark BAR gives a falling
aircraft. The mark outlasts the crash by a few frames, so the library may
count it slightly longer than the training.

A unit an enemy builder reclaimed is no loss. The state export names every
destroyer, seen by the team or not, but none for a chain of the team's own
exploding buildings. The library takes an unnamed weapon for an enemy out of
sight, unless it is a death or self-destruct explosion: such a chain loses a
unit only after an enemy hurt it in the 30 seconds before.

Two cases still differ. The export can name an enemy whose own death explosion
hurt the team, where the library is told of no attacker. A shell whose shooter
died before it landed has no destroyer in the export, but counts as an unseen
enemy's in the library, and in [the check](#checking-its-inputs).

BAR makes some units neutral that the team still sees: a nanoframe until 5% of
its build, an aircraft while its plant builds it, a crashing aircraft and
walls. The engine's enemy list leaves them out, so the general also reads the
engine's list of neutral units the team has in sight or on radar, without its
allies' and Gaia's. The engine names a unit's owner only when the unit is in
sight, so the general tells sight from radar by that. Health does not tell: a
crashing aircraft in sight has negative health, like a blip on radar.

That list holds what the team senses only when every alliance of the game goes
both ways, as BAR's fixed teams do. Otherwise the general reads no neutral
units and says so in the engine log.

#### Which enemies it knows of

One record holds the enemies the general and the army's memory know of
(`EnemySightings.h`). It refuses units the team or its allies own. A unit
leaves the record when:

- the team sees it destroyed. For ten seconds the record refuses that unit's
  id, though the engine lists it for some frames more. The ten seconds are an
  approximation: the engine does not promise to keep the id unused that long,
  and a new unit under it that stays in sight is entered after they pass;
- the team or an ally gains it, up to a second late. What was seen before
  stays, and it counts as no sighting. One the team gives back is entered
  again, at the place the team sees it;
- the engine shows it in sight no more without telling that it left, as when
  it changes hands among the enemy in the frame it moved out of sight. Its
  sight ends at the next listing, and what was seen before stays.

A unit that comes into sight already destroyed is not entered. The engine
tells a destruction only to a team that has the unit in sight or on radar, and
shows a destroyed unit until it deletes it. The general and the army's memory
take no contact with a unit in sight at no health that is not a falling
aircraft, so they know of it what the team last saw of it alive. A unit that
destroyed itself, or that a script destroyed, keeps its health and is entered.
Its sight ends when the engine deletes it.

A commander the team saw die, or that the team or an ally gained, is
forgotten. So is a unit the team sees to be Gaia's when it enters sight or
radar.

The retreat's inputs count a finished aircraft until its destruction, the
team's own and the enemy's in sight, as the training does. An ally's counts
only while its health is above zero, since the AI is not told of its allies'
losses, so a falling allied aircraft counts in training only.

The general and the army's memory see only what the team sees when BARb's
`cheating` option is off, which is the default. With it on, the engine lists
every unit of the map and names every owner, so they see the whole map.

#### Building its examples

Build examples from saved state in a fresh directory with
`tools.army_general_data` ([commands](../research/learned-retreat.md)). Use
`--from-state DIR` to choose a frozen clean-games table. Each game records its
extraction window, unit definitions, calculation and output sizes.

To detect replacements without scanning the full history, resume checks input
paths, sizes and modification times. Run extraction again before packing to
check those files. Packing also checks for incomplete games, changed
calculations and overlap between training and validation. A checkpoint belongs
to its pack of games.

### The unified player

When the AI's folder holds `reason8/unified_player.json`, one network plays
the whole team
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)).
It moves the camera, selects units and gives them one command, then pauses and
looks again. BARb still loads its scripts and finds the metal spots, but it
hears of nothing that happens in the game, and the governor keeps back any
command of its own.

- **When it plays.** The AI option `unified_player` is `auto` by default: the
  player is on when the folder holds the manifest. `on` also reports a missing
  one. `off` leaves the game to the other models. A manifest or graph that
  does not fit the library, or whose SHA-256 differs, writes the notice
  `unified_player_failed`, and the other models play.
- **No waiting queue.** The player decides only when the action budget has
  room, from the game as it is then. A command goes out in that frame or not
  at all.
- **What an action is.** Every selection with its command costs one action,
  however many units and commands it holds: a dragged row of buildings, a ping
  and a repeated click on the same units each cost one.
- **How strong it is.** The skill, the sampling temperature and the caps of
  every band of [ADR 0004](../decisions/0004-play-under-human-like-limits.md)
  are in `ai/native/UnifiedDifficulty.h`. The manifest's `difficulty_default`
  names a band and can lower its caps, never raise them.
- **Where a building goes.** On the building grid under the place the network
  chose, or nowhere. Where the team can see, the engine says whether it fits.
  Elsewhere the ground as the game began and the buildings the team knows of
  decide. An extractor must cover a free metal spot from there.
- **Blocked places in the viewport are not drawn.** For a single building that
  is no extractor, the player draws only among the cells of its viewport where
  that building can stand as far as the team knows, as the game shows a person
  a red or green blueprint. When it can stand in none of them, the try gives
  nothing. The network's choice of a place outside the viewport is left alone.
- **When a try gives nothing**, because a site is blocked, there is no target
  or no selected unit can do it, it costs no action and the player does not
  remember it. It looks again after the shortest time between two clicks and
  draws its action, unit type and target by their chances, so that it does not
  repeat one blocked try forever.
- **What the network does not say.** The library faces buildings towards the
  middle of the map, makes one unit per click (five with shift) and labels no
  pings. The network does not say who gets shared units or whom to guard in an
  area, so those two actions give nothing.
- **Construction turrets.** One with nothing to do gets a standing order to
  work on what is around it, as BAR players' turrets do. It costs no action.
- **Its other options.** `team_pings=off` stops its pings and `command_budget`
  works as before. `army_control` has no effect, and `eval scenario` refuses a
  game that asked for one. `eval scoreboard` and `eval screen-eco` cannot
  score its games yet.

To build an AI with it, give the network's manifest. The build checks the
graph's hash and installs no other model unless one is named:

```sh
uv run reason8 bot build --data-dir data/bar --game "$GAME" \
    --unified-player data/models/unified_player_v1/unified_player_v1.json \
    --engine-copy data/bar/engine-variants/unified
```

Where the code is, in `ai/native`: `UnifiedManifest.h` and `UnifiedModel.h`
read the manifest and run the graph, `UnifiedState.h` makes its inputs,
`UnifiedDecision.h` reads its answers and `UnifiedOrders.h` turns them into
commands. `UnifiedGround.h` and `UnifiedMetal.h` say where a building fits.
`UnifiedEngine.h`, `UnifiedGround.h` and `UnifiedController.cpp` are the only
parts that talk to the engine.

### Receiving allied points on a trusted host

Use this temporary relay only in a controlled game. **Every Lua widget on the
host must be trusted.** Recoil 2026.09.03 gives local drawings and network
points the same `MapDrawCmd` callback. A local-only point can name another
player. Any local widget can also send an unauthenticated message to the AI.
Disable widgets that draw private plans or local markers. Public lobbies do
not supply this widget and cannot guarantee these conditions.

1. Install the matching native library and select `army_control=general`.
2. On the machine running the AI, copy
   [reason8_markers.lua](../../ai/lua/reason8_markers.lua) into
   `LuaUI/Widgets/`. Allow user widgets and enable **Reason8 markers** before
   or during play. Use the standard `Reason8` AI name and one AI per team.
3. From an allied team, mark a point with an empty label and another with
   `Need help`. With `event_file=on`, check the first two counts in `events`
   of the next `general_minute` event (ordinary points and requests for help).

The widget forwards only points the host sees from active players. It targets
one local Reason8 team in the sender's ally team. The library checks the
player's team and alliance again, rejects spectators and keeps the public
world coordinates and receipt frame on the shared board. The general ignores
its own team's points. A word starting with `need` or `help` marks a request
for help. Other labels and empty labels have the same ordinary meaning. The
relay sends no orders, task choices, lines or erasures.

After a reload, the widget registers again. If the host resigns, switches
sides or disables the widget, the old board resumes direct sharing.

When the host plays on the same side, the board waits for the public echo of
each local ping, which Recoil sends under the host's player ID. The oldest
pending point with the same integer coordinates and label supplies the
original team. An identical host point in flight can take that attribution. If
the host misses the echo, the general misses the point.

Without the widget, local bots still share their points directly. A spectator
host also uses that direct path for its own bots, because Recoil marks their
echoes as spectator drawings. Only an engine event with sender and echo
identity can remove these ambiguities.

### Pinging the team

When `army_control=general` runs a general exported with learned ping heads,
each bot marks predicted tactical situations on the map for its allies
([ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md)); the AI
option `team_pings=off` turns markers off, and there are no pings when the
general does not hold the army. Evaluation and rate limiting live in
`ai/native/GeneralPings.h`, live emission and event logging in
`ai/native/GeneralController.cpp`, and host-visibility checks in
`ai/native/TeamPings.h` (`PingHost`).

When it pings
: At each decision moment of the general (every 30 s and at events), the model
  gives each cell of a 12 x 12 grid a probability for three kinds of ping:
  `need_help` ("Bot: Need help"), `enemy_weak` ("Bot: Enemy weak here") and
  `enemy_coming` ("Bot: Enemy coming").
: A kind qualifies when its highest cell on the map reaches the manifest's
  threshold (at least 0.50; calibrated defaults `0.50`, `0.65`, `0.90`). Of
  the kinds that qualify, the bot sends the one furthest above its threshold,
  at that cell's centre.

Limits
: Each bot sends at most 12 pings in any 20 minutes, and at most 3 in a burst,
  regaining one every 100 s. Bots of the same ally team in one process also
  share a burst of 6, regaining one every 15 s. These are the defaults: the
  limits and thresholds are read from `manifest.json`. There is no 2:00 start
  delay.
: Those bots also send the same kind of ping at the same map cell only once in
  60 s. No bot pings at a decision that only teammates' pings prompted. A
  marker held back this way uses up none of the limits above, and the army
  moves as decided.

Who sees them
: The engine sends an AI's marker as its host's, the player who runs it. It
  shows under that player's name, to that player's allies, and to spectators
  only when the host spectates.
: The bot reads its host from the start script (`Host` of the AI's section)
  and pings only when the host plays on its ally team or spectates. When the
  host plays for the enemy, or the script does not say, it does not ping. In
  headless evaluation games the host spectates, so markers appear in the
  replay and only spectators would see them.

What it logs
: In the engine log, with the prefix `Reason8 pings: team <id>:`, whether it
  pings and who sees the markers.
: In the event file, every decision moment of a ping-enabled general
  (`general_ping_eval`), with the three kinds' highest probabilities and
  cells, the kind chosen and what the limits said. Sent markers also write
  `ping` and those the limits stopped `ping_held_back`
  ([`event-file.md`](event-file.md)).
: `reason8 bot check` summarizes pings by kind, per game minute and in the
  busiest minute, and pings held back by kind and limit. A team that pinged
  with the option off is an error.

### Sharing second-tier builders

Each bot gives second-tier builders to its team, pays for its own and takes
the tech role of a side that has no teammate in its tech seat
([ADR 0021](../decisions/0021-share-second-tier-builders-and-pay-for-them.md)).
The AI option `share_builders` off turns all of it off. The model still
decides the factory: the sharing starts with a builder that a second-tier
factory of the bot finished. A bot without a model, which BARb plays, does not
share.

The rule and its numbers are in `ai/native/Sharing.h`, the game's side in
`ai/native/SharingLive.cpp`. Why these numbers is in
[`sharing-second-tier-builders.md`](../research/sharing-second-tier-builders.md).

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
  none, does not tech and has no living one from this bot: those that paid
  first, then those this bot has given none yet, then the back seats (air,
  tech, front/tech), then the nearest start. A teammate that paid still gets
  one while its own second-tier factory is being built, but not once that
  factory is finished. The bot gives the first four it makes and keeps the
  fifth. While it holds one, it gives every following one that a teammate
  waits for.
: Once a second the bot checks that each builder it gave is still on its side,
  by the unit's id and type. When one died or was captured, its receiver may
  get another a minute later, and the wait doubles with each further loss. A
  payment made before the loss no longer counts.
: It sends one gift at a time with the engine's send-units command and checks
  ownership on the next whole second. A gift not carried out in 5 s goes to
  the next teammate, and the refused one is tried again after a minute. After
  three such gifts in a row the bot gives no more in that game: the game does
  not allow it, and each try stops the builder. Two bots of a process do not
  give to the same teammate within 5 s.

Counting the gift
: The engine sends a STOP when it accepts a unit for transfer. If that STOP
  would cost an action the player cannot yet spend, the gift waits outside the
  ordinary queue. Each frame the governor checks the gift first. Once it fits,
  the player checks ownership, payments and recipient priority again.
: A request rejected before the STOP costs nothing. A later refusal leaves the
  charge in place. The engine log records `transfer STOP` with the unit,
  recipient, dispatch frame and whether it counted, and the governor counts it
  as sent at once. The `unit_given` event records confirmation, which can come
  several frames later.

Paying
: A bot without a second-tier builder or factory, that never had a builder,
  pays once a teammate that techs (the tech seat's first, then the nearest).
  The price is the metal cost, in the game's unit definition, of the cheapest
  second-tier builder that teammate's second-tier factories can build.
: It pays when it holds that price and 200 metal more, and the receiver's
  storage has room for the price below its share level, counting the payments
  of the side's other bots still on their way.
: The payment counts when at least half of it left the bot in one of the next
  3 seconds. The bot reads that from the engine's counters: the metal sent, or
  the metal missing from its store after income and spending. Otherwise the
  game refused it, and that teammate is not paid for a minute.
: Overflow looks the same. When the game refuses a payment while the bot
  overflows half as much metal in one second, to teammates or wasted, the bot
  takes it for paid and does not try again.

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

[`workflows.md`](workflows.md#exporting-for-the-bot-and-building-it) has the
commands: build the bot,
[play a headless game and check it](workflows.md#running-a-headless-game-and-checking-it),
or [play it in a lobby](workflows.md#playing-a-lobby-game-with-the-bot). All
paths are arguments, and nothing under `data/` is committed. The shared engine
folder is never changed: `--engine-copy` makes a copy with the AI inside.

`reason8 bot game` writes the start script of a game on the map's recommended
positions, eight Reason8 teams against eight stock BARb teams.
`--ai-option KEY=VALUE` gives the Reason8 teams an AI option, such as
`reaction_delays=off` or `skill=30`. It needs `--engine-dir`, the engine the
game will run in: the command stops when the menu of the AI installed there
has no such option.

For a quick look, one Reason8 (Armada) can play one stock BARb (Cortex). The
army general does not know games of this size, so BARb commands the army.
Build the AI with `--skirmish-dir data/runs/reason8/AI/Skirmish`, then:

```sh
uv run reason8 headless run --data-dir data/bar --threads 1 \
    --run-dir data/runs/reason8 --timeout 300 \
    --var "MAP=Supreme Isthmus v2.1" \
    --var "GAME=Beyond All Reason test-32018-ad135b9" \
    --var SEED=1 --var FRAMES=9000 \
    --var "AI0=ShortName=Reason8; [OPTIONS] { log_inputs=on; army_control=barb; }" \
    --var "AI1=ShortName=BARb; Version=stable;" \
    reason8/headless/startscripts/ai_vs_ai.txt
```

`AI0` and `AI1` hold everything that identifies an AI in the start script.
Leaving `Version` out is what a lobby does.

### What bot check reads

`reason8 bot check` reads the replay, the game's event file
([`event-file.md`](event-file.md)) and the engine log (`--infolog`, required).
It finds the event file next to the log, or `--events` names it. For a game
without one it reads the engine log itself (`log.source` says which).

It exits non-zero unless the AI loaded without errors, its governor kept the
budget and lost nothing, and the model decided orders for every team it
played. Its output has the `teams`, each with its `next_order` summary, and
the `log`. Per team it reports:

`next_order_by_team`
: What came of the model's decisions. How often an idle builder needed an
  order, how often the model decided it (`decided_by_model`), how often the
  builder waited (`without_order`), and how often it was left to BARb
  (`left_to_barb`). `ended_at_once` counts orders after which the builder was
  idle, or decided for again, within a second.
: The same counts by kind of answer (`by_answer`), by kind of builder
  (`by_kind`) and by game minute (`by_minute`).

`policy` (within it)
: The batches, how targets, metal spots and places were chosen (the policy's
  pick, how often its first, and the nearest when it saw none of the
  candidates) and the time a decision took.

`own_orders` and `guards` (within it)
: The bot's own orders per game minute and per builder unit: given, carried
  out, refused, redrawn, ended at once, placed again, waits, and how they
  ended. For guards of a factory, how many, how long they lasted and how they
  ended.

`governor_by_team`
: Whether the library ran in the engine it was built for, whether every
  command the AI gave is accounted for (none dropped), whether the minutes add
  up, and whether the logged actions kept every window of the budget. A game
  of an earlier budget is checked against the caps it was played under.
: A team that played with the budget off passes. With `--governor defer` the
  check fails unless every team played with it. A team that logs a second mode
  or a revision that is no whole number fails either way.

`reaction_waits_by_team`
: How often each team's idle factories and builders waited out a reaction
  delay, for how long in all and at most. A bot whose units stand idle shows
  here.
: The check fails a team that never waited in 50 decisions or more, unless its
  game was started with `reaction_delays=off`. In 272 saved team-games the
  first wait came after 22 decisions at most. It also fails a team that waited
  with the delays off, a wait that is no whole number of frames above 0, and
  an event file whose start record does not say what was asked for. With the
  army model, the notice `no_reaction_delays` has to agree with the option.

`replay_budget`
: The replay counts commands and groups them into actions. Its action count
  and windows are diagnostic. The server can record a batch in several frames
  or join commands that the governor sent in different frames. Only the live
  action frames decide whether the player kept the budget.
: For the current budget the check compares every replay command, including
  free settings, with immediate and delayed sends less recorded refusals.
  Extra commands and commands outside the governor fail the check.
: A scheduled forced quit can leave commands in transit. The check allows two
  seconds for delivery across each minute boundary. If the game ends on a
  boundary, the last two seconds include the minute that just closed. The
  check reports a shortfall in `log.notes` only when earlier minutes reconcile
  and the final sends can account for it.
: A late action can explain one missing command. Logged builder orders and the
  number of orders given in a group can explain more. For BARbLimited and
  fallback orders without those records, a group that exceeds the action count
  can still fail the check.
: A complete set of initial settings can explain four missing commands without
  an action. The governor counts submissions by topic. If it withdrew, held,
  dropped or failed to send any commands, the check also needs `--state` to
  show a unit that finished in the last two seconds with none of its settings
  in the replay. Other shortfalls fail. The log lacks individual send times,
  so this [cross-check](../research/command-governor.md#the-replay-as-a-check)
  cannot prove which packets the shutdown cut off.

`live_state_by_team`, `model_inputs_by_team`, `policy_inputs_by_team`
: With `--state`: the live state, the model's inputs and its entities compared
  with the state export. A game without logged inputs says so in `notes`. The
  check fails [beyond these limits](#limits-on-the-builders-inputs).

`policy_stops_by_team`
: With `--policy FILE`: whether each logged batch should have ended, computed
  again from the file. A chance more than 0.001 off fails.

`general_retreat_by_team`
: The retreat cut each team's general played and the hit units it rated. The
  check fails when the cut is missing or does not follow from the AI options,
  when the totals at the end are missing, impossible or count other units than
  were logged, or when a logged risk is no number. With `--general FOLDER` it
  also compares the cut with the manifest's and evaluates the folder's trees
  on every logged row. A risk off by more than 0.0001 fails. The library and
  the file agree within 0.0000002 in saved games.

`unified_player_by_team`, `unified_times_by_team`
: The [unified player's](#the-unified-player) decisions by action, those that
  gave no command and why, and the network's times. The check fails when a
  command waited for the budget, when another model played too, when the
  player went over the caps of its own manifest, when the network could not be
  read or run, or when records of the player or the governor are missing or
  damaged. With `--max-decision-ms` it also fails on a slower decision.

`log_size_by_team`
: Each team's lines in the engine log, their bytes and the bytes per game
  minute.

Two versions of the bot can play in one game when they were built with
different `--short-name`s. The engine logs the scripts and lines of both under
the name of the first one loaded. The lines carry their team, so they stay
apart, but checking the second AI by its name (`--ai NAME`) finds no scripts
loaded.

#### Limits on the builders' inputs

One library plays every team, so each share is over all Reason8 teams of the
game. The healthy column is one game of the current library, 6 games for the
factories and 98 for the resources. The faulty column is an earlier library
whose inputs differed from training. It has the value nearest to the limit: of
96 games for health and age, 11 for the work, one for the steps.

| compared with the state export                      | fails                | healthy | faulty |
| --------------------------------------------------- | -------------------- | ------: | -----: |
| units on either side that are in both               | below 95%            |   99.3% |      - |
| type and side of a unit                             | below 99.9%          |    100% |      - |
| flags of a unit (finished, in sight, moves)         | below 99.5%          |    100% |      - |
| health of a unit                                    | below 98.5%          |   99.8% |  98.1% |
| age of a unit's place                               | below 98.5%          |   99.6% |  97.8% |
| work of the team's own finished builders            | below 85%            |   97.3% |  51.3% |
| the previous step and the count of steps            | over 1% differ       |      0% |  31.9% |
| metal and energy: stock, storage, income, expense   | over 5% differ       |    1.0% |      - |
| unfinished structures, busy and idle factories (v5) | below 99%            |   99.7% |      - |
| a unit type with 20 units or more                   | over half is missing |    none |      - |

- **Radar contacts count too.** For an enemy on radar alone, the check uses
  the position age from the last full snapshot or a later reading in direct
  sight. Radar supplies no health. The player remembers the last health seen
  in direct sight until a full snapshot loses the contact. With no reading,
  health is unknown and a new contact's position has age zero. A transfer
  between enemies preserves the readings. In format 7, direct sight of a
  finished structure records neither its position nor its health for later
  radar contact.
- **The work of other units is not judged.** The library sees no commands of
  allies and enemies. Resurrection bots are left out too, because the library
  misses much of their help.
- **Walls and turrets that close may be missing.** They are neutral in BAR,
  and the lists of units the library reads leave neutral ones out.
- **If the type of most units differs,** `--policy-table` names another table
  than the one the policy was trained on.
- **Missing or damaged records fail.** A team that logs its inputs has them
  for every 4th of its decisions, its units for every 32nd, and the chance to
  stop for every later order of a batch among those. A decision without a
  later order has no batch and lacks nothing. A game that logged no inputs
  fails with `--policy`, which then compares nothing. `--state` fails without
  the definition of the inputs (`--inputs`).
- **Fewer than 200 units or builders are not judged.**
- **The factories' queues come from the replay,** which has every order the
  engine took, whoever gave it, and the switches of repeat.

### On Windows, from WSL

The same steps run a Windows engine from WSL, which starts Windows programs
directly. `reason8 headless run` gives `spring-headless.exe` Windows paths and
passes `SPRING_DATADIR` on through `WSLENV`. Keep its run folder on the
Windows drive.

A content folder of our own on the Windows drive keeps BAR's install
untouched. It holds a copy of the engine folder from the install
(`<BAR install>/data/engine/recoil_<tag>`) under `engine/`, and the game's
`rapid/`, `packages/` and `pool/` files and the map, copied from `data/bar`.
The engine runs with `--isolation` and its own write folder, so it reads
nothing else.

Build the AI with `--data-dir /mnt/c/<folder>/bar`
([command](workflows.md#build-it)). Then run the headless game with that
`--data-dir`, with `--engine-dir` on that engine and with run folders under
`/mnt/c/<folder>`.

The engine's CPU time and memory are not measured on Windows: WSL sees only
the process that relays to it.

## What failure looks like

Check the log and replay with `reason8 bot check`. A script compilation
failure (look for `Script: Fix compilation errors!`) or a library load failure
(`FetchSkirmishAILibrary`) can leave a team idle while the game runs to the
end and the engine exits with code zero. The check also reports a team that
issued no model orders.

## Installing it in a real game

A [GitHub release](https://github.com/nineinchnick/reason8/releases) has an
archive for Linux and one for Windows, each with the `Reason8` folder, the
models, the [markers widget](#receiving-allied-points-on-a-trusted-host) and
`INSTALL.md` with the steps for a player. A release works with one engine
version, which its text names
([how one is made](workflows.md#cutting-a-release)).

To install a build of your own, follow
[Playing a lobby game with the bot](workflows.md#playing-a-lobby-game-with-the-bot).
What holds for both:

- **The library has to match the engine.** An engine update replaces the
  engine folder with the AI in it, so install again after an update.
- **The AI may be missing from the lobby's list.** BAR's lobby lists every AI
  the engine finds (`VFS.GetAvailableAIs`), but its "Simple AI list" setting,
  on by default, shows only AIs it knows by name. Turn it off to see
  `Reason8`.
- **Keep one version installed.** The lobby sends the short name and no
  version, so the engine loads the highest installed version.
- **Options need no profile.** The lobby sends AI options to the host only
  when they are set, and fills in a default profile only for the name `BARb`.
  Our `AIOptions.lua` defaults make that unnecessary.

## Not covered

- The shipped policy's comparisons are headless. They cover Supreme Isthmus,
  All That Glitters and Rosetta
  ([`policy-on-whole-games.md`](../research/policy-on-whole-games.md)).
- The command budget in a game played in real time: in headless games the
  replay can record a command over a second late, so only the governor's own
  log shows the budget exactly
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
