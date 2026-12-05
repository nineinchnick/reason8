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
  plays against it headlessly. With the engine's own library instead, it needs
  no C++ build at all.
- **The model decides each builder's next order, and where and on what.** For
  the whole game the bot, as one player, decides the next order for every unit
  with build power that has nothing to do, by consulting one model, and our
  library gives the engine's commands for it
  ([When the model decides](#when-the-model-decides)). Built with `--policy`,
  the model is the neural policy of
  [ADR 0006](../decisions/0006-one-policy-decides-what-where-and-on-what.md),
  which decides the answer, its target, metal spot or place and facing, and
  whether another order of the batch follows; the library evaluates it in
  plain C++ from a 2.3 MB file, with inputs gathered from the live game as its
  samples hold them, checked against the state export, in about 1.7 ms a
  decision. This is the bot's only mode: it is meant to be a player of its
  own, not BARb with a learned start. It plays as well as the trees of
  [ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)
  in the opening and worse after: long drags of wind turbines, metal makers
  and dragon's teeth, few extractors
  ([`evaluation.md`](evaluation.md#the-neural-policy)). So the trees stay the
  default, as ADR 0006 decides until the policy plays better: `builder_v2`
  decides the answer, and a stand-in the place or target.
- **An opening table came first, and is retired.** The first versions played a
  fixed human opening per start position, exported offline from the next-build
  model, with the commander and the first factory, and handed the game to
  stock BARb at first contact. The model now decides from the start; what was
  measured of the opening table is kept only where a decision cites it.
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
  later in order, so nothing is lost and BARb keeps playing; the scripts read
  the current wind, the team's economy and its standing units. See
  [Our BARb library](#our-barb-library).
- **Past the tables, our own build of BARb's library was the route that covers
  everything.** A script-to-widget bridge also works, but only adds a little
  state and cannot limit commands. See [Past the tables](#past-the-tables).

## The options

Each option is judged on the same points: how a decision gets into the game,
how long that takes, what the bot can see, how it is installed and whether it
works in a normal lobby, and how it is tested headlessly. "Measured" means we
ran it; everything else was read from the engine, the game or the lobby
source.

### 1. BARb variant with tables generated offline (built)

How decisions get in
: The model's predictions are written to a data file before the game. The
  build turns the file into an AngelScript table inside the AI's folder. Hooks
  in BARb's builder and factory scripts play the table. *Measured.*

Latency
: None at decision time: a table lookup inside the AI's own update.

What it sees
: Whatever BARb's scripts are given (listed below): own economy, own units,
  map name, side, positions, sums about the enemy. Enemy information goes
  through BARb's own tracking, which uses line of sight and radar unless the
  `cheating` option is on ([`barb.md`](../research/barb.md)); our options
  leave it off. A table of openings needs none of it.

Install and lobbies
: One folder, `AI/Skirmish/Reason8/<version>/`, in the engine folder or in the
  data folder. *Measured for both, headlessly.* A Skirmish AI runs on the
  computer of the player who added it, and its orders travel as ordinary
  network commands, so only that player needs the folder; the game archive is
  not changed. Details and what is still untested are under
  [Installing](#installing-it-in-a-real-game).

Headless test
: `reason8 headless run` with a start script that names the AI. *Measured:* 30
  s of wall time for a 5-minute game.

Limits
: Only decisions that are known before the game, or that depend on the little
  the scripts can see. The scripts have no file or network access.

### 2. BARb variant that asks a model during the game

How decisions get in
: Two routes. (a) The script calls Lua with `ai.CallUI(text)`; a widget on the
  same computer answers with a string. *Measured: the call and the answer
  arrive, and an outside process can answer through files.* (b) A C++ build of
  the AI (CircuitAI) that runs the model itself or talks to another process,
  which is what Apex does ([`related-work.md`](../research/related-work.md)).
  *Measured: it builds, loads and plays.* Both are in
  [Past the tables](#past-the-tables).

Latency
: (a) The call is synchronous and in-process. The widget's log line and the
  script's log line with the answer were 14 microseconds apart. The game waits
  for the answer, so a slow model would freeze it; a real bridge has to ask in
  one update and read the answer in a later one. (b) In-process.

What it sees
: (a) The script can only send what it sees itself; the widget could add what
  the local player's interface sees. (b) Everything the AI interface offers.

Install and lobbies
: (a) The AI folder plus a widget on the same computer. BAR runs user widgets
  in a sandbox that removes `socket` (*measured: `socket` is `nil`*) and
  allows files only under `LuaUI/Config/` and `LuaUI/Widgets/` (*measured:
  anything else is refused*). So a user widget reaches another process through
  files only. The host can also switch user widgets off (`allowuserwidgets`,
  or anonymous mode). (b) One folder, but a library to build for Windows and
  Linux against each engine release.

Headless test
: Same runner; `--widget` installs the widget.

Limits
: (a) In one of three early runs that had a test widget installed, the engine
  stopped advancing after frame 289 and had to be killed; the two later runs
  with a widget finished. The cause is unknown, so a bridge needs a timeout.
  The test widgets and the script changes are not in the repo.

### 3. Own native Skirmish AI

How decisions get in
: A library the engine loads through its C interface, like BARb. It is
  ordinary native code, so it can embed a model runtime or open a socket or
  pipe to a Python process. The engine ships a minimal example, `NullAI`
  (`AIInfo.lua`, `AIOptions.lua` and one library).

Latency
: In-process; a second process adds one round trip per decision.

What it sees
: The AI interface: own units and resources, the map, and enemy units as the
  team sees them, unless cheats are switched on. *By the interface's design;
  not checked here.*

Install and lobbies
: Like option 1: a folder under `AI/Skirmish/`, needed only by the player who
  adds the bot. A second process would have to be started and found on that
  player's computer too.

Headless test
: Same runner.

Limits
: Everything BARb does (pathing, placement, threat maps, army control) has to
  be written again or done without. That is against
  [ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md).
  The library has to be built for each platform and engine version.

### 4. Lua AI (a gadget in the game)

How decisions get in
: BAR's own Lua AIs (`SimpleAI`, `ScavengersAI`, `RaptorsAI`, listed in the
  game's `luaai.lua`) are synced gadgets inside the game archive, for example
  `luarules/gadgets/ai_simpleai.lua`. The model would be Lua tables or Lua
  code in such a gadget.

Latency
: Runs inside the simulation on every player's computer, so it must be
  deterministic and cheap. No sockets, no files, no other process.

What it sees
: Everything. Synced code is not limited to a team's line of sight, so the
  limits of [ADR 0004](../decisions/0004-play-under-human-like-limits.md)
  would be self-imposed.

Install and lobbies
: It has to be in the game archive that every player runs. That means getting
  it merged into BAR, or a modified game, which normal lobbies do not host.

Headless test
: Same runner, with `ShortName=<Lua AI name>` and no library. *Not tried.*

Limits
: Not installable by one player. Ruled out for the proof of concept.

### 5. Widget that plays a player's slot

How decisions get in
: A widget is unsynced Lua on one player's computer. It gives orders for that
  player's own team, so the bot occupies a human slot, not an AI slot.

Latency
: Per frame, in-process.

What it sees
: Exactly what that player sees, enforced by the engine. This is the only
  option that is human-like in what it sees by construction. *Not checked
  here.*

Install and lobbies
: A file in the player's widget folder, but one game client per bot. BAR's
  sandbox stops user widgets from giving orders when the host switches off
  `allowunitcontrolwidgets`, and removes `socket`, so the model has to be Lua
  or sit behind files. *Read in the game's `luaui/barwidgets.lua`; both mod
  options are on by default.*

Headless test
: Possible in principle (our state export is a widget), but the runner would
  have to join as a player. *Not tried.*

Limits
: No AI slot, so no "add a bot" in the lobby; a whole client per bot; and
  everything BARb does would have to be written in Lua.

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

`stand_in.json`
: The stand-in model's table, written by the same command: how often players'
  builders of each unit got each answer in each minute. The AI plays it when
  it was built without the learned model's file.

`script/hard/reason8/next_order.as`
: The script side of the model's orders: it finds the start position and its
  usual metal spots for our library and asks the library for the next order of
  an idle builder, which the library gives itself
  ([When the model decides](#when-the-model-decides)).

`script/hard/manager/builder.as`, `factory.as`
: Copies of BARb's two scripts with added calls into `reaction.as` and
  `next_order.as`, marked `Reason8:`.

`script/hard/main.as`
: A copy of BARb's main script with one call into `next_order.as` once a
  second: the state log and the team's first contact.

`base.json`
: The SHA-256 of the stock scripts those copies were made from.

`reason8 bot build` puts the AI folder together from five sources:

1. the engine's own `AI/Skirmish/BARb/stable/`: the files that come with
   BARb's library;
2. our build of BARb's library in place of the engine's (see
   [Our BARb library](#our-barb-library));
3. the installed game's `luarules/configs/BARb/stable/`: BARb's scripts and
   configs for the `hard` profile, read from the game package;
4. `ai/Reason8`, on top, with `reactions.json` turned into
   `script/hard/reason8/reaction_table.as` and `next_order.json` into
   `script/hard/reason8/next_order_table.as`, with the role of each start
   position from the map list, and `stand_in.json` into the stand-in's
   `reason8/stand_in.txt`, which our library reads.
   `script/hard/reason8/live_state.as` is generated for the library installed;
5. with `--policy` (a file `reason8 policy export` writes, or its name in the
   data directory's `models/`, such as `neural_policy_v2_no_strategy`), the
   neural policy, copied to `reason8/policy.r8policy`; without it the learned
   trees (`--model`, by default `whole_game/builder_v2`), copied to
   `reason8/builder_model.json` when it is there. Both are built from players'
   data and never committed; `reason8_build.json` records the name, size and
   SHA-256 of the one installed.

The tables are rows of strings, split by the script when it reads them: the
480 openings of the retired opening table as nested script arrays made each AI
take minutes to compile.

It stops when a stock script that we replace no longer has the recorded hash,
because our copy would silently drop the game's change.

### Our BARb library

The library is CircuitAI at the commit the engine pins for BARb, with our
files in [`ai/native`](../../ai/native), built by
[`ai/native/build.sh`](../../ai/native/build.sh) (see
[Our own build of BARb's library](#c-our-own-build-of-barbs-library) for the
toolchain and the pinned downloads).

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
  Windows library. Both are built on Linux x86-64: Linux with the toolchain
  below, Windows with `build.sh --platform windows`, which cross-compiles in
  BAR's own Windows build image, run by podman or docker without network (see
  [Windows](#c-our-own-build-of-barbs-library) under Past the tables). Where
  neither can be built, `--library stock` installs the engine's own library:
  the model cannot decide and BARb plays every order, under the reaction
  delays but without the command budget, and the live state reads as unknown
  (-1).

Engine version

: The library is built for one engine tag. `reason8 bot build` stops when the
  build it would use is for another tag, and the library logs, when it starts,
  the engine it was built for and the one it runs in
  (`Reason8 library: team 0: built for engine 2026.09.03, running in engine 2026.09.03`),
  and an `engine mismatch` line when they differ. `build.sh` knows the commit
  of one tag; another needs `--engine-commit`.

The tests

: The parts of the library that need no engine have tests (`test_*.cpp`).
  [`ai/native/test.sh`](../../ai/native/test.sh) names each one with what it
  is compiled with and the vectors it reads, and takes the compiler's command:
  `build.sh` runs it with the compiler of the library before every build, for
  Windows too (the programs run only where Windows programs do, under WSL).

In CI

: Every pull request and every push to `main` runs `test.sh` with the runner's
  g++, and again under the address and undefined behaviour sanitizers
  ([`ci.yml`](../../.github/workflows/ci.yml)). When a file under `ai/` or
  `.github/` changed, it also builds the whole library with `build.sh`, for
  Linux and for Windows; otherwise the two builds are skipped, which does not
  hold a pull request back; a run started by hand builds both. The tests take
  under 3 minutes, each build 6 to 10 on the runner's four cores, nearly all
  of it compiling BARb. BARb's jsoncpp for the tests comes with the engine's
  sources, which are kept in a cache from `build.sh --sources-only`, before
  any file of ours goes into them, and fetched again when `build.sh` changes;
  the toolchain and the Windows image download in 10 s and are not cached. The
  vectors are the committed ones, which the Python tests hold to what the
  exports write. On the runner the Windows tests are compiled but not run. CI
  plays no game: a library that builds and passes its tests can still play
  badly, which only games show ([`evaluation.md`](evaluation.md)).

The command governor

: Every command the library sends goes through one engine callback
  (`Engine_handleCommand`, see [A command governor](#a-command-governor)). The
  governor counts each unit command as an action the way a player's is counted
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
  other). Past 1,024 held commands the oldest is dropped and counted. Spending
  is paced: each window also has a bucket of a quarter of its cap that refills
  at the rate that spends the rest evenly, so a busy AI acts every second or
  two instead of spending a window's cap at once and then waiting. The logic
  is in `Budget.h`, which knows nothing of the engine; `test_budget.cpp` tests
  it and `build.sh` runs the test with the same compiler before every build.

What it reports

: Its mode (`governor_mode`), one `governor_minute` event per team and minute
  with that minute's tally and action frames, and the totals when the AI ends
  (`governor_total`), in the event file ([`event-file.md`](event-file.md)).
  The engine log gets the totals only:

  ```
  Reason8 governor: team 0: total to frame 9000: seen 877, sent at once 241, sent later 533, deferred 636, collapsed 97, dropped 0, failed 10, actions 234, worst delay 59 frames, held 6
  ```

  `collapsed` commands were replaced by a newer order while held, `failed`
  ones were held and then refused by the engine (the unit was gone), `held` is
  what was still waiting when the game ended. The AI option `command_budget`
  (in the start script's `[OPTIONS]` of the AI) switches it to `count` (log
  only) or `off`; `defer` is the default.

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
  (the AI's folder has a model, the learned one or the stand-in;
  `reason8 bot build --limits-only` installs neither),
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
  again) is in `OwnOrders.h`. The learned trees are read and evaluated by
  `Trees.h`, their inputs computed in `NextOrder.cpp` with the rules of
  `ModelInputs.h`; the mask and the choice are in `Choice.h`. The parts
  without the engine have tests that `build.sh` runs before every build:
  `test_next_order.cpp` (mask, choice, stand-in, order history, the export's
  rounding, orders carried out and held back), `test_own_orders.cpp` (the
  stand-in for places and targets, a stuck builder, places and targets taken
  and refused) and `test_trees.cpp` (every decision of the builder model's
  test vectors, [`builder-model.md`](builder-model.md#test-vectors)).

The event file

: Everything the library and the scripts report, the governor's minutes, the
  live state, the reaction delays, every decision and order, the army's
  threats and answers, the model files read with their SHA-256, goes as one
  JSON line each into a file of the game in the engine's writable data
  directory, `reason8/events/` next to its log and demos
  ([`event-file.md`](event-file.md),
  [ADR 0019](../decisions/0019-report-through-an-event-file.md)); the AI
  option `event_file=off` writes none.

Our changes to BARb's own files

: A few lines in `AIExport.cpp` (install and release the governor, call it on
  every update and unit-finished event; pass each unit-damaged event to the
  live state; pass every update and each idle event to the next order, for the
  model's inputs, each unit-created event, for what the bot's own build orders
  started, and each command-finished event, for the commands that reached
  their units) and four in `InitScript.cpp` (register the live state and the
  next order), as patches in `ai/native`; the rest is new files.

What it measured is in
[`command-governor.md`](../research/command-governor.md) and
[`evaluation.md`](evaluation.md#our-barb-library).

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
  one or two structures for a builder. Only a finished task uses up the batch,
  so a unit taking back a task it dropped adds no delay. The AI option
  `reaction_delays=off` gives idle units their next task at once.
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

For the whole game, from its first second, the bot decides the next order for
every unit with build power that has nothing to do (the commander, factories,
construction units and the others) by consulting one model of the team's
state, as
[ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)
decides. Construction turrets are played as players play them: once finished,
a turret is given one fight next to its own place and left alone; the model
does not decide for it (Construction turrets, below). The bot is one player:
it notices an idle builder and gives it something to do, as a person does; the
builder is what the decision is about, not who makes it. There is no option
for it: our library decides whenever the AI's folder has a model. With the
engine's own library, or in `BARbLimited`, which has no model, BARb decides
every order.

The model

: With `bot build --policy`, the neural policy of
  [ADR 0006](../decisions/0006-one-policy-decides-what-where-and-on-what.md),
  `reason8/policy.r8policy` in the AI folder
  ([`policy-file.md`](policy-file.md)): `neural_policy_v2_no_strategy`,
  trained without the strategy summary on whole games of state format 8
  ([`policy-on-whole-games.md`](../research/policy-on-whole-games.md)), is the
  one to build with. It decides the answer, and for it the target, the metal
  spot or the place and facing, and whether another order of the batch
  follows. The library reads the 2.3 MB file once per process in a few
  milliseconds and takes about 1.5 ms a decision, 0.8 ms of it reading the
  game ([Cost](#cost)). Without the policy, the default, the learned trees of
  ADR 0007 answer, `reason8/builder_model.json`
  ([`builder-model.md`](builder-model.md)): `builder_v2`, 6.4 to 8.1 s to read
  the 221 MB file and about 1.7 ms a decision
  ([Loading and deciding](#loading-and-deciding)); they decide only the
  answer, and the stand-in below the place or target. Without either a
  **stand-in** answers: NOT the learned model, but a fixed table of how often
  players' builders of each unit got each answer in each of the first 20
  minutes, measured on the training split of the decision table `context_v3`
  (`reason8 bot export-next-order`, `reason8/bot/next_order.py`,
  `stand_in.json`). It knows nothing of the game state. The library logs which
  model answers when the AI starts.

The inputs

: Computed from the live game for every decision, as the decision table
  defines them ([The model's inputs](#the-models-inputs)), and for the policy
  the units, features and metal spots the team has, as its samples hold them
  ([The entities](#the-entities)). The AI option `skill` sets the skill the
  model is told; empty, it is the 90th percentile of the training players'
  skill (45.5 for `builder_v2` and the policy, which reads the same vector,
  43.9 for `builder_v1`), high but inside the range seen in training, as ADR
  0007 asks.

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
  to one and draws among those of at least 10%, in proportion to their
  probabilities. What the team cannot afford stays possible.

  In the opening it draws only among those that are also at least half as
  likely as the most likely one (`OPENING_SHARE` in `Choice.h`), so that an
  answer the model finds unlikely, such as a factory before any extractor or
  energy, cannot be one of the team's first orders. The opening lasts until
  the team has a factory and three extractors, finished or under construction,
  for the first time, or for 2 minutes, whichever comes first: without the
  time a team whose model never finds a factory half as likely as its most
  likely answer would never build one. Then the line
  `the opening is over at frame ...` is logged, and the opening does not come
  back when they are lost. The rule and the window are chosen from players'
  openings in [`opening-draws.md`](../research/opening-draws.md). It applies
  to the trees and the policy alike, to a choice drawn again and to the later
  orders of a batch; the most likely answers tried when nothing drawn can be
  given (Waiting, and BARb, below) are tried as before. A decision's line ends
  with `at 10% or more and half the most likely (the opening)` while it holds.

Carrying it out

: The bot gives the engine's commands itself
  ([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)):
  the model decides what, and where or on what is chosen among the candidates
  the game allows. Our library gathers the candidates, BARb's library
  answering only questions (can this site be built on, can the builder get
  there safely, which metal spots are free, which features the team sees).
  With the policy, the candidate it finds most likely is taken
  ([Places and targets from the policy](#places-and-targets-from-the-policy));
  with the trees the stand-in `NearestStandIn` chooses: for an extractor the
  metal spot its position's players usually take first among those left,
  otherwise the nearest candidate. What a player means by the order, with the
  trees:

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
  - a structure of a type the team is building already: help build it (repair
    the unfinished structure) instead of starting another, a factory wherever
    it is, any other structure within 600 of the builder (the distance within
    which BARb's builders assist a factory);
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
    by the engine in the last 30 s, not in an ally's area (near an ally's
    factory), one the game lets the extractor be built on, and one the builder
    can reach safely. The usual spots of its position come first
    (`metal_spots` in `next_order.json`, those no further from the AI's own
    start than the farthest usual spot is from its position's start: a lobby
    game with fewer players than positions starts a team hundreds of units
    from the nearest position), then the nearest;
  - a geothermal plant: build it on the nearest free vent, likewise;
  - any other structure: build it on the site BARb's site finder gives near
    the builder (within 1,600, facing the middle of the map, not overlapping a
    site another order of the bot plans, reachable safely); when there is
    none, a site where the structure can stand (below);
  - a job, on the nearest target within 1,500 that the builder can reach. To
    repair, a damaged finished unit of the team or an ally; to assist, a unit
    under construction (help build it) or a factory of the team that is the
    bottleneck (guard it, below); to reclaim, a feature with metal or energy
    in it (a rock, a wreck or a tree); to resurrect, a wreck. A feature is
    reclaimed or resurrected by one order at a time.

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
  teeth stay closed.

  While the team stalls (metal or energy nearly gone), a structure that is not
  an extractor, a geothermal or another energy building is built at BAR's low
  build priority, so that the economy is built first. The priority is one
  state of the builder, not of an order, so the first structure of a batch
  sets it for the batch, also when a job comes before it.

Places and targets from the policy

: The candidates are the same; the policy chooses among them:

  - a job: the target the policy's pointer scores highest among the targets
    the game allows; when it sees none of them (they are beyond the 128 units
    or 256 features nearest to the builder), the nearest;
  - an extractor: the free metal spot it scores highest;
  - a geothermal plant: the free vent nearest to the place it finds most
    likely;
  - any other structure: the policy's facing, and the first cell around its
    three most likely anchors, in the order of the joint probability of anchor
    and cell, where BARb's site finder finds a site within 16 of the cell's
    centre (inside the map, free for BARb and the engine with that facing,
    with the gap BARb's block masks keep around it, not overlapping a site
    another order of the bot plans, reachable safely), at most 64 tried; when
    none can, the site BARb's site finder gives within 400 of the most likely
    one, and when there is none, a site where the structure can stand (below):
    a shipyard's cells around a builder on land are all on land, which is
    where every one of the policy's shipyard orders failed before. A place the
    engine refuses is not tried again for the order, and placing again goes on
    down the same list; an order without such a list (a geothermal plant, an
    extractor whose spots the policy did not see) is placed again as with the
    trees, since the policy's last decision is by then usually another
    builder's;
  - a structure of a type the team is already building is helped only for a
    factory: the policy points at a structure to help build with the answer
    `assist`, and a build order on an unfinished structure's place helps build
    it.

Batches

: With the policy, an order can be the first of a batch, as a player's drag or
  queue. The policy draws whether the order is the last of its batch with the
  probability its stop answer gives; while it is not, the next order is
  decided from the one before it (the policy's answers for that order of the
  batch, masked and drawn as the first, and its place or target), up to 8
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
  commands go is idle all the same.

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
  can be given or no answer of 10% is left, at most 10 times.

Waiting, and BARb

: When no possible answer reaches 10%, or none is left after those that cannot
  be given, the most likely answers the mask leaves, below 10% too, are tried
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
    model -->|"no answer of 10%"| fallback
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

  The engine log keeps a line for the model read, or why there is none, and
  one summary per team when the AI ends:

  ```
  Reason8 next order: team 0: model neural_policy_v1_no_strategy (the neural policy) from reason8/policy.r8policy: 554175 weights, 561 answers, 510 inputs and the entities, read in 0.010027778 s, 2.25588012 MB; skill 45.5039101 (the 0.9 quantile of training); 90 metal spots, the first worth 9.01917648; batches of at most 1
  Reason8 next order: team 0: summary: 547 decisions (the model chose 547, below threshold 0, nothing possible 0, no answers 0), 533 orders given, 528 carried out, 14 waits; a decision takes 2.87049236 ms, at most 8.018531 ms; the rest is in the event file
  ```

  With the AI option `log_inputs` on, the inputs of every fourth decision of a
  team (`inputs`) and the policy's entities of every 32nd (`entities`), with
  what each later order of their batch is decided from (`batch_follows`), are
  written for the comparisons with a state export; the option is off by
  default, as in a lobby game, and evaluation games and `reason8 bot game`
  turn it on. A `notice` at the start says which (`inputs_off`, `inputs_on`);
  `reason8 bot check` with `--state`, `--model` or `--policy` of a game
  without inputs says so in `notes` and compares nothing.

  An order ends `done`, `unfinished` (the builder is idle and what it started
  is still under construction), `nothing_started`, `stuck`, `timed_out` (a
  guard of a minute), `not_needed` (a guard of a factory that is no longer the
  bottleneck), `destroyed` or `given` (the builder went to a teammate)
  (`order_ended`). A wait has its length (`order_wait`); when something enters
  a waiting rezbot's reach, a `rezbot_woken` follows. A construction turret
  put on fight next to its own place is a `tower_on_fight`, which
  `reason8 bot check` counts as `towers_on_fight`, the end of that order not
  among the own orders' ends; a turret takes no decisions, so `by_kind` has
  none for `tower`. When the opening is over (`opening_over`: its factories
  and extractors), choices are drawn among every answer of 10% or more.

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

The library computes every input of the learned model when it decides, as
[`builder-model.md`](builder-model.md#the-inputs) defines it from the decision
table, so that the model sees in the game what it saw in training:

```mermaid
flowchart LR
    engine["the engine:<br/>units, economy, map"]
    events["idle events,<br/>every frame"]
    script["next_order.as:<br/>start position and role,<br/>BARb's orders"]
    history["the bot's orders:<br/>the model's carried out,<br/>and BARb's"]
    inputs["the 281 inputs"]
    trees["the trees<br/>(Trees.h)"]
    choice["mask and choice<br/>(Choice.h)"]
    engine --> inputs
    events --> inputs
    script --> history --> inputs
    script --> inputs
    inputs --> trees --> choice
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
: `reason8 bot check --model FILE`, with `--infolog` and `--state`
  (`reason8/bot/model_inputs.py`), computes the inputs of every logged
  decision again from the state export of the same game, the way the table
  does, encodes both rows as the trees read them, and lists every input that
  differs (`model_inputs_by_team`). The policy reads the same inputs, so the
  same check holds for it.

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
  finished, in sight and of a type that moves. As in the export, a unit that
  moves or is being built is where the last snapshot saw it (every 150 frames:
  the library takes the same snapshot of what the team sees), or the team's
  own unit where its last idle or created event was, with the health and build
  progress of that snapshot; a finished structure is where it stands, its
  health unknown; a unit being built is at 0 until its first snapshot.

By the model's state format
: A model's file names the state format of the entities it was trained on
  (`state_format` in its settings, [`policy-file.md`](policy-file.md)), and
  the library gives each model the entities of its format (`LiveEntities.h`).
  The above is format 7, which a file that names none is of: the models the
  bot plays today. For a model of format 8, trained on the tables of whole
  games
  ([`context-dataset.md`](context-dataset.md#the-policy-table-policy_v2)), a
  finished unit that moves is where the export's last position line saw it
  (every 30 frames between the snapshots: the library takes the same), with
  that line's health, and a finished structure has the health the export's
  health lines leave known (the library reads it every 30 frames). A structure
  with no line yet has full health when it is the team's or an ally's, as the
  table has it from when it is finished, and the health the engine tells when
  it is an enemy's that came into sight since. A unit being built keeps the
  snapshots' place and progress in both formats. The library keeps the lines
  of format 8 beside the snapshots while a model of format 8 plays, and each
  model reads its own, so the policy and the army model can be of different
  formats.

Features
: The 256 nearest of those the team sees (`getFeatures`), with the metal and
  energy left in them and the unit a wreck can be resurrected as.

Metal spots
: Every spot of BARb's metal manager, with its worth divided by 255 (the
  game's spot finder sums the metal map's bytes, the map metadata the samples
  use scales a byte of 255 to 1; without it the policy built dragon's teeth
  instead of extractors) and who has an extractor within 80 of it: the team,
  an ally, or an enemy, once the team has seen it and while BARb's enemy
  manager knows it. A policy whose file has `settings.spot_danger` also gets
  the danger at each spot, counted as the samples count it
  ([`context-dataset.md`](context-dataset.md#the-danger-at-a-spot)): the enemy
  units that move in sight or on radar (`getEnemyUnitsInRadarAndLos`, critters
  left out) and the team's and its allies' finished ones within the file's
  radius, the enemies it remembers (the army's enemy memory, fed each second
  and at every decision, and forgetting a unit destroyed), and how far the
  nearest spot of the enemy and of its own side lie.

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
  their fields and each metal spot's state and worth agree. With a policy that
  reads the danger, it also counts the spots whose five danger fields all
  agree (`spot_danger_equal_share`; the distances within twice the spot
  match).

### Answering threats

With `bot build --army-model` and the AI option `army_model` on, the bot
answers threats to it with the army model of
[ADR 0017](../decisions/0017-answer-threats-with-a-first-army-model.md)
(`ai/native/ArmyAnswers.cpp`), all its open threats together, while BARb's
military manager keeps the army otherwise. Without the file, or with the
option off (the default), BARb's manager keeps the whole army.

The model
: `reason8/army.r8army` in the AI folder
  ([`army-model-file.md`](army-model-file.md)): `army_v2`, the model of
  moments that follow events. The library reads the file once per process and
  evaluates it in plain C++. A file it cannot read, of an earlier format (such
  as `army_v1_converged`'s, which answered one threat at a time) or whose
  moment features or sizes are not the library's is refused when it is read:
  the library logs why, and BARb's military manager keeps the whole army.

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
  (structures always, mobile units for 2 minutes, a unit's type only if it was
  once in sight; not one the team saw destroyed, which the engine tells it of
  an enemy in its sight or on its radar, and which the table does not remember
  either), and the allies' army. Places are those of the state export's
  snapshots, as for the policy; an enemy on radar only has no type, no health,
  and the place radar shows. For a model of state format 8
  ([By the model's state format](#the-entities)) units are placed each second,
  structures in sight have their health, the enemy is followed each second
  (where radar shows a blip and where a remembered enemy was last seen), and a
  remembered structure is forgotten once the team sees its place without it,
  looked for at each snapshot in BARb's sight map when it has been out of
  sight for 5 s or more. The table forgets a structure destroyed out of sight
  at the first 5 s coverage grid that has its square in sight; the library
  cannot know of that death, only that the place is in sight and the structure
  is not, so it also forgets one that stands there cloaked.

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
  (`reason8/bot/army_inputs.py`,
  [The army model's answers](#the-army-models-answers)).

### Pinging the team

Each bot marks its big fights on the map for its allies
([ADR 0018](../decisions/0018-ping-the-team-about-big-fights.md)), with the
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
  its sight or radar, of a type it once saw. A loss counts for every fight it
  lies in. Without the army model the unit classes come from the engine's unit
  defs (commander, builders, factories, defences and other structures; every
  other mobile unit is army, scouts by a category named with "scout", weapons
  that only aim or show a range left out).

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
([ADR 0022](../decisions/0022-share-second-tier-builders-and-pay-for-them.md));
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
  engine once a second when it has a builder to give or metal to pay with: a
  teammate holds a builder when it has a finished one, and techs when it has a
  second-tier factory, built or being built.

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
  time with the engine's send-units command and checks a second later that the
  unit is the receiver's; a gift not carried out in 5 s goes to the next
  teammate, and the refused one is tried again after a minute. After three
  gifts in a row that the game did not carry out the bot gives no more in that
  game: the game does not allow it, and each try stops the builder. Two bots
  of a process do not give to the same teammate within 5 s.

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
#    metal spots and the kind of each structure (ai/Reason8/next_order.json) and the
#    stand-in (ai/Reason8/stand_in.json, from the decision table context_v3);
#    the learned model itself is data/models/whole_game/builder_v2.json, from
#    `reason8 model train`
uv run reason8 bot export-reactions
uv run reason8 bot export-factory-counts
uv run reason8 bot export-next-order --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9"

# 1. build the AI into the folder the game will run in (the first time this
#    also builds our BARb library, 5 to 7 minutes), with the learned model
#    when data/models/whole_game/builder_v2.json is there (--model to pick
#    another, e.g. --model builder_v1 for the model of the openings only)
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
    --max-frame 7500 --out data/runs/reason8.state.jsonl \
    data/runs/reason8/demos/*.sdfz

# 4. check the game: the model decided, no script errors, the budget kept
#    (from the event file in data/runs/reason8/reason8/events/ and the log)
uv run reason8 bot check data/runs/reason8/demos/*.sdfz \
    --infolog data/runs/reason8/infolog.txt \
    --state data/runs/reason8.state.jsonl \
    --model data/models/whole_game/builder_v2.json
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
replaced by a newer order to the same unit or still held at the end (none
dropped), the minutes add up, and the logged actions kept every window of the
budget. With `--state` too it compares the live state the script logged with
the export (`live_state_by_team`). `reaction_waits_by_team` tells how often
each team's idle factories and builders waited out a reaction delay, for how
long in all and at most: a bot whose units stand idle shows there. Each team
also gets `replay_budget`: its commands in the replay counted as actions, and
the most in each window, a cross-check that is not part of the verdict (see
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

## Measurements

Setup: engine `recoil_2026.09.03`, game
`Beyond All Reason test-32018-ad135b9`, map Supreme Isthmus v2.1, one AI per
side, BARb `stable` with the `hard` profile (library version 1.6.29 by its own
log line), the machine of
[`state-extraction.md`](../research/state-extraction.md), one worker thread,
speed cap 100.

### Does a custom variant load?

Yes. This settles the open point in [`barb.md`](../research/barb.md).

Stock scripts under the name `Reason8`, no `Version` in the start script
: Loads. The log says
  `Skirmish AI <Reason8-0.0>: Load script: <engine>/AI/Skirmish/Reason8/0.0/script/hard/init.as`,
  where stock BARb says
  `Load script: LuaRules/Configs/BARb/stable/script/hard/init.as` (the game
  archive). So the AI falls back to the files next to its library when the
  game has none under its short name, as Apex described. The build orders are
  stock BARb's.

Two versions installed (`0.0` and `0.1`), no `Version` in the start script
: The engine loads `0.1`, the higher one. The replay records the AI's short
  name and no version.

AI folder in `<write dir>/AI/Skirmish/` instead of the engine folder
: Loads, with the untouched stock engine.

Default options
: The profile (`hard`) and `game_config = false` are taken from our
  `AIOptions.lua` when the start script sets nothing.

### The army model's answers

In the 10 games of the army model's run
([`evaluation.md`](evaluation.md#the-army-model)) the library read the 2.0 MB
file in 4 to 13 ms for the first AI of the process and shared it with the
others, and a gesture, from reading the game (for a moment's first) to the
answer, took 0.66 ms on average and 16 ms at most. Of the 13,676 units taken
for answers, 9,484 went back to BARb's manager when their threat closed or the
game ended, 4,192 died in an answer and 1,374 were handed over to a threat
joined with theirs on the way; none was left. Every game passed
`reason8 bot check`. The checks of the inputs below are from the run with
moments on the clock alone, whose inputs are the same but for the seconds
since the last moment.

`reason8 bot check --state` on the first game (8 teams, 1,030 moments) against
the army table built from its state export and replay:

Threats
: 115 the library saw, 111 in the table; of the library's, 102 have one of the
  same kind in the table beginning within 5 s, by kind sighted 14 of 14,
  massing 15 of 15, economy 22 of 28, front 18 of 22, away 28 of 29, commander
  5 of 7. At 90% of moments the library has as many joined threats open as the
  table, and of those it has in the same order 87% lie within 100 map units of
  the table's and 91% have the same kinds.

The entities
: The own army: 99.8% of the units in both, places 99%, health 99.8%, the
  current order's command 97%, its place 73%, its age 91% and the kept group
  79%. The enemy: 97% in both, type and flags (in sight, moves) 100%, health
  89%, places in sight 58% (the library's and the export's snapshots of a
  moving unit differ), and 96% of radar blips within 150 map units, both off
  by radar's error. Units hurt: 91% in both, places 95%. The remembered enemy:
  54% in both (it follows from the enemy seen), type 99.9%, flags 100%.
  Allies: 99% in both, places 99%.

Before the inputs left out what the team could not know, the enemy's health
agreed at 64% of decisions and the remembered enemy's mobility differed for
units seen on radar only.

### The bot's pings

Four games of Supreme Isthmus, seeds 1 and 2 from both sides, the bot (neural
policy `neural_policy_v1_no_strategy`, `batch_cap` 1, the limits off, the army
model off) against stock BARb, 20.5 minutes each; per ally team of 8 bots:

| game  | pings | need help | held | lost | a minute | busiest minute | held back |
| ----- | ----: | --------: | ---: | ---: | -------: | -------------: | --------: |
| 001-a |    17 |         9 |    4 |    4 |     0.83 |              2 |        44 |
| 001-b |    19 |        12 |    5 |    2 |     0.93 |              2 |        49 |
| 002-a |    17 |        11 |    5 |    1 |     0.83 |              2 |        65 |
| 002-b |    23 |        16 |    2 |    5 |     1.12 |              2 |        90 |

- A team of 8 bots pinged 0.83 to 1.12 times a minute, against 0.68 for a team
  of 8 players about anything ([`team-pings.md`](../research/team-pings.md));
  a bot 2.4 times a game (0 to 6; 5 of 32 bots never). Every game reached the
  team's cap of two in a minute; the first ping came in minute 7 to 10.
- The limits held back 248 pings the rule wanted: 91 as a fight a teammate had
  pinged, 83 by the team's two a minute, 74 by a bot's 30 s.
- Of 381 to 456 fights over a game, 82 to 108 were big (18% to 28%).
- "Need help" came a median of 86 s after its fight's first event (quartiles
  54 and 151 s): the bot's fights are long, and the losses that make one go
  badly add up over them.
- Typical pings: "Need help" 15 s into a fight with 4,220 enemy seen at most,
  1,195 against 126 of the bot's army at the time, 645 lost against 180; "Held
  here" with 3,046 enemy seen, 370 lost against 1,890; "Lost here" with 4,138
  lost (6 structures) against 1,241.
- Every ping is in the replay, a point of the spectating host with its label,
  and every game passed `reason8 bot check`. With `team_pings=off` (seed 1
  from both sides, 20.5 minutes) each bot logged that it was off, followed no
  threats, and the replays hold no drawings.

### Sharing second-tier builders

Sixteen games of Supreme Isthmus, seeds 1 to 4 from both sides, with
`share_builders` on and off: the bot (a trial neural policy of state format 8,
`batch_cap` 1, the limits off, the army model off) against stock BARb, 20.5
minutes each. Per team of the bot's side, next to players' games of 8 against
8
([`sharing-second-tier-builders.md`](../research/sharing-second-tier-builders.md)):

| measure                                   |   on |  off | players |
| ----------------------------------------- | ---: | ---: | ------: |
| teams with a second-tier builder by 10:00 |  59% |   6% |     88% |
| teams with a second-tier builder by 15:00 |  88% |   9% |     96% |
| teams with a second-tier extractor, 10:00 |  27% |   3% |     65% |
| teams with a second-tier extractor, 15:00 |  75% |  27% |     93% |
| metal income at 10:00                     | 20.3 | 19.6 |    33.9 |
| metal income at 15:00                     | 32.5 | 21.6 |    58.5 |
| metal income at 20:00                     | 31.7 | 20.1 |    87.0 |
| tech seat's factory, seconds to build     |  133 |  242 |      63 |
| tech seat's factory finished, minute      |  5.7 |  8.4 |     5.2 |
| built metal at 10:00, share of BARb's     | 104% |  99% |         |
| built metal at 15:00, share of BARb's     | 103% |  84% |         |
| built metal at 20:00, share of BARb's     |  75% |  52% |         |

- With sharing on the tech seat gave a builder to all seven teammates in 7 of
  8 games: the first a median of 42 s after its factory was finished (players
  50 s), the seventh 6.4 minutes after it (players 5.0). In the eighth game
  the tech seat built no factory, and a sea seat that did gave it a builder.
  Two other teams with a factory of their own gave one builder each. No gift
  and no payment was refused.
- 26 teams paid, 3.3 a side, at a median of 4.2 minutes: half of the builders
  given went to a team that had paid (players 25%). Every payment was seen by
  the giver.
- The players' shares of teams are of three maps, their metal income of
  Supreme Isthmus; the factory's build time is the median of the tech seats
  that built one. With 8 games a side the built metal's shares do not differ
  beyond chance (`reason8 eval fights`).
- Checked in single games of 14 minutes: with the tech seat's team started
  elsewhere, the bot of the air seat took the tech role, built the factory and
  served all seven teammates; with the game's tax on sharing (`easytax`) and a
  stock BARb teammate, payments left the payers, the giver knew of them from
  the bots and served those teams first; in another such game the BARb team
  got a builder too.

### The neural policy's orders

**Summary.** With the neural policy the library's inputs are those of
training: in 10 games the entities it gave the policy matched those made from
the state export of the same game for 98% of the units and nearly all features
and metal spots, and the vector for 405 of 414 decisions checked. A decision
took 0.81 ms to read the game and 0.86 ms in the network. Its orders turn into
work as the trees' did, and its jobs find a target more often: construction
turrets and rezbots wait after 48% and 61% of their decisions, against 57% and
67% with the trees.

The 10 games of [The neural policy](evaluation.md#the-neural-policy), counted
by `reason8 bot check --infolog --state` and summed over the 80 Reason8 teams.
By kind of builder:

| builder      | decisions | carried out | ended at once | without order |
| ------------ | --------: | ----------: | ------------: | ------------: |
| commander    |     3,734 |       96.3% |          3.7% |          0.0% |
| construction |    10,057 |       96.1% |          3.8% |          0.0% |
| factory      |     6,327 |      100.0% |          0.0% |          0.0% |
| tower        |    25,451 |       48.4% |          3.1% |         48.3% |
| other        |    35,671 |       35.1% |          4.3% |         60.6% |

How the 47,060 orders with commands ended: done 41,206, guards timed out
2,427, nothing started 1,791, the builder destroyed 996, unfinished 323, stuck
317\. A build that started nothing was placed again 4,370 times.

The entities logged (every 32nd decision of a team, 2,577 decisions) against
those made from the export:

units in the same slots
: 97.9%; of those, type, side and flags 100%, place (within 2 map units)
  97.2%, health 96.5%, build progress 97.0%, how long ago their place was seen
  93.4%, what a builder works on 85.3%.

features in the same slots
: 99.8%; of those, place 99.2%, metal, energy and wreck 100%.

metal spots
: state 97.6%, worth 100%.

- **Units differ where the library sees less than the export.** The export is
  a spectator's: it knows what allies' and enemies' builders work on (the
  library knows only its own team's commands, and reads the first command
  rather than the work), enemies' health on radar, and when the team learns of
  an enemy extractor's end. A unit created between two snapshots can also be
  on either side of the nearest 128.
- **Batches.** 3,206 decisions queued later orders, 16,665 in all, 57% of the
  batches to the cap of 8; 222 ended on an order that could not be given.
- **Places and targets.** 32,986 targets were the policy's pick, 53% its first
  choice among every unit or feature it saw, and 2,384 the nearest because it
  saw none of the candidates; 883 metal spots, 56% its first; 20,523
  structures went to a cell it scored, 33% its most likely, and 773 to BARb's
  site finder near its place.

### The entities by state format

**Summary.** The library gives a model of state format 7 the entities it gave
before, but for the enemy it saw destroyed, which it no longer remembers, and
a model of format 8 the entities of the tables of format 8. In a 20-minute
game each, the units it gave agreed with those made from the game's state
export as often as before for format 7, and for format 8 more often for the
enemy in sight (place 88% against 77%, health 96% against 78%); the remembered
enemy agreed for 96% in both, against 59% before. Taking the export's lines
each second costs an AI about 0.1 ms a second.

One game each of Supreme Isthmus, seed 1, the bot against stock BARb, the
limits off, the army model on, 20 minutes, checked with
`reason8 bot check --state` and summed over the 8 Reason8 teams: a game of the
library before it knew a model's format, a game of the models of format 7
(`neural_policy_v1_no_strategy`, `army_v2`), and a game of the same weights in
files that name format 8, so that the library gave them the entities of format
8 and the check compared them with the export of format 8. The games differ,
as every game does: where the first two columns agree, format 7 did not
change. Shares of the units in both the library's and the export's inputs, and
for the remembered enemy the share of the library's that the export remembers
too:

| agrees with the export             | format 7, before | format 7 | format 8 |
| ---------------------------------- | ---------------: | -------: | -------: |
| policy: units in the same slots    |            96.1% |    98.7% |    98.6% |
| policy: place, within 2 map units  |            97.2% |    98.3% |    98.4% |
| policy: health                     |            95.1% |    96.7% |    96.0% |
| policy: build progress             |            96.0% |    97.1% |    96.2% |
| policy: how long ago seen          |            93.3% |    94.6% |    95.7% |
| own army: place                    |            96.9% |    99.0% |    98.4% |
| own army: health                   |            99.8% |    99.9% |   100.0% |
| enemy in sight that moves: place   |            73.1% |    76.5% |    88.0% |
| the same, within 100 map units     |            85.1% |    84.7% |    99.3% |
| enemy in sight that moves: health  |            78.9% |    78.2% |    95.7% |
| radar blips, within 100 map units  |            78.6% |    78.5% |    85.7% |
| remembered enemy, also the table's |            58.8% |    95.9% |    95.5% |

- The policy's shares are of 137, 137 and 154 logged decisions, the army's of
  2,050, 1,979 and 1,749 moments.
- In format 8 the health of the enemy's structures in sight agreed for 89%; in
  format 7 it is unknown on both sides.
- The place of a unit that moves still differs by a few map units where the
  library and the export read it in the same frame, in both formats; the cause
  is not known.
- The remembered enemy: while the library remembered an enemy where the team
  saw it destroyed, 41% of the mobile units it gave in a format 7 game (17,715
  of 43,052) and 62% in a format 8 game were such units, which the table never
  has. Without them, of the mobile units it gives the table's memory lacks
  0.4% (162 of 40,157) in the format 7 game and 1.2% (433 of 34,888) in the
  format 8 game, all of them units the table still sees then; of the
  structures, 1.0% in both (73 of 7,087 and 65 of 6,490). The other way, 96%
  of the mobile units and 98% and 96% of the structures in the table's slots
  are the library's too.
- The table's forgetting of structures destroyed out of sight changed 10 of
  5,114 of its structure slots in a format 8 game, so the library's is
  measured by its tests only.
- A game of the trial models trained on the 60-game sample of the tables of
  format 8, exported with `reason8 policy export` and `reason8 army export`,
  loads as format 8 and passes the check with `--policy-table` naming their
  table; its policy, trained for 145 steps, builds too little for the shares
  to mean much (16 logged decisions, no army).
- Over the first 10 minutes of a format 8 game an AI spent 43 to 74 ms in all
  on the 480 position lines and 14 to 22 ms on the 121 snapshots, following
  1,139 units at the end; in a format 7 game, 14 to 25 ms on the snapshots.

### The bot's own orders

**Summary.** With the library giving the commands, 92% of the orders it gives
are carried out and none of the model's decisions goes to BARb; past the
opening, 9 of 10 orders of commanders, construction units and factories are
carried out. Construction turrets and rezbots still have nothing to do most of
the time: 57% and 67% of their decisions end without an order, waiting 5 s,
because no job of theirs has a target within reach. A build that started
nothing was placed again 2,184 times, 179 orders were stopped as stuck, and
the library made no decision for BARb.

The 20 games of [The bot's own commands](evaluation.md#the-bots-own-commands),
counted by `reason8 bot check --infolog` (`own_orders`, `by_kind`) and summed
over the 160 Reason8 teams:

| minutes |   given | carried out | refused |  waits | ended at once | placed again |
| ------- | ------: | ----------: | ------: | -----: | ------------: | -----------: |
| 0–4     |   6,307 |       6,182 |   1,709 |  2,248 |            82 |          132 |
| 4–8     |  17,688 |      16,609 |   8,195 | 12,532 |         1,032 |          343 |
| 8–12    |  28,918 |      26,512 |  13,225 | 20,720 |         2,308 |          518 |
| 12–16   |  32,675 |      29,692 |  12,790 | 19,127 |         2,967 |          642 |
| 16–20   |  26,625 |      24,020 |  10,522 | 15,399 |         2,575 |          518 |
| all     | 114,879 |     105,397 |  47,549 | 71,757 |         9,230 |        2,184 |

"Refused" are choices that could not be given (no place or target), each drawn
again; "all" includes the last half minute. By kind of builder:

| builder      | decisions | carried out | ended at once | without order |
| ------------ | --------: | ----------: | ------------: | ------------: |
| commander    |     7,136 |       96.6% |          3.4% |          0.0% |
| construction |    46,335 |       87.5% |         12.4% |          0.0% |
| factory      |    17,243 |       99.9% |          0.0% |          0.0% |
| tower        |    54,438 |       39.8% |          3.5% |         56.5% |
| other        |    61,484 |       31.0% |          2.2% |         66.7% |

How the 113,365 orders with commands ended: done 97,804, guards timed out
after a minute 7,849, nothing started 5,555 (after being placed again), the
builder destroyed 1,655, unfinished 323, stuck 179.

- **What BARb did with the turrets' and rezbots' decisions is now waiting.**
  Before, 62% of the turrets' and 43% of the rezbots' decisions fell to BARb
  ([The whole-game model's orders](#the-whole-game-models-orders)); now 57%
  and 67% end without an order. Their carried-out share rose from 30% to 40%
  and from 30% to 31%.
- **Jobs on the nearest target turn into work.** Ended at once fell from 17.5%
  of the decisions to 4.9%: an idle event within half a second of the commands
  was then taken for a late one, and a target is chosen among those that
  exist.
- **Construction units' builds still end at once one time in eight**, mostly
  extractors and structures whose site the engine refused, which are then
  placed again.

### The whole-game model's orders

**Summary.** The bot plays `builder_v2` for 20 minutes past first contact
without errors, and every team keeps deciding until 20:00, but past the
opening only about half the decisions turn into work. In the first four
minutes 84% of the decisions are carried out; from minute 4 on, 44 to 51%,
with 31 to 38% left to BARb and 17 to 19% ending at once. Commanders',
construction units' and factories' orders are carried out 79 to 99% of the
time and are never left to BARb since a choice that cannot be given is drawn
again. Construction turrets and rezbots, whose answers are all jobs, make 69%
of the decisions: their jobs usually have nothing to do, and 62% of the
turrets' and 43% of the rezbots' decisions fall to BARb. The file of 221 MB is
read in 6.4 to 8.1 s, its arrays take 28.5 MB, and a decision 1.7 ms.

20 games of 20.5 minutes on Supreme Isthmus, seeds 1 to 10, 160 Reason8 teams
against stock BARb, the human-like limits off
([`evaluation.md`](evaluation.md#the-models-bot-with-and-without-the-limits)),
counted by `reason8 bot check --infolog` and summed over the teams:

| minutes | decisions | carried out | left to BARb | ended at once |
| ------- | --------: | ----------: | -----------: | ------------: |
| 0–4     |     5,533 |       83.8% |         9.4% |          6.8% |
| 4–8     |    23,209 |       51.3% |        30.9% |         17.8% |
| 8–12    |    39,169 |       45.8% |        37.5% |         16.8% |
| 12–16   |    39,644 |       44.1% |        36.9% |         18.9% |
| 16–20   |    30,854 |       43.5% |        38.2% |         18.2% |
| all     |   138,409 |       47.3% |        35.2% |         17.5% |

By kind of builder, over the 20 minutes:

| builder      | decisions | carried out | left to BARb | ended at once |
| ------------ | --------: | ----------: | -----------: | ------------: |
| commander    |     5,455 |       91.3% |         0.0% |          8.7% |
| construction |    24,855 |       79.4% |         0.0% |         20.6% |
| factory      |    12,450 |       99.3% |         0.0% |          0.7% |
| tower        |    40,867 |       29.8% |        61.8% |          8.4% |
| other        |    54,782 |       29.5% |        42.9% |         27.5% |

By kind of answer, the choices (a decision drawn again has several), those
that could not be given, ended at once and were carried out:

| answer          | chosen | not given | ended at once | carried out |
| --------------- | -----: | --------: | ------------: | ----------: |
| `assist`        | 26,596 |     5,982 |         3,362 |      17,248 |
| `reclaim`       | 28,119 |    13,517 |         7,258 |       7,344 |
| `repair`        | 29,017 |    18,990 |         2,740 |       7,270 |
| `resurrect`     | 16,519 |     3,690 |         6,874 |       5,955 |
| extractor       |  3,053 |       532 |           792 |       1,729 |
| factory         |    396 |         6 |           110 |         280 |
| other structure | 16,267 |        79 |         2,973 |      13,213 |
| unit            | 13,188 |       738 |            90 |      12,360 |

- **What does not turn into work is the jobs.** Of the 43,534 choices that
  could not be given, 42,179 were jobs with no target: `repair` (18,990),
  `reclaim` (13,517), `assist` (5,982) and `resurrect` (3,690). The rest were
  units not available (773), extractors with no free metal spot (532) and
  structures no BARb task builds (50).
- **Rezbots' reclaim and resurrect end at once.** 7,258 of 28,119 reclaims and
  6,874 of 16,519 resurrections ended within a second, as in the opening:
  BARb's reclaim task drops itself at the builder's first idle event, and why
  the rezbot is idle again so soon is still not known.
- **Construction units' orders end at once one time in five**: 2,973 of the
  16,267 other structures and 792 of the 3,053 extractors ended within a
  second. Why was not looked into.
- **Drawing again changes little in the totals.** In the 10.5-minute games
  with the limits off, decisions left to BARb went from 33.6% to 31.6% and
  carried out from 50.4% to 51.8%. The commander, construction units and
  factories were left to BARb in 4 to 9% of their decisions before and in none
  after; turrets went from 69.4% to 64.1% and rezbots from 46.7% to 48.3%:
  when every job of a turret has nothing to do, nothing is left to draw.
- **Assisting a build near the builder does not help.** A version whose
  `assist` first helped the structure under construction nearest to the
  builder, within 600, instead of BARb's choice (a factory that wants help,
  else guarding the closest one), built 83.6% (80.7–86.2%) of BARb's metal
  value at 10:00, against 83.3% (79.9–87.1%), in the same 10.5-minute games.
  In the two games of seed 1 the bot's construction units spent 46% of their
  build time helping others build, BARb's 30 to 36%, and a third of their
  build time went to units factories made, mostly more construction units and
  rezbots: what the model orders, not where `assist` goes. The version was not
  kept.
- In the games with the limits on (10.5 minutes, 20 games) the shares are
  those with the limits off: 52.5% carried out, 30.3% left to BARb, 17.1%
  ended at once.
- Every one of the 160 teams met the enemy before 20:00 and the model went on
  deciding; its orders ended at 20:00 for all of them. `reason8 bot check`
  passed for all 20 games: no script error, no command dropped.

#### Loading and deciding

| measure                                            |    `builder_v2` |    `builder_v1` |
| -------------------------------------------------- | --------------: | --------------: |
| file (MB)                                          |             221 |            73.5 |
| trees, nodes                                       | 48,900, 868,692 | 28,900, 489,020 |
| reading the file, in the game (s)                  |      6.4 to 8.1 |             2.8 |
| reading the file, `test_trees` (s)                 |             7.3 |             2.8 |
| the model's arrays (MB)                            |            28.5 |            13.7 |
| resident memory after reading, `test_trees` (MB)   |            59.5 |            24.7 |
| peak memory of `test_trees`, with the vectors (MB) |             296 |             146 |
| one decision, `test_trees` (ms)                    |             1.7 |             0.9 |
| peak memory of the 8v8 engine (MB)                 |           6,070 |           6,020 |

The first AI of the process reads the file while the game loads, the other
seven share it; reading it in the game is the time the library logs. A
decision walks all 48,900 trees: 1.7 ms, against 0.9 ms for `builder_v1`
measured the same way, both on a machine running two engines. In a 20-minute
8v8 game the eight Reason8 AIs make about 6,900 decisions, 12 s of evaluation
in all. The engine's peak memory is the mean over the 10.5-minute evaluation
games of each model with the limits off
([`evaluation.md`](evaluation.md#the-models-bot-with-and-without-the-limits)).

### The learned model's orders

**Summary.** The learned model plays: in 8v8 games every team's orders were
decided by it, 93% of them with skill and 86% without, the rest left to BARb
when BARb had no task for the order. The inputs the library computes are the
ones the decision table has: all 240 logged decisions of the game with
`builder_v1` and 190 of 191 with `builder_v1_no_skill` gave exactly the row
computed again from the state export. No script error, and every team kept the
action budget. Its metal income at 8:00 was 11.0 and 12.3. One finding held it
back: about half the model's orders ended at once, mostly `assist` and
extractors for the commander, and the builder was idle again within half a
second. That was how BARb's tasks carried the orders out, not the model; it is
fixed in [Orders that turn into work](#orders-that-turn-into-work), and these
games were played before.

10-minute 8v8 games on Supreme Isthmus, seed 1, Reason8 as Armada against
stock BARb as Cortex, one game per row, one at a time on a machine running six
other engines. Each game was played again with the state export for the check.
The model draws its orders at random, so one game per model shows how it
plays, not which of the two is better.

What came of the idle builders, the 8 teams together:

| outcome                                         | `builder_v1` | `builder_v1_no_skill` |
| ----------------------------------------------- | -----------: | --------------------: |
| needed an order                                 |          946 |                   753 |
| decided by the model and given to the builder   |          882 |                   650 |
| chosen by the model, but not carried out        |           64 |                   103 |
| left to BARb before a choice                    |            0 |                     0 |
| given, but the task ended unfinished            |          208 |                   161 |
| the same answer to the same builder within 1 s  |          443 |                   274 |
| orders BARb gave the builders left to it        |          159 |                   183 |
| decisions whose inputs were logged and compared |          240 |                   191 |
| of them, the same row as from the state export  |          240 |                   190 |

- No order was left to BARb before a choice: for every idle builder an answer
  it could carry out reached 10%. The orders not carried out were units not
  available to build (24 and 47), jobs BARb had no task for (`repair`,
  `reclaim`, `resurrect`: 33 and 53), and extractors with no metal spot left
  (7 and 3).
- The repeats: the task given for the order ends at once and the builder is
  idle again. With `builder_v1`, 218 of the 443 were `assist`, 102 an
  extractor and 35 a lab, 286 for commanders. Each repeat is an order of the
  bot, so it also counts in the model's order history.
- The one input that differed: an energy income of 364 against 365 in the
  export, at 7:56.
- The model's orders ended at first contact for 6 and 7 teams (from 2:07 to
  7:43) and at the end of the 8-minute window for the others.
  `reason8 bot check` passed for both games: no script error, no command
  dropped, and every team kept every window of the budget (the busiest
  5-minute window had 249 actions of 250).

The teams' economy from the state export, the mean of the 8 teams:

| game                  | metal income at 5:00 | at 8:00 | energy income at 8:00 | extractors at 8:00 | factories at 8:00 | units at 10:00 |
| --------------------- | -------------------: | ------: | --------------------: | -----------------: | ----------------: | -------------: |
| `builder_v1`          |                  7.9 |    11.0 |                   214 |                3.4 |               1.2 |             49 |
| `builder_v1_no_skill` |                  8.5 |    12.3 |                   354 |                3.2 |               1.1 |             43 |

Loading and deciding, with the 73 MB `builder_v1`:

| measure                                            | Linux | Windows |
| -------------------------------------------------- | ----: | ------: |
| reading the file, in the game (s)                  |   2.8 |         |
| reading the file, `test_trees` (s)                 |   4.1 |    14.6 |
| the model's arrays (MB)                            |  13.7 |    13.7 |
| resident memory after reading (MB)                 |    25 |         |
| peak memory of `test_trees`, with the vectors (MB) |   146 |         |
| one decision (ms)                                  |   1.7 |     1.9 |

The file is read once per process; the other seven AIs of a game share it.
Parsed whole by jsoncpp it took 1.9 GB, so the library parses the file without
its trees and then each tree alone. On Windows `test_trees.exe` read the file
over WSL's file share, which makes its time an upper bound; its memory is not
measured there. A decision walks all 28,900 trees and takes 1.7 ms, on a
machine running six other engines.

### Orders that turn into work

**Summary.** The model's orders now turn into work or are left to BARb once.
In an 8v8 game with `builder_v1`, 8% of the decisions ended at once, against
67% before; nearly every build order ends with the structure built. Most
orders that had ended at once were not ended at all: BARb asks the script for
a task while it reevaluates the task a builder is on, and the model was
consulted again each time, so a builder walking to its site got the same order
over and over. The model is now consulted only for an idle builder. More
decisions are left to BARb (37% against 5%): jobs with nothing to do, mostly
`repair` and `reclaim` by rezbots and turrets, held back for 30 s and then
left to BARb. The economy at 8:00 is stronger: 10.9 metal income against 9.4
before, 3.8 extractors against 2.9. One game each: a first look, not a
ranking.

What the orders that ended at once were, in the game before the change, from
the end of every order's task that the log now has:

`assist`, factories, other structures, extractors
: The builder was still on the task. BARb's `IBuilderTask::Reevaluate` asks
  the script for a task for a builder on its way to the site, and all the time
  for one guarding a factory; each call consulted the model, logged a
  decision, entered the order history and enqueued a new task nobody took. Of
  207 `assist` orders, 176 were such repeats, of 90 factories 83, of 211 other
  structures 101 and of 88 extractors 57. Labs chosen again while the first
  was being built came from the same cause.

Extractors
: Besides the repeats, 9 tasks ended unfinished within a second: the spot was
  in an ally's area, where BARb's extractor task drops itself, or taken.
  BARb's fallback could also give an energy, reclaim or converter task in
  place of an extractor.

Jobs
: `repair`, `reclaim` and `resurrect` often had no target near the builder (19
  of 39 not given). A construction turret's job went the way of a factory's
  order and was never given (17). A rezbot's reclaim often ends within a few
  frames: BARb's reclaim task drops itself at the builder's first idle event
  (`IReclaimTask::OnUnitIdle`); why the rezbot is idle again so soon is not
  known. Neither a single feature nor an area around the builder kept it
  reclaiming, so the bot keeps BARb's choice of target and holds the answer
  back.

What came of the idle builders, the 8 Reason8 teams together:

| outcome                                         | before | after |
| ----------------------------------------------- | -----: | ----: |
| decisions                                       |    682 |   446 |
| ended at once                                   |    458 |    34 |
| left to BARb                                    |     36 |   167 |
| of them, could not be given                     |     36 |   111 |
| of them, every likely answer held back          |      0 |    56 |
| orders carried out (in the order history)       |        |   245 |
| decisions whose inputs were logged and compared |    172 |   116 |
| of them, the same row as from the state export  |    172 |   116 |

By kind of answer, chosen / could not be given / ended at once:

| answer          |     before |    after |
| --------------- | ---------: | -------: |
| `assist`        | 207/13/174 |   69/8/3 |
| `reclaim`       |     20/9/6 | 62/36/12 |
| `repair`        |    12/12/0 |  53/53/0 |
| `resurrect`     |      7/2/2 | 48/14/13 |
| extractor       |    88/0/75 |   33/0/1 |
| factory         |    90/0/83 |    9/0/0 |
| other structure |  211/0/117 |   44/0/0 |
| unit            |     47/0/1 |   72/0/5 |

The teams' economy at 8:00 from the state export, the mean of the 8 Reason8
teams, and of the 8 stock BARb teams they played against:

| game                 | metal income | extractors | BARb's metal income | BARb's extractors |
| -------------------- | -----------: | ---------: | ------------------: | ----------------: |
| `builder_v1`, before |          9.4 |        2.9 |                14.3 |               4.8 |
| `builder_v1`, after  |         10.9 |        3.8 |                15.4 |               5.0 |

- 10-minute 8v8 games on Supreme Isthmus, seed 1, Reason8 as Armada against
  stock BARb as Cortex, played one at a time on a machine running six other
  engines; each game played again with the state export for the check. The
  model draws its orders at random, so the two model games went different
  ways: the second made more rezbots and turrets, whose jobs are most of what
  is left to BARb.
- The model's orders ended at first contact, from 3:04 to the end of the
  window before and from 1:25 after, so the economy at 8:00 is partly BARb's.
- After the change, every logged decision's inputs were the row computed again
  from the state export: the order history counts what was carried out the
  same way in the library and in the check.
- The extractors chosen all went to usual spots (32 of 32); BARb's spot was
  not needed.
- The lobby case, two teams of four on a map of 16 positions with the bots
  away from the positions, cannot be set up with `reason8 bot game`: the map
  list has no layout for two teams of four on Supreme Isthmus. The usual spots
  are now measured from the AI's own start, which is where the lobby game went
  wrong.

### The model's orders, with the stand-in

10-minute 8v8 games on Supreme Isthmus, seed 1, Reason8 as Armada against
stock BARb as Cortex, one at a time on a machine running six other engines,
each taking 2 to 3.5 minutes of wall time.

What came of the idle builders in a game with the model's orders, the 8 teams
together:

| outcome                                          | idle builders |
| ------------------------------------------------ | ------------: |
| needed an order                                  |           452 |
| decided by the model and given to the builder    |           409 |
| chosen by the model, but BARb had no task for it |            43 |
| left to BARb before a choice                     |             0 |
| given, but the task ended unfinished             |            41 |

- Of the 43 orders not given, 21 were `assist` with no factory to assist and
  22 `reclaim` for which BARb had no task (no feature in reach, or enough
  reclaim tasks already). No order was left to BARb before a choice: the
  stand-in always had an answer for the builder, one the builder could carry
  out and of at least 10%.
- The model decided 214 times for commanders, 163 for construction units, 44
  for factories and 31 for resurrection bots. The share decided by the model
  ranged from 73% to 98% per team.
- 35 of the 51 extractors went to a usual metal spot of the team's position,
  16 to BARb's when the position's usual spots were taken.
- The model's orders ended at first contact for 7 teams (from 2:26 to 5:57)
  and at the end of the window for one. `reason8 bot check` passed: no script
  error, and every governor sent all commands within the budget.

The stand-in draws its orders at random, so games differ: in an earlier game
with the same seed the model decided 168 of 205 orders, and no construction
unit was built before its orders ended, because the stand-in seldom orders a
factory (a lab is 6% of the commander's answers in its first minute).

The teams' economy as the live state logged it, the mean of the 8 teams. The
first game was played before the usual order of metal spots left out the
openings built away from their start; the second one after:

| game                      | metal income at 5:00 | at 8:00 | extractors at 8:00 | factories at 8:00 | units at 10:00 |
| ------------------------- | -------------------: | ------: | -----------------: | ----------------: | -------------: |
| the model's orders        |                  8.1 |    10.6 |                3.5 |               0.9 |             40 |
| the model's orders, after |                  7.4 |    10.8 |                3.2 |               1.0 |           49.5 |

*The stand-in plays a weak economy, as a table that knows nothing of the game
should: more wind, fewer extractors.*

### What failure looks like

Script error (one bad token in a script of ours, the retired `opening.as`)
: The log has the file, line and message
  (`opening.as (60, 25) : ERR : Unexpected token '<identifier>'`), then
  `Script: Fix compilation errors!`, and the AI is removed before the game
  starts. The team gives **no orders at all**. The game runs to the end and
  the engine exits with code 0. (Apex saw "near-stock behaviour" in this case
  on its own fork; on this engine the team does nothing.)

AI that cannot be loaded (we broke `interfaceVersion` in `AIInfo.lua` by accident)
: `Error: [FetchSkirmishAILibrary] unknown skirmish AI specified`. Same
  result: an idle team and exit code 0.

Stock BARb checked as if it were ours
: `reason8 bot check --ai BARb` fails, as it should: the model decided no
  order for its teams.

`reason8 bot check` reports all three as failures.

### Cost

5-minute game, Reason8 against BARb
: 30 to 36 s wall time with the machine to ourselves, of which about 22 s is
  loading; the simulation runs at about 50 times real time. 33 to 45 s when
  other jobs shared the machine. Peak memory 5.5 GB.

15-minute game
: 55 to 64 s wall time, 26 to 34 times real time, peak memory 5.6 GB.

Building the AI folder
: Under a second; 38 files, 8.5 MB, almost all of it the library. Our library
  takes 5 to 7 minutes to build the first time for an engine, seconds after a
  change to `ai/native`, and 2 GB of disk for the toolchain and the build
  tree; stripped, it is 8.3 MB.

### Command rate

Commands per minute, counted from the replay of a 15-minute game of the
retired opening table, before our library and its governor. This is BARb's own
behaviour: both sides run the same library, and after the opening the script
did nothing.

| Minute  | 1   | 2   | 3   | 4   | 5   | 8    | 10  | 13   | 15   |
| ------- | --- | --- | --- | --- | --- | ---- | --- | ---- | ---- |
| Reason8 | 46  | 74  | 80  | 223 | 669 | 1112 | 613 | 2558 | 925  |
| BARb    | 46  | 44  | 103 | 172 | 437 | 477  | 511 | 968  | 1150 |

The busiest single second had 77 commands (Reason8) and 49 (BARb). An earlier
15-minute game went higher: 3,239 commands in its last minute and 125 in one
second. In a 5-minute game most commands were `MOVE`, `WAIT` and `REMOVE`.

*This is far from a person's rate, and it comes from BARb's unit handling, not
from the opening: the opening itself was 5 build orders in the first minute.
The limits of [ADR 0004](../decisions/0004-play-under-human-like-limits.md)
cannot be met by scripts; they need a change in the library (see
[the governor](#a-command-governor)) or have to be accepted for the layers
BARb still plays.*

The opening table's own timing was not human-like either: each order was given
2 to 4 s after the previous structure was finished, one at a time. People
queue the first buildings at once. *So order times of the bot and of humans
cannot be compared directly; compare when things are started or finished.*

## Past the tables

Three pieces of planned work need more than a table fixed before the game:
models that decide from the game state
([ADR 0006](../decisions/0006-one-policy-decides-what-where-and-on-what.md)),
the action budget of
[ADR 0004](../decisions/0004-play-under-human-like-limits.md), and placement
and other things the scripts cannot see. We compared three routes for them.

Setup for everything measured here: engine `recoil_2026.09.03`, game
`Beyond All Reason test-32018-ad135b9`, Supreme Isthmus v2.1, Reason8 (Armada)
against stock BARb (Cortex), 5 game minutes (9,000 frames), one worker thread.
Each game took 73 to 100 s of wall time while other jobs shared the machine.

### A. Tables that branch on state

Read, not run.

What a table can branch on
: Whatever the scripts see (see
  [What a script can see and do](#what-a-script-can-see-and-do)): the frame,
  own metal and energy, how many of each unit the team has, game and team
  rules parameters (BAR publishes the metal spots there), BARb's sums of the
  enemy's threat and cost by role, and the map's average wind through the
  energy BARb expects from a wind generator.

What fits
: A decision tree or an n-gram whose context includes a few state buckets,
  such as income bands or "has a factory", exported like the opening table of
  the time. Tables have to stay strings decoded when used: 480 openings as
  nested script arrays took minutes to compile.

What cannot be done
: Anything that needs the current wind, the team's line of sight or a list of
  enemy units; any limit on the commands BARb's library sends; placement
  beyond "near this position" and "this metal spot".

*Covers part of the first need only. It costs nothing new to build or keep.*

### B. A bridge to a widget and another process

Measured with a stand-in for a model. One line added to `Main::AiUpdate`,
which BARb runs every 30 frames, sends the frame and the team's metal and
energy income with `ai.CallUI`. A user widget answers: it reads the wind,
writes the request to a file, and returns the reply that a Python process
wrote to another file after the previous call. The Python process polls every
0.5 ms. The widget, the script line and the process are not in the repo.

Calls
: 301 in 5 minutes, one per update, all answered by the widget in the same
  frame.

The outside process
: Answered 300 of 300 requests before the next call. The game ran at about 15
  times real time, so it had about 67 ms; in a real game it has a second.

Cost in the game
: The widget spent 0.19 ms per call on average, 2 ms at most, on reading and
  writing the files.

Files
: User widgets may read only under `LuaUI/` and write only under
  `LuaUI/Config/` and `LuaUI/Widgets/`. Our first try wrote to the write
  folder's root: the sandbox refused, the widget was removed at frame 0, and
  the AI got empty answers for the rest of the game without any script error.

What it sees
: The current wind, which scripts cannot read (0 at frame 0, 1.5 to 19 later).
  Otherwise what the hosting player sees: in our runs the host spectates, and
  `Spring.GetSpectatingState` gave a full view of the map. In a lobby game the
  widget runs on the computer of the player who added the AI, with that
  player's view, which is not the AI team's.

Hangs
: None in the two runs with a widget. One early run hung (see option 2).

Read in the game: `ai.CallRules` reaches only LuaRules gadgets, which live in
the game archive. User widgets are off when the host sets `allowuserwidgets`
to false or turns on anonymous mode. A player would install the AI folder, the
widget and the model's process, and start the process before the game.

*Covers the wind, but not the team's view, not the action budget and not
placement beyond what scripts already pass to BARb. Cheap to build; every
install has three parts, and the game can take the widget away.*

### C. Our own build of BARb's library

Measured. BAR's engine repository
([RecoilEngine](https://github.com/beyond-all-reason/RecoilEngine)) at tag
`2026.09.03` pins BARb as a git submodule: CircuitAI
([rlcevg/CircuitAI](https://github.com/rlcevg/CircuitAI)), commit `f4a6ca3` on
branch `barbarian`, two commits behind its head. The AI is built inside the
engine's CMake tree, which generates the C++ wrapper around the AI interface.
[`ai/native/build.sh`](../../ai/native/build.sh) does every step.

Toolchain
: This machine had no compiler and no root. GCC 13 (the version in BAR's own
  build image), CMake and Ninja came from conda-forge through `micromamba` in
  11 s. Configuring the engine tree needs DevIL and SDL2 even for the AI
  alone; BAR's prebuilt `spring-static-libs` and conda's SDL2 headers satisfy
  it, with the engine's own targets switched off.

Pinned downloads
: The script builds on Linux x86-64 only and stops elsewhere. Everything it
  downloads is checked before it runs: `micromamba` against a SHA-256 in the
  script, the 98 toolchain packages against the SHA-256 of each in
  [`ai/native/toolchain.lock`](../../ai/native/toolchain.lock), the engine and
  `spring-static-libs` against their commits, and for Windows the build image
  against its digest. The engine commit fixes the commit of every submodule,
  BARb included. Another engine tag needs its commit as an argument, and for
  Windows a look at the image digest its release used. To change the
  toolchain, create the environment from package names and write the lock
  again with `micromamba list --explicit --sha256`.

Build time
: 4 min 56 s of wall time on 4 cores (18 min of CPU) for the first build; 6
  min 50 s (23 min of CPU) for a clean rerun of the script with the governor.
  Peak memory 1 GB. A change to our own files rebuilds in seconds.

Result
: 8.3 MB after stripping (stock: 8.5 MB), with `libstdc++` linked in like
  stock. conda's default sysroot made it need glibc 2.38, where the engine
  needs 2.27; the script pins the glibc 2.17 sysroot.

Loads next to stock BARb
: Yes. Copied over the library of a `reason8 bot build` folder, it logged
  `Skirmish AI <Reason8-0.1>: 1.6.29`, the stock library's version, and played
  its opening: 27 of 30 commander steps and 13 factory units in 5 minutes, no
  script errors.

Another engine
: The same library, in a `Reason8` folder built from engine
  `recoil_2026.07.04`, loaded in that engine and played. The AI interface did
  not change in between.

Windows
: Built and played. BAR builds its Windows engine on Linux with MinGW GCC 13,
  in a public image (`ghcr.io/beyond-all-reason/recoil-build-amd64-windows`)
  that holds the toolchain, CMake 3.27, Ninja and BAR's Windows libraries. The
  engine pins the image by digest in `docker-build-v2/images_versions.sh`; at
  tag `2026.09.03` that is `sha256:3ba630ac…f058ef`, and the log of the
  release build of that tag shows it pulled exactly that digest.
  `build.sh --platform windows` runs the same image, by that digest, with
  rootless podman (or docker) and no network: the sources are cloned and
  checked on the host as for Linux, and the container builds the `BARb` target
  only. The first build took 6 min 6 s on four cores; the stripped
  `SkirmishAI.dll` is 7.0 MB (stock: 7.0 MB) and, like stock, needs only
  `KERNEL32.dll` and `msvcrt.dll`. The image cannot run Windows programs, so
  the budget's test is compiled with MinGW in it and run where Windows
  programs run (under WSL, as here). In the Windows engine
  (`spring-headless.exe`, started from WSL) it loaded as `Reason8`, logged the
  engine it was built for and played: two 1v1 and six 8v8 games against stock
  BARb, every governor within the budget with no command lost
  ([`evaluation.md`](evaluation.md#on-windows)).

#### A command governor

Every command the library sends goes through one function. The engine hands
the AI a table of callbacks (`SSkirmishAICallback`) in `init` in
`src/AIExport.cpp`. BARb gives unit orders through `CCircuitUnit::Cmd*` (245
call sites) and a few direct calls to the C++ wrapper; all of them end in the
table's `Engine_handleCommand`, and only debug drawing calls the table itself.
The governor ([`ai/native`](../../ai/native)) copies the table, replaces that
one pointer, and counts each unit command the way
`reason8.analysis.apm.ActionCounter` counts a player's: at most one action a
frame, and a command counts only if its unit got no command in the 7 frames
before. In `cap` mode it drops a command that would go over any window of the
30-40 band's budget. A spike setting (`REASON8_GOVERNOR=count` or `cap`)
switches it on; it is off otherwise. It is three added lines in BARb's code
and two new files of about 200 lines.

The governor's counts and the replay's, for the Reason8 team. Two seeds, each
played counting and capped; the opening script drew a different opening (of
the position's five) in each game.

| Game           | Opening |  Sent | Actions | Dropped | Replay: commands | Replay: actions | Most in 1 s | 10 s | 60 s |
| -------------- | ------: | ----: | ------: | ------: | ---------------: | --------------: | ----------: | ---: | ---: |
| seed 1, count  |       2 | 1,565 |     969 |       0 |            1,562 |             946 |          11 |   74 |  345 |
| seed 1, cap    |       3 |   445 |     250 |     377 |              445 |             244 |           8 |   41 |   91 |
| seed 11, count |       2 | 1,410 |     797 |       0 |            1,399 |             776 |          10 |   53 |  262 |
| seed 11, cap   |       4 |   526 |     250 |     387 |              526 |             247 |           7 |   39 |   91 |

"Sent" is what reached the engine; the last three columns are from the replay
(the budget allows 11, 50 and 90).

- **The counts agree with the replay.** Every command the capped governor let
  through is in the replay, and its action count is within 3% of the replay's.
  The replay saw 91 actions in one 60-second window against a cap of 90.
- **The cap holds and costs half of BARb's commands.** Each capped game used
  its whole 5-minute budget of 250 actions, and 45% of the commands BARb sent
  were dropped, all from minute 3 on and most in minutes 4 and 5. Uncapped,
  the Reason8 team took up to 345 actions in a minute.
- **Stock BARb on the other side** took 541 actions in the first counted game:
  by this count it is over a strong player's budget on its own.
- **Effect on play: not known.** No game had script errors. The capped games
  drew late-factory openings (3 and 4) and the counting ones the factory-first
  opening 2, so the openings, not the cap, explain most of the difference in
  what was built. In the seed 1 capped game, the factory was lost at 4:38.

Read in the source: a dropped command returns success, because CircuitAI
treats an error as a broken unit. BARb then believes the unit has its order; a
unit that was idle gets no new idle event and may wait until a task times out.
*Dropping proves the budget can be enforced underneath BARb, not that BARb
plays well under it; the governor has to defer commands, or BARb's tasks have
to plan within the budget.* The governor now defers
([Our BARb library](#our-barb-library),
[`command-governor.md`](../research/command-governor.md)); the measurements
above are of the spike that dropped.

#### What a model could use and how it would run

Read from the AI interface (`rts/ExternalAI/Interface/SSkirmishAICallback.h`)
and CircuitAI:

State
: The current wind (`Map_getCurWind`) as well as its range; the team's line of
  sight, air sight and radar maps; enemy units in line of sight or radar, as
  the engine allows without cheats; every unit's command queue; game, team and
  unit rules parameters; and what CircuitAI already keeps: metal spots, the
  threat map, terrain and pathing.

Running a model
: Tables loaded from a data file at start: the library already contains a JSON
  reader (`jsoncpp`), so the export stays data. A runtime such as ONNX Runtime
  is one more library per platform in the AI folder; not tried. A socket to
  another process is possible in native code, but players would have to
  install and start that process.

What has to be rebuilt
: The library for every engine release, from the engine's BARb commit with our
  changes carried over, for Linux and Windows. The scripts still come from the
  game: a game whose scripts call something our library lacks fails to compile
  them, and the team stands still (`reason8 bot check` reports it).

*Covers all three needs. The cost is a fork of CircuitAI to keep current with
each engine release and a build for two platforms.*

### Comparison

A. Tables that branch on state
: *Measured:* nothing new; the scripts' reach was read from the bindings.
  *Needs:* state in part (resources, units, average wind); no budget; no new
  placement. *Build:* nothing new. *Keep working:* as today, rebuilt per
  engine and game. *Install:* one folder.

B. Bridge to a widget and a process
: *Measured:* calls, an outside answer within one update, the widget's cost,
  the file sandbox. *Needs:* adds the current wind, with the host's view
  instead of the team's; no budget; no new placement. *Build:* small, in Lua
  and Python. *Keep working:* follows BAR's widget sandbox, which changed
  since the first measurement. *Install:* folder, widget and process; the host
  can switch widgets off.

C. Own build of the library
: *Measured:* build for Linux and Windows, load next to stock BARb, the
  governor counting and capping, the library in an older engine. *Needs:* all
  three. *Build:* a toolchain and 5 to 7 minutes per platform. *Keep working:*
  a fork rebased for each engine release, two platforms. *Install:* one
  folder, as today.

### Recommendation

Build the library ourselves (C) and keep the scripts and their tables on top
of it; the hooks of the time, those of the opening table, needed no change. Do
not use the bridge (B) for play. Tables that branch on state (A) stay useful
for anything the scripts can see, in either library.

Done since: the governor defers commands over the budget instead of dropping
them, `reason8 bot build` installs our library, and the scripts read the
current wind, the team's economy and its standing units
([Our BARb library](#our-barb-library)), for Linux and Windows, and CI builds
both.

## What we learned that the next step needs

1. **Check every run.** Nothing fails loudly. Use the log and the replay.
2. **An order is not a build.** BARb sometimes sends a factory order twice (3
   of 11 games in both versions). The check on orders cannot tell a re-sent
   order from a second unit; the check on what was built can. Judge a build
   order by what was built.
3. **Games are not repeatable.** With the same seed, stock BARb as Cortex
   opened with four wind generators and a bot lab in one game, and with three
   solar collectors and a vehicle plant in another. BARb seeds its own random
   numbers from the clock. Evaluation needs several games per setting.
4. **Placement is shared.** The model's extractors go on the next free spot of
   those the position's players usually take. Other structures are built next
   to the builder, and BARb picks the exact site.
5. **The parser's `kind` is wrong for AI factories.** An AI's factory orders
   carry a position, so `reason8.replays.replay` labels them `structure`. Tell
   factories from the builder's id, as `reason8 bot check` does.
6. **Use a timeout.** One run never finished (see option 2).
7. **The replaced scripts follow the game.** When BAR changes `builder.as`,
   `factory.as` or `main.as`, the build stops and the hook lines have to be
   carried over.

## Installing it in a real game

Reason8 has played real-time lobby (skirmish) games in the Windows BAR client:
three 4v4 games, two on Supreme Isthmus and one on All That Glitters, of 30 to
50 minutes, with Reason8 bots as allies and opponents of a human player next
to stock BARb. They were played with the retired opening table: our library
loaded, the action budget held, the openings were played and BARb took over
after them. The games also showed bugs that were fixed or filed: a commander
waiting on a step, openings built at another position, and a second factory
from BARb. The model's bot has not played a lobby game yet.

How it is installed and checked:

- `reason8 bot build` writes into a separate folder, never into the real
  install: `--data-dir` and `--skirmish-dir` point at a test copy of the
  game's data, with the same engine and game version as the install. The built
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

- Legion and Rosetta (only Supreme Isthmus and All That Glitters were played),
  and more than a few lobby games.
- A model that runs during the game. The bridge and our own library were
  measured with a stand-in, not with a model.
- Our library in a lobby game on Linux: only the Windows client was played.
- The command budget in a game played in real time: in headless games the
  replay records the bot's commands up to a second late, so only the
  governor's own log shows the budget exactly
  ([`command-governor.md`](../research/command-governor.md#the-replay-as-a-check)).
- Saving and loading a game in the middle.
- Human command rates to compare with; only BARb's were measured.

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
