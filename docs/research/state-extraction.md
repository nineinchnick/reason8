# Recovering game state by re-running replays

## Summary

**Go.** Running a replay again in a headless engine plays back the same game,
faster than real time, so the state a replay leaves out (units, positions,
resources, what each team saw) can be recovered for training. The re-run is
exact: no desync warnings, the same winner and length as recorded, and
byte-identical output across runs. A spectator widget writes the state, and
its reclaim and sight lines agree with the game's own counts and with each
other where they can be checked. The cost is what limits it in big games: a
1v1 replay plays 48 times faster than real time (80 to 100 replays an hour per
core), an 8v8 only 3.8 times (5 to 8), and every engine needs about 5 GB of
RAM, which caps how many run at once. Only the exact engine and game version
reproduce a game, and a wrong game version gives no error, just wrong state.
The answers per question, with the numbers, are in sections 1 to 6.

State format 8 adds the attacker of every damage, the health of structures,
every unit's position each second, builders' queues and the overflow between
allies, and plays games to their end. On a trial of 47 whole games it held
every check, and a whole game cost 2.1 times its first 20 minutes and 5.2 MB
of tables
([format 8](#damage-health-positions-queues-and-whole-games-format-8)).

What to use: re-simulate each replay with the engine and game version named in
its header, reject any run with a desync warning, and play 8v8 games only for
the part being learned
([ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md);
in bulk on spot instances,
[ADR 0013](../decisions/0013-re-simulate-in-bulk-on-spot-instances.md)).
[Section 4](#4-state-snapshots) describes the state files and tables the
widget writes, in state format 8, and [section 7](#7-the-budget) the cost.

A replay records **commands**, not the world. To know what the game looked
like at minute 7 (units, positions, resources) the replay has to run through
the engine again while a widget writes the state down. This document measures
how well that works.

## How it works

```mermaid
flowchart LR
    replay[("replay (.sdfz)")]
    engine["spring-headless<br/>engine, game version and<br/>map of the recording"]
    widget["reason8_state_export.lua<br/>spectator: sees everything,<br/>gives no orders"]
    jsonl[("state file (.jsonl.gz)<br/>one line per snapshot<br/>or event")]
    tables[("Parquet tables<br/>next to it")]
    replay --> engine
    engine -- "units, resources, events" --> widget
    widget --> jsonl
    jsonl -- "reason8 headless tables" --> tables
```

The idea comes from Apex (`apexearth/bar-ai`: `tools/replay_extract.py` and
`barai_replay_export.lua`). Apex's widget logs events (builds, deaths, damage,
resource waste) to the engine log. Ours adds full snapshots, writes to its own
file, and does not write player names. We ran Apex's widget too, unchanged, on
the same 1v1 replay: it works on the current game, costs the same time, and
wrote 949 event lines (134 KB, 24 KB gzipped).

### Tools

All in `reason8/headless/`, run as `reason8 headless <command>`. Paths are
arguments; nothing is committed from `data/`.

`setup`
: Downloads engine, game version and map into one data dir. `--replay X.sdfz`
  fetches what X needs

`run`
: Runs a start script or plays a replay in its own write dir; prints time,
  speed, memory, desyncs

`batch`
: Plays many replays, several engines at once: fetches what each needs, keeps
  the state as `date=<day>/<replay name>.jsonl.gz` with its Parquet tables
  next to it, skips the ones already done

`list`
: Writes the replay list of a batch from a sample, in parts for several
  machines, leaving out the games already played (`batch_list.py`)

`state`
: Reads a state file; prints sizes and counts, and the first finished builds
  per team

`tables`
: Converts state files to Parquet tables (`tables.py`); with `--check`
  compares the units rebuilt from the events with every snapshot
  (`standing.py`) and checks features, reclaim and work (`features.py`) and
  sight and radar (`visibility.py`)

`widgets/reason8_state_export.lua`
: The widget that writes the state file

`startscripts/barb_vs_barb.txt`, `startscripts/ai_vs_ai.txt`
: start script templates: BARb against BARb, and any two AIs

`reason8 header` (in `reason8/replays/sdfz.py`) reads a replay's header:
engine version, game version, map, length.

```sh
# fetch what a replay needs (engine, game version, map)
uv run reason8 headless setup --data-dir data/bar \
    --replay data/replays/date=D/X.sdfz
# play it and keep the state
uv run reason8 headless run --data-dir data/bar --threads 1 --snapshots \
    --out X.jsonl data/replays/date=D/X.sdfz
uv run reason8 headless state X.jsonl --builds
# tables for the state files of a date range (those written before, too)
uv run reason8 headless tables --state-dir data/state --since 2026-11-01
# the first 12 game minutes of many replays, 4 engines at once
uv run reason8 headless batch --data-dir data/bar --out-dir data/state \
    --jobs 4 --max-frame 21600 data/replays/date=D/A.sdfz data/replays/date=D/B.sdfz

# an AI vs AI game at full speed, 10 game minutes
uv run reason8 headless run --data-dir data/bar --threads 1 \
    --var "MAP=Supreme Isthmus v2.1" \
    --var "GAME=Beyond All Reason test-32018-ad135b9" \
    --var SEED=1 --var FRAMES=18000 \
    reason8/headless/startscripts/barb_vs_barb.txt
```

`reason8 headless run` exits non-zero when the engine fails, times out, or
reports a desync.

## Test setup

- Machine: Intel i9-13900F (8 fast + 16 slow cores, 32 threads), 31 GB RAM,
  Linux under WSL2. Other engines on the same machine slow a run down by up to
  60% (section 5), so the "alone" numbers were taken with no other engine
  running, unless noted.
- Engine: prebuilt Recoil releases from GitHub (`spring-headless`), mainly
  2026.09.03.
- Replays: 6 public human replays (three 1v1, three 8v8) from November,
  September and June 2026, on engines 2026.09.03, 2026.09.02, 2026.07.04 and
  2025.06.24.
- How measured: wall time with a monotonic clock around the engine process;
  CPU time and peak memory from `wait4` (what the kernel charged the process);
  frames and load time from the timestamps in the engine log. "Speed" is game
  time divided by simulation wall time, without loading. All of it is printed
  by `reason8 headless run`.

## 1. Running faster than real time

By default a headless game runs at real time: 1,800 frames (1 game minute)
took 60 s.

These settings change that:

AI vs AI game (a start script)
: `MinSpeed=100; MaxSpeed=100;` in `[MODOPTIONS]`. The server then starts at
  speed 100

Replay
: The replay's own script wins, so a widget sends `setmaxspeed 100` and
  `setminspeed 100`

Both
: `WorkerThreadCount = 1` in `springsettings.cfg`

Speed 100 is only a cap; the engine runs as fast as the CPU allows.

The thread setting matters more than expected. By default the engine starts 16
worker threads here. They mostly wait for each other. BARb vs BARb, Supreme
Isthmus, 10 game minutes, speed 100:

| WorkerThreadCount | Simulation time | Speed | Cores used | Peak RAM |
| ----------------- | --------------- | ----- | ---------- | -------- |
| default (16)      | 58.3 s          | 10x   | 3.0        | 5.7 GB   |
| 8                 | 25.7 s          | 23x   | 2.1        | 5.6 GB   |
| 4                 | 16.4 s          | 37x   | 1.8        | 5.5 GB   |
| 2                 | 14.6 s          | 41x   | 1.5        | 5.5 GB   |
| 1                 | 13.6 s          | 44x   | 1.1        | 5.4 GB   |

One thread is 4 times faster than the default and uses a third of the CPU. In
a big game more threads help a little, at double the CPU: the 8v8 replay below
took 402 s with 1 thread (1.0 core) and 325 s with 4 threads (2.0 cores).
**Use 1 thread per engine and run more engines.**

Loading is not affected by the speed setting: 16 to 21 s per run with 1 thread
(10 s with 16 threads).

## 2. Playing back human replays

All with 1 thread, speed 100, snapshots every 5 s. Players are not named here
on purpose.

| Replay               | Engine     | Game length | Load | Simulation | Speed | Wall  | Peak RAM | Most units | Desyncs |
| -------------------- | ---------- | ----------- | ---- | ---------- | ----- | ----- | -------- | ---------- | ------- |
| 1v1, Canis River     | 2026.09.03 | 12.9 min    | 17 s | 16 s       | 48x   | 37 s  | 4.7 GB   | 336        | 0       |
| 1v1, Canis River     | 2026.09.03 | 14.3 min    | 17 s | 20 s       | 43x   | 40 s  | 4.7 GB   | 309        | 0       |
| 1v1, Avalanche       | 2026.09.02 | 14.0 min    | 14 s | 13 s       | 67x   | 30 s  | 4.5 GB   | 140        | 0       |
| 8v8, Supreme Isthmus | 2026.09.03 | 25.7 min    | 21 s | 402 s      | 3.8x  | 427 s | 5.7 GB   | 4,735      | 0       |
| 8v8, Supreme Isthmus | 2026.07.04 | 21.1 min    | 37 s | 270 s      | 4.7x  | 311 s | 6.1 GB   | 3,035      | 0       |
| 8v8, Supreme Isthmus | 2025.06.24 | 20.7 min    | 45 s | 312 s      | 4.0x  | 361 s | 5.7 GB   | 3,263      | 0       |

The last two rows ran next to other engines, so they are somewhat slower than
they would be alone (see section 5).

Speed drops as the game fills with units. Game minutes per wall minute, in
5-minute steps:

| Game minutes | 1v1 (336 units at most) | 8v8 (4,735 units at most) |
| ------------ | ----------------------- | ------------------------- |
| 0 to 5       | 78x                     | 23x                       |
| 5 to 10      | 49x                     | 9.5x                      |
| 10 to 15     | 31x                     | 4.7x                      |
| 15 to 20     |                         | 2.8x                      |
| 20 to 25     |                         | 1.8x                      |

So the first 10 minutes of an 8v8 cost 44 s of simulation, and the last 5
minutes cost 165 s. A 40-minute 8v8 will run close to real time at the end. To
learn only part of a game, stop early with `--max-frame`.

BAR's own 250 UI widgets also load in headless mode. Switching them all off
made the 1v1 16% faster (16.3 s to 13.7 s) and made no clear difference for
the 8v8. Not worth the trouble.

### Is the re-run really the same game?

Three checks, all passed:

1. **The engine's own check.** While a replay plays, the engine compares its
   state checksum with the checksums the original players sent, every 60
   frames, and logs `[DESYNC WARNING]` on a mismatch. Every correct run had 0
   warnings; every wrong-version run below had hundreds.
   `reason8 headless run` counts them and fails the run.
2. **Same result as recorded.** For all six replays the winning side matches
   the public replay API (`api.bar-rts.com/replays/<id>`), and the game-over
   frame is within 1 second of the API's duration.
3. **Deterministic.** The state file of the same replay is byte-identical
   across runs, with 1 or 4 threads, and with BAR's widgets on or off.

## 3. Version matching

Replay from engine 2026.09.02 on engine 2026.09.03
: Exit code 21 in under 1 s:
  `demo-file ... corrupt or created by a different Spring version, expected "2026.09.02"`

Same, forced with `DisableDemoVersionCheck = 1`
: Plays. First desync at frame 4,020 (2.2 min), 414 warnings. "Ends" at 9.1
  min with the **wrong winner** (real: 14.0 min)

Same replay on engine 2026.09.02
: Correct: 0 desyncs, right winner, right length

Game version 2 days newer than the replay's
: No error, exit code 0. First desync at frame 3,660 (2.0 min), 2,582
  warnings, different unit counts

Game version 2 months older than the replay's
: No error, exit code 0. Desync from frame 0; almost nothing gets built (3
  units at most, real: 309)

Game version not installed
: Exit code 21:
  `Dependent archive "beyond all reason test-31992-e7a6cff" ... not found`

Map not installed
: Exit code 21: `Dependent archive "canis river v1.4" ... not found`

Notes on the game version tests: the engine takes the game name from the
replay itself, so the wrong version cannot be loaded by accident. To test it
we rewrote the name inside a copy of the replay. Editing only the header's
script has no effect; the name the engine uses is in the first packet of the
command stream.

**Verdict: confirmed. A replay only plays back correctly on the exact engine
version and exact game version it was recorded on.** Even a patch release of
the engine (2026.09.02 to 2026.09.03) and a game version 2 days apart desync
within about 2 minutes. A wrong engine is caught by the engine. A wrong game
version is not: the only sign is the desync warnings, so the pipeline must
treat any desync as a failed replay.

One more trap: in older game versions (seen with one from June 2026; one from
September 2026 was fine) a new user widget is not switched on by itself in a
replay, even with `enabled = true`. Without the widget nothing sets the speed,
and the replay runs at real time, writing nothing. `reason8 headless run`
therefore writes `LuaUI/Config/BYAR.lua` with the widget switched on.

## 4. State snapshots

The widget (`reason8/headless/widgets/reason8_state_export.lua`) is unsynced,
watches as a full-view spectator, and writes JSON lines to
`LuaUI/Config/reason8_state.jsonl` in the run's write dir. That folder is one
of the two that BAR allows a user widget to write to.

Format 8 (the `v` of the header) writes these lines:

`header`
: *When:* once
: *Content:* game, map, engine, map size, the map's wind range and tidal
  strength, teams (number, ally team, AI or not, side), unit type id to name,
  the types that cannot move (`static`), the types whose work is sampled
  (`builders`), how often resource, snapshot and work lines come, whether
  sight and radar are written, and every unit type as the game loaded it
  (`loaded`: build power, the types it can build, and whether it can move,
  assist, repair, reclaim and resurrect); from format 8 how often damage,
  health and positions are written, which units the positions are of, whether
  queues are written, and the game's rule of which features each team sees
  (`feature_visibility`)

`r`
: *When:* every second (30 frames)
: *Content:* the wind strength at that moment; per team: metal and energy
  (stored, storage, income, expense), and from format 8 what the team sent to
  and received from other teams and wasted with full storage in the last
  second, as the engine counts it (`Spring.GetTeamResources`; sent and
  received count shares by hand and the overflow of full storage into
  allies'), what its spending asked for (pull: more than the expense when it
  stalls), its share levels, and what its metal makers can convert and convert
  now (the game's `mmCapacity` and `mmUse`)

`s`
: *When:* every 5 game seconds
: *Content:* per unit that can move or is still being built: id, type, team,
  x, z, health %, build %. Finished buildings and units that are dying are
  left out

`created`
: *When:* unit placed
: *Content:* frame, unit, type, team, position, builder; for a resurrected
  unit the feature it came from

`finished`
: *When:* unit completed
: *Content:* frame, unit, type, team, position

`destroyed`
: *When:* unit died
: *Content:* frame, unit, type, team, position, whether it was finished,
  attacker's team, the attacking unit, the engine's weapon number (negative:
  no weapon, such as a crash) and whether the attacker reclaimed it

`given`
: *When:* unit changed team
: *Content:* frame, unit, type, new team, old team

`idle`
: *When:* a factory or builder ran out of orders
: *Content:* frame, unit, type, team, position

`hit`
: *When:* a unit is damaged by a given enemy team for the first time
: *Content:* frame, unit, type, team, position, the attacking unit, its type
  and team, the damage, whether it paralyses

`damage`
: *When:* every second in which one team damaged units of an enemy team
: *Content:* frame, damaged team, attacking team, number of hits, damage

`fdef`
: *When:* before the first feature of a type
: *Content:* feature type id, name, metal, energy, reclaim time

`fcreated`
: *When:* a feature with metal or energy appears; the map's own when the
  widget starts
: *Content:* frame, feature, type, position, metal, energy, for a wreck the
  unit type it can be resurrected as

`fdestroyed`
: *When:* such a feature goes
: *Content:* frame, feature, metal and energy left, reclaim left (0: reclaimed
  away)

`reclaim`
: *When:* a team stops reclaiming a feature, the feature goes, or the game
  ends
: *Content:* frame, feature, team, first frame, metal and energy taken

`work`
: *When:* every 5 frames, for each builder whose work changed
: *Content:* frame, builder, team, task (build, repair, reclaim, resurrect,
  capture, restore, none), the unit or feature worked on

`los`, `radar`
: *When:* an enemy unit enters or leaves an ally team's sight or radar
: *Content:* frame, unit, the ally team, in or out, position

`dmg` (format 8)
: *When:* every second in which a unit was damaged
: *Content:* per damaged unit and attacker: both units' ids, types and teams,
  hits, damage and paralysis. Attacker -1 when the engine no longer knows it.
  Friendly damage too; damage to the neutral team is left out

`hp` (format 8)
: *When:* every second, for a finished structure whose health changed: from a
  hit until it is full again or destroyed
: *Content:* frame, unit, health %. A structure without a line is at full
  health

`p` (format 8)
: *When:* every second, but on snapshot frames
: *Content:* every finished unit that can move: id, x, z, health %

`q` (format 8)
: *When:* at the end of a frame in which a builder (not a factory) got an
  order, finished one or went idle, and its queue changed
: *Content:* frame, builder, team, and the queue: every order (command id, for
  a build order minus the unit type id, and its parameters), or how many
  orders were taken off its front and which were added at its end, or its
  first order alone when only that changed (the engine rewrites the order it
  carries out: a move's next point, the target of an area reclaim)

`aq` (format 8)
: *When:* as `q`, for finished units that can move and do not build
: *Content:* as `q`

`us` (format 8)
: *When:* every second, for the finished units whose state changed
: *Content:* unit, fire state, move state, cloaked, switched on, paralysed,
  the unit carrying it

`tgt` (format 8)
: *When:* every second, for the armed finished units whose first weapon's
  target changed
: *Content:* unit, what it aims at (nothing, a unit, the ground, a
  projectile), the unit aimed at, whether the player chose it

`cov` (format 8)
: *When:* every 5 seconds, once per ally team
: *Content:* the squares of a grid of 64 over the map's longer side that the
  ally team has in sight and on radar, sampled at their middles, as hex bit
  strings

`stock` (format 8)
: *When:* every second, for the units that stockpile whose stock changed
: *Content:* unit, missiles stockpiled and queued (nuke and anti-nuke silos)

`stats` (format 8)
: *When:* at the end, once per team
: *Content:* the engine's team statistics, every 15 s of the game: metal and
  energy used, produced, wasted, sent and received, damage dealt and received,
  units produced, lost, given, taken, captured and killed

`end`
: *When:* game over or last frame
: *Content:* frame, reason, winning ally teams, how the attackers were told
  (below), when in the frame resources and snapshots were taken, each team's
  reclaim as the game counts it (only newer game versions count it: seen in
  `test-31836` and `test-32018`, not in `test-30903` or older), and how many
  sight and radar call-ins the widget could not put down to one ally team

Resource and snapshot lines are written in `GameFramePost`, after everything
the frame did, so a line of frame F shows the world after the unit lines up to
frame F (`"sampled":"frame_end"`). An engine without that call-in gets them at
the start of the frame (`"frame_start"`); every engine we use has it.

Format 7 had the same lines without those of format 8 and the new fields of
the header and `r`. Format 6 had them without sight and radar and the new
fields of the header and `end`. Format 5 had them without the features,
reclaim and work and the new fields of `created`, `destroyed`, the header and
`end`. Up to format 4 the snapshot held the wind and the resources too, listed
every unit, and was written in `GameFrame`, at the start of its frame (formats
2 to 4 add the `hit` and `damage` lines and the wind, the exact attacker, and
`idle`). `read_records()` in `state.py` reads every format the same way: the
snapshots of format 5 come back whole, with the wind and resources of the same
frame and the finished buildings rebuilt from the unit lines (health unknown).

The `finished` lines are the **finished builds**: what was actually built and
when, not just what was ordered. `reason8 headless state --builds` prints them
per team.

Unit type ids change between game versions, which is why every file carries
its own id-to-name table.

The `hit` and `damage` lines are what [`first-contact.md`](first-contact.md)
is measured from. BAR's widget handler passes a widget only the first five
arguments of `UnitDamaged` (unit, type, team, damage, paralyzer), not the
attacker, so the widget asks the engine instead: `Spring.GetUnitLastAttacker`
returns the unit that last damaged a unit, in every game version and without
access to the handler (`"attackers":"last_attacker"` in the `end` line).
Damage with no attacker (wreckage, fire, terrain) is left out.

Checked on two Supreme Isthmus 8v8 replays, first 6 game minutes:

- `test-30868`, where a widget can still wrap the handler and read the real
  attacker: `GetUnitLastAttacker` named the same unit in 1,457 of 1,497 damage
  events (97.3%). In the other 40 it named an earlier attacker of the same
  unit, or none; the function doesn't say when the attack happened, so a hit
  without an attacker of its own can be put down to the previous one. A unit's
  first hit, which is what first contact uses, is not affected.
- `test-31986`, where the handler is closed to user widgets: the call-in gave
  no attacker in any of 400 damage events, and `GetUnitLastAttacker` gave one,
  always an enemy unit, in 394.

Older state files (format 2) used two other ways: wrapping the handler
(`"attackers":"attacker"`, exact) and, in game versions from `test-31820`
where that is no longer allowed, the nearest enemy unit within 1,300 map units
(`"attackers":"nearest"`, a guess). How well the guess agrees with the real
attacker is measured in [`first-contact.md`](first-contact.md).

### Size per game

Snapshots cost little time: a 1v1 took about 15 s without them, 16.3 s with a
snapshot every 5 s and 19.1 s every 1 s, whose file is 4.5 times as big. The
first 10 minutes of an 8v8 game in format 7 are 3.3 MB of JSON lines, 643 KB
gzipped and 403 KB of tables
([cost against format 6](#cost-against-format-6)). For comparison an 8v8
replay is about 3 MB.

### The tables

The state is joined with every order of every player: what stood on the map
and what the team had at that frame. A Lua widget can only write text, so the
JSON lines are converted to Parquet tables after the run
(`reason8 headless tables`, run by `batch` and the evaluation games). A state
file `<name>.jsonl.gz` gets one file per table next to it,
`<name>.<table>.parquet`, in the date partition of the replay:

`game`
: one row: format, versions, map, wind range, intervals, teams, unit types
  (with `static`, and from format 7 as loaded: build power, build options,
  what they can do), last frame, how the game ended

`resources`
: per team and resource line: metal and energy (stored, storage, income,
  expense), wind. Sorted by team and frame

`events`
: units created (with builder), finished, destroyed (finished or not, by which
  team), given (from which team), gone idle; with position. In the order the
  engine reported them

`units`
: snapshot units with position, health and build progress. Sorted by unit and
  frame

`hits`
: first hit of a unit by each enemy team, with the attacker

`damage`
: hits and damage per damaged and attacking team, per second

`features` (format 6)
: one row per reclaimable feature: type, position, metal and energy when it
  appeared, resurrect type, when it went, what it had left and how it went
  (reclaimed, resurrected, destroyed)

`reclaim` (format 6)
: metal and energy per feature, team and stretch of reclaiming it

`work` (format 6)
: builders' work changes. Sorted by builder and frame

`visibility` (format 7)
: an enemy unit entering or leaving an ally team's sight or radar, with
  position. Sorted by unit and frame

`unit_damage` (format 8)
: damage per damaged unit, attacker and second, with both units' types and
  teams

`health` (format 8)
: a finished structure's health each second in which it changed. Sorted by
  unit and frame

`positions` (format 8)
: every finished unit that can move, every second but on snapshot frames, with
  position and health. Sorted by unit and frame

`queues` (format 8)
: a builder's queue each time it changed: the whole queue (`set`), orders
  taken off its front and added at its end (`drop`), or its first order
  (`head`); `tables.expand_queues()` gives the whole queue of every row.
  Sorted by builder and frame

`army_queues` (format 8)
: the queues of army units, as `queues`. Sorted by unit and frame

`unit_states` (format 8)
: units' fire and move states, cloak, being on, being paralysed and carrier,
  when changed. Sorted by unit and frame

`targets` (format 8)
: what each armed unit's first weapon aims at, when changed. Sorted by unit
  and frame

`coverage` (format 8)
: per ally team every 5 s, the grid squares in sight and on radar

`stockpiles` (format 8)
: silos' stockpiled and queued missiles, when changed

`team_stats` (format 8)
: the engine's statistics per team, every 15 s

Unit types are names, dictionary-encoded, so tables of different game versions
can be read together; teams are 16-bit, frames, ids and positions 32-bit
integers, money and damage 32-bit floats; zstd level 19. Sorting the units by
unit and frame instead of frame and unit makes that table a quarter smaller (a
unit's rows repeat each other's values), and level 19 instead of 9 makes all
tables 13% smaller; writing a game's tables takes 0.07 s. `tables.scan()`
reads one table of many games as a lazy Polars frame, by date range;
`read_records()` reads a game's tables as if they were its JSON lines (with
the units of a snapshot sorted by id). Games written before format 6 have no
`features`, `reclaim` and `work` files and fewer `events` columns, those
before format 7 no `visibility` file and fewer `game` columns and unit type
fields, those before format 8 none of its ten tables and fewer `resources` and
`game` columns; `tables.scan()` and `tables.read_game()` read them with the
full schema, as empty tables and null columns. A state file of a format newer
than the code is rejected.

Format 5 made two changes for the tables: resources and wind, which change all
the time and are small, come every second, and finished buildings, which do
not move, are left out of the snapshots. In format 4 they were 62 to 67% of
the snapshot rows of 8v8 games, and what stands follows from the unit lines
(below). Their health is the only thing lost; the `hit` and `damage` lines
still say when and how hard they were attacked. The widget's own time was the
same in both formats (0.41 s for the first 10 minutes of an 8v8).

The JSON lines stay next to the tables: they are what the engine wrote, they
are converted again in a fraction of a second when the layout changes, and
writing them again means playing the game again. They are 40% bigger than the
tables.

### What stands, from the events

`standing.standing_units()` rebuilds the units of every team at any frame from
the `events` table: the last `created` line of each unit id (ids are used
again), less those `destroyed` after it, finished if a `finished` line
follows, owned by the team of the last `given` line. The position is where the
unit was created: where a building stands, and for a unit that can move the
factory or builder that made it.

`reason8 headless tables --check` compares that with every snapshot of a game:
the same units, of the same type and team, finished or not, and for units that
cannot move at the same place.

Results, on every state file there was (186 replays: 72 of format 2, 114 of
format 4; 24,174 snapshots, 15.7 million unit rows) and on every fifth
evaluation game (61 AI games of format 3; 6,283 snapshots, 3.0 million unit
rows), comparing a snapshot with the units after the previous frame, and the
last snapshot of a game over or shutdown with the units after its own frame:

Units still dying
: 5,624 rows (0.03%), in every game. A unit that was destroyed stays in the
  engine's unit list while its death animation plays (up to 50 frames seen),
  so the snapshot still has it. Format 5 leaves dying units out of snapshots

Units made by the game at the start of the frame
: 19 rows in 11 replays, all `legdrone`: drones that Legion units launch from
  the game's scripts. Those run before the widget's `GameFrame`, so a format 4
  snapshot already has the drones that the rebuilt units only get after the
  frame

A unit reported destroyed before it was created
: 3 rows, one unit (a `corak` in one replay): its `destroyed` line came before
  its `created` line in the same frame, so it is rebuilt as standing until the
  end. Not seen anywhere else

There were no differences of type, team, being finished or position.

On the format 5 run of the replay above (121 snapshots, 27,551 unit rows) the
snapshot at the end of the frame and the units rebuilt after the same frame
differ in one row: a lab whose `created` line has the snapshot's frame but
came after the snapshot, between two frames. Frame numbers alone cannot tell
it apart. Everything else matches, including units given, units destroyed
before they were finished, and the commanders created by the game at the
start.

### Features, reclaim and builders' work (format 6)

A policy that decides on what a builder works
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md))
chooses what to reclaim, resurrect and assist. Reclaim and resurrection are
among the decisions that set experienced players apart, so format 6 records
what a spectator widget can read of them. What each item comes from, read in
the engine's Lua API (Recoil 2026.09.03 source) and BAR's widget handler, and
checked on every engine we use (2025.06.19 to 2026.09.03):

Features the map starts with
: *Exact.* `Spring.GetAllFeatures()` when the widget starts: type, position,
  metal and energy (`GetFeatureResources`). Only features with metal or energy
  that can be reclaimed are written

Features that appear (wrecks, heaps, gadget-made ones)
: *Exact.* `FeatureCreated` call-in, with the same fields and, for a wreck,
  the unit type it can be resurrected as (`GetFeatureResurrect`)

Features that go, and how
: *Exact.* `FeatureDestroyed` runs in the feature handler's update, after the
  units of the frame and before the feature is freed, so its metal, energy and
  reclaim progress can still be read: reclaim progress 0 means it was
  reclaimed away. A resurrected one is named by the unit made from it (below);
  every other one was blown up, crushed or burnt

Which unit a wreck came from
: *Not given.* The call-in has only the feature and its ally team. Matched in
  the check by type and position against the deaths of the 300 frames before:
  682 of 683 wrecks in five games

Metal and energy reclaimed, per feature and team
: *Exact per feature, sampled between teams.* The engine has no reclaim
  call-in for widgets (`AllowFeatureBuildStep` is synced only) and no reclaim
  figure in the team statistics. The widget reads, at every work sample, what
  each feature being reclaimed has left, and gives what it lost to the teams
  whose builders work on it, split by their reclaim speed. What a feature had
  left when reclaimed away goes to the builders still pointing at it in that
  frame (`GetUnitWorkerTask` in `FeatureDestroyed`), which is exact. A loss
  without reclaim progress or without a builder on the feature is not reclaim:
  BAR's tree feller takes the energy of trees that explosions fell

What every builder works on
: *Sampled* (every 5 frames). `Spring.GetUnitWorkerTask` tells what a builder
  is doing, not what it was ordered to: building (with the unit; assisting
  when someone else started it), repairing, reclaiming a unit or feature,
  resurrecting, capturing, restoring ground. No call-in tells when it changes.
  Factories are left out: what they make is in the unit lines

Builder of a unit
: *Exact,* as before (`UnitCreated`), now with the feature for a resurrected
  unit: while the unit is made, its resurrector still points at the feature

Units reclaimed
: *Exact.* `UnitDestroyed` gives the attacker, which for a reclaimed unit is
  the builder still pointing at it. The metal it gives back is not written; it
  follows from the unit's cost and build progress

Orders to builders (command queues)
: *Not recorded.* The orders are in the replay itself; the `UnitCommand`
  call-in could write them too

#### Checks on real games

`reason8 headless tables --check` checks the units against the snapshots and,
from format 6, the features, reclaim and work (`features.py`). Five 8v8 games
of the context sample, first 10 minutes, three maps, engines 2025.06.24 to
2026.09.03:

| Game                          | Features | At start | Reclaimed | Resurrected | Work lines | Built by builders, seen building |
| ----------------------------- | -------- | -------- | --------- | ----------- | ---------- | -------------------------------- |
| Supreme Isthmus, 2026.07.04   | 2,914    | 2,638    | 1,708     | 15          | 10,335     | 757 of 758                       |
| All That Glitters, 2026.07.04 | 330      | 158      | 240       | 1           | 7,571      | 1,114 of 1,115                   |
| Supreme Isthmus, 2025.06.24   | 2,918    | 2,638    | 1,814     | 0           | 10,795     | 918 of 918                       |
| Rosetta, 2026.06.12           | 459      | 132      | 334       | 7           | 8,943      | 664 of 664                       |
| Supreme Isthmus, 2026.09.03   | 2,801    | 2,638    | 1,783     | 1           | 9,344      | 818 of 818                       |

- **Reclaim against the game's count.** Newer game versions count each team's
  reclaim themselves, in a synced gadget that sees every reclaim step, and
  leave it in team rules params; the widget writes them in its `end` line. Two
  of the five games have them. Supreme Isthmus on 2026.07.04: 15,083.7 metal
  and 296,214 energy reclaimed against the game's 15,076.3 and 296,193; no
  team differs by more than 3 metal and 148 energy. On 2026.09.03: 14,177
  metal against 14,143 (0.24%) and 307,987 energy against 307,469; per team up
  to 32 metal (2.2% of a team's reclaim) and 752 energy (1.3%) move between
  allies. Those games had 82 and 43 features reclaimed by more than one team,
  all but one by allies; the split between them by reclaim speed at the
  samples is where the difference comes from, the totals hold. The game
  credits a step at the next step on the feature, a frame later, which
  explains the few metal left over at the last frame.
- **Reclaim against the features.** Every feature reclaimed away (5,879) was
  credited exactly its metal and energy; no other feature was credited more
  than it lost.
- **Wrecks and deaths.** 682 of 683 wrecks match a death of their unit type
  within 64 map units in the 300 frames before. 665 features were destroyed
  otherwise; 306 of them left a feature in their place in the same frame (a
  wreck blown up into a heap, a tree into a falling tree).
- **Resurrection.** All 24 resurrected units name their feature, the feature
  went as resurrected, and the unit is the feature's resurrect type.
- **Builders' work.** Of the 4,273 units that builders (not factories) built,
  4,271 have a work line of their builder building them; 4,033 units were
  assisted by another builder. All 133 units reclaimed have a work line of
  their reclaimer on them.
- **Units.** The units against the snapshots differ as in format 5 (the same
  two `corwin` made between frames in one game, units still dying).
- **Same output.** The state written next to the line-of-sight probe (below)
  was byte-identical to the run without it.

#### How often to sample builders' work

On the first game, with the work sampled every 1, 5, 15 and 30 frames:

| Every     | Widget time | Work lines | Raw work lines | Built, seen building | Reclaimed metal | Largest team difference to the game |
| --------- | ----------- | ---------- | -------------- | -------------------- | --------------- | ----------------------------------- |
| 1 frame   | 2.65 s      | 11,888     | 770 KB         | 758 of 758           | 15,083.7        | 3.0 metal, 145 energy               |
| 5 frames  | 0.83 s      | 10,335     | 664 KB         | 757 of 758           | 15,083.7        | 3.0 metal, 148 energy               |
| 15 frames | 0.68 s      | 9,250      | 597 KB         | 757 of 758           | 15,083.7        | 6.9 metal, 141 energy               |
| 30 frames | 0.55 s      | 8,244      | 538 KB         | 752 of 758           | 15,076.2        | 9.9 metal, 133 energy               |

Five frames lose almost nothing against every frame and cost a third of the
time; 30 frames start to miss short jobs and reclaim.

#### Cost against format 5

The same five games and first 10 minutes, each played with the format 5 and
the format 6 widget, one engine at a time while 8 engines of another batch ran
on the machine (which sets the wall and simulation times):

| Per game (average of 5) | Format 5 | Format 6 | Change |
| ----------------------- | -------- | -------- | ------ |
| Simulation              | 120.9 s  | 118.6 s  | noise  |
| Widget's own time       | 0.26 s   | 0.75 s   | +0.5 s |
| JSON lines, raw         | 1.68 MB  | 2.69 MB  | +60%   |
| JSON lines, gzip        | 355 KB   | 504 KB   | +42%   |
| Tables                  | 275 KB   | 346 KB   | +26%   |

The widget's own time (summed with `Spring.GetTimer` in its call-ins) grows by
half a second, under 0.5% of the simulation. Of the 71 KB of tables added,
`work` is 28 to 38 KB, `features` 11 to 36 KB and `reclaim` 5 to 16 KB; the
features are mostly the trees and rocks a map starts with (2,638 on Supreme
Isthmus, 30 KB), the same in every game of the map (below), so a table per map
instead of per game would save about a tenth.

#### What the games of format 5 can get without playing them again

- **The features a map starts with:** yes. They were identical in type,
  position, metal and energy in three Supreme Isthmus games from June to
  November 2026, so one format 6 game per map (and game version, to be safe)
  gives them to every game.
- **Wrecks:** only approximately. The `destroyed` lines give the unit type,
  place and frame, and the unit definition its wreck and metal, but not
  whether a wreck was left (units destroyed unfinished, self-destructed or
  blown apart leave a heap or nothing), when it appeared, or when it went.
- **Reclaim, resurrection, builders' work, the attacker of a destroyed unit:**
  no. They need the simulation. The replay's commands say what builders were
  ordered to reclaim, repair or resurrect, not what they did or got.

### Sight, radar and loaded unit types (format 7)

The bot plays on what a player could see, so the state has to say which enemy
units each ally team saw, and when. Format 7 records it as events, and also
writes the unit types as the game loaded them, which the builders and the mask
of the decision table need
([ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md)).

#### How the widget learns what each team sees

From the engine's source (Recoil 2025.06.19 and 2026.09.03, the same in both):

- Every frame, the unit handler recomputes each unit's state for each ally
  team in turn (`UpdateUnitLosStates`). When the sight or radar bit changes it
  calls `UnitEnteredLos`, `UnitLeftLos`, `UnitEnteredRadar` or `UnitLeftRadar`
  with the unit and that ally team. It sets the new bit before an "entered"
  call and clears it before a "left" call.
- The event handler passes a call to every Lua handle that can read that ally
  team. A spectator with full view can read them all, so the widget's handle
  gets the call for every ally team, with the ally team as its third argument.
- BAR's widget handler (`luaui/barwidgets.lua`) passes a widget only the unit
  and its team.

So the widget reads the unit's raw state for every ally team
(`Spring.GetUnitLosState(unit, allyTeam, true)`) and writes the ally team
whose bit differs from what it wrote last. Ally teams the engine has not come
to yet in that frame have not changed, and those before it were written at
their own call, so one ally team differs at each call. A unit in sight is on
radar too, as the engine counts it (the radar bit is set with the sight bit).
A unit's own ally team is left out. The engine sends nothing when a unit dies;
the widget skips dying units, whose `destroyed` line ends their being seen.

When a unit changes team, the engine works its state out again for every enemy
ally team, and announces it again to those that already saw it, before the
`given` call-in. The widget writes nothing then and does not count it as a
call without a change (it knows each unit's team from `created` and `given`).
A unit given to the ally team that saw it is that team's own from then on.

#### Checks on real games

The same five 8v8 games, first 10 minutes, played again with the format 7
widget. Each has 16 players in two ally teams.
`reason8 headless tables --check` (`visibility.py`):

| Game                          | Sight in / out | Radar in / out | Ended by leave / death / end | Hit first: in sight / radar only / neither | Destroyed: in sight / radar only / neither |
| ----------------------------- | -------------- | -------------- | ---------------------------- | ------------------------------------------ | ------------------------------------------ |
| Supreme Isthmus, 2026.07.04   | 2,075 / 1,735  | 1,769 / 1,327  | 3,062 / 641 / 141            | 358 / 117 / 32                             | 232 / 31 / 11                              |
| All That Glitters, 2026.07.04 | 2,130 / 1,847  | 1,861 / 1,492  | 3,339 / 496 / 156            | 379 / 62 / 36                              | 216 / 11 / 5                               |
| Supreme Isthmus, 2025.06.24   | 2,157 / 1,839  | 1,920 / 1,521  | 3,360 / 618 / 99             | 320 / 76 / 7                               | 229 / 15 / 1                               |
| Rosetta, 2026.06.12           | 4,165 / 3,592  | 3,181 / 2,491  | 6,083 / 1,020 / 243          | 677 / 58 / 13                              | 409 / 15 / 4                               |
| Supreme Isthmus, 2026.09.03   | 1,819 / 1,610  | 1,234 / 875    | 2,485 / 374 / 194            | 249 / 56 / 8                               | 143 / 15 / 3                               |

- **Pairs.** Every enter is followed by a leave, the unit's death, or the end
  of the run; no leave comes without an enter, and no unit is seen twice
  without leaving in between. No unit was given to an ally team that saw it.
- **Sight within radar.** Every one of the 10,346 entries into sight came
  while the unit was on radar.
- **The widget's own count.** No call matched several ally teams. Four games
  had no call that matched none; the first had two, both for one unit given
  twice in one frame, the second time to the team that already owned it, which
  the engine announced again. Nothing was missed.
- **Independent of the call-ins:** of the 2,448 units that an enemy team hit
  for the first time, 81% were in that team's sight and 15% on its radar only;
  of the 1,340 units an enemy destroyed (not counting units reclaimed by their
  own side), 92% and 6%. The rest, 3.9% and 1.8%, were hit out of sight:
  artillery and splash, and shots at other targets.
- **Same output.** The other lines are byte-identical to the format 6 widget's
  on all five games.
- **More than two ally teams.** With two, only one ally team can be the one
  that changed. A game of four BARb AIs, each its own ally team, on All That
  Glitters (engine 2026.09.03, 12 minutes): 9,000 lines spread over all four
  ally teams, no call matched none or several, every enter paired, and in 8
  frames a unit entered the sight of two ally teams at once, written as one
  line each.

#### Cost against format 6

The same five games, each played with the format 6 and the format 7 widget,
one engine at a time while 8 engines of another batch ran on the machine:

| Per game (average of 5) | Format 6 | Format 7 | Change  |
| ----------------------- | -------- | -------- | ------- |
| Simulation              | 150.7 s  | 148.1 s  | noise   |
| Widget's own time       | 0.93 s   | 1.00 s   | +0.07 s |
| JSON lines, raw         | 2.69 MB  | 3.30 MB  | +23%    |
| JSON lines, gzip        | 504 KB   | 643 KB   | +28%    |
| Tables                  | 351 KB   | 403 KB   | +15%    |

Of the 52 KB of tables added, the `visibility` table is 37 to 77 KB per game
(5,500 to 13,400 rows) and the unit types as loaded add 5 KB to the `game`
table. The sight and radar lines are 49 to 112 KB gzipped. The unit types make
the header 56 KB instead of 14 KB raw, 10 KB gzipped.

The position of each row is about half of the `visibility` table: without it
the table is 17 to 39 KB, close to the estimate of the probe below. It is kept
because a unit that can move is otherwise only placed by the snapshots, every
5 s, and where a scout was seen is what scouting is about. Sorting the table
by unit and frame, as `units` and `work` are, makes it 18% smaller than in the
order of the game.

Before format 7, a probe widget measured three ways of recording sight on two
of the games: events as above (13 to 14 KB of table for sight, 12 to 13 KB for
radar, without positions), a mask of the ally teams that see each unit of each
5 s snapshot (5.5 KB, but a scout that passes between two snapshots is lost),
and the same mask for every unit, buildings too (7.5 to 8 KB). Events were
chosen because scouting contacts are often shorter than a snapshot interval.

#### Unit types as the game loaded them

Compared with the unit files of the same game version as `reason8` reads them
(`reason8.game.unitdefs`, as the decision table does):

| Game version | Types with build power, loaded | Only loaded | Only in the files | Build lists that differ |
| ------------ | ------------------------------ | ----------- | ----------------- | ----------------------- |
| `test-31836` | 191                            | 67          | 94                | 18                      |
| `test-30903` | 205                            | 67          | 94                | 7                       |
| `test-30318` | 205                            | 67          | 86                | 20                      |
| `test-30664` | 275                            | 87          | 43                | 5                       |
| `test-32018` | 191                            | 67          | 94                | 6                       |

- **Only loaded:** types from files that build their units with code, which
  the reader skips: commander levels, assist drones, respawners.
- **Only in the files:** types the game did not load at all in that lobby:
  Legion's units in the three games whose lobby left Legion off, and types
  behind other options (experimental factories, the commander and raptor
  bosses, the raptors).
- **Build lists:** the higher commander levels lose two units, naval builders
  gain turrets in two game versions and a Cortex shipyard loses a submarine in
  two others; with Legion off, the Legion types that are still loaded keep one
  option.
- **Build power** matched for every type in both. The job flags differed for
  two to three types (loot pods and a Legion extractor that builds); factories
  can move and repair as the engine counts it, which the decision table's rule
  that factories do no jobs already overrides.

The decision table still reads the unit files: the games of the context sample
are of formats 5 and 6.

#### Builder and factory queues: what they would cost

Measured before format 8, which writes the queues of builders (not factories)
as changes
([below](#damage-health-positions-queues-and-whole-games-format-8)). The
replay has every order a player gave, but not what is left of a queue when its
unit finished, failed or skipped an order. A probe copy of the format 7 widget
wrote a builder's or factory's whole queue at the end of each frame in which
it got an order or finished one (`UnitCommand`, `UnitCmdDone`, `UnitIdle`,
`UnitFinished`), when it changed; two of the games:

- 7,600 to 9,100 lines from 238 units, 2.1 to 2.4 MB raw and 165 to 171 KB
  gzipped: two thirds more JSON and a quarter more gzipped. Factories with
  long repeat queues make most of it (up to 387 orders in one queue).
- As a table of one row per order of each queue written, 101,000 rows and 128
  KB: a third more tables.
- The widget's own time doubles, from 1.0 s to 1.95 s per game; still about 1%
  of the simulation.
- Written as changes (orders added and removed against the previous queue of
  the unit), the same queues are about 28,000 rows, a quarter of the above.

### Damage, health, positions, queues and whole games (format 8)

**Verdict: format 8 records what format 7 left out, at a cost that holds, and
the late game can only be learned from whole games.** On a trial of the first
47 games of the context sample played to their end, no game desynced or
failed, and the new lines agree with format 7's own, with the replays' orders
and with the engine's resource counts. 38 of the 47 games went past 20:00. A
whole game cost 2.1 times the engine time of its first 20 minutes and made 5.2
MB of tables (format 7: 1.1 MB for 20 minutes), about $0.012 in the cloud.
What can be used: the attacking unit of 71% of all damage (format 7: 21%), the
health of every structure, where every unit was each second, what every
builder had queued, and how much allies got by overflow. Checked afterwards
against what the next models need, it gained army units' queues, units'
states, weapon targets, a sight and radar grid and stockpiles, for a quarter
more tables and 0.4% more engine time
([is the format complete?](#is-the-format-complete)). The longer a game runs,
the less the team economy at 19:00 tells its winner, and the economy at the
later minute tells it better, on few games so far.

The army model needs who hits whom and where armies are between snapshots; the
policy needs a builder's place at an order, its queue and the health of what
it repairs; the late game needs the rest of the game. Format 8 adds the lines
`dmg`, `hp`, `p`, `q` and `stats` and the resources sent, received and wasted
([the lines](#4-state-snapshots)); games are played to their end
(`--max-frame` still cuts them).

#### What each line costs, and the choices

Two probe games (Supreme Isthmus and All That Glitters, 29 to 30 minutes,
engine 2025.06.24) were played with the widget writing the alternatives too
(`Reason8DamageEvents=1`, `Reason8PositionUnits=3`):

| per game                                   | Supreme Isthmus | All That Glitters |
| ------------------------------------------ | --------------: | ----------------: |
| damage events                              |          71,873 |            61,733 |
| as a table                                 |          519 KB |            470 KB |
| damage per unit pair and second            |          28,949 |            23,038 |
| as a table                                 |          222 KB |            192 KB |
| positions every second, engaged units only |         102,254 |            99,614 |
| as a table                                 |          463 KB |            401 KB |
| positions every second, every unit         |         713,279 |           502,732 |
| as a table                                 |        2,256 KB |          1,431 KB |
| engaged units' share of the movement       |             19% |               26% |

- **Damage per unit pair and second**, not every event: the events are 2.3 to
  2.4 times the table and add only the frame within the second and the size of
  each shot. The sums agree to a hundredth of a hit point.
- **Positions of every unit that can move**, not only of those engaged (in an
  enemy's sight, or hurt or shooting in the last 10 s): the engaged units are
  a fifth of the rows, but between two snapshots they move only 19 to 26% of
  the distance all units move. Builders going to their next job and armies on
  their way are the rest, and those are what the policy and the army model ask
  about. Writing only the units that moved since their last row saves 15 to
  20%, not worth a rule.
- **Queues as changes**: a builder's queue changes several times a second in a
  fight (the engine rewrites the first order of a move or an area reclaim), so
  a line says only what changed: orders taken off the front and added at the
  end, or the first order rewritten, and the whole queue otherwise. On the
  trial about a third of the lines hold the whole queue.
- **Health of structures** only after a hit, each second until full again:
  most structures are never hit, so the table is the smallest of the new ones
  (21 KB a game).
- **Features in sight: nothing to record.** BAR sets `featureVisibility = 3`
  in `gamedata/modrules.lua` (all 47 games of the trial): every team sees
  every feature from the moment it appears, so the `features` table already is
  what each team knew. The engine does not give the rule to a widget (the
  header's `feature_visibility` is -1); `reason8 analysis state-trial` reads
  it from each game version.
- **Overflow**: the engine counts per team and second what it sent and
  received and what it wasted (`Spring.GetTeamResources`), and sent includes
  both shares by hand and the overflow of full storage into allies'.

#### The trial

`reason8 headless list --first 100` lists the first 100 games of the context
sample, which is shuffled, so they are spread over the maps in its
proportions; 47 of them were played, in that order, at most two engines at
once next to other tasks' engines, as many as fit in a night (19 on All That
Glitters, 24 on Supreme Isthmus, 4 on Rosetta). Commands:
[`workflows.md`](../reference/workflows.md#a-trial-of-a-new-state-format).

| per game, the trial's 47 games                   | median | mean | largest |
| ------------------------------------------------ | -----: | ---: | ------: |
| game length, minutes                             |   25.2 | 27.5 |    50.6 |
| engine time, whole game (load and simulation), s |    688 |  885 |   2,327 |
| engine time until 20:00 in the same run, s       |    410 |  429 |     700 |
| peak memory, GB                                  |    5.4 |      |     6.8 |

- **Length.** 38 of the 47 games went past 20:00 (81%; the sample's format 7
  runs: 68%), a quarter past 32.6 minutes; of those past 20:00, a quarter
  ended after 36.6 minutes and a tenth after 42.1. The longest lasted 50.6
  minutes. The median was 25.1 minutes on Supreme Isthmus, 25.2 on All That
  Glitters and 28.2 on Rosetta.
- **Time.** The whole games took 2.06 times the engine time of their first 20
  minutes in the same runs (11.6 against 5.6 engine hours): late minutes are
  slow, so the 11 games of more than 35 minutes cost 28 minutes of an engine
  each. The per-game ratio has a median of 1.48 and quartiles of 1.12 and
  2.62. The CPU time is the wall time (1.02 cores), and the widget's own time
  1.3% of the simulation.
- **Memory** grows a little with the late game: a median peak of 5.4 GB, as in
  the 20-minute runs, and 6.8 GB at most (three games above 6.2 GB), against
  5.8 GB.
- **Size.** A whole game is 52.1 MB of JSON lines (11.7 MB gzipped) and 5.2 MB
  of tables, against 10.8 MB and 1.1 MB for the format 7 runs of the same
  games' first 20 minutes. The positions are 37% of the tables (1.9 MB) and
  the snapshots 14% (0.7 MB); the other new tables add 0.8 MB.
- **Desyncs:** none; no game failed or timed out. Three games played twice by
  mistake, under other load, gave identical tables both times.

For all games, the cloud's $0.006 per 20-minute game
([`cloud.md`](../reference/cloud.md)) scaled by the engine time:

| games  | cost | engine hours | tables | JSON lines, gzipped |
| ------ | ---: | -----------: | -----: | ------------------: |
| 2,991  |  $37 |          735 |  16 GB |               35 GB |
| 10,000 | $124 |        2,458 |  52 GB |              117 GB |

That assumes five engines still fit an instance of 32 GiB. At 6.8 GB, five of
the longest games at once would not; four engines an instance would cost a
quarter more ($46 for the sample). The JSON lines are twice the tables, mostly
the positions. The additions made after the trial
([below](#is-the-format-complete)) bring the tables to about 6.6 MB a whole
game: 20 GB for the sample and 66 GB for 10,000 games.

#### Checks

`reason8 headless tables --check` on every game of the trial:

- **Damage against format 7's lines.** Summed per second and pair of enemy
  teams, the damage per unit pair is the `damage` line of that second in
  369,372 of 369,426 seconds (the rest differ by more than the line's rounding
  to a whole hit point), and all 284,357 first hits of a unit by an enemy team
  are among the pairs of their second.
- **Damage against the engine.** The engine's team statistics count 36% of the
  damage received that the widget sees (135 against 371 million) and 46% of
  the damage dealt by known attackers. The widget gets the damage BAR's
  gadgets let through, overkill included; what the engine counts is not known,
  so the statistics do not check the damage totals.
- **Resources sent and received** add up to the engine's statistics: 3,096,476
  metal sent against the engine's 3,096,124 over all games; the largest
  difference of a team is 592 metal, in games where a team left.
- **Health** rows: 301,559, all of structures standing finished at the frame.
- **Positions**: 31.6 million rows, all of units that can move, standing
  finished at the frame, and none farther from its nearest snapshot than any
  unit could move in between.
- **Queues**: 4.1 million rows, all of builder types. Of the 453,518 build
  orders the replays sent to units with a queue, 85.0% are in the unit's queue
  within a second, at their place; on one game looked at closely, 6% changed
  no queue at all (nearly all shift-queued: an order given again at the same
  place takes it off the queue, and one on a blocked place is dropped), and
  the rest changed it otherwise.
- **Units against snapshots** as in format 7, plus 34 rows of units given to
  another team on a snapshot frame after the snapshot was taken (a player
  leaving or resigning hands over units between two frames), and 350 units
  made between two frames. No other differences.
- **Sight and radar** call-ins: none unmatched or matched to several ally
  teams.
- **Units made, lost and given** against the engine's statistics: deaths agree
  within 2 a team; units made and received differ by up to 297 and 176 for a
  team, which the events do not explain (the engine may count units made by
  gadgets and given when a team dies differently).

#### What it adds

- **Who did the damage.** Format 7 named the attacking unit of a unit's first
  hit by each enemy team only: 21% of all damage. Format 8 names it for 71%
  (66% after 20:00). The rest has no attacker the engine still knows: on the
  probe games mostly structures in chains of explosions (wind turbines, metal
  makers, construction turrets) and shots that land after their unit died. 64%
  of all damage is dealt after 20:00.
- **Health at repair time.** Format 7 had no health for any finished
  structure. Of 173,680 sampled repair jobs on finished structures, format 8
  gives the health for all; 24% found the structure below full health (the
  rest: repairing what had just been repaired, or a job that went on to the
  next target).
- **Positions between snapshots.** At each 1 s row, a unit was a median of 72
  map units from where the last 5 s snapshot had it; 44% more than 100 and 21%
  more than 300 away (the 90th percentile is 513). For engaged units alone, on
  the probe games, the median was 99 to 177.
- **Queues.** 20% of all orders, and 93% of build orders, entered a queue
  behind at least one other order (a drag of structures queues all but the
  first behind it), which only format 8 shows.
- **Overflow against shares by hand.** Of the metal teams sent to each other,
  74% was overflow and 26% shares by hand (from the replays' share messages);
  of the energy, 99% was overflow. Teams also wasted 574,000 metal and 49
  million energy with full storage over the 47 games.

#### The late game

`reason8 analysis player-objectives --last-minute 60` measures the trial's
games every minute to their end. A logistic model of the winner on the team
economy (log ratios of the two teams' finished unit value and metal and energy
income, as in [`player-objectives.md`](player-objectives.md)) is fitted on the
2,944 format 7 games not in the trial at 19:00, their last full minute, and
scored on the trial's games:

| games still running at | games | at 19:00, AUC / log-loss | at that minute |
| ---------------------- | ----: | -----------------------: | -------------: |
| 25:00                  |    24 |            0.825 / 0.524 |  0.867 / 0.465 |
| 30:00                  |    14 |            0.796 / 0.588 |  0.837 / 0.471 |
| 35:00                  |    11 |            0.700 / 0.667 |  0.767 / 0.554 |

The longer a game runs, the less its economy at 19:00 says of its winner, and
the economy at the later minute, through the same model, says more. On all 38
games running at 19:00 the AUC was 0.869. The counts are small, so the numbers
are a direction, not a measurement: a model of the late game needs whole
games, and more of them.

#### Is the format complete?

Every new re-simulation of all games costs a night of engines, so after the
trial each thing the next models are to learn was checked against what format
8 records: the army model that answers threats
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md))
and after it attacks, scouting and orders to single units; the builders' and
factories' answers to the enemy; learning to win by playing
([ADR 0005](../decisions/0005-start-from-human-replays-then-learn-by-playing.md));
and the map and the team. What
[`answering-the-enemy.md`](answering-the-enemy.md),
[`policy-table.md`](policy-table.md) and
[`player-objectives.md`](player-objectives.md) found missing was checked too.
Format 8 then gained army units' queues, units' states, weapon targets, a
sight and radar grid, stockpiles and more of the economy: 1.2 MB more tables
on a game of 26 minutes (a quarter more), most of it the army's queues, and
about 0.4% more engine time.

Health of units that can move
: *Verdict:* already recorded. `positions` has every unit's health each
  second, the snapshots every 5 s; damage per pair gives the losses, and the
  rows between them repairs and regeneration.

The 29% of damage without an attacker
: *Verdict:* no field to add. BAR's widget handler passes a widget five of the
  arguments of `UnitDamaged` (no attacker type or team, weapon or projectile),
  and the engine forgets a unit once it died, so a widget cannot get more. A
  death explosion can be put down to the unit destroyed near the victim in the
  same second, from `events` and `positions`; the weapon of a kill is in the
  `destroyed` line, and a unit's weapons follow from its type.

What a unit aims at, and its states
: *Verdict:* added. The army model and fights need what a unit shoots at even
  when it misses, and states the replay does not settle: a unit made by a
  factory takes the factory's fire and move state, the game switches metal
  makers on and off, cloak drops near enemies, paralysis comes from damage,
  and transports carry units. `targets` (first weapon, every second) and
  `unit_states` (every second, changes only). Experience is left out: it
  changes a unit little in BAR. Build progress between snapshots is left out:
  the 5 s snapshots and the exact `finished` line give it.

Army units' queues
: *Verdict:* added, as builders' are. The replay has the orders but not when a
  unit finished one, dropped one, or what the engine and widgets made of them;
  an army model choosing a group needs which units are busy. Half of the
  army's orders are a held button repeating a move to a new point, and each
  changes the queue: the army's queues are 0.9 MB of tables a game, as much as
  the snapshots. The engine's own changes of a first order are only 2 to 6% of
  that.

Sight and radar as an area
: *Verdict:* added. Scouting and "where has the team not looked" need the area
  a team sees, not only the enemy units in it. Rebuilding it from the team's
  units and their ranges ignores terrain, which blocks sight in the engine,
  and radar jamming. A grid of 64 squares on the map's longer side (192 map
  units on the slice's maps) every 5 s per ally team.

Features over time
: *Verdict:* no. What a feature has left between two reclaim lines follows
  from them (reclaim is steady), and a feature's end is exact. Resurrection
  progress is not given to a widget; the resurrected unit's `created` line is.

Nukes and long-range shots
: *Verdict:* added: `stockpiles`. A missile launched is a drop of the silo's
  stock, one intercepted a drop of the anti-nuke's, and where it landed is its
  damage, by the silo as attacker. Long-range cannon shots are damage by their
  attacker's type already.

The economy in detail
: *Verdict:* added to `resources`: pull (what spending asked for, which tells
  a stall), share levels (where overflow starts) and the game's energy
  conversion (what metal makers can convert and convert). Build power used
  against what stands follows from `work` and the build power of the types;
  reclaim income from `reclaim`; what a factory or builder makes, and how far,
  from `events` and the snapshots.

Team play
: *Verdict:* nothing for the widget. Shares by hand, map marks, pings and chat
  are in the replay's tables; overflow is now in `resources`.

Per map, not per game
: *Verdict:* not in the export. The height map is in the same map file as the
  metal map, which `reason8.game.metal_spots` reads already; slopes, and what
  each kind of unit can pass, follow from it and the game's move types; start
  boxes and positions are in BAR's map list. None of it is extracted yet; a
  reader of the map file, not a run of the engine, is the cheap way.

The engine's team statistics
: *Verdict:* kept, 53 KB a game. They are what the replay records at the end
  of the original game, so they check that a re-simulation is the recorded
  game (below), and they are sampled over time. They count damage their own
  way, so they do not check the damage table.

The game's own team statistics and milestones
: *Verdict:* maybe. BAR's team stats gadget
  (`luarules/gadgets/api_teamstats.lua`) keeps a history every 15 s (build
  power used and idle, energy converted, value made, lost by cause and killed,
  actions a minute) and the milestones of its end-of-game charts, and hands
  them to LuaUI. Only game versions from `test-31357` have it: 945 of the
  2,991 games of the sample. Its hand-over to widgets changed between
  versions, and most of it follows from the state
  ([`player-objectives.md`](player-objectives.md) computes the milestones).
  Recording it for the newer games would cost little: some 50 KB of tables a
  game.

Checking a re-simulation
: *Verdict:* nothing to add. Some replays record the engine's team statistics
  at the end of the original game; for the 10 trial games whose replays have
  them, all 160 teams' metal and energy produced and used, damage dealt and
  received, and units made, lost and killed agree with the re-simulation's to
  within 0.1%; resources sent and wasted differ by up to 1.7% where the
  original game ran a few seconds past the end. With no desync warnings, the
  winner and the length, that is the check.

The candidates judged "maybe", with what each would cost, for one decision
each:

| candidate                                              | tables a game |
| ------------------------------------------------------ | ------------: |
| every damage event, not per pair and second            |   +250–300 KB |
| the game's statistics and milestones, newer games only |  about +50 KB |
| a sight and radar grid twice as fine (estimated)       |   +150–250 KB |
| army queues: first orders at most once a second        |       −285 KB |
| army queues: re-orders rebuilt from the replay (est.)  |       −600 KB |
| positions of engaged units only, not of all            |   −1.0–1.8 MB |
| army queues: the engine's own rewrites left out        |     −15–40 KB |

Each costs a fraction of a percent of engine time; the shield charge of shield
units was not measured.

#### What the additions cost and check

The two probe games and four of the trial's, one more per map and engine,
played again with the additions, 25.7 minutes on average:

| per game, mean           | before | with the additions |
| ------------------------ | -----: | -----------------: |
| tables                   | 4.5 MB |             5.7 MB |
| of which `army_queues`   |        |             924 KB |
| `targets`                |        |             106 KB |
| `coverage`               |        |              60 KB |
| `unit_states`            |        |              28 KB |
| `stockpiles`             |        |               4 KB |
| more `resources` columns |        |              80 KB |
| JSON lines, raw          |  44 MB |              57 MB |
| widget's own time        |  9.4 s |             11.9 s |

The widget's 2.5 s more is about 0.4% of the trial's simulation of the same
games; the simulation itself ran faster on a quieter machine, so its wall time
does not compare. No desync; peak memory as before (6.8 GB at most). The
checks, summed over the six games:

- **Army queues**: of the 671,673 move orders the replays gave finished army
  units, 99.4% are at their place in the unit's queue as it stood at the order
  or in a line within a second after it. All rows are of army units standing.
- **Builders' queues** as before: 86.6% of the replays' build orders are in
  the builder's queue within a second.
- **Targets**: all 125,285 rows aiming at a unit aim at an enemy's; 2% at one
  already destroyed and still dying.
- **Unit states**: all rows of standing units; 815 rows of paralysed units,
  306 cloaked, 1,423 carried, all by a standing transport.
- **Coverage**: of the 128,966 times an enemy unit was in an ally team's sight
  at a grid's frame, by the sight lines and placed by that frame's snapshot,
  83% lie in a square the grid has in sight and 94% in or next to one; the
  rest are at the edge of sight, which a square's middle misses, or aircraft,
  which are seen farther.
- **The rest** as on the trial: damage lines, first hits, units against
  snapshots, health and positions.

#### The price per minute

From the time the engine log gives each game minute, on the trial's 47 games
(format 8 before the additions, which add about a quarter to the tables and
0.4% to the engine time):

| played until | engine time a game | against 20:00 | tables a game | cloud cost a game | for 2,991 games |
| ------------ | -----------------: | ------------: | ------------: | ----------------: | --------------: |
| 20:00        |              429 s |          1.00 |        2.2 MB |           $0.0060 |             $18 |
| 30:00        |              681 s |          1.59 |        3.7 MB |           $0.0095 |             $28 |
| 40:00        |              828 s |          1.93 |        4.7 MB |           $0.0116 |             $35 |
| the end      |              885 s |          2.06 |        5.2 MB |           $0.0124 |             $37 |

Half of the games end before 25 minutes and a quarter run past 32.6, so a cut
at 30:00 keeps most of the late minutes played, and one at 40:00 all but the
longest tenth of games.

## 5. Per engine: RAM, CPU, throughput

| Workload                       | Peak RAM | Cores used | Game minutes per wall minute | Wall per replay |
| ------------------------------ | -------- | ---------- | ---------------------------- | --------------- |
| BARb vs BARb, 10 min, 1 thread | 5.4 GB   | 1.1        | 44x                          | 34 s            |
| 1v1 replay, 13 min, 1 thread   | 4.7 GB   | 1.0        | 48x                          | 37 s            |
| 8v8 replay, 26 min, 1 thread   | 5.7 GB   | 1.0        | 3.8x                         | 427 s           |
| 8v8 replay, 26 min, 4 threads  | 5.8 GB   | 2.0        | 4.7x                         | 347 s           |

The RAM figure agrees with Apex's 5 to 6 GB. All of it is the engine's private
memory (4.6 GB is already there when the game starts: map, models and textures
are loaded even without a screen), so engines do not share it. **This machine
fits 5 engines by RAM, not 32 by cores.**

Engines also slow each other down. Four at once, 1 thread each:

| Test                              | Alone | Four at once | Slowdown |
| --------------------------------- | ----- | ------------ | -------- |
| 1v1 replay, simulation            | 16 s  | 21.5 s       | 1.3x     |
| 1v1 replay, whole run             | 37 s  | 44 s         | 1.2x     |
| 8v8 replay, first 15 game minutes | 108 s | 171 s        | 1.6x     |
| 8v8 replay, loading               | 21 s  | 32 s         | 1.5x     |

Replays per hour per core:

| Replay type | One engine alone | Four engines at once  |
| ----------- | ---------------- | --------------------- |
| 1v1, 13 min | 99               | 81                    |
| 8v8, 26 min | 8.4              | about 5.3 (estimated) |

The 8v8 figure for four engines is an estimate: the 1.6x slowdown was measured
on the first 15 game minutes and applied to the whole game.

Per 1,000 replays that is 10 to 12 core-hours for 1v1 and 120 to 190
core-hours for 8v8, with 6 GB of RAM per core. Cloud prices are not covered
here.

Two things to know when running engines in parallel:

- A replay is served on UDP port 8452 by default. A second playback on the
  same machine dies with `bind: Address already in use`.
  `reason8 headless run` sets `HostPortDefault = 0` (any free port).
- Give each run its own write dir and share the content read-only through
  `SPRING_DATADIR`. `reason8 headless run` does this.

## 6. Getting the right engine, game and map at scale

Everything needed is in the replay header (`reason8 header`): engine version,
game version, map name.

### Engine

Prebuilt Linux engines are on GitHub (`beyond-all-reason/RecoilEngine`
releases), with `spring-headless`, `pr-downloader` and BARb inside.

2025.03.1 and later (March 2025)
: *Asset name:* `recoil_<version>_amd64-linux.7z`
: *Size:* 28 to 34 MB, 120 MB unpacked

2025.01.x and 105.1.1-\* (2022 on)
: *Asset name:* `spring_bar_.<branch>.<version>_linux-64-minimal-portable.7z`
: *Size:* 27 to 56 MB

`reason8 headless setup` handles the first kind, which covers every replay
since 2025-04-16. Engines are few: in the last 12 months 9 engines had 100 or
more matches (697,035 matches in total). All 9 would take 300 MB to download
and 1.1 GB on disk.

### Game version

BAR game versions are published through "rapid": a small index of names
(`versions.gz`, 0.65 MB) and a pool of files stored by content hash, so
versions share files. `pr-downloader --download-game "<exact name>"` fetches
one.

- The index lists 12,605 `test-` versions. **Every one of the 4,876 game
  versions in `matches.parquet` (back to 2022) is in it by exact name.**
- Fetching by exact name worked for all 7 versions we tried, from this week
  back to October 2023.
- Disk: the first version is 1.99 GB. Each further one only adds the files
  that differ:

| Extra version, age relative to the first | Added to the pool | Download time |
| ---------------------------------------- | ----------------- | ------------- |
| 2 days                                   | 1.0 MB            | 5 s           |
| 3 days                                   | 1.4 MB            | 10 s          |
| 2 months                                 | 6.1 MB            | 48 s          |
| 4 months                                 | 39.4 MB           | 172 s         |
| 5 months                                 | 4.0 MB            | 50 s          |
| 3 years (October 2023)                   | 234 MB            | 204 s         |

(In download order: 2 days, 3 days, 4 months, 2 months, 5 months, 3 years. A
version adds less when a nearby one is already there. All seven together: 2.27
GB.) Each version also has a 0.55 MB file list. Download time is with our
limit of 20 requests per second; every missing file is one request.

- There are many versions: 379 in the last 12 months, median 1,146 matches
  each.

### Map

`pr-downloader --download-map "<name>"` fetches a map from BAR's CDN by its
exact name: 36 MB (Avalanche), 62 MB (Canis River), 144 MB (Supreme Isthmus).
251 maps were played in the last 12 months; 12 of them cover half of all
matches and 136 cover 90%.

`pr-downloader` downloads a map again even when it is already there, so
`reason8 headless setup` keeps a list of what it has fetched
(`headless_setup.json` in the data dir) and skips those.

### Example: the slice

The slice ([`dataset.md`](../reference/dataset.md)) was 42,913 ranked 8v8
games on three maps over 6 months when this was measured. It spans 7 engines
and 199 game versions. Three engines cover 94% of it: 2026.07.04 (52%),
2025.06.24 (30%) and 2026.06.12 (12%).

Content
: all 7 engines about 230 MB to download and 0.8 GB on disk, all with the
  `recoil_<version>_amd64-linux.7z` name; the 199 game versions about 2.5 to 4
  GB (estimated from the versions measured), one to three hours of polite
  downloading, once; replays 1 to 3 MB each, about 100 GB

Simulation
: whole games 42,913 × 430 to 670 s, 5,100 to 8,000 core-hours with 6 GB of
  RAM per engine; the first 10 minutes only 42,913 × 65 to 100 s, 800 to 1,200
  core-hours (the 100 s assumes the 1.5x slowdown of engines side by side)

Replay files since 2023 still download, 2022 ones do not
([`dataset.md`](../reference/dataset.md)). Engine 2025.06.24 logs a line about
a texture atlas several hundred times per second, 23 MB of log for one 8v8
game, so clean up run dirs.

## 7. The budget

- **1v1:** about 40 s and 90 KB per replay. 100,000 duels are about 1,100
  core-hours, two weeks on one machine like the test machine or a small cloud
  job, and 9 GB of state.
- **8v8:** a full game costs 7 to 11 minutes of one core and 6 GB of RAM; its
  first 10 minutes about 65 s. Whole games in bulk belong on a cloud cluster
  ([ADR 0013](../decisions/0013-re-simulate-in-bulk-on-spot-instances.md) has
  the measured cost per game there).

What the pipeline must do, all of it in `reason8/headless/`:

1. Read engine, game version and map from each replay's header and fetch
   exactly those.
2. Run one engine per replay with 1 thread, its own write dir and a free port.
3. Reject any run with a desync warning, a non-zero exit code, or a timeout.

## Limits

- 30% of the damage in format 8 has no attacker: the engine forgets a unit
  that died, and `Spring.GetUnitLastAttacker` names none for chains of
  explosions and for shots that land after their unit died. Which weapon did a
  damage is not given to a widget at all (BAR's handler passes five arguments
  of `UnitDamaged`); only a death names the weapon.
- The engine's team statistics count about a third of the damage the widget
  sees; what they leave out (overkill, shields, damage changed by gadgets) is
  not known.
- The JSON lines of a whole game in format 8 are twice its tables, mostly the
  positions; keeping them for every game costs 35 GB for the sample.
- Reclaim between allies on the same feature is split by reclaim speed at the
  samples. Each builder's own income (`Spring.GetUnitResources`, which
  includes what it reclaims, summed over the engine's last 30 frames) would
  split it exactly, at the price of a line per reclaiming builder and second.
- Why engines slow each other down (memory bandwidth, or fast and slow cores)
  is not known, nor whether a server CPU behaves better.
- Engines before 2025.03 use another download name and are untested. Engines
  older than 2025.06.24 are untested for playback.
- RAM: 4.6 GB per engine is mostly rendering data a headless run does not
  need. Engine settings that skip it would let more engines fit.
- Replays that end without a game over (host left) stop at the header's last
  frame; this path is only tested with `--max-frame`.
