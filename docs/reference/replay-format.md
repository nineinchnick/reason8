# Parsed replay format

How we turn BAR replays (`.sdfz`) into a parsed document, the Parquet tables
that keep it, and the parts of it we rely on. Code: `tools/fetch-parser.sh`,
`reason8/replays/parse.py` (replay to document), `reason8/replays/tables.py`
(document to rows and back), `reason8/replays/replay.py` (reading a document).

Why orders are read from the commands and why the tables are the only copy:
[ADR 0011](../decisions/0011-parse-replays-into-tables.md); the game state
from re-simulated replays:
[ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md).

## Pipeline

```sh
# once: download the pinned sdfz-demo-parser 5.15.1 into data/tools/
tools/fetch-parser.sh
# data/replays/**/*.sdfz -> data/tables/date=<day>/<day>.<table>.parquet
uv run reason8 parse
# only the replays of some days
uv run reason8 parse --since 2026-11-01 --until 2026-11-08
# other inputs and tables directory
uv run reason8 parse some/dir file.sdfz --out other/tables \
    --jobs 8 --force
```

1. **[sdfz-demo-parser](https://github.com/beyond-all-reason/demo-parser)**
   (BAR's own parser, used by bar-lobby) runs as a standalone executable, so
   no Node.js install is needed. `tools/fetch-parser.sh` downloads the pinned
   release and checks its SHA-256. We ask only for the packet types listed in
   `INCLUDE_PACKETS`, so frame, sync and ping packets are never emitted.
2. **`reason8/replays/sdfz.py`** reads the command packets straight from the
   demo to recover each command's numeric id. The parser leaves the id out
   whenever it has no name for it, and that's the case for every BAR custom
   command. It also reads the shared command id of `AICOMMANDS` packets as
   unsigned, so BUILD orders sent by widgets come out without a unit name (435
   of about 5,900 build orders in one 8v8 game). The two streams are zipped
   packet by packet, and any difference in count or parameters raises an
   error. Both bugs are worth reporting upstream.
3. **`reason8/replays/parse.py`** keeps what we need (metadata, players,
   statistics and a flat list of events) as one [document](#document) per
   replay, in memory.
4. **`reason8/replays/tables.py`** turns the document into rows of the
   [tables](#tables) and stages them; when the replays of a day are done, the
   day's files are rewritten with them. No JSON is written.

A replay is done when the `games` table of its day lists it with the size of
its `.sdfz` file; the others are parsed, and all of them with `--force`.
Failures don't stop the run. Each replay parsed gets a line in
`data/tables/_index.jsonl` with `status` (`ok` or `error`), the error message,
the game and engine version (read with `--header-only` when the full parse
fails), the size of the replay and of the parser's output, and the time taken.
A replay that failed is tried again by the next run. The run ends with a
summary that includes failures per game version and per engine. The index also
holds the entries of earlier versions, which wrote JSON documents and record
their sizes (`json_bytes`, `compressed_bytes`).

## Document

The document is the shape `reason8.replays.replay.Replay` reads. It exists in
memory while a replay is parsed, `tables.replay_documents()` gives it back
from the rows of the tables (without the names), and the test fixture is one
kept as JSON.

`format`
: `"reason8.replay/1"`. Bump it when the structure changes.

`source`
: `file` (replay file name), `bytes`, `parser` (parser name and version)

`meta`
: From the parser: `gameId`, `engine`, `game` (BAR version), `map`,
  `startTime`, `durationMs`, `fullDurationMs`, `winningAllyTeamIds`,
  `startPosType`. Added by us: `demoVersion`, `gameTime` and `wallclockTime`
  (seconds, from the demo header), `startFrame` (0, or null if the game never
  started), `endFrame` (frame of the first `gameover` event, null if there is
  none), `serverMatchId` (the lobby's match id, for joining with match
  metadata).

`allyTeams`
: `allyTeamId`, `startBox` (if any), `playerCount`

`players`
: `playerId`, `teamId`, `allyTeamId`, `name`, `userId`, `faction`, `rank`,
  `skill` (OpenSkill as a string, e.g. `"[45.67]"`), `skillUncertainty`,
  `startPos` `{x,y,z}`

`ais`
: Bots: `aiId`, `teamId`, `allyTeamId`, `name`, `shortName`, `version`,
  `faction`, `startPos`

`spectators`
: `playerId`, `name`, `userId` (needed to attribute chat)

`modoptions`, `mapoptions`, `restrictions`
: Lobby settings, as strings

`unitdefs`
: The game's unit definition names. Index *i* is the unit built by command id
  *-i*.

`statistics`
: `winningAllyTeamIds`, `playerStats` (per player: `numCommands`,
  `unitCommands`, mouse and keyboard counters), `teamStats` (see below)

`events`
: Everything that happened, in demo order (see below)

The names of players and spectators are left out of the tables: no pass needs
them. User ids are kept, to join with the match metadata, so the tables are
still personal data and are never published. The committed fixture
(`tests/fixtures/replay.json`, made from the tables by
`reason8/replays/fixture.py`) is trimmed and anonymised: players become
`Player1`…, spectators `Spectator1`…; user ids, the game and match id, the
start time and the file name are replaced; chat text and map labels are
replaced with placeholders.

Things the parser output loses before the document: the raw script and setup
text (they contain names and IPs), `hostSettings` (IPs; only `server_match_id`
is kept), SPADS settings, the parser's `chatlog` (the same as the `chat`
events), Lua messages (camera state, mouse positions, FPS, selected units and
similar), system and log messages, and sync and frame packets.

BAR's always-on gadgets broadcast each player's camera
(`luarules/gadgets/data_camera_broadcast.lua`, `=` prefix plus 2-byte
validation tag, every 0.10-0.35 s, 14-bit packed floats) and ground cursor
(`luarules/gadgets/cmd_mouse_pos_broadcast.lua`, UTF-8 `£` / `0xC2 0xA3` plus
2-byte validation tag, every 0.12-0.35 s) as `NETMSG_LUAMSG` packets in every
`.sdfz` replay. Neither is parsed into the tables today, so both stay
available directly from the raw `.sdfz` files when needed.

One Lua message is read separately: the list of user widgets each player had
installed, which BAR sends one second into the game. `reason8 widgets` reads
it straight from the `.sdfz` files into `data/widgets/`
([`automation-widgets.md`](../research/automation-widgets.md)).

## Time

Every event has `frame`, the simulation frame relative to game start (30
frames per second). It is computed from the demo's per-packet game time and
the `STARTPLAYING` packet with countdown 0. **Pregame events have negative
frames.** These are start-position picks, lobby chat and map drawing during
the countdown. Frames within a game are exact: packet times fall on 1/30 s
boundaries.

- Game start: the `start` event, frame 0.
- Game end: `meta.endFrame`. Every player sends its own `GAMEOVER` packet, and
  we take the first. `meta.gameTime` is the game length in seconds from the
  header.
- `meta.durationMs` is game time and `fullDurationMs` includes the lobby and
  countdown.

## Events

All events have `frame` and `type`. Most have `player`, the sender's player
number (`playerId` in `players` and `spectators`).

`cmd` (COMMAND, AICOMMAND, AICOMMANDS)
: See [Commands](#commands)

`select` (SELECT)
: `units`: the unit ids the player selected. A `COMMAND` applies to the
  current selection.

`start` (STARTPLAYING (countdown 0))
: (none)

`startpos` (STARTPOS)
: `team`, `ready`, `x`, `z`. Sent every time a player moves their start point;
  the last one per team wins. `players[].startPos` already holds the final
  position.

`gameover` (GAMEOVER)
: `winners` (ally team ids). One per player.

`chat` (CHAT)
: `to`, `message`. Per Recoil's `ChatMessage`: 252 = allies, 253 = spectators,
  254 = everyone, any other value is a player id (private message).

`mapdraw` (MAPDRAW)
: `action` (`point`, `line`, `erase`), `x`, `z`, and `x2`, `z2` for lines,
  `label` for points, `from_lua`

`share` (SHARE)
: `to_team`, `units` (true if the selected units were given), `metal`,
  `energy`

`setshare` (SETSHARE)
: `team`, `metal`, `energy`: the share-overflow fractions

`aishare` (AISHARE)
: `ai`, `from_team`, `to_team`, `metal`, `energy`, `units`

`team` (TEAM)
: `action` (`giveaway`, `resign`, `join_team`, `team_died`, …), `param`

`playerleft` (PLAYERLEFT)
: `reason` (0 lost connection, 1 left, 2 kicked)

`pause` (PAUSE)
: `paused`

`quit` (QUIT)
: (none)

`chat`, `mapdraw`, `share`, `setshare` and `aishare` are kept for team
communication.

### Commands

```json
{
  "frame": 1140,
  "type": "cmd",
  "player": 8,
  "via": "AICOMMANDS",
  "ai": 255,
  "team": 8,
  "units": [28370],
  "cmd": "BUILD",
  "cmd_id": -162,
  "unit": "armmex",
  "opts": ["shift"],
  "params": [5200, 38.1, 6704, 1]
}
```

`via`
: `COMMAND`: the player clicked; it applies to the player's current selection
  (`select` events), so there is no `units` field. `AICOMMAND`: one command
  for one unit (`units` has one id). `AICOMMANDS`: a batch; `units` is the
  target unit for each command when the packet is pairwise, otherwise every
  command goes to all listed units.

`ai`
: `aiId` for the AICOMMAND packets. **255 means a LuaUI widget of a human
  player**, not a bot. BAR widgets send many orders this way: the pregame
  build queue, area mex, build splitting, formation moves, and queue clean-up.

`team`
: The commanding team: the player's team, or the bot's team for a real AI
  (`ais[].teamId`). Taking over a teammate's units (`team` events with
  `join_team`) is not tracked; we use the player's starting team.

`cmd`, `cmd_id`
: Name and raw id. Negative ids are BUILD. Engine names come from `Command.h`.
  BAR custom commands come from BAR's `modules/customcommands.lua`: `PRIORITY`
  34571, `UNIT_SET_TARGET` 34923, `FACTORY_GUARD` 13921, `STOP_PRODUCTION`
  13923, `QUOTA_BUILD_TOGGLE` 23000, `AREA_MEX` 30100, `SHARE_UNIT` 30102, and
  others. An unknown id becomes `CMD_<id>`.

`unit`
: For BUILD, the unit's name (`unitdefs[-cmd_id]`). The table comes from the
  `UNITDEFS` Lua message BAR writes into every replay, bot games included.

`opts`
: Modifier keys: `shift`, `ctrl`, `alt`, `meta` (space), `right` (right mouse
  button), `internal`

`params`
: Raw parameters. Floats are rounded to 2 decimals.

`pos`, `inner`
: For INSERT only: the queue position and the inserted command (`cmd`,
  `cmd_id`, `unit`, `opts`, `params`), instead of `params`

**BUILD orders.**

- *Structure* (placed by a constructor or commander):
  `params = [x, y, z, facing]` (facing 0–3 = S, E, N, W). Without `shift` it
  **replaces** the builder's queue; with `shift` it is appended.
- *Factory* (unit production): `params = []`. Each order adds 1 unit, ×5 with
  `shift`, ×20 with `ctrl`. With `right` it **removes** that many from the
  queue. `alt` puts it at the front. `Replay.build_orders()` turns this into a
  signed `count`.
- *Pregame queue*: what the player queued before the start is sent in the
  first half second (frames 5–13) as `AICOMMAND` (`ai` 255) BUILD orders for
  the commander, all with `shift`. This is the planned opening; 12–15 of 16
  players used it in each of our 8v8 games.
- A single shift-drag sends one BUILD per spot in the same frame (we saw 64
  wind turbines at once). Many of them are never built.

**Queue edits.**

- `INSERT` (`cmd_id` 1): with `alt`, `pos` is a queue index (mostly 0, the
  front); without it, `pos` is a command *tag*.
- `REMOVE` (2): with `alt`, `params` are command ids to remove; without it,
  `params` are command *tags*. Tags are assigned at run time and are **not**
  in the replay, so removal by tag can't be resolved without re-simulating the
  replay. Widgets send thousands of these per game.
- `STOP` (0) clears the queue, and `WAIT` (5) pauses it.
- For factories, `ctrl` on INSERT and REMOVE targets the build queue rather
  than the rally orders.

**Factory settings.**

- `REPEAT` (115): `params [1]` on, `[0]` off. With repeat on, a factory keeps
  cycling its queue, so one order can produce many units.
- `QUOTA_BUILD_TOGGLE` (23000): `[1]` switches a factory to quota mode. The
  quotas themselves are local to BAR's `unit_factory_quota` widget and are
  **not** in the replay; only their effect is. The widget sends `INSERT` with
  `opts ["alt","ctrl"]` and an inner BUILD with `["internal","alt"]`.
  `BuildOrder.quota` marks these.
- `FACTORY_GUARD` (13921) sets whether new units guard the factory.
  `STOP_PRODUCTION` (13923) clears the queue.

## Commands aren't outcomes

A replay records what players **asked for**, not what happened. A BUILD order:

- can be replaced (a structure order without shift), dequeued (a factory order
  with `right`), removed by tag (`REMOVE`) or cleared (`STOP`,
  `STOP_PRODUCTION`);
- can be given to a builder that dies, can't reach the spot, or never gets to
  it (drag-placed rows of turbines);
- can turn into many units (`REPEAT`, ×5/×20 orders), or appear without the
  player clicking anything (quota widget, pregame queue).

So for openings, the data tells us the **order sequence** and how it was
given. Use frame, `via`, `queued`, `count`, `inserted` and `quota` to tell
"ordered" from "probably built", for example by dropping orders that were
dequeued or replaced soon after. Knowing what was actually **finished** needs
re-running the replay headlessly. The only outcome data in the replay is in
`statistics`:

- `teamStats[team]` is a list of snapshots with `frame`,
  `metalUsed`/`Produced`/`Excess`/`Received`/`Sent`, the same for energy,
  `damageDealt`/`Received`, and
  `unitsProduced`/`Died`/`Received`/`Sent`/`Captured`/`OutCaptured`/`Killed`.
  In the 2026.09 replays we looked at there is **only one snapshot per team,
  at the end of the game** (its frame is rounded up to the 15 s stats period,
  so it can be slightly past `endFrame`). There is no time series.
- `playerStats` holds command and input counters per player.

## Tables

The parsed replays are kept only as Parquet tables, one row per command,
selection, event, player, statistics sample and game, so that a pass over many
games reads only the columns it needs. Code: `reason8/replays/tables.py`. Why:
[ADR 0011](../decisions/0011-parse-replays-into-tables.md); layout:
[ADR 0010](../decisions/0010-download-and-store-the-data.md).

### What the tables hold

Everything in the [document](#document) but the names of players and
spectators. `replay_tables()` turns a document into rows and refuses one with
a field it has no column for (`UnknownField`), or a value its column can't
hold exactly (`TypeError`): a parser that starts emitting something new fails
its replays, with the error in the index, instead of losing the field.
`replay_documents()` gives the documents back; on the 399 replays of
2026-10-14 and 2026-10-15 they are equal to the parsed documents without the
names ([measured below](#measurements)).

Every table has `replay`, the replay's file name without `.sdfz`, the key that
joins them all. A replay's rows are together, the replays in name order.

`games`
: *Row:* a replay.
: *Columns:* `sdfz_bytes` (the size of the replay file, to tell whether it
  changed), `parser`; from `meta`: `match_id` (Int64, from `serverMatchId`;
  joins the match dumps), `game_id`, `engine`, `game`, `map`, `start_time`,
  `duration_ms`, `full_duration_ms`, `winning_ally_teams`, `start_pos_type`,
  `demo_version`, `game_time`, `wallclock_time`, `start_frame`, `end_frame`;
  `ally_teams` (a list of id, player count and start box), `modoptions`,
  `mapoptions` and `restrictions` (lists of `name`/`value`;
  `tables.options_dict()` turns one back into a dict), `unitdefs`;
  `statistics_teams` (the teams the end-of-game statistics list, in order,
  some of them without samples; null when the replay has no statistics) and
  `statistics_winning_ally_teams`.

`players`
: *Row:* a player, AI or spectator of the start script, in the replay's order:
  players, then AIs, then spectators (`slot`).
: *Columns:* `role` (`player`, `ai`, `spectator`), `player_id` (players and
  spectators; the `player` of the events), `ai_id` (AIs), `team_id` and
  `ally_team_id` (null for spectators; join the `team` of the events and
  `ally_teams`), `user_id` (joins the match dumps), `faction`, `rank`, `skill`
  (as written, e.g. `"[45.67]"`), `skill_uncertainty`, `start_x`, `start_y`,
  `start_z` (where the team started), and for AIs `ai_name`, `ai_short_name`
  and `ai_version`. No names of players or spectators.

`commands`
: *Row:* a command (`cmd` event); an `AICOMMANDS` packet gives a row per
  command.
: *Columns:* `seq`, `frame` (Int32), `player`, `team`, `ai` (Int16), `via` (an
  enum of `COMMAND`, `AICOMMAND`, `AICOMMANDS`), `units` (List of Int32, null
  for `COMMAND`, which applies to the player's current selection), `command`
  and `command_id`, `unit` (the unit a BUILD orders), `options` (UInt8, the
  bits of `OPTION_BITS`: 4 meta, 8 internal, 16 right, 32 shift, 64 ctrl, 128
  alt), `params` (List of Float32, null for NaN), and `x`, `z` (Float32) and
  `facing` (Int8) for a BUILD of a structure. For an INSERT whose inserted
  command could be read, `inserted` is true, the columns above describe the
  inserted command, and `insert_options` and `insert_position` are the
  INSERT's own; an INSERT of an INSERT keeps the inner one's raw parameters.

`selections`
: *Row:* a `select` event.
: *Columns:* `seq`, `frame`, `player`, `units` (the new selection). A
  `COMMAND` applies to the player's last selection before it in `seq`.

`events`
: *Row:* an event that starts, ends or interrupts a player's game: `start`,
  `gameover`, `team`, `playerleft`, `pause`, `quit` (`type`).
: *Columns:* `seq`, `frame`, `player` (null for `start` and `quit`), `action`
  and `param` (`team`: `resign`, `team_died`, … and its parameter), `reason`
  (`playerleft`), `paused` (`pause`), `winners` (`gameover`).

`chat`
: *Row:* a chat message.
: *Columns:* `seq`, `frame`, `player`, `to` (a player id, or 252 allies, 253
  spectators, 254 everyone), `message` (the text, as written).

`drawings`
: *Row:* a map drawing (`mapdraw` event).
: *Columns:* `seq`, `frame`, `player`, `action` (`point`, `line`, `erase`),
  `x`, `z`, `x2` and `z2` (lines), `label` (points), `from_lua`.

`start_picks`
: *Row:* a move of a start point before the game (`startpos` event). The last
  one per team wins; `players.start_x`/`start_z` hold where the team started.
: *Columns:* `seq`, `frame`, `player`, `team`, `ready`, `x`, `z`.

`shares`
: *Row:* a resource or unit share, or a change of share levels: `share`,
  `setshare`, `aishare` (`type`).
: *Columns:* `seq`, `frame`, `player`, `ai` (`aishare`), `team` (`setshare`:
  the team whose levels are set), `from_team` (`aishare`), `to_team` (`share`,
  `aishare`), `selected_units` (`share`: the player's selected units went
  too), `units` (`aishare`: the units given), `metal` and `energy` (the
  amounts given, or for `setshare` the share levels).

`team_statistics`
: *Row:* a sample of a team's end-of-game statistics (`statistics.teamStats`);
  in the replays we looked at, one per team, at the end of the game.
: *Columns:* `team_id`, `frame`, `metal_used`, `metal_produced`,
  `metal_excess`, `metal_received`, `metal_sent`, the same for energy,
  `damage_dealt`, `damage_received` (Float64), `units_produced`, `units_died`,
  `units_received`, `units_sent`, `units_captured`, `units_out_captured`,
  `units_killed` (Int32).

`player_statistics`
: *Row:* a player's counters (`statistics.playerStats`), in the replay's
  order; they include player ids that are in no other table (players who
  joined and left).
: *Columns:* `player_id`, `num_commands`, `unit_commands`, `mouse_pixels`,
  `mouse_clicks`, `key_presses`.

`seq` is the position of the event in the replay's stream, numbered across
`commands`, `selections`, `events`, `chat`, `drawings`, `start_picks` and
`shares`: sorting the rows of a replay from these tables by `seq` gives the
events in the order they happened. A `player` is a `player_id` of `players` (a
player or a spectator), a `team` a `team_id`.

### Files

Each day has one file per table, `tables/date=<day>/<day>.<table>.parquet`, in
the same partitions as the replays ([`dataset.md`](dataset.md#data-layout)).
Strings are dictionary-encoded by the Parquet writer; files are compressed
with zstd (level 9), with statistics, in row groups of 16,384 rows, so a scan
of the opening skips the rest of each game. Every file holds the layout
version (`reason8.tables/2`) in its metadata. A day whose files hold another
version, or lack a table, is not read: a pass says so and leaves it out, and
`reason8 parse` rebuilds it from the replays of that day. A change to the
layout is a new version, and the replays are parsed again.

`reason8 parse` stages the rows of each replay in small files
(`tables/_staging/<day>/`). When the replays of a day are done, every table of
the day is streamed into a new file that also copies the rows of the replays
it already held, written under a temporary name and renamed into place,
`games` last. A run that stops halfway leaves the day as it was, or with some
tables ahead of `games`, which lists what the day holds; the next run does the
day again. `reason8 sync` copies the `tables` area and merges its
`_index.jsonl`.

### Reading

```python
from datetime import date

from reason8.replays import tables

# since inclusive, until exclusive
source = tables.open_source(since=date(2026, 10, 14), until=date(2026, 10, 28))
# a row per build order, counted as Replay.build_orders() does
opening = tables.build_order_frame(
    source.scan(tables.COMMANDS), until_frame=8 * 60 * 30
).collect()
```

A pass over the parsed replays opens them with `open_source()`, which reads
the days asked for, leaves out the days of another layout, and can read some
replays or tables only. `replay_headers()` makes a `Replay` of the game's
setup from rows of `games` and `players`, so that `Replay.teams()`, the
positions and the game's lobby options work as on the document, and
`replay_documents()` gives whole documents from the rows of every table:

```python
source = tables.open_source(since=date(2026, 10, 14), until=date(2026, 10, 15))
headers = tables.replay_headers(
    source.scan(tables.GAMES).collect(), source.scan(tables.PLAYERS).collect()
)
```

From these, `Replay.build_orders()` (with `count`, `queued`, `inserted` and
`quota`), `Replay.teams()`, the action counting of `reason8.analysis.apm`
(commands, selections and events in `seq` order) and what the opening dataset,
first contact and the position check take from a replay are read. The tests
check them against the documents of the fixture and of synthetic replays.

## Measurements

What parsing costs and what the tables take, with sdfz-demo-parser 5.15.1 on a
WSL2 machine with 32 threads.

- **Failures are rare.** None of the first 100 replays of the slice (68 game
  versions from test-30166 to test-32018, 6 engines) failed, and the game and
  engine version of every one matched the match dump's. Of the 42,909 replays
  of the slice, 5 fail to parse. A truncated and a non-gzip file are recorded
  as errors (`unexpected end of file`, `incorrect header check`).
- **Parse time** is proportional to the number of events (correlation 0.996 on
  the first 100, about 17 µs per event): an 8v8 replay has about 100,000
  events (Glitters 88k, Isthmus 130k, Rosetta 162k on average), a 1v1 a tenth
  of that. Parsing, making the rows and staging them takes 3.5 s per replay in
  a worker, 0.92 s of wall time per replay with 4 processes. Over the slice
  the parse index records 88.5 hours of compute for 42,931 replays (7.4 s per
  replay, most of them parsed with 24 jobs). The parser binary uses 150 to 400
  MB of RAM per process.
- **Everything comes back.** `replay_documents()` gives back the parsed
  document of each of the 399 replays of 2026-10-14 and 2026-10-15, but for
  the names, and so do 8 replays of every tenth day of the slice from
  2025-12-10 on and one replay with AIs.
- **Reading is fast.** The build orders of the first 8 minutes of every game
  of two weeks (2,830 replays, 6.2 million orders) take 2.4 s to collect as a
  Polars frame (`build_order_frame(..., until_frame=14400)`), 53 s when each
  is also made into a `BuildOrder`. The frame filter skips row groups:
  counting the BUILD commands takes 1.1 s for whole games and 0.26 s for the
  first 8 minutes.

### Size of the tables

The 399 replays of 2026-10-14 and 2026-10-15:

| Table             | Rows       | Size     | Bytes per row |
| ----------------- | ---------- | -------- | ------------- |
| commands          | 46,704,021 | 572.8 MB | 12.3          |
| selections        | 1,166,083  | 13.2 MB  | 11.3          |
| events            | 24,504     | 0.2 MB   | 8.2           |
| chat              | 66,239     | 1.0 MB   | 15            |
| drawings          | 229,393    | 3.9 MB   | 17            |
| start_picks       | 100,777    | 1.0 MB   | 9.9           |
| shares            | 61,415     | 0.5 MB   | 8.1           |
| team_statistics   | 6,368      | 0.4 MB   | 63            |
| player_statistics | 10,466     | 0.1 MB   | 10            |
| players           | 9,158      | 0.1 MB   | 11            |
| games             | 399        | 0.1 MB   | 250           |
| all               |            | 593.3 MB |               |

That is 1.49 MB per replay, about 300 MB a day, and about 64 GB for the whole
slice. `seq` costs 2.5 bytes a row of `commands` (221 MB a day without it, 278
MB with it); storing instead how many other events come before each command
would cost about the same, but a command's place would then depend on its row
number. Half of the commands table is `params`: map coordinates as float32
take about 2.5 bytes each after compression, and storing them as integer
hundredths or as separate columns saves under 10%. zstd level 9 is 3% smaller
than level 3 and costs nothing measurable when writing.
