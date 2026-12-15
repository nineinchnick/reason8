# The bot's event file

Our BARb library writes what it did in a game to a file of its own, one JSON
object per line, and `reason8 bot check`, `reason8 eval fights` and the
comparisons of the inputs read that file. The engine's log is for people
([ADR 0018](../decisions/0018-report-through-an-event-file.md)). This document
is the schema: where the file goes, how it is written, what every line holds,
and how a reader treats what it does not know.
[Machine-learning terms](architecture.md#the-terms).

## Where it goes

One file per game for all the AIs of our library in the engine's process, in
the engine's writable data directory, next to its log (`infolog.txt`) and its
demos (`demos/`):

```
<write dir>/reason8/events/<YYYY-MM-DD_HH-MM-SS>_<process id>_<AI short name>.jsonl
```

The time is when the first AI of the library started, in UTC as the engine
names its demos (`2026-12-01_09-12-02-251_<map>_<engine>.sdfz`), so that a
file and the replay of its game start within seconds of each other; the
process id keeps apart two games of different processes, a suffix (`_2`, ...)
two games of one process started in the same second, the short name two builds
of the library in one game (each is a library of its own and writes its own
file). A headless run's folder (`reason8 headless run`, `reason8 eval games`)
is its writable data directory, so its file is `run/reason8/events/*.jsonl`;
on a player's machine it is the `reason8/events/` folder of the BAR data
folder. The library asks the engine for the folder
(`DataDirs_Roots_locatePath`, writable, created when missing), on Linux and
Windows alike, and opens the file with a UTF-8 path.

One file for the process rather than one per team: the AIs of a game run in
one engine process, one after the other, so one file with one buffer and one
writer is the least that can go wrong (no two writers to keep apart, one file
handle), and every line carries its team and AI.

## How it is written

- The lines of every AI go to one buffer in memory, under a lock. The buffer
  is written out at the start of a frame (the governor's update, before any AI
  decides) when it holds 64 KiB or 10 game seconds have passed since the last
  write, and when an AI ends; whole lines only, so a crash leaves at most a
  last line cut short, which a reader drops. A buffer that reaches 4 MiB
  within one frame is written out at once, so the memory it takes stays
  bounded.
- A library unloaded without its AIs ending (one whose start failed) writes
  out its buffer as it goes. A known limit: an AI whose start fails after the
  file was opened is never released by the engine, so the file stays open for
  the rest of the process, and a later game in that process adds to it rather
  than starting its own.
- A game's file stops at 256 MiB, with a last line of kind `capped`: at the
  rates measured below, 451 game minutes of a game with the army model off
  (595 KB a minute) and 175 with it on and its inputs written (1,530 KB), so a
  game of an hour or two is never cut short.
- The AI option `event_file=off` writes no file; the first AI of the library
  to start decides it, and the folder, for all of them. When the folder cannot
  be written, or a write fails (a full disk), the library writes nothing more,
  says so once in the engine log and the game goes on.
- `ai/native/Events.h` and `Events.cpp` hold the writer, `test_events.cpp`
  tests it (numbers, strings, the buffer, the cap, a path with a space and a
  letter outside ASCII, `\n` line ends on Windows too), and `build.sh` runs
  the test before every build, for Windows as a Windows program.

## A line

```json
{
 "v": 1,
 "frame": 90,
 "team": 1,
 "ai": 0,
 "kind": "order_wait",
 "unit": 100,
 "unit_def": "armcom",
 "builder_kind": "commander",
 "frames": 300
}
```

(written on one line). Every line starts with the same header:

`v`
: The schema version, 1.

`frame`
: The game frame (30 a second); -1 before the game starts.

`team`, `ai`
: The team and the skirmish AI id it is about; -1 for the file's own lines.

`kind`
: What the line is (below); the fields of its kind follow.

Numbers are numbers at full precision: the shortest text that reads back as
the same float or double, `null` when not finite. Ids (units, features, metal
spots, threats) are integers, enums short strings (`help_build`,
`model_chose`), lists JSON arrays. A field that does not apply is left out.

## Versions and what a reader does not know

The library and the readers change on their own, so:

- a new kind or a new field does not change `v`; a reader ignores a kind or a
  field it does not know;
- `v` goes up only when the meaning or type of a field that is there changes;
  a reader skips a line of a version newer than it knows and counts it;
- a line that is not JSON (the last one, cut off by a crash) is dropped and
  counted.

The kinds and their fields are listed once in the library, in
`REASON8_EVENT_KINDS` of `ai/native/Events.h`, and once in the reader,
`reason8.bot.events.KINDS`; a test fails when the two differ.

## Reading it

`reason8.bot.events` reads a file into one record per line, of a class per
kind whose attributes are the kind's fields (`None` when the line left one
out). `events.load(infolog)` gives a game's records: from the event files next
to the engine log when there are any (the files of the process that started
nearest the replay's start when a folder holds several games), else from the
engine log of a library that wrote no file, whose text lines
`reason8.bot.engine_log` turns into the same records. Old runs, games of other
builds are read that way. The library's engine log holds only its summaries
now, so for a game with `event_file=off` (its log says there is no event file)
every check of `reason8 bot check` that reads the records says
`not checked: this game has no event file` and none fails for it: a check
fails only on evidence. The same goes for `--engine-log` on a game that has
its event file: those checks say they read only summaries. `reason8 bot check`
says which (`log.source`), and `--engine-log` reads the engine log even when
there is a file, to compare the two.

## What it costs

Measured in 20.5-minute games on Supreme Isthmus, seeds 1 and 2 from both
sides, eight Reason8 teams with the neural policy (`batch_cap=1`,
`log_inputs=on`, the team pings on, the limits off) against eight BARb teams.
"Before" is main's logging in the same setting, a run of four games
(`team-pings-final2-policy-cap1-no-limits-20`); "with the army model" is a
game of seed 1 measured before the pings came, with the text lines still
written:

| game                               | games | event file, KB/min | the bot's engine log, KB/min | writing, ms/min | building lines, ms/min |
| ---------------------------------- | ----: | -----------------: | ---------------------------: | --------------: | ---------------------: |
| before: text lines only            |     4 |                  - |                          700 |               - |                      - |
| the file, engine log summaries     |     4 |                595 |                          0.6 |            0.77 |                   14.3 |
| `event_file=off`, summaries only   |     2 |                  - |                          0.6 |               - |                      - |
| with the army model and its inputs |     1 |              1,530 |                        1,345 |            1.75 |                   25.6 |

A game's engine log went from 13.5 MB to 0.6 MB. In every team of the four
games with the file, the summaries the engine log keeps (decisions by outcome,
orders given and carried out, waits, the pings and fights) equal the same
counts from the event file. A decision of the builders takes a median of 2.67
ms per team with the file, 2.48 ms without it and 2.87 ms with main's text
lines (the teams' medians spread from 2.25 to 3.49 ms); no decision took 50 ms
or more. The time is in building the lines, in the decisions themselves;
writing the file is under a millisecond per game minute, at the start of
frames.

## The kinds

The file and the AIs:

`file`
: The first line, once per file: `schema`, `short_name`, `engine` (the engine
  it runs in), `built_for` (the engine the library was built for), `started`
  (UTC), `pid`, `cap_bytes`.

`start`
: An AI starts: `short_name`, `engine`, `built_for`, `options` (the AI's own
  options that were set: `command_budget`, `reaction_delays`, `skill`,
  `batch_cap`, `army_control`, `team_pings`, `share_builders`, `log_inputs`,
  `event_file`, `general_tilt`, `general_tilt_levels`, `general_tilt_scale`,
  `general_diagnostic`, `general_retreat`, `general_retreat_cut`).

`notice`
: A message with `code` and `text`. The codes include `no_model`,
  `policy_unreadable`, `no_factory_counts`, `army_off`, `army_missing`,
  `army_unreadable`, `army_control_unknown`, `no_reaction_delays`,
  `engine_mismatch`, `inputs_on`, `inputs_off` (the AI option `log_inputs`).
  For `construction_interrupted`, the text gives the builder, the source of
  the move (`player` or `unknown`) and how many queued sites it replaced.
  Older runs can also report `barb_recovery` when a movement failure cleared a
  construction queue.

`model`
: A model file read: `role` (`policy`, `army`), `name`, `file`, `sha256` and
  `bytes` of the file, `read_seconds` (`null` when another AI of the process
  read it), `megabytes` in memory; the policy's `weights`, `answers`,
  `inputs`, `skill`, `skill_source`, `batch_cap`, `metal_spots`,
  `first_spot_metal`; the army model's `weights`, `reaction_band`; the
  policy's and the army model's `state_format`, the state format of the
  entities the library gives it ([`in-game.md`](in-game.md#the-entities)). The
  policy's `map_awareness` flag says whether it reads the twelve map inputs
  even if every logged value is zero. For older event files the checker uses
  logged field names or the supplied policy file.

`factory_counts`
: `file`, `unit_types`.

`release`
: An AI ends: the file's `lines` and `bytes` so far, `flushes`, `write_ms`
  (time spent writing the file), `emit_ms` (time spent building lines),
  `dropped` (lines past the cap or after a failed write).

`capped`
: The last line of a file that reached its cap: `bytes`.

The command governor
([ADR 0004](../decisions/0004-play-under-human-like-limits.md)):

`governor_mode`
: `mode` (`defer`, `count`, `off`), `band`.

`governor_minute`
: A game minute: `minute` (from 1), `part` (the last one, cut short), the
  tally `seen`, `sent_at_once`, `sent_later`, `deferred`, `collapsed`,
  `withdrawn`, `expired`, `dropped`, `failed`, `actions`, `worst_delay`
  (frames), `held` and `action_frames`. The governor counts a direct army move
  without Shift as `expired` in the minute it discards the move, even if the
  AI gave the order in an earlier minute. It costs no action. The reader
  treats missing `withdrawn` and `expired` fields in older files as zero.
  `withdrawn` also counts the held orders of a unit the bot's own army control
  takes from BARb (`control_taken_late`). `by_recipient` splits the minute by
  the class of the unit a command goes to (`army`, `scout`, `builder`,
  `factory`, `commander`, `other`, told from the unit def as
  `reason8.analysis.unit_classes` tells them, with every fighting or
  supporting mobile class as `army`) and then by priority (`high` for builds
  and for builders and factories, `normal` for the rest), each with `seen`,
  `sent` (at once or later), `deferred`, `held` (at the end of the minute) and
  `delay_frames` (the frames the commands sent later in the minute were held,
  summed). A class or priority with nothing is left out. Files from before it
  have no `by_recipient`.

`governor_total`
: At the end: the same tally, `by_topic` (commands by the engine's command
  topic), `not_governed`.

The scripts:

`start_position`
: The start position chosen: `map`, `x`, `z` (the AI's start), `position`,
  `role`, `usual_spots`, `distance` (to the position's start; -1 when the map
  has no usual spots for it), `reach` (of the usual spots used).

`state`
: The live state every 30 game seconds: `wind`, `metal`, `metal_storage`,
  `metal_income`, `metal_expense`, the same for `energy`, and `standing` (the
  team's finished units by name).

`reaction_wait`
: An idle unit waits its reaction delay: `unit`, `frames`.

`contact`
: The team's first contact: `contact_frame`, `what` (`armck by corak`).

The builders' next orders
([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md),
[ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)).
A builder's fields are `unit`, `unit_def` and `builder_kind`; once a unit is
gone only `unit`:

`decision`
: A decision for an idle builder: its place `x`, `z`; `again` (drawn again in
  the same decision after an order that could not be given); `outcome`
  (`model_chose`, `below_threshold`, `nothing_possible`, `no_answers`);
  `answer` and `p` (the one chosen, or the most likely below the threshold);
  `candidates` (answers at 5% or more), `possible` (after the mask), `answers`
  (all); `top` (the five most likely possible, `[answer, p]`); `held_back`
  (answers it could not carry out lately).

`batch_choice`
: A later order of a batch: `position` (2 for the second), `outcome`,
  `answer`, `p`.

`batch_follows`
: What that order is decided from, for a decision whose entities are written:
  `position`, `follows` (the order before), `dx`, `dz`, `placed`, `stop` (the
  policy's probability that the batch ends), `ends`.

`batch_ended`
: The batch ends before `position`: `answer`, `why` (`not_given`, with
  `reason`, `guard`, `wait`, or `reclaim_unit`).

`not_carried_out`
: An order that cannot be given or did not turn into work: `answer`, `reason`
  (text), `code` (`refused`, `search_refused`, `ended_at_once`), `then`
  (`drawn_again`, `waits`, `decided_again`, `falls_back`,
  `the_next_one_falls_back`).

`not_tried`
: `answer`, `draws`: drawn but never tried after that many draws.

`fell_back`
: Nothing drawn could be given: `answer`, `p`, `tried`, `possible`.

`order`
: An order given (`position` 1) or queued after it (2, 3, ...): `answer`,
  `command` (`build`, `help_build`, `repair`, `reclaim`, `reclaim_unit`,
  `resurrect`, `guard`), `built`, `units` (a factory's), `x`, `z`, `target`,
  `spot`, and `place`: how the place or target was chosen, with `pick`
  (`target`, `spot`, `site`), `what` (`usual_spot`, `metal_spot`,
  `geothermal_vent`, `site`, `unit`, `feature`, `under_construction`,
  `factory`), `by` (`policy`, `nearest_unseen`, `nearest_to_policy_place`,
  `policy_cell`, `site_near_policy`, `site_where_it_stands`, `factory_counts`,
  or `nearest` for the nearest candidate), `rank` (from 1), `p`, `seen`,
  `candidates`, `cells`, `usual_rank`, `mean` (a factory order: what players'
  orders make).

`order_wait`
: The model chose nothing or `stay_idle`: the builder waits `frames`.

`tower_on_fight`
: A construction turret put on fight next to its own place, as players leave
  theirs: the model does not decide for it.

`rezbot_woken`
: Something entered the reach of a rezbot waiting with nothing to do: the
  model decides for it again.

`queued_left_out`
: `answer`: a queued order whose target went away before it was sent.

`carried_out`
: `answer`, `chosen_frame`, `queued` (an order queued after the batch's
  first). This records an order in the player's history. Construction at that
  site can still be interrupted.

`order_ended`
: `answer`, `end` (`done`, `unfinished`, `interrupted`, `nothing_started`,
  `stuck`, `timed_out`, `not_needed`, `retreated`, `destroyed`, `given`),
  `lasted` (frames). For a builder's construction batch, `done` requires all
  its sites to finish. A move that replaced remaining sites ends the batch as
  `interrupted` when the builder goes idle. A builder handed to BARb to
  retreat ends as `retreated`. A builder given away or captured ends as
  `given`.

`placed_again`
: A build that started nothing, at another place: `answer`, `attempt`,
  `attempts`, `refused_x`, `refused_z`, `x`, `z`, `place`.

`not_placed_again`
: `answer`, `reason`, `code` (`refused`, `search_refused`).

`barb_ordered`
: BARb gave a unit left to it a task: `answer`.

`stands_nowhere`
: `unit_def`: a structure that can stand nowhere on the map, never given.

`inputs`
: The model's inputs of every fourth decision of a team: `inputs`, by name, a
  number, a name, or `null` when missing; zeros left out.

`entities`
: The policy's entities of every 32nd decision: `centre` (`[x, z]`), `units`
  (`[id, type, side, task, dx, dz, health, build, age, flags]`), `features`
  (`[id, dx, dz, metal, energy, wreck]`), `spots`
  (`[index, dx, dz, metal, state]`), in the order of their slots.

`decision_times`
: Every 512 decisions of a team and at the end (`final`): `decisions`,
  `median_ms`, `p99_ms`, `max_ms` of the whole decisions; `frames`,
  `frame_median_ms`, `frame_p99_ms`, `frame_max_ms` count each frame with
  decisions once, including the latest frame. They use the sum of decision
  times in that frame up to the report. The site search fields are
  `search_places`, `search_ms`, `empty_ring_places`, `empty_ring_ms`,
  `search_refused` and `searches_skipped`.

`policy_times`
: `gather_ms`, `network_ms` (means), `decisions`.

`slow_decision`
: A decision that took 50 ms or more, where its time went: `ms` in all, then
  by step, `ended_ms` (ending the order the builder was on), `decided_ms` (the
  model and the choice), `prepared_ms` (places and targets, choices drawn
  again), `fell_back_ms`, `batched_ms` (later orders of a batch), `given_ms`;
  `search_ms` and `search_places` of BARb's site finder, `write_ms` of the
  event file, `draws`, `answer`.

The pings to the team about big fights
([ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md)), whose
`tally` holds what the fight was: `enemy_most` (the most enemy army seen near
it), `own_at_most` (the own army then), `enemy_now`, `own_now`, `own_lost`,
`structures_lost`, `enemy_lost`:

`pings_state`
: At the start: `on`, and `text` saying why (the AI option `team_pings`, who
  would see the markers).

`ping`
: A marker put on the map: `ping` (`need_help`, `held`, `lost`), `label`, `x`,
  `z`, `fight`, `threat`, `threat_kind`, `after_s` (since the fight began),
  `tally`.

`ping_held_back`
: A ping a limit held back: `ping`, `limit`, its place `x`, `z` (none for a
  `need_help`), `fight`, `threat`, `threat_kind`, `tally`.

`fight_over`
: `fight`, `threat`, `threat_kind`, `seconds`, `big`, `tally`.

`ping_totals`
: At the end: `pings` and `held_back` by kind, `fights` over, `big`.

Sharing second-tier builders
([ADR 0021](../decisions/0021-share-second-tier-builders-and-pay-for-them.md)):

`tech_role`
: The team takes the tech role of its side, which has no teammate in its tech
  seat: the seat's `position`, `x`, `z`, the `distance` from the team's start
  to it, and the role the team's own seat has (`was`).

The events of gifts and payments name the kind of unit given or paid for in
`unit_kind`; the bot shares one kind, `second_tier_builder`.

`unit_given`
: A unit became a teammate's: `unit_kind`, `unit`, `unit_def`, the team it
  went `to` and the role of that team's seat (`to_role`), whether that team
  `paid`, and the giver's count of units of the kind `made` and `given` so
  far.

`unit_not_given`
: The game did not carry out a gift within 5 s: `unit_kind`, `unit`,
  `unit_def`, `to`. The unit goes to the next teammate or stays; `gives_up`
  after three in a row, when the team gives no more in this game.

`payment_sent`
: The team's one payment left it: `unit_kind`, the type of the unit paid for
  (`unit_def`, the builder the payee's factory makes), `to`, `to_role`, the
  `metal` sent, which is that type's price in the game, and the metal `stored`
  before.

`payment_not_sent`
: The team's metal did not drop within 3 s of a payment sent: `unit_kind`,
  `unit_def`, `to`, `metal`. That teammate is not paid for a minute.

`payment_seen`
: A teammate paid the team: `unit_kind`, `payer`, and how the team knows
  (`by`): `bot`, told by a bot of the same process, or `counters`, with what
  the payer `sent` in a second of the engine's counters, what the team
  `received` and the `price` of the team's builder: both count from 0.45 of
  it.

The army's answers
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)):

`army_base`
: `x`, `z`: where the commander starts.

`threat_begins`
: `threat`, `threat_kind` (`sighted`, `massing`, `economy`, `front`, `away`,
  `commander`), `first_frame`, `x`, `z`, `reaction_s`.

`threat_over`
: `threat`, `threat_kind`, `decisions`, `answers`.

`gesture`
: A gesture decided at a moment: `open` (threats open), `threats`
  (`[threat, slot]` of the threats joined), `position`, `answer` (`send`,
  `pull_back`, `in_place`, `other`, `none`), `drawn` (the answer chance gave
  from the `probabilities`: `answer` is `none` instead when the model would
  move no unit for it), `probabilities` (by answer), `threat` (the one
  answered, `null` for none), `ms`.

`army_inputs`
: A moment's inputs at its first gesture: `centre`, `moment`, `threats`
  (`[dx, dz, kinds, numbers...]`), `base`, `has_vector`, `vector_age`,
  `numeric` (the team's numbers of the builders' last decision, as the samples
  store them), `categorical`, `army`
  (`[id, type, dx, dz, health, order, order_dx, order_dz, order_age, group]`),
  `enemies` (`[id, type, dx, dz, health, flags]`), `hurt`
  (`[id, class, dx, dz, age, flags]`), `remembered`
  (`[id, type, dx, dz, age, flags]`), `allies` (`[id, type, dx, dz, health]`).

`answer_waits`
: `threat`, `answer`, `until` (the frame its reaction delay ends).

`answer_given`
: `threat`, `threat_kind`, `members` (the threats joined, the one answered
  first), `answer`, `units` (ids), `x`, `z`, `command` (`move`,
  `attack_move`), `decided_frame`, `after_frames` (since the threat began),
  `unreachable`, `skipped`, `moved` (from another answer).

`answer_not_given`
: `threat`, `answer`, `skipped`.

`hand_back`
: `threat`, `threat_kind`, `units`, `why`, `gone`, `with_barb`.

`hand_over`
: `threat`, `threat_kind`, `units`, `to` (the threat that keeps them).

`army_times`
: Every 50 decisions: `mean_ms`, `max_ms`, `decisions`.

`army_totals`
: At the end: `threats` and `gestures` (by kind and answer), `moments`,
  `moments_by_event`, `group_events`, `passed`, `handed_over`, `taken`,
  `handed_back`, `gone`, `taken_by_barb`, `held_at_end`, `mean_ms`, `max_ms`,
  `steps`.

The bot's own control of the whole army, with the AI option
`army_control=player` ([`in-game.md`](in-game.md#the-bots-own-army-control)):

`army_control`
: At the start: `mode` (`player`, `general`).

`control_taken_late`
: A unit taken from a task other than BARb's idle one, or with orders the
  governor still held: `unit`, `unit_def`, `task_type` (BARb's task type
  number), `withdrawn` (the held orders withdrawn).

`control_left`
: A unit that left the control task for another: `unit`, `unit_def`,
  `task_type` of the task it has now (-1 for none). It should not happen.

`control_foreign`
: One of the first 20 commands of an AI sent to a unit of the task that the
  controller did not give: `unit`, `topic` (the engine's command topic),
  `order` (an order rather than a setting such as a fire state).

`control_gesture`
: One gesture of the controller: `command` (`move`, `attack_move`), `queued`,
  `orders` (asked for), `given`, `unreachable` (sent to the nearest place the
  unit can reach instead).

`control_minute`
: A game minute: `minute` (from 1), `part` (the last one, cut short), `units`
  (in the task at its end), `taken`, `left`, `gone` (destroyed or given away),
  `withdrawn`, `foreign_orders`, `foreign_settings`, `move_failed` (the
  engine's reports of a unit that could not move on, which BARb is not told
  of).

`control_totals`
: At the end: `taken`, `left`, `gone`, `held_at_end`, `withdrawn`,
  `foreign_orders`, `foreign_settings`, `move_failed`, `gestures`,
  `orders_given`.

The controller that decides the army's gestures with the player army models
([`army-control-models.md`](army-control-models.md#in-the-game)):

`control_models`
: At the start: `folder`, the SHA-256 of the manifest and of each model file
  (`manifest_sha256`, `clock_sha256`, `first_move_sha256`,
  `selection_state_sha256`, `selection_replacement_sha256`,
  `destination_sha256`), and the AI options `other_as_fight`,
  `clamp_game_time` and `log_inputs`.

`control_decision`
: A gesture the controller decided: `model` (`first_move` before the first
  MOVE, else `clock`), `p` (the clock's four chances: nothing, another
  command, MOVE with the same group, MOVE with a new group), `first_move_p`
  (-1 after the first MOVE), `drawn` (the class drawn), `command` (`move`,
  `fight`), `trees` (`state` or `replacement`, the trees that chose the
  units), `candidates`, `selected`, `other_as_fight` (the stopgap made it a
  FIGHT), `clamped` (the stopgap held the game time at 20:00), `given` (units
  that got the order), `units` and `points` (their ids and places, `x`, `z`
  each, after the governor's correction of an unreachable place), `trips`
  (each unit's distance to its place), `ms` (the time of the decision).

`control_clock_inputs`
: With `log_inputs` on, every interval of 6 frames: `inputs` (the clock's 26
  inputs, in the manifest's order), `p`, `first_move_p`.

`control_move_inputs`
: With `log_inputs` on, every gesture: `trees`, `candidates` (every
  candidate's id), `chances` (each one's chance to be selected), `selected`,
  `sums` and `missing` (each of the 38 inputs summed over the candidates and
  counted where missing), `rows` (the full rows of up to 8: the selected ones
  first, as `unit` and `row`), and the destination's inputs: `group`,
  `features` (per selected unit, in order) and `grid` (the cells that are not
  0, as channel, row, column, units).

`control_army_minute`
: A game minute: `minute`, `units` (in the control task), their metal by where
  they stand between the nearest start of the own side and of the enemy's (the
  map's recommended starts, else the own start and its mirror): under 40% of
  the way (`metal_own_half`), 40% to 60% (`metal_middle`) or beyond
  (`metal_enemy_half`); `never_ordered` (units of the task the controller
  never gave an order), `idle_60s` (units of the task idle for 60 s or more),
  `intervals`, `drawn` (the classes drawn, by class), `first_move_draws`,
  `gestures`, `fights`, `clamped`, `mean_ms`, `max_ms`, `slow` (decisions over
  50 ms).

`control_times`
: At the end: `decisions`, `mean_ms`, `median_ms`, `p99_ms`, `max_ms`, `slow`,
  `gestures`, `fights`, `clamped`.

The general that decides where each class of the army stands, with
`army_control=general` ([`army-general-model.md`](army-general-model.md)), and
the matching, a stopgap for the officer, that places the units by it:

`general_models`
: At the start: `folder`, `manifest_sha256`, `general_sha256`, the AI options
  `tilt` (`0`, a number or `explore`), `tilt_levels` (the numbers `explore`
  draws from), `tilt_scale`, `clamp_game_time` and `log_inputs`, and
  `across_team` (the enemy player across the front).

`general_decision`
: A decision: `moment` (the state frame it saw), `tick` (made by the 30 s
  tick), `kinds` (the events that made it), `beta` (the tilt towards the enemy
  played), `beta_p` (the chance it had: 1, or one over the number of levels
  with `explore`), `block` (the 3-minute block it was drawn for, -1 when not
  drawn), `tilt_scale`, `clamped` (the stopgap held the game time at 18:00),
  `army_metal`, `army_units`, `classes` (for each class the player has:
  `class`, `units`, `metal` and `acted`, the class's share for each of the 144
  cells, tilted, that the matching placed it by), `orders` (`[unit, cell]` of
  each order, all in one gesture), `kept` (units in their cell idle or sent
  there, or stopped as near to it as they can get; not ordered), `on_the_way`
  (units still going to their cell, not ordered again), `reassigned` (units
  whose cell changed since the last decision), `first_orders`,
  `sent_elsewhere` (to another cell than their last order), `sent_again` (to
  the cell of their last order, which they stopped short of), `sent` at once
  and `held` by the governor, and `ms`.

`general_inputs`
: With `log_inputs` on, every decision: `moment` and `grid`, every input of
  the network (67 channels of 144 cells) as half-precision numbers,
  little-endian, in base64.

`general_gesture_resolved`
: A gesture whose orders the governor held is over: `decision`, `gesture` (0,
  the decision's one gesture), `held`, `sent_later`, `replaced` (by a newer
  order of the unit before it was sent) and `gone` (the unit died or left).

`general_minute`
: A game minute: `minute`, `units`, their metal by where they stand
  (`metal_own_half`, `metal_middle`, `metal_enemy_half`, as
  `control_army_minute` counts them), per class in `CLASS_NAMES`' order the
  units (`class_units`) and their metal by where they stand
  (`class_metal_own_half`, `class_metal_middle`, `class_metal_enemy_half`),
  `never_ordered`, `never_placed` (units no decision has placed yet),
  `idle_60s`, `decisions`, `ticks`, `events` (by kind, in `GeneralInputs.h`'s
  order: ping, help, threat, ally threat, big, loss, sighting, arrival),
  `gestures`, `orders`, `sent_at_once`, `held`, `sent_later`, `replaced`,
  `reassigned`, `first_orders`, `sent_elsewhere`, `sent_again`, `clamped`,
  `mean_ms`, `max_ms`, `slow`.

`general_times`
: At the end: `decisions`, `mean_ms`, `median_ms`, `p99_ms`, `max_ms`, `slow`,
  `gestures`, `orders`, `sent_at_once`, `held`, `sent_later`, `replaced`,
  `reassigned`, `first_orders`, `sent_elsewhere`, `sent_again`, `clamped`.

`general_retreats`
: At the end, with `general_diagnostic=retreat` or `general_retreat=learned`:
  retreats `started`, `returned` (repaired to over 98% health), `lost` (the
  unit died or left on the way back) and still going back `at_end`,
  `unit_seconds` spent going back, the `trigger` (`rule` or `learned`), the
  learned retreat's `cut`, its `checks` (one each half second), the hit units
  it `rated`, and the `mean_ms` and `max_ms` of a check.

`general_retreat_inputs`
: With `general_retreat=learned` and `log_inputs` on, every rated unit:
  `moment` (the state frame), `unit`, `risk` and `inputs`, the row the trees
  read in `RetreatInputs.h`' order.
