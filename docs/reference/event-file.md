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

- a new kind or a new field does not change `v`; a reader skips an unknown
  kind and leaves out an unknown field on a known kind, counting both;
- `v` goes up only when the meaning or type of a field that is there changes;
  a reader skips a line of a version newer than it knows and counts it;
- a line that is not a JSON object with a `kind` and whole numbers for `v`,
  `frame`, `team` and `ai` (the last one, cut off by a crash) is dropped and
  counted.

`reason8 bot check` fails a game with a line it could not read: one that is
damaged or cut off, of a newer version, of an unknown kind or with an unknown
field. A file that does not name its AI fails too, such as an empty one: it
may be the missing log. No check has seen what such a line says. So check a
game with the code of the library that played it, or newer.

The kinds and their fields are listed once in the library, in
`REASON8_EVENT_KINDS` of `ai/native/Events.h`, and once in the reader,
`reason8.bot.events.KINDS`; a test fails when the two differ.

## Reading it

`reason8.bot.events` reads a file into one record per line, of a class per
kind whose attributes are the kind's fields (`None` when the line left one
out). It reads an archived game's gzipped file (`.jsonl.gz`) the same way.
`events.load(infolog)` gives a game's records: from the event files next to
the engine log when there are any (the files of the process that started
nearest the replay's start when a folder holds several games), else from the
engine log of a library that wrote no file, whose text lines
`reason8.bot.engine_log` turns into the same records. Old runs, games of other
builds are read that way. The library's engine log holds only its summaries
now, so for a game with `event_file=off` (its log says there is no event file)
every check of `reason8 bot check` that reads the records says
`not checked: this game has no event file` and none fails for it: a check
fails only on evidence. The same goes for `--engine-log` on a game that has
its event file: those checks say they read only summaries. The command does
fail when `--state`, `--policy`, `--general`, `--governor` or
`--max-decision-ms` asked for a comparison, because none was made.
`reason8 bot check` says which (`log.source`), and `--engine-log` reads the
engine log even when there is a file, to compare the two.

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
  `batch_cap`, `army_control`, `general_retreat`, `general_retreat_cut`,
  `general_explore`, `team_pings`, `share_builders`, `log_inputs`,
  `event_file`, `unified_player`).

`notice`
: A message with `code` and `text`. Diagnostic notices include `no_model`,
  `policy_unreadable`, `no_factory_counts`, `army_off`, `army_missing`,
  `army_unreadable`, `army_control_unknown`, `command_budget_unknown`,
  `event_file_unknown`, `log_inputs_unknown`, `team_pings_unknown`,
  `reaction_delays_unknown`, `share_builders_unknown`,
  `marker_relay_malformed`, `no_reaction_delays`, `engine_mismatch`,
  `cheating_ignored` (BARb's AI option `cheating`, which only BARbLimited
  takes), `inputs_on`, and `inputs_off` (the AI option `log_inputs`). The army
  general's notices (`general_missing`, `general_unknown`,
  `general_unreadable`, `general_no_spots`, `general_no_start`,
  `general_no_start_spots`, `general_no_front`, `general_no_ground`,
  `general_ground_mismatch`, `general_pings_failed`, `general_failed`,
  `general_retreat_unreadable`, `general_retreat_unknown`, and
  `general_explore_unknown`) all fail `reason8 bot check`. For
  `construction_interrupted`, the text gives the builder, the source of the
  move (`player` or `unknown`) and how many queued sites it replaced. Older
  runs can also report `barb_recovery` when a movement failure cleared a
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
: `mode` (`defer`, `count`, `off`), `band` and `revision`, which caps and
  counting of the budget the library plays under. Older files have no
  `revision`: they are of the first, and the reader checks them against its
  caps. `control` says whose commands go out: `barb` for BARb and the models
  that play beside it, `player` for the
  [unified player](in-game.md#the-unified-player) alone. That one takes over
  after the first record, so its games have a second one with the band it
  plays in.

`governor_minute`
: A game minute: `minute` (from 1), `part` (the last one, cut short), the
  tally `seen`, `sent_at_once`, `sent_later`, `deferred`, `collapsed`,
  `withdrawn`, `expired`, `dropped`, `failed`, `actions`, `worst_delay`
  (frames), `held` and `action_frames`. The frames of minute `m` run from
  `(m - 1) * 1800` up to, not including, `m * 1800`; an action before the game
  starts, at frame -1, is in minute 1. The governor counts a direct army move
  without Shift as `expired` in the minute it discards the move, even if the
  AI gave the order in an earlier minute. It costs no action. The reader
  treats missing `withdrawn` and `expired` fields in older files as zero.
  `withdrawn` also counts the held orders of a unit whose order from the bot
  ended, and of one the bot's own army control takes from BARb
  (`control_taken_late`). `by_recipient` splits the minute by the class of the
  unit a command goes to (`army`, `scout`, `builder`, `factory`, `commander`,
  `other`, told from the unit def as `reason8.analysis.unit_classes` tells
  them, with every fighting or supporting mobile class as `army`) and then by
  priority (`high` for builds and for builders and factories, `normal` for the
  rest), each with `seen`, `sent` (at once or later), `deferred`, `held` (at
  the end of the minute) and `delay_frames` (the frames the commands sent
  later in the minute were held, summed). A class or priority with nothing is
  left out. Files from before it have no `by_recipient`.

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
: An idle unit waits out its reaction delay: `unit`, `frames` (what is left of
  the delay when BARb first asks for the unit's next order). The delay runs
  from the end of the last order, so one that is over by then has no event.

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
: A queued order whose target went away before it was sent: `answer` and
  `position`, that of its `order`. Logs of older libraries have no position.

`batch_not_sent`
: The target of the first order, `answer`, went away before it was sent. None
  of the unit's last orders (`order`) was sent, the queued ones included.

`carried_out`
: `answer`, `chosen_frame`, `queued` (an order queued after the batch's
  first). The order's task lasted a second, or finished a build sooner.
  Construction at that site can still be interrupted. The player's history has
  the order from when it was given: every `order` but those that
  `queued_left_out` or `batch_not_sent` tells were not sent.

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
  by step, `ended_ms` (ending the order the builder was on, and whether a
  builder that got stuck finds a way out), `decided_ms` (the model and the
  choice), `prepared_ms` (places and targets, choices drawn again),
  `fell_back_ms`, `batched_ms` (later orders of a batch), `given_ms`;
  `search_ms` and `search_places` of BARb's site finder, `write_ms` of the
  event file, `draws`, `answer`. When the paths of a frame run out before the
  way out is known, the decision ends there and its time is in `given_ms`.

Team pings ([ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md)):

`pings_state`
: At the start: `on`, and `text` saying why (the AI option `team_pings`, who
  would see the markers).

`general_ping_eval`
: Written at every decision moment when the general has learned ping heads:
  `moment` (state frame), `probs` (array of 3 peak on-map probabilities in
  order `need_help`, `enemy_weak`, `enemy_coming`), `cells` (array of 3
  corresponding canonical grid cells in `0..143`, or `-1`), `ping` (chosen
  kind name or empty string), `cell` (chosen canonical cell or `-1`), `p`
  (chosen probability), `limit` (`allowed`, `off`, `below_threshold`,
  `answers_ping` when only teammates' pings prompted the decision, `bot_cap`,
  `bot_bucket`, `repeats_ping` when the team sent the same ping in the last 60
  s, or `team_bucket`), `label` (emitted marker label or empty string), and
  world coordinates `x`, `z` (cell centre when chosen).

`ping`
: A marker put on the map: `ping` (`need_help`, `enemy_weak`, `enemy_coming`;
  older rule logs also used `held`, `lost`), `label`, `x`, `z`. Legacy
  rule-based logs also include optional `fight`, `threat`, `threat_kind`,
  `after_s`, and `tally`.

`ping_held_back`
: A ping a limit held back: `ping`, `limit`, and its place `x`, `z`. Legacy
  rule-based logs also include optional `fight`, `threat`, `threat_kind`, and
  `tally`.

`fight_over`
: Legacy rule-based logs only: `fight`, `threat`, `threat_kind`, `seconds`,
  `big`, `tally`.

`ping_totals`
: Legacy rule-based logs only: `pings` and `held_back` by kind, `fights` over,
  `big`.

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
: The game refused a payment: in none of the 3 s after it did half of it leave
  the team, by the engine's counters. Fields: `unit_kind`, `unit_def`, `to`,
  `metal`. That teammate is not paid for a minute. A payment refused while the
  team overflowed half as much metal in one second is reported as
  `payment_sent` instead, because the counters do not tell the two apart.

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

`structure_forgotten`
: With `log_inputs=on`, each enemy structure the army's memory forgot as gone,
  at the coverage sample it did (`moment`): the unit (`unit`, `unit_def`), the
  place the team knew (`x`, `z`), the frame it left sight and radar (`until`),
  the half side of the ground the rule looked at (`half`), whether the team
  saw it under water (`under_water`), the ground's height at its place
  (`ground`), whether sonar covered that ground (`sonar`), and the sight map's
  cell size (`cell`) and the cells it read (`cells`: first column, first row,
  last column, last row). `reason8.bot.general_inputs.structure_forgets` reads
  them as a table.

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
`army_control=general` ([`in-game.md`](in-game.md#the-bots-own-army-control)):

`army_control`
: At the start, when the library takes the army: `mode` (`general`). A general
  that cannot play the game leaves a notice instead, and `army_off`.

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

### Army general

`general_models`
: The model folder, manifest and network hashes, where the enemy starts come
  from (`starts`: `map_spots`, the map's start spots on the side the ally team
  does not hold, or `script`, the enemy teams' starts of the start script, as
  bundles without the rule have them), the start across the front
  (`across_team` with the script's starts, `across_spot` with the map's spots,
  -1 otherwise) and the input logging setting. `retreat_cut` gives the
  effective cut at startup. `retreat_cut_source` is `option`, `manifest` or
  `off` (cut zero). A general that decides pushes adds its `push_cut`.

`general_explore`
: Only with `general_explore=blocks`, once at the start: the `mode`, the
  game's `seed`, how far one unit of each shift goes (`strengths`, in the
  order of `reason8.army.general_explore.SHIFTS`), the length of a block
  (`block_frames`), the first block's start (`first_frame`) and the last one's
  end (`end_frame`).

`general_decision`
: The state frame (`moment`), tick and event kinds, army totals, each present
  class's counts, metal and shares (`classes[].acted`), unit and cell pairs
  (`orders`), counts of units kept, reassigned, sent or held, and elapsed
  `ms`.
: Within the blocks of `general_explore=blocks` also the block
  (`explore_block`, from 0), whether it keeps the general's plan
  (`explore_control`) and the five numbers drawn (`explore_draw`, all 0 in a
  control block). Where the draw shifts a class's shares, `classes[].planned`
  holds the general's own and `classes[].acted` the shifted ones the player
  acts on.
: A general that decides pushes adds the chance (`push_chance`), the start it
  was told the player pushed at the last tick (`push_last`) and the one it
  pushes at now (`push_target`), as cells of the player's own grid, -1 for
  none. In a push, `push_x` and `push_z` give the centre of the start's cell
  on the map, which teammates pushing at one start share.

`general_gesture_resolved`
: How many orders the governor eventually sent, replaced or lost with their
  units, by decision and gesture. An order withdrawn because a later decision
  keeps the unit where it stands counts as replaced.

`general_minute`, `general_times`
: The minute includes army positions by class, idle units and event counts.
  When the general places scouts, the last entry in each per-class array
  tracks scouts. The aggregate unit, metal, idle and unplaced counts exclude
  scouts. The final totals include decisions, gestures, orders, slow decisions
  and timing in milliseconds. `max_ms` covers the slowest placement.

`general_retreats`
: With learned retreat, final counts of checks, units rated, retreats started,
  returned, lost, failed at dispatch or after retry and still out,
  unit-seconds away, trigger, cut, `mean_ms` and `max_ms`. Timing includes
  checks with no eligible unit. When the general gave the army back to BARb,
  the counts are those of that moment.

`slow_retreat`
: A retreat check that took more than 50 ms, by part: reading the task's units
  (`units_ms`), gathering the army and defences around them (`neighbours_ms`),
  rating the hit units (`rate_ms`), writing their inputs with `log_inputs=on`
  (`log_ms`) and sending those that go back (`orders_ms`), with the counts of
  each part. A stall of the host shows in a part that is cheap in every other
  check; more work shows in the part whose count grew.

`general_inputs`, `general_retreat_inputs`
: With `log_inputs=on`, the placement grid in base64 half precision and each
  rated unit's input row and risk. Both identify the state frame as `moment`.
  `general_inputs` also lists each enemy of the general's view as the library
  placed it, for `bot check` to compare unit by unit: `enemies`, those in
  sight or on radar, as `[unit, x, z, in sight, army]`, and `remembered` as
  `[unit, x, z, age in frames, moves, army, type known]`, flags as 0 or 1.

`general_threat`
: With `log_inputs=on`, each threat of the team's news the general reads, in
  the frame it reads it: the state frame (`moment`), the threat's first event
  (`threat_frame`), whether it is the team's own (`own`) or an ally's, its
  place as the size was measured from it (`x`, `z`), the metal of the enemy
  army and scouts in sight within reach of it (`metal`, a big threat from
  2,000) and those units' ids (`enemies`). A threat whose first event moved
  earlier, by a health drop the team learned of at the next snapshot, is read
  and logged again with the new first event and place and the size measured
  when the news is read, up to a snapshot after that event, unless the general
  has forgotten the threat by then; the line does not say which threat it
  moves. The threat keeps the big fight of its opening, moved with it: the
  training measures a threat once.
  `reason8.bot.general_inputs.threat_openings` reads them as a table.

### Unified player

Written when one network plays the whole team
([`in-game.md`](in-game.md#the-unified-player)). A network that cannot be read
leaves the notice `unified_player_failed`, and the first run of it that fails
leaves `unified_player_run_failed`. Both fail `reason8 bot check`.

`unified_model`
: At the start: the network's `tag` and the `sha256` of its graph, the
  `difficulty` it plays at with its `skill` and `temperature`, and the most
  actions in one second, ten seconds, a minute of the opening, a minute and
  five minutes (`cap_1s`, `cap_10s`, `cap_60s_opening`, `cap_60s`, `cap_5m`).

`unified_decision`
: One selection with one command: the `action`, whether it is added to the
  units' queues (`shift`), whether the last selection is kept
  (`keeps_selection`) and the `units` selected.
: The camera it was decided from (`camera_x`, `camera_z`, `camera_distance`)
  and whether the player moved it there first (`camera_jumped`).
: What the action needs of these: the place (`x`, `z`) and `radius`, the unit
  type to build (`built`) and the `target`, as the id the command carries.
: What became of it: the commands made of it (`orders`) and those the engine
  took (`given`), and `decision_ms`, the time from reading the game to the
  last command.
: `nothing` when there was no command to give, and why. Such a try is no
  action. A further try that fails for the same reason is counted but not
  logged again.

`unified_times`
: At the end: the `decisions` that gave commands or a ping, each one action,
  the tries that gave none (`empty`), commands taken and refused (`orders`,
  `refused`), pauses drawn (`pauses`), runs of the network that failed
  (`failed_runs`), and `median_ms`, `p99_ms` and `max_ms` over every pause and
  decision.
