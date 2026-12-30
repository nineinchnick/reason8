# The army table (`army_v5`)

For the next model, start with [player orders](#player-orders). The existing
experimental army model answers threats. It sends groups of army units to a
front attack, a raid, a hurt commander or an enemy seen near the base, and
pulls them back, while BARb's military manager keeps scouting, attacking and
unit micro. The table has every army order of the policy table's games as a
step, every threat with what the player did about it, the points per threat
the rules of [`army-baselines.md`](../research/army-baselines.md) are scored
at, and the moments a team decides at for all its open threats together, with
what the player did. Same games, splits and entity timelines as the policy
table ([`context-dataset.md`](context-dataset.md#the-policy-table-policy_v2)).
What it holds and the rules a model has to beat are in
[`army-baselines.md`](../research/army-baselines.md); the definitions of
threats come from
[`answering-the-enemy.md`](../research/answering-the-enemy.md). Code:
`reason8/context/army.py`, `army_loader.py`, `army_baselines.py`, with the
threats and hurt events of `reason8/analysis/army.py` and what happened at
each threat of `reason8/analysis/threat_outcomes.py`.
[Machine-learning terms](architecture.md#the-terms).

`army_v5` holds whole games of state format 8: units placed each second,
structures' health, destroyed structures forgotten once seen gone, and each
threat's outcome.

```sh
uv run reason8 context army              # policy_v2 + data/state-v8 -> data/datasets/army_v5/
uv run reason8 context army --limit 3 --out data/datasets/army_try   # a quick try
uv run reason8 context army-baselines    # the rules to beat, on the validation games
```

The build reads, per game, the policy table's timelines, the state tables'
`hits`, `events`, `damage`, `visibility`, `units` and `unit_damage`, and the
replay's commands and selections. It writes chunks of 10 games
(`--games-per-chunk`) to `data/datasets/army_v5.building/parts/` and keeps
them, so a stopped build goes on where it stopped; then it appends them by
split, one at a time. The full format 8 rebuild measured 25.1 million army
steps, 1.04 million threats and 14.0 million moments
([`tables-of-format-8.md`](../research/tables-of-format-8.md)).

## Player orders

To learn when the player acts, who receives each order and where each unit
goes, build a separate table from the replay commands. Choose match IDs from
`games.parquet`. This example builds one game for a quick check.

```sh
uv run reason8 army orders --matches 11455093 --out data/scratch/orders
```

The command reads the army table (`--table`), its matching policy table and
the replay commands and selections in `data/tables`. It writes a new
directory. Existing runs and the threat responder's samples stay intact.

- `manifest.json` records the format, source tables and packet counts.
  `games.parquet` gives the original split, replay and last observed frame for
  each match. `teams.parquet` includes teams without any army orders. Use
  these bounds to include stretches of play with no orders. The end of the
  recording gives no evidence about the next order.
- `<split>/<match_id>.parquet` holds one row for each command packet that the
  player addressed to at least one of their own army units. It records
  **issued** orders. Use queue and work records separately to test what
  happened in the game.
- Within one game and `player_slot` (team), read rows in `seq` order. `player`
  identifies the sender. A click uses that player's preceding selection. A
  formation uses the units listed in each packet from the player's interface
  with the right-button flag. This flag is a proxy for player input. Other
  widget orders and bot packets are excluded. `unit_ids` keeps the army
  recipients alive and owned by the team just before the packet, even when the
  selection also contains builders. For clicks, `selection_size` counts the
  original selection before filtering. It is null for formation packets.
- `gesture_seq` links the packets of a formation by the first sequence number
  in that frame for the same sender, team, command and options. The replay
  cannot always separate drags with identical fields in the same frame. Keep
  the packets in order even when a unit appears twice. `command_id`, `params`,
  `options`, `shift` and the insertion fields preserve the original order. For
  a three-coordinate MOVE the first and third parameters are the map point. A
  unit target stays an ID. Do not look up a hidden enemy's coordinates from
  the full state.
- `step_index` groups gestures into one decision for scoring. Repeats up to
  six frames apart chain as in
  [ADR 0016](../decisions/0016-evaluate-on-held-out-games.md) when sender,
  command, options, origin and selected army units match. Shift gestures and
  insertions stay separate. Each packet keeps its own `frame`.
- `step_frame` is the frame of the first gesture. `delay_frames` counts from
  the previous step's last gesture, or frame zero for the first. There are 30
  frames per second. Predict this delay from earlier history alone. When
  predicting what the player orders at a known time, join the team's view at
  `state_frame`, the frame before the step, bounded below by zero. Exclude the
  current step and other commands from the same frame from input history.

For MOVE destinations, pass complete per-match packet tables to
`reason8.army.orders.move_targets`. The result has one row per recipient with
its `x` and `z`. Use `first_in_step` for the first order and keep the other
rows as updates to the player's history. These are issued points. A queue
change or arrival needs separate evidence.

For a direct click with six parameters and exactly one selected unit, the
engine sends that unit to the first point. With several units, the two points
can define a formation. One remaining army recipient does not prove that the
player selected just that unit. The query skips six-parameter orders without
evidence of a single-unit click, including inserted orders and older tables
without `selection_size`. It also skips a whole gesture if any recipient has
two assignments or lacks a clear point. A later update never substitutes for
an unclear first gesture. Score a step once, including all its targets.

### Predict when the player acts

The offline timing check uses the first 20 minutes of complete training and
validation games. Start from an army orders directory with both splits. Use
new output directories for each run.

```sh
uv run python -m tools.army_clock orders windows
uv run python -m tools.forecast_army_clock windows forecasts
```

Each row covers six frames, the same interval used to group held clicks. The
first new step in that interval gives the answer. Later steps still enter the
player's history. A held update alone counts as no new step. A formation lists
all its recipients together. History ends before the first frame of the
interval, even if the player issues several commands in that interval.

The model predicts four probabilities. The `label` column records what
happened.

- 0 means no new army step.
- 1 means another kind of army command.
- 2 means a MOVE with at least one recipient from the last MOVE, or the
  player's first MOVE.
- 3 means a MOVE with no recipients in common with the last MOVE.

`latest` sees the last occupied interval, including the time since the last
command and the last MOVE. `memory` also carries a learned summary of earlier
intervals for that player. Both use the human's previous orders. Neither sees
which units are available or what the enemy is doing.

The reports compare MOVE proposals in two ways. `ranked` gives each model the
observed total number of MOVEs and switches across validation. It measures
ranking only. `calibrated` sets both cutoffs on training games and uses them
unchanged. In these two columns 0 means no MOVE proposed, 2 proposes a MOVE
and 3 proposes a switch. A false switch includes calling one during a quiet
interval. Check first orders and restarts separately because an accurate
forecast during rapid exchanges can still miss the start of every exchange.

### Include the army available to the player

For an offline check of opening moves and restarts, use the same orders,
windows and trained command history as above.

```sh
uv run python -m tools.army_clock_roster orders windows with-units
uv run python -m tools.forecast_army_clock with-units adjusted --adjust forecasts/memory.pt
```

The extra inputs count finished and unfinished mobile army units, arrivals,
departures and completions, plus the time since the last arrival and
completion. The window starting at frame F sees events through F−1. A gift
changes ownership and can bring an already finished unit. It counts as an
arrival for the new owner.

The command model stays fixed. The adjustment changes the chance of a MOVE
while keeping the relative odds of continuing or changing groups at each
instant. Different instants can still clear the cutoff. The report in
`adjusted/memory.json` compares the original and updated MOVE probability
errors on intervals up to and including the first MOVE and on intervals
starting at least ten seconds after the last MOVE update. Lower error can mean
correctly anticipating inactivity. Check the separate results with army units
available and the number of actual MOVE intervals found.

### When does the player first move army units?

The first MOVE check gives the model the player's army roster as it changes
over time. It withholds all human order history. Run this after the timing
adjustment above.

```sh
uv run python -m tools.first_army_move with-units adjusted/memory.pt first.json
```

Each interval with a selectable unit offers a chance to start. That includes
units still under construction. The model learns from the waits and the first
MOVE. A player with no MOVE contributes waits until the end of the
observation. Multiplying the chances of waiting through successive intervals
gives the chance the player has yet to start.

The report compares three predictions.

- `history` uses the previous timing adjustment with no commands supplied.
- `elapsed` uses the fraction of training players who first moved at each
  count of intervals with selectable units, among those still waiting. A count
  never observed in training receives zero probability.
- `first` learns the chance of starting from game time, changes in army
  numbers and time since arrival or completion.

`timeline_error` averages the squared difference between the probability of
having started and whether the player had started at each interval. Lower is
better. `within_10` is the predicted probability of a start within ten seconds
of the player's first MOVE, averaged over players who moved. Check
`missing_players_predicted_to_start` separately for the others. The roster
comes from the human game. Later losses and arrivals may depend on commands
already issued in that game. The check cannot show how an independent player
would fare.

## Steps

`steps/<split>.parquet`, one row per army step of a player, keyed by
`match_id`, `player_slot` and `step_index` (the player's steps in the order of
the replay's stream).

A step is a gesture (the commands of one kind that a player gave in one frame
from one source, with the same shift bit) that went to at least one of the
player's own army units, with the gestures that repeat it folded in: the same
command to the same lead unit (lowest id) at most 6 frames after the one
before, which is what holding the right button does. Gestures that only set a
state (fire state, move state, idle mode) are steps too; leave them out with
`target_kind != "state"`. A step can span several destination cells and cost
several actions under
[ADR 0004](../decisions/0004-play-under-human-like-limits.md).

`frame`, `state_frame`, `seq`, `last_frame`
: The first gesture's frame, the frame whose state the row has (the one
  before), its place in the stream, and the frame of the last gesture folded
  in.

`command`, `origin`, `shift`, `ctrl`, `alt`
: The command and how it was given: `clicked` (a `COMMAND` packet),
  `formation` (the player's right-drag, which a widget sends one unit at a
  time) or `widget` (any other widget's command).

`repeats`, `packets`, `step_packets`
: Gestures folded into the step (0 for a single gesture; steps plus repeats
  are the gestures), commands of the first gesture, commands of the whole
  step.

`unit_ids`
: The player's own army units the step went to, alive at the frame before it,
  sorted: the set a model points at. `n_army` counts them; `n_units` counts
  every own unit of the step, `n_<class>` by class
  (`reason8.analysis.unit_classes`), so a step to army and the commander has
  `n_commander` 1.

`army_metal`, `army_x`, `army_z`
: The metal value of those units and their middle at the frame before.

`target_kind`
: `place`, `unit`, `area`, `feature`, `state` or `none`.

`place_x`, `place_z`, `place_spread`
: The place (for a formation move the mean of its units' places) and how far a
  formation's places lie from it (root mean square).

`target_unit`, `target_side`, `target_class`, `target_def`, `target_seen`
: For an order on a unit, its id, whose it was at the frame before (`own`,
  `ally`, `enemy`, `gaia`, `dead`, `unknown`), its class and type, and for an
  enemy whether the ally team had it in sight (`los`), on radar only
  (`radar`), saw it before but not now (`seen_before`) or never (`never`).

`point_x`, `point_z`, `last_point_x`, `last_point_z`
: Where the step points: its place, or its target unit's place at the frame
  before. The same for the last gesture folded in, where a held button ended.

`relative_to`
: What the point lies at: the first of `enemy` (an enemy unit in sight or
  radar), `hurt` (an own unit or structure hurt in the last 30 s), `own` (an
  own finished structure), `ally` (an ally's), `remembered` (an enemy seen in
  the last minute), `units` (the units' own middle) within 400 map units, else
  `open`. Null without a point.

`enemies_visible`, `enemy_unit`, `enemy_in_sight`, `enemy_distance`
: How many enemy units the ally team had in sight or radar (as of the whole
  second), and the one nearest the point, whether in sight, and how far.

`units_enemy_distance`, `remembered_distance`
: How far the nearest visible enemy was from the units, and the nearest enemy
  seen in the last minute from the point.

`hurt_unit`, `hurt_distance`, `hurt_age_s`, `hurt_structure_distance`
: The own unit hurt in the last 30 s nearest the point, how far, how long ago,
  and the distance of the nearest hurt structure.

`own_distance`, `ally_distance`, `start_distance`, `axis`
: The nearest own and allied finished structures, the player's start, and how
  far along the line from the team's starts to the enemy's the point lies (0
  at the start, 1 at the enemy's).

`units_distance`, `previous_distance`
: How far the point is from the units, and from the mean of the points of the
  last steps that went to the same units.

`batch_index`, `batch_size`, `in_batch`, `queue_index`
: As in the policy table: a batch is the steps of one frame to the same units,
  a queue a batch given without shift and the shift-queued batches to the same
  units after it.

`group_id`, `group_overlap`, `group_age_s`
: A group the bot could keep itself: a step joins the player's group used in
  the last 60 s whose units (those of its last step) it shares most, by at
  least half of the units in either (Jaccard), and the group takes the step's
  units; otherwise it starts a group. `group_overlap` is that share (0 for a
  new group), `group_age_s` how long ago the group was last used.

## Threats and answers

`threats/<split>.parquet`, one row per threat to a player, keyed by
`match_id`, `player_slot` and `threat_index` (the player's threats in time).
The kinds and their definitions are those of
[`answering-the-enemy.md`](../research/answering-the-enemy.md#threats):
`sighted`, `massing`, `economy`, `front`, `away`, `commander`; a threat is the
first of a run of events of a kind with no gap of a minute.

`kind`, `frame`, `last_frame`, `x`, `z`, `events`
: The kind, the first and last event's frames, the first event's place and the
  number of events.

`event_frames`, `event_x`, `event_z`
: Every event of the threat, in time: the place a threat moves to while it
  lasts.

`unit_class`, `by_def`, `by_class`, `lost`, `metal_lost`, `metal_max`
: The class of the unit hurt first, the first known attacker's type and class
  (not known to the player unless in sight), units lost and their metal, and
  the largest metal value among the events.

`enemy_metal`, `enemy_units`, `enemy_radar`, `own_army_units`, `own_army_metal`
: At the first event: the enemy army the ally team had in sight within 1,200
  map units of it (metal and count; units on radar only are counted apart,
  since their type is not known), and the player's own finished army within
  1,000.

`outcome_*`
: What happened at the threat, as `reason8 eval fights` measures the bot's
  threats (`reason8.analysis.threat_outcomes`), from the first event to 30 s
  after the last and within 1,000 map units of any event: `outcome_lost_value`
  (the value, metal plus a sixtieth of energy, of the player's units the enemy
  destroyed), `outcome_structures_lost`, `outcome_extractors_lost`,
  `outcome_ally_lost_value` (the value the player's whole side lost to the
  enemy), `outcome_killed_value` (the enemy's value that side destroyed),
  `outcome_enemy_value` (the enemy army in sight near the last event), of it
  `outcome_enemy_died_value` and `outcome_enemy_left_value` 30 s later,
  `outcome_army_before` and `outcome_army_after` (the player's fighters near
  the first event at it and 30 s later), `outcome_damage_taken`,
  `outcome_ally_damage_taken` and `outcome_damage_dealt` (damage by the enemy
  to the player's units and to the whole side's, and by that side to the
  enemy, at the damaged unit's place that second). Tables built before the two
  `outcome_ally_` columns existed lack them until they are rebuilt. Outcomes,
  not inputs: the loader does not read them into a sample.

`answers/<split>.parquet` has, for each threat with a whole minute of game
after it, what the player did after it (`moment` `threat`) and after its
control moment (`quiet`): the nearest time to the threat, on a 5 s grid up to
3 minutes away, with no threat of any kind for the player within a minute,
measured against the threat's place. Orders count when given by hand (clicked
or a formation move), unless said otherwise. For each window `<w>` of 5, 15,
30 and 60 s:

`army_orders_<w>`
: Army steps by hand.

`sent_<w>`, `sent_units_<w>`, `sent_metal_<w>`, `sent_from_<w>`
: Whether army was sent to the place from farther away (a move, attack-move,
  patrol or attack with its point within 800 map units of the place and at
  least 300 nearer it than the units were), how many distinct units, their
  metal, and their median distance from the place when ordered.

`pulled_away_<w>`, `in_place_<w>`
: Whether army within 1,000 of the place was sent at least 300 farther from
  it; whether army already there was moved within it.

`defence_<w>`, `defence_near_<w>`
: Whether a defence was ordered (any origin), and within 800 of the place.

`builders_moved_<w>`, `builders_away_<w>`
: Whether builders (or the commander) within 1,000 of the place were moved,
  and moved at least 300 farther away.

`first_send_step`, `first_send_s`, `send_distance`
: The first step that sent army there, its time after the moment and how far
  its point was from the place.

`pull_back_step`, `pull_back_s`
: The first later step by hand, within 180 s, that sent at least half of the
  first send's units farther than 800 from the place, and its time after the
  first send. Null when they stayed.

`answer_s`, `clicked_answer_s`
: Seconds to the first answer by hand (army sent there or pulled away, an
  attack on a unit near it, a defence or a repair near it, builders sent
  away), and to the first clicked one, as the research counted it.

## Decision points

`decisions/<split>.parquet`, one row per moment a model decides whether to
send anyone, keyed by `match_id`, `player_slot` and `decision_index` (the
player's decision points in time), with `threat_index`:

- every 5 s while a threat is open, from its first event to 30 s after its
  last one, at most 2 minutes, each with a whole 5 s before the end of the
  game's span (`moment` `threat`);
- the threat's control moment (`moment` `quiet`), where no threat is open and
  the model should mostly leave the army alone.

A point per threat and time step is what the bot will run: it consults the
model while a threat is open and leaves the army to BARb otherwise. Five
seconds is the snapshot interval and close to the median time players take to
answer the front (4.5 s). The quiet moments give "do nothing" the base rate of
army orders that are not answers. Points per idle group are left out: the
state does not say which army units are idle or what they were last told,
beyond the steps.

`frame`, `state_frame`, `kind`, `since_threat_s`, `events_known`, `since_last_event_s`
: When, the frame whose state the row has, the threat's kind, how long it has
  been open, how many of its events had happened, and how long since the last
  one (null at a quiet moment).

`x`, `z`, `centre_x`, `centre_z`
: The threat's place as the team knew it then: its latest event, and the
  centroid of its events so far (at a quiet moment, the threat's first place).

`answer`, `answer_step`
: What the player did by hand in the next 5 s about that place: `send` (army
  sent there from farther away), `pull_back` (army near it sent away),
  `in_place` (army there moved within it: the fight going on), `other`
  (another army step), or `none`; and the `step_index` of that step.

`enemy_metal`, `enemy_units`, `enemy_radar`, `own_army_units`, `own_army_metal`
: As for threats, at the point.

## Moments

The moments a team decides at for all its open threats together, the model of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md). A
threat is open from each of its events until 30 s after it, at most 2 minutes
after its first, by the events known at the frame (as the bot's library has
it). While any threat is open, a team decides when something happens, and 5 s
after its last moment otherwise. What happens is:

- a threat opens, or opens again with a new event;
- a new event of an open threat that tells more than that it goes on: enemy
  army sighted, or a unit or structure lost (a hit or a health drop does not
  count, nor a massing army seen again);
- an answering group's own event: the units of one of the player's gestures
  going idle (the first of them, as units do when they arrive) or one of them
  lost, within 2 minutes of the gesture.

A moment comes no sooner than 1 s after the last, so a burst of events makes
one moment, and a team decides at most once a second.

`moments/<split>.parquet`, one row per moment, keyed by `match_id`,
`player_slot` and `moment_index` (the player's moments in time):

`frame`, `state_frame`, `until_frame`, `since_last_moment_s`
: When, the frame whose state the row has (the one before), the end of what
  the player did about it (the next moment, or 5 s later), and how long since
  the team's last moment (at most a minute).

`threats_open`, `threats_merged`, `answers`
: The threats open, how many remain once those close together are joined, and
  the player's gestures about them before `until_frame`.

`moment_threats/<split>.parquet`, one row per open threat of a moment, those
whose latest events lie within 800 map units of each other (linked one to the
next) joined into one: an order within 800 of one is about the other too.
Keyed by the moment and `threat_number`, the most recent first:

`threat_indices`, `kinds`
: The threats joined, and their kinds.

`x`, `z`, `first_frame`, `since_threat_s`, `events_known`, `since_last_event_s`
: The latest event of any of them, the first event of the earliest, how long
  ago it was, their events so far, and how long since the latest.

`enemy_metal`, `enemy_units`, `enemy_radar`, `own_army_units`, `own_army_metal`
: As for threats, around its place at the moment.

`moment_answers/<split>.parquet`, one row per gesture the player gave by hand
about the open threats before `until_frame`, keyed by the moment and
`position` (in order): an army step that sends army to one of them from
farther away (the nearest such to its point), else pulls army near one away,
else moves army within one, as for decision points. `answer`, `threat_number`,
`step_index`, `step_frame`, and `unit_ids`: the step's units less those an
earlier gesture of the moment took, so that no unit goes twice; a step left
with none is not a gesture.

In the validation games, 52% of the 886,260 moments come sooner than 5 s after
the team's last, for an event, and 26% a second after it, at the end of a
burst. 54% have more than one open threat, and at 33% some of them lie close
enough to be joined. Of the joined threats, 13% are a front attack with a
sighting, 12% an economy raid with a front attack, 8% a massing army with a
sighting and 7% a hurt commander with an economy raid (at moments on the clock
alone); the rest are other pairs and threes. Players give no gesture at 69.5%
of the moments, one at 26.5%, two at 3.6% and three or more at 0.4%. With
moments on the clock alone (a threat opening and every 5 s) there were
620,096, 46% with more than one open threat and 27% with some joined, and
players gave no gesture at 65.7%
([`army-model.md`](../research/army-model.md#moments-that-follow-events)).

## The samples and their targets

`reason8 army prepare` turns the moments into the army model's samples
(`reason8/army/samples.py`), one per gesture of a moment and one for "nothing
more" after the last. A sample's target is the gesture: its answer, the threat
it answers, its units and where it pointed. In the stored samples the field
called `decision_index` holds the moment's `moment_index`. Its `position`
orders the gestures within that moment.

The table finds a gesture at a threat by where its order points, so some of
its gestures are no answer to the threat. The samples drop two kinds:

scouts alone
: A gesture, of any answer, whose units are all scouts. They scout: a player
  picks 27% of their scouts for an answer and 42% of their other army. A scout
  in a gesture with other units stays.

sends ordered away
: A send of which at least half the units get another order by hand within 20
  s that points more than 800 map units from the threat: the units went on, or
  the click was taken back. 13.6% of players' sends, a median of 1.6 s later.

In 40 validation games (51,951 gestures), scouts are 6.8% of the units of all
gestures and 8.0% of the units of sends; sends of scouts alone are 3.7% of the
sends. Without the sends of either kind (15.9% of the sends), scouts are 4.9%
of the units of all gestures and 2.0% of the units of sends. Dropping the
gestures of scouts alone of every answer as well, the samples of 629 games
leave out 64,235 of 870,252 gestures (7.4%), and players answer 24.5% of the
moments of 61 test games instead of 26.3%. A send whose units are nowhere near
the threat 20 s later (23.3% of the sends) is not dropped: most of them are
still on the way. What the cleaning changes in the model and in the game is in
[`army-targets.md`](../research/army-targets.md).

`context rebuild` leaves these samples out by default. Build them with
`context rebuild --only army`, which also brings their tables up to date
([workflow](workflows.md#rebuilding-the-tables-from-state-format-8)), or from
a finished army table with:

```sh
uv run reason8 army prepare                # -> data/cache/army_samples_v6/
uv run reason8 army prepare --targets all  # every gesture -> data/cache/army_samples_v6_uncleaned/
```

A samples directory holds one or the other: its file `targets` and the
manifest's `settings.targets` say which, the manifest's `gestures` how many
the moments had and how many were dropped, and `prepare` refuses to add
samples of the other.

## The outcome of each moment

`reason8 army outcomes` writes, for every moment, how the fight went after it
(`reason8/army/outcomes.py`), one file per 25 games under
`data/datasets/army_v5_outcomes/<split>/`, keyed by `match_id`, `player_slot`
and `moment_index`. It reads the table only: `hurt` for the units destroyed,
`threats` for the events of each threat, `moments` and `moment_threats`, and
the policy table's teams. All 3.0 thousand games take 7 minutes with 2
processes.

`killed`, `lost`, `lost_side`
: Metal cost of the units destroyed after the moment while a threat open at it
  stays open (from each event until 30 s after it, at most 120 s after the
  threat's first), within 1,000 map units of an event of that threat up to
  then: enemy units the player's side destroyed, the player's own units, and
  the units of the player's side, the player's among them. A unit near two
  open threats counts once. It is the rest, from the moment on, of what the
  threat's `outcome_*` columns measure for the whole threat; those value a
  unit by metal and energy and an unfinished one by its progress, these by its
  metal cost.

`until_s`
: How long after the moment its last open threat closes.

`killed_after`, `lost_after`, `lost_side_after`
: The same sums over the 60 s after the moment within 1,000 map units of where
  an open threat was at the moment (`moment_threats`): a time of the same
  length for every moment and a place known at it.

A `lost` row of `hurt` is a unit lost to the enemy
([Hurt events](#hurt-events-players-and-unit-classes)), so the outcome counts
no unit that was replaced by its upgrade, taken apart or blown up by its
owner.

The exchange of a moment is `(killed - lost_side) / (killed + lost_side)`, 0
when nothing was destroyed (`outcomes.exchange`). What the outcomes hold and
how much of them can be told at the moment is in
[`army-outcomes.md`](../research/army-outcomes.md).

## Hurt events, players and unit classes

`hurt/<split>.parquet`

: Every time an enemy hurt a player's unit (`reason8.analysis.army`): its
  first hit by each enemy team (`how` `hit`), a drop of a mobile unit's health
  between snapshots (`damaged`), or its loss (`lost`), with `frame`,
  `unit_id`, `team`, `x`, `z`, `class`, `metal`, `moves` and the attacking
  team.

  The game names no destroyer for a crashed aircraft, nor for a unit its owner
  blew up, took apart or replaced by its upgrade: 45% of the units that go,
  and four in five of the structures. Such a unit is `lost` to the enemy team
  that last hurt it within 30 s (89% of the aircraft) and has no row when none
  did (91% of the structures), so an extractor replaced in peace is no loss
  and opens no threat. On 40 validation games this leaves out 29% of the
  `lost` rows and 13% of the threats: 26% of those to the economy, 20% of
  those at the front and 15% of those to the commander.

`players.parquet`

: Every player of the games with `role`, `position`, `skill`, `faction` and
  start, from the decision table.

`unit_classes.parquet`

: The class of every unit type (`reason8.analysis.unit_classes`), with the
  builders' and factories' kinds as the decision table has them.

`games.parquet`, `manifest.json`

: The games with their split; the policy table the build used, every setting
  (radii, windows, the decision step), the rows of every table by split, the
  games that failed, the size of every file and the build time.

## Loader

`reason8.context.army_loader` reads a split and rebuilds, at any frame, what
the team knew of both armies:

```python
from reason8.context.army_loader import ArmyDataset, threat_features

dataset = ArmyDataset("data/datasets/army_v5", "validation")
match_id = dataset.match_ids[0]
rows = dataset.decisions(match_id)
game = dataset.game(match_id)
views = [
    game.at(frame, team) for frame, team in rows.select("state_frame", "player_slot").iter_rows()
]
threat = threat_features(rows)
```

`ArmyGame.at(frame, team)` gives five groups of NumPy arrays, one entry per
entity (`ArmyView`):

army
: The team's own finished army units: `unit_id`, `type`, `class` (index in
  `unit_classes.CLASSES`), `x`, `z`, `health` (NaN unknown), `place_age` (up
  to 30 frames), and the unit's current order, from the last step that went to
  it: `order` (an index of `ORDER_COMMANDS`, -1 for none), `order_x`,
  `order_z`, `order_age` (frames), `group` (the step's `group_id`).

allies
: The allies' finished army units: `unit_id`, `type`, `class`, `x`, `z`,
  `health`.

enemies
: The enemy units in the ally team's sight or radar: `unit_id`, `type` and
  `class` (unknown, -1, on radar only), `x`, `z`, `health`, `in_sight`,
  `moves`. On radar only, only what radar tells the team: no health (NaN),
  `moves` true, and the place off by radar's error. The state export has the
  true place, and no record of the error radar showed, so the loader draws one
  (`radar_error`): uniform in a disc of 72 map units, the same for a unit for
  15 s, which matches the bot's own radar blips in a game (off by a median of
  50 map units from where the export has them, those in sight not at all).

hurt
: The team's own units and structures hurt in the last 30 s, one entry per
  hurt event: `unit_id`, `class`, `x`, `z`, `age` (frames), `lost`, `moves`.

remembered
: Enemy units the ally team saw before and does not see now, at the place it
  last saw them: every structure it once had in sight, and mobile units and
  units seen on radar only for 2 minutes, since a blip does not show whether
  it stands still. `unit_id`, `type` and `class` (unknown unless the unit was
  once in sight), `x`, `z` (with radar's error when last seen on radar only,
  but for a structure once in sight, which the engine keeps showing where it
  stands), `age` (frames since last seen), `moves` (true unless once in
  sight). Rebuilt from the `sight` timeline: a unit destroyed while the team
  saw it is not remembered, one destroyed out of sight still is, as a player
  would, until in games of format 8 the coverage grid shows the team the place
  of a destroyed structure again (sampled every 5 s at the middle of squares
  of 192 map units on the slice's maps). `army prepare` refuses to add to
  samples that hold such structures with radar's error.

`threat_features` gives the threat's features of each decision point
(`THREAT_FEATURES`: whether a threat is open, its kind, time since it began
and since its last event, its events so far, the enemy seen and own army near
it), all zero at a quiet moment. A game takes 0.1 s to load and a point about
2 ms to rebuild.

### Every moment of some games at once

`reason8.context.army_views_sql` gives the same five groups for all the
moments of one game or several from DuckDB queries over the games' timelines,
one row per moment and entity instead of one view per call:

```python
from reason8.context import army_views_sql, views_sql

dataset = ArmyDataset(army_directory, "validation", match_ids=match_ids)
connection = views_sql.connect(threads=4, memory_limit="1GB")
army_views_sql.load_games(connection, dataset, match_ids)
views = army_views_sql.moment_views(connection)  # {"army": pyarrow.Table, ...}

# or a moment at a time, as from ArmyGame.at
army_views_sql.run_queries(connection)
game = army_views_sql.GameViews(connection, match_id)
view = game.at(frame, team)  # an ArmyView
```

DuckDB reads the games' rows from the Parquet files into tables of its own;
the queries are files of `reason8/context/sql` run in order
(`army_views_sql.QUERY_FILES`: those of `shared`, which every view of a team
is made of, and those of `army_views`), each making tables named for what they
hold. Units alive, places, health and orders are joins of the moments to
stretches of frames and to the latest line before them; what a team remembers
is worked out once per ally team as stretches of frames (from a stretch of
sight ending until the unit is seen again, forgotten after 2 minutes or seen
gone), and the moments are joined to the stretches they fall in. The rows
equal `ArmyGame.at`'s at every moment (checked field by field on six games of
the three splits, 31,904 moments and 26 million entities, and by a test on a
tiny game), and are the same whether the games are run one at a time or
together. `GameViews` lists a moment's entities in `ArmyGame.at`'s order as
well. The army samples take their views from here, five games to a run of the
queries
([ADR 0022](../decisions/0022-compute-what-teams-knew-with-duckdb-sql.md)).

The current and remembered views read a unit's coordinates from the same
timeline of its observations, built once per game.

### The entities of the samples

The samples keep of each view the entities nearest to any of the moment's open
threats (`reason8.army.samples.LIMITS`), written as small whole numbers.
`reason8.army.sample_entities` makes them for every moment loaded with the
queries of `reason8/army/sql/sample_entities`, run after the views': one table
`sample_<group>` per group, a row per moment and entity kept, the nearest
first. `entity_fields` makes the same from one `ArmyView`, for the bot's
inputs and the rollouts. Of entities as near as each other both keep the one
that comes first in the view (of hurt events at one place, the earlier): the
samples of a chunk of 25 validation games are the same files, byte for byte,
either way.

The samples of that chunk (126,833 moments, 160,682 samples) in one process
with 4 threads for Polars, as `reason8 army prepare` runs its workers; each
time is the mean of two runs:

| views and entities from               | seconds | peak memory |
| ------------------------------------- | ------- | ----------- |
| `ArmyGame.at` and `entity_fields`     | 198     | 1.8 GB      |
| SQL views, `entity_fields`, 4 threads | 108     | 2.7 GB      |
| SQL, 1 thread, 1 GB for DuckDB        | 161     | 2.1 GB      |
| SQL, 2 threads, 1 GB                  | 120     | 2.1 GB      |
| SQL, 4 threads, 1 GB (the default)    | 89      | 2.1 GB      |
| SQL, 4 threads, 2 GB                  | 72      | 3.1 GB      |

The training chunk with the most moments (142,768) takes 96 s and 2.2 GB with
the default. Of the default's time the views' queries take about 55 s and the
entities' 22 s, most of it ranking each group's entities by distance; the
gestures take 6 s and the threats 4 s. The times move by a tenth with what
else the machine runs, and without the 4 threads for Polars a process takes
0.7 GB more.
