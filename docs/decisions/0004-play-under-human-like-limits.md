# 0004. Play under human-like limits

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

An AI can win by seeing everything or acting faster than any person, which
makes it neither a fair opponent nor a good teammate. AlphaStar is the main
lesson here. Imitation of humans also only makes sense if the bot acts on the
same information people have.

People also spend their actions carefully. One drag of the mouse places a
whole line of buildings, and about half of the build orders in a replay repeat
the order before them in the same frame
([`openings-dataset.md`](../reference/openings-dataset.md)).

A player's action is one kind of order. Of the actions players click, 99.4%
give a single kind of order (one command with its options, to any number of
units or places: a click to a selection, a dragged line of buildings), and
with the commands of their widgets 89.6% do, the rest being widgets'
housekeeping of units the player didn't click. Counted by frames, one action
of the bot's command governor held 4.8 kinds and 9.9 different orders on
average in games played in real time, mixing orders to many units that a
player gives with several clicks
([`command-governor.md`](../research/command-governor.md#what-one-action-holds)).

How fast people act is measured on every game of the slice in
[`apm.md`](../research/apm.md), counting actions by the rule below. Measured
there:

- A player-minute has a median of 13 clicked actions (p90 35) and of 35 when
  the commands of the player's widgets are added (p90 80).
- Skill doubles the rate: averaged over a game, the median player clicks 11
  actions a minute below skill 10 and 24 at 40 and up (24 and 56 with
  widgets).
- Short bursts barely depend on skill: the most clicked actions in any 10
  seconds of a game has a p90 of 23 to 24 in every band, and of 38 to 60 with
  widgets; in any second, a p90 of 11 to 14 with widgets.
- The first two minutes are the quietest: a p90 of 25 to 46 actions a minute
  with widgets, depending on skill.

Attention is scarcer than actions. Noticing that a factory finished its queue
or a builder stopped takes a look, and players spend looks carefully: they
queue ahead so that a factory or builder stays busy while they look elsewhere,
they rely on BAR's interface, which lists idle factories and builders, to find
what needs a new queue, and they change queues already given when something
happens. An AI that sees every unit go idle the frame it happens, and gives
one order at a time, plays nothing like that, and a classifier tells its
openings from human ones at once
([`evaluation.md`](../reference/evaluation.md)).

## Decision

The bot plays under the same limits as people: only what it can see, human
command rates (including bursts), reaction time and limited attention. It
should win by decisions, not by speed or extra information. This holds for
every milestone, including any later reinforcement learning.

The command rate is an action budget, counted the way a player spends it:

- One action is one kind of order in a frame: the command, the unit it builds
  and its options, to any number of units or places; its targets and
  parameters don't count. A click to a selection, a dragged line of buildings
  and a formation move are one action each; a move and a shift-queued move in
  the same frame are two, and so are orders of two kinds to different units.
- As in BAR's own APM gadget, a command counts only if at least one of its
  units got no command in the 7 frames before its frame, and the commands a
  unit gets in the frame it is finished (the settings an AI or a widget gives
  a new unit at once) don't count.

Batching orders of one kind, such as dragging a line of buildings, is one
action, and the bot learns to batch where players do. Every command the bot
sends counts, so the comparable human figure is the one with widget commands
(`all` in [`apm.md`](../research/apm.md)), counted by the same rule. BAR's
in-game APM counts at most one action a frame, so it reads a little lower.

The bot plays at a chosen skill band, and its actions must stay within every
window of that band's row at all times:

| skill band | any 1 s | any 10 s | any 60 s | any 60 s, first 2 min | game average |
| ---------- | ------: | -------: | -------: | --------------------: | -----------: |
| below 10   |      11 |       40 |       50 |                    25 |           25 |
| 10-20      |      12 |       50 |       65 |                    30 |           30 |
| 20-30      |      13 |       60 |       80 |                    35 |           40 |
| 30-40      |      14 |       60 |       90 |                    40 |           50 |
| 40 and up  |      14 |       60 |      100 |                    45 |           55 |

These limits are our recommendation, rounded from the measurements: the 1 s
and 10 s caps are the p90 of the most actions a player takes in that window of
a game; the 60 s caps are the p90 of actions per minute over the whole game
and over its first two minutes; the game average is the median of a player's
average over the game, kept over any 5 minutes as a running budget. A bot that
keeps to them acts like a busy player of its band, not like its fastest
moment.

### Attention

Attention is modelled in steps, each measured from human games before the bot
uses it:

1. **Reaction delay.** When a factory or builder goes idle, the bot gives it
   orders only after a delay drawn from how long players of its band take from
   the moment a unit goes idle to their next order to it, by kind of unit
   (factory, mobile builder, construction turret) and phase of the game, as
   measured in [`reactions.md`](../research/reactions.md). The player's own
   clicks count, not the commands their widgets send at once. The draw is
   always one of those delays. Players also leave an idle unit without orders
   for a minute or longer, a factory in the first three minutes after more
   than half of its idle moments, but the bot does not copy that with a draw:
   a player has a reason the draw does not see (nothing more wanted, nothing
   to pay with), and a bot that waits blindly leaves a factory idle for most
   of the opening. Leaving a unit idle is a decision for the model that orders
   the builders
   ([ADR 0007](0007-play-trees-that-decide-each-builders-next-order.md)),
   which sees the economy.
2. **Queue ahead.** When the bot gives orders it queues as the player did: the
   whole drag for a builder, several units for a factory, so that a unit stays
   busy until it needs attention again. Changing a queue already given, in
   answer to an event, is a separate action.
3. **A focus, later.** One point of attention that moves between areas of the
   map, costs time to move, and limits where the bot can act at once. Replays
   record no camera, only selections and commands, so this waits until
   selections and re-simulated games can show how attention moves.

The command-rate windows above cap all of it.

### Enforcing the budget

A command over the budget is held, not dropped: dropping it leaves BARb
believing the order was given, and a unit can stand idle until a task times
out. The command governor in our build of BARb's library
([ADR 0017](0017-ship-the-model-as-tables-in-a-barb-variant.md)) counts every
command the bot sends as above, holds the ones that would take an action the
budget has no room for, and sends them later, in the order they were given.
When an action fits, the held commands of its kind go with it; each other kind
waits for an action of its own. Commands to one unit keep their order; a new
order that replaces a unit's queue replaces the held orders to that unit too,
as it would replace them a moment after they arrived. The governor also spends
the budget evenly rather than in bursts, so that a busy bot acts every second
or two instead of spending a window's cap at once and then waiting for the
window to pass.

### Skill band

The bot plays as the 30-40 band by default, a strong player, as the README's
"strong human teammate" asks.

## Consequences

- Game state used for training has to be what the player could see, not the
  spectator's full view: the team's own and its allies' state, and enemy units
  only with line of sight per ally team
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).
- The in-game side needs explicit limits on command rate and reaction time:
  the windows above, enforced on every command the bot sends by the governor,
  and the reaction delays, which the scripts draw
  ([`in-game.md`](../reference/in-game.md#how-the-hooks-work)).
- The state export has to record when units go idle, and re-simulated human
  games are needed to measure reaction delays per band.
- Evaluation must check that the bot stays within these limits:
  `reason8 bot check` checks the governor's log of every game (no command
  lost, every window kept) and counts the bot's commands in its replay the
  same way as a player's (`reason8.analysis.apm.ActionCounter`; the
  `analysis apm` command itself leaves out games with bots). A replay doesn't
  say when a unit was finished, so there the frame of a unit's first command
  stands in for it, for the bot as for players' widgets. In a headless game
  that runs many times faster than real time the replay records an AI's
  commands up to a second of game time after they were sent, unevenly, which
  moves a few actions across the edges of the windows; the replay is a
  cross-check there, and the governor's log is the measure
  ([`command-governor.md`](../research/command-governor.md)).
- Models predict a step (one drag or click), and how many orders a step holds
  is learned separately, as part of the action budget.
- BARb already sends commands that a person would leave to widgets (formation
  moves, queue clean-up). They count against the budget, as widget commands
  count in the measured figure; the settings it gives a new unit don't, as a
  widget's don't.
- Revisit the numbers if the counting changes (BAR's gadget or the parser), if
  a check against BAR's own in-game APM shows `all` to be off, or if the bot
  turns out unable to play at all within its band's budget.
