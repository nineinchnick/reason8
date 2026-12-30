# 0004. Play under human-like limits

- **Status:** Accepted
- **Date:** 2026-12-30

## Context

An AI can win by seeing everything or acting faster than any person, which
makes it neither a fair opponent nor a good teammate; AlphaStar is the main
lesson here. Learning from human replays also only makes sense if the bot acts
on the information people have.

People spend actions and attention carefully. One drag of the mouse places a
whole line of buildings, and 99.4% of the actions players click give a single
kind of order, to any number of units or places
([`command-governor.md`](../research/command-governor.md#what-one-action-holds)).
Measured on every game of the slice ([`apm.md`](../research/apm.md)), a
player-minute has a median of 35 actions with the commands of the player's
widgets (p90 80); skill doubles the rate over a game, while short bursts
barely depend on it. Noticing that a builder stopped takes a look: players
queue ahead so that units stay busy while they look elsewhere, and take
seconds to give an idle unit new orders, a median of 6 s for a builder and 13
s for a factory ([`reactions.md`](../research/reactions.md)). BARb sends 400
to 3,000 commands a minute and reacts to an idle unit in the same frame
([`in-game.md`](../reference/in-game.md)).

## Decision

The bot plays under the same limits as people: only what its team can see,
human command rates including bursts, reaction time and limited attention. It
should win by decisions, not by speed or extra information. This holds for
every model, including the ones improved by playing.

**Actions.** Under the unified player action loop
([ADR 0006](0006-one-network-decides-building-and-the-army.md)), one action is
one player gesture: selecting a group of units (or keeping the current
selection) and giving that selection one BAR command—a move or formation drag,
a dragged line of buildings, an area circle, a single-target order, or a
factory click. One click to a manual or auto unit group can lawfully command
units spread across the map toward one target or area circle.

**Upkeep is no action, for people and for the bot.** People leave some
commands to widgets that run on their own. These spend no budget and leave no
mark on their unit:

- `REMOVE`: queue clean-up;
- `PRIORITY`: BAR's build priority of a builder;
- `FIGHT` with the meta option: it keeps an idle construction turret working;
- any order with the engine's internal option: idle builders' repairs, factory
  quotas.

An order inside an `INSERT` is judged by its own command and the options of
both. The list is closed, and the command alone decides, never who sent it or
to which unit. So one rule fits a player's replay and the bot
([the evidence](../research/apm.md#upkeep-that-widgets-do)). Every other
command counts, also when a widget sends it: a formation move follows a drag
of the player, and people click settings such as repeat and fire state too.

**Budget.** The bot plays at a chosen skill band, by default 30-40, a strong
player, and its actions stay within every window of that band's row at all
times:

| skill band | any 1 s | any 10 s | any 60 s | any 60 s, first 2 min | any 5 min |
| ---------- | ------: | -------: | -------: | --------------------: | --------: |
| below 10   |       3 |       12 |       18 |                     8 |        78 |
| 10-20      |       6 |       28 |       45 |                    19 |       205 |
| 20-30      |       6 |       32 |       58 |                    22 |       273 |
| 30-40      |       8 |       33 |       68 |                    27 |       318 |
| 40 and up  |       9 |       38 |       79 |                    29 |       371 |

Each cap covers nine in ten of the players' own values (the p90), rounded
down. For 1 s and 10 s the value is the most actions in that window of a game.
For 60 s it is the actions of each minute, over the game and over its first
two minutes. For 5 min it is the actions of every running 5 minutes. The caps
come from 180 clean 8v8 games, counted by exactly the bot's rule
([`apm.md`](../research/apm.md#the-caps-of-the-budget)). The lowest band has 8
player-games and is a rough guide.

A cap on 5 minutes is not a target for the whole game: 318 is 64 a minute,
while the busiest tenth of these players average 57 or more over a game.
Compare the bot's game average with that figure as well.

**Difficulty and muscle-memory parameters.** Skilled human players train
routine actions (such as auto-group recalls, factory clicks, and habitual
macro clicks) until they spend little or no cognitive capacity on them, saving
attention for fights and strategy. Represent this with explicit, easy-to-find
difficulty parameters kept in one place: the player skill band fed to the
model, the click-rate caps, and the routine-action attention cost. Test
initially with one fixed default set (the 30-40 skill band) so early runs do
not multiply across difficulty presets, while keeping the parameters clean to
adjust later.

**Attention and viewport**, modeled together inside the unified player loop:

1. **Camera viewport (center and zoom level).** The player decides where to
   look on the map and at what zoom level, learned from the camera broadcasts
   recorded in every `.sdfz` replay
   ([`replay-format.md`](../reference/replay-format.md#document)). Inside the
   viewport, the player sees individual units, buildings, wrecks and metal
   spots in detail and can select all units of one kind visible on screen.
   Outside the viewport, the player sees the minimap (coarse unit and radar
   presence, metal spots), its own unit groups, standard game alerts (enemy
   spotted, T3 spotted, unit or commander under attack, nuke warnings) and
   teammate map pings. Fine-grained click-precision handicaps (such as
   misclicking small overlapping units next to each other) are deferred to
   later difficulty knobs.
2. **Pacing and queueing ahead.** The player chooses when to act next and
   queues work ahead (Shift queues, build drags, factory repeat) rather than
   waiting for a unit to go idle.

**Evaluating under limits.** Fog-of-war limits (visibility and radar) are
always on in training and play. Models are judged under their default
human-like limits against plain (stock) BARb
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)).

**Enforcing it without delayed orders.** Reason8 **never holds or delays
commands in a waiting queue**. If the click budget has no room for a click on
the current tick, the player loop does not decide or emit an order; it waits
until a click fits, then reads the live board fresh and makes one decision
right then.

## Consequences

- Game state used for training is what the player's side could see: the team's
  own and its allies' units and resources, and enemy units only while in an
  ally team's sight or radar
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).
- In every game, check the governor's log to account for every command and
  verify each budget window. Cross-check the replay by counting the bot's
  actions the same way as a player's.
- A model predicts one step, a drag or a click; how many orders it holds is
  learned with the budget.
- The list of upkeep and the counting are written twice, in `Budget.h` and in
  `reason8/analysis/apm.py`. A test runs one table of commands through both. A
  new kind of upkeep needs a new count of people's actions and new caps.
- A replay does not say when a unit was still being built, so a count from the
  replay alone is a little higher than the governor's.
- No separate gesture-level click-counting heuristic is needed for the unified
  player loop: every emitted selection plus command is already one player
  click.
- Difficulty and muscle-memory parameters live in one easy-to-find place and
  run with one fixed default set (30-40 band) during initial development.
- The old holding queue in `Governor.cpp` / `Budget.h` is retired when the
  unified player loop lands in the library.
- Revisit the numbers if BAR's upkeep rules change or if new difficulty
  presets are calibrated.
