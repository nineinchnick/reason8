# 0007. Learn one player's sequence of construction commands

- **Status:** Superseded by
  [ADR 0006](0006-one-network-decides-building-and-the-army.md)
- **Date:** 2026-12-30

## Context

A player orders a wind turbine, adds another with Shift while the commander is
walking, then sends a group of constructors elsewhere. Both turbines can
finish while the player is busy with other units. The first turbine finishing
tells us something about the game, but very little about when the player next
issues an order.

The current model learns what to order given a particular unit. Knowing that
unit and the state improved prediction in
[earlier replay tests](../research/context.md). In live play the bot usually
consults the model when a unit runs out of work. It can queue several orders
at once. It misses opportunities to add a later click to a running queue or to
return to a group after doing something else.
[Following players across their teams](../research/player-construction-commands.md)
shows how often this happens.

## Decision

**Superseded by
[ADR 0006](0006-one-network-decides-building-and-the-army.md).** Unit
selection, command timing and area/build orders work identically for every
kind of unit—constructors, rezbots/rezsubs, factories, scouts and the army—so
the builder-only command sequence recorded here is folded into ADR 0006's
unified team-wide player action loop rather than built as a separate builder
model.

The original builder-only decision is retained below for historical reference
only.

Learn the player's command sequence across one team. Start with **move** and
**place a structure** orders for the commander and mobile constructors. The
player can continue with the same selection, switch groups, return to a
previous selection or leave construction alone. Finishing a project updates
the state without requesting a new decision about that unit.

- **When.** Learn the gaps between commands, including periods with no
  construction. Keep other activity, including factory and army commands, in
  the history. Preserve the separation of models in
  [ADR 0006](0006-one-network-decides-building-and-the-army.md).
- **Who.** Predict the recipients together. Busy and idle units can both be
  selected. An order given to a group is one player decision. An unchanged
  queue needs no new command.
- **What.** A player can send a group to a point without choosing a building.
  Learn the move and destination even if no build follows. A later
  construction order has its own time, structure and site. For both kinds of
  command, learn whether to add to the queue with Shift or replace work.
  Walking automatically to carry out a build needs no separate order. Keep a
  line of structures placed in one drag together.
- **Corrections.** When the player rapidly redirects the same group without
  Shift, learn one move to the final point at the first click's time. Use only
  the state before that click. Follow the
  [six-frame rule](0016-evaluate-on-held-out-games.md) between consecutive
  updates. A different selection or another order ends the run. Keep every
  Shift waypoint at its own time, even within the same frame.
- **What the player knows.** Use only the team's visible state and history
  before the command, as in
  [ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md). The
  selection receiving the new command is an answer to learn. Keep later
  outcomes, including whether the engine accepted the order and whether it
  finished, out of the inputs. Separate direct commands from widget actions.
  The replay does not tell us where the player looked.
- **Limits.** Keep the team's shared action budget, fog of war, reaction
  delays and action counting in
  [ADR 0004](0004-play-under-human-like-limits.md). Send each command through
  the governor at its own time. A move followed by a build a few seconds later
  normally counts as two actions. Keep the existing rules for bursts.

## Consequences

The [default bot](../reference/in-game.md#when-the-model-decides) stays on v4
while we test this design. Its existing rules still apply. It filters
impossible orders, draws among answers with at least 5% probability, retries
when no current target is available and limits factory assistance to times
when production can use the help. The default skill is the 90th percentile of
the training players. Construction turrets still receive one fight order, as
in [the replay evidence](../reference/context-dataset.md#builders). Factory
production, other jobs and army control remain outside the first construction
test.

Check timing and recipients separately on unseen games, then together. At
equal numbers of proposed commands, compare with simple timing rules and
reusing the last selection. Inspect switches, repeats, group orders and pauses
separately on each map. Check that the player can start a move before the
human replay reveals its recipients or a later building site. A high score
from repeating long runs of orders can hide an inability to start a new one.

Before switching the default, check the same inputs in replays and live play.
Measure how often queued work continues, whether expansion suffers, fallbacks,
action rates and delays. Judge the resulting play against v4 and the
[game goals](0003-set-the-goal-and-judge-it-in-the-game.md). A better replay
prediction alone cannot establish that the bot plays better.
