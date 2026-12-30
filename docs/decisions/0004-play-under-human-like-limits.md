# 0004. Play under human-like limits

- **Status:** Accepted
- **Date:** 2026-12-08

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

**Actions.** In each frame the player spends one action per kind of eligible
order. The command, the unit it builds and its options distinguish kinds. A
click to a selection or a dragged line of one building costs one action. Shift
changes the kind. An `INSERT` keeps both sets of options and uses the inserted
command's destination.

**Movement.** For `MOVE`, `PATROL` and `FIGHT` with a ground destination,
include the first point's cell on the army's 1,024-unit grid in the kind. Use
`(floor(x / 1024), floor(z / 1024))` without clipping to the map. This keeps a
group going to one place together and charges separately for orders across the
map. Nearby points can fall on opposite sides of a cell boundary.

**Formation drags.** A player's formation widget sends one order per unit and
can split one drag across packets. In replays, group right-button `AICOMMANDS`
rows with one recipient under one formation key in place of the cell, across
packets of the same kind and frame. This estimates a drag. The live governor
sees individual orders. Only a trusted generator that produces and logs a
single drag could justify grouping them. Neither a right-button flag nor a
shared plan proves one, so live orders pay by cell.

**Eligibility.** At least one recipient must be past its finish frame and have
gone at least 7 frames since its previous non-upkeep command. Orders in the
same frame do not suppress each other. Even an uncharged order marks its units
for later frames unless it is upkeep
([`apm.md`](../research/apm.md#what-counts-as-an-action)).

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

**Budget.** Revision 3 uses these limits. Reason8 and `BARbLimited` play in
the 30-40 band. The governor enforces every window of that row at all times.

| skill band | any 1 s | any 10 s | any 60 s | any 60 s, first 2 min | any 5 min |
| ---------- | ------: | -------: | -------: | --------------------: | --------: |
| below 10   |       4 |       12 |       18 |                     9 |        78 |
| 10-20      |       6 |       28 |       45 |                    19 |       206 |
| 20-30      |       7 |       32 |       59 |                    23 |       275 |
| 30-40      |       9 |       33 |       69 |                    27 |       321 |
| 40 and up  |      11 |       40 |       81 |                    30 |       378 |

Each cap covers nine in ten of the players' own values (the p90), rounded
down. For 1 s and 10 s the value is the most actions in that window of a game.
For 60 s it is the actions of each minute, over the game and over its first
two minutes. For 5 min it is the actions of every running 5 minutes. The caps
come from 180 clean 8v8 games with actual construction and finish frames
([`apm.md`](../research/apm.md#the-caps-of-the-budget)). The lowest band has 8
player-games and is a rough guide.

The 30-40 band allows 321 actions in 5 minutes, about 64 a minute. Compare the
bot's game average with the busiest tenth of players as well. They average
about 58 or more over a game.

`BARbLimited` plays under the same budget and the same counting as Reason8, so
a change of the caps changes both sides of a matched game.

**Attention**, modelled in steps, each measured from human games first:

1. **Reaction delay.** An idle factory or builder gets orders only after a
   delay drawn from how long players of the band take, by kind of unit and
   phase of the game. Leaving a unit idle for longer is a decision of the
   model, which sees the economy, not a random draw.
2. **Queue ahead.** One look gives a unit as much work as players give it at
   once, so that it stays busy until it needs attention again.
3. **A focus, later.** One point of attention that moves over the map at a
   cost. BAR replays record every player's camera and cursor broadcasts
   ([`replay-format.md`](../reference/replay-format.md#document)), though the
   parser currently drops Lua messages. Decoding them waits until focus limits
   or camera-filtered training labels become the active bottleneck.

**Evaluating with and without limits.** Fog-of-war limits (visibility and
radar) are always on in both training and play, because they define what the
model sees. Action-rate limits, reaction delays and multi-order batches stay
the default for lobby builds and fair matched checks against `BARbLimited`,
but inner-loop model development evaluates with `reaction_delays=off`,
`command_budget=off` and `batch_cap=1` against stock BARb so decision quality
is not confounded with speed handicaps or governor bugs.

**Enforcing it.** The command governor in our build of BARb's library holds
commands over budget until an action fits
([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md),
[`command-governor.md`](../research/command-governor.md)). It also paces them:
after a rest at most 6 actions go in a second and 15 in 10 seconds, well under
the caps of 9 and 33
([what the pacing lets through](../research/command-governor.md#the-bursts-the-pacing-lets-through)).
Builder and factory orders take priority over BARb's frequent army orders so
the economy can keep working. Discarding an order usually leaves BARb
believing it was given.

In `defer` mode, discard a direct move without Shift to a mobile army unit
once its deadline is past. Recoil would replace the unit's current route and
immediately finish the move. Keep the route, count the move as `expired` and
spend no action. The deadline frame itself is valid. A move can still expire
in transit after dispatch. Shift queues, builders, factories and other
commands keep their usual rules.

When the player gives a constructor to a teammate, the engine sends a STOP
before transferring it. Count that STOP once under the same rules as a direct
STOP. If it would exceed a limit, the gift gets the next available action
ahead of held orders. Otherwise a steady stream of orders can take every
opening before the next sharing check
([ADR 0021](0021-share-second-tier-builders-and-pay-for-them.md)).

## Consequences

- Game state used for training is what the player's side could see: the team's
  own and its allies' units and resources, and enemy units only while in an
  ally team's sight or radar
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).
- In every game, check the governor's log to account for every command and
  verify each budget window against the revision the game logged. Check
  successful sends against replay commands. Use replay action counts only as a
  guide because delivery can split or join batches.
- A model predicts one step, a drag or a click; how many orders it holds is
  learned with the budget.
- The list of upkeep and the counting are written twice, in `Budget.h` and in
  `reason8/analysis/apm.py`. A test runs one table of commands through both. A
  new kind of upkeep needs a new count of people's actions and new caps.
- Without state, a replay can only approximate a unit's finish by its first
  command. Use the actual finish frame when setting limits.
- Games against `BARbLimited` compare only with games of the same caps.
- Limits cost stock BARb built metal, so the fair opponent with the limits on
  is BARb under the same limits
  ([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)).
- Revisit the numbers if the counting changes (BAR's gadget or the parser), or
  if the bot turns out unable to play within its band's budget.
