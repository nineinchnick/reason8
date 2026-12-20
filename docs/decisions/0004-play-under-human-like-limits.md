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

**Actions.** One action is one kind of order in a frame: the command, the unit
it builds and its options, to any number of units or places. A click to a
selection, a dragged line of buildings and a formation move are one action
each. As in BAR's own APM gadget, a command counts only if at least one of its
units got no command in the 7 frames before, and the settings a new unit gets
in the frame it is finished don't count
([`apm.md`](../research/apm.md#what-counts-as-an-action)). Every command the
bot sends counts, so the human figure to compare with includes widget
commands.

**Budget.** The bot plays at a chosen skill band, by default 30-40, a strong
player, and its actions stay within every window of that band's row at all
times:

| skill band | any 1 s | any 10 s | any 60 s | any 60 s, first 2 min | game average |
| ---------- | ------: | -------: | -------: | --------------------: | -----------: |
| below 10   |      11 |       40 |       50 |                    25 |           25 |
| 10-20      |      12 |       50 |       65 |                    30 |           30 |
| 20-30      |      13 |       60 |       80 |                    35 |           40 |
| 30-40      |      14 |       60 |       90 |                    40 |           50 |
| 40 and up  |      14 |       60 |      100 |                    45 |           55 |

The 1 s and 10 s caps are the p90 of the most actions a player takes in that
window of a game; the 60 s caps the p90 of actions per minute over the game
and over its first two minutes; the game average is the median of a player's
average, kept over any 5 minutes as a running budget.

**Attention**, modelled in steps, each measured from human games first:

1. **Reaction delay.** Where the policy decides when to leave a builder or
   factory idle, its learned timing is the limit: the unit waits for the
   policy's first look at it, one second after it goes idle as in the samples,
   and the policy's "leave it" answers hold it idle as long as players hold
   theirs. When the player orders at a look, the order comes when players'
   orders came after that look. Builders may stand idle for less time than
   players' do: only the moment of the first look and the action budget are
   held to players'. Those answers are learned from the same idle time the
   delays were measured from, so a drawn delay before them would count it
   twice. Every other idle factory or builder gets orders only after a delay
   drawn from how long players of the band take, by kind of unit and phase of
   the game.
2. **Queue ahead.** One look gives a unit as much work as players give it at
   once, so that it stays busy until it needs attention again.
3. **A focus, later.** One point of attention that moves over the map at a
   cost. Replays record no camera, so this waits until selections and
   re-simulated games show how attention moves.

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
[`command-governor.md`](../research/command-governor.md)). Builder and factory
orders take priority over BARb's frequent army orders so the economy can keep
working. Discarding an order usually leaves BARb believing it was given.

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
  verify each budget window. Cross-check the replay by counting the bot's
  actions the same way as a player's.
- A model predicts one step, a drag or a click; how many orders it holds is
  learned with the budget.
- Commands BARb sends that a person leaves to widgets (formation moves, queue
  clean-up) count against the budget, as widget commands count in the human
  figure.
- Under the limits stock BARb loses about 12% of its built metal at 4:00, so
  the fair opponent with the limits on is BARb under the same limits
  ([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)).
- Revisit the numbers if the counting changes (BAR's gadget or the parser), or
  if the bot turns out unable to play within its band's budget.
