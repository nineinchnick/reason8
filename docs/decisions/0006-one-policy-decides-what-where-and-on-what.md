# 0006. One policy decides what, where and on what

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

The trees the bot plays today answer what an idle builder does next: a unit to
build or a job, one of 489 classes, from the team's totals
([ADR 0007](0007-play-trees-that-decide-each-builders-next-order.md)). Where
to build and what to work on were left to BARb. Measured in the game, that gap
decides it: the model that predicts orders best left the bot at 39% of BARb's
built metal at 20:00, with half its extractors and with most jobs of
construction turrets and rezbots finding no target
([`whole-game-model.md`](../research/whole-game-model.md),
[`evaluation.md`](../reference/evaluation.md)).

The trees cannot close it. They take a fixed list of numbers, so they see no
positions, no single unit, wreck or metal spot, and can point at none. They
have a set of trees per class (48,900 trees, 221 MB), training on more than
1,200 games does not fit the GPU, and each choice is drawn on its own, so a
game's choices do not add up to a plan: a bot built four extractors before its
first wind turbine.

A player decides what, where and on what at once, sees the map, and follows a
plan, and none of it follows from their previous orders alone:

- They set up their queues from the resources they have, which change during a
  game; wind strength is random within each map's range, so whether wind
  generators pay differs from game to game.
- Where a building goes matters as much as what it is: expensive buildings get
  protection, cheap ones are expendable, and buildings that explode when
  destroyed are kept apart.
- After first contact, orders answer raids and losses.

Most of that context can be had: every build order carries its position, the
map and BAR's map metadata give metal spots and terrain, the unit definitions
give costs and build power, and re-simulating a replay gives the economy, the
wind, what stood where and what each team saw
([ADR 0012](0012-re-simulate-replays-headlessly-for-game-state.md)).

Team games are where the bot is wanted and where the data is: Large Team (8
against 8) is the biggest queue, one game holds 16 players' decisions, and on
popular team maps each start position has an established opening meta
([`maps/`](../research/maps/README.md)). In a team game a player is one of
several, with allies to share the map, the metal and the fights with.

## Decision

The next model is one neural policy for builders and factories. For the
builder that needs an order it decides, together:

- **what**: a unit or structure to build, or a job (assist, repair, reclaim,
  resurrect), or to wait;
- **on what**: for a job, the unit, structure under construction or wreck,
  chosen among the ones that exist; for an extractor, the metal spot;
- **where**: for any other structure, the place.

It reads the game as a player's side has it: the team's economy and game time,
the team's own and allied units and structures one by one with type, place and
state, the map's metal spots and reclaimable features, and what the team can
see of the enemy
([ADR 0012](0012-re-simulate-replays-headlessly-for-game-state.md) records
visibility). It is told which strategy it plays, a summary of a human game's
choices such as its opening and what it had built by a given minute, so that
the choices of one game belong together and different games differ; in a game
the bot draws a strategy players used on its map and position.

It is trained first to predict players' orders with their targets and places
from the re-simulated games, then improved by playing
([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)). Our
library evaluates it in the game and gives the commands itself
([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).

The trees of ADR 0007 stay in the bot until this policy plays better than they
do against stock BARb.

The policy is learned and played in team games first, as one player of a team.
PvE modes (Scavengers, Raptors) and free-for-all games are out of scope for
now.

## Consequences

- The policy learns from a table that holds, for every order, its target or
  place and the units, features and metal spots that existed then
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).
- More re-simulated games become useful again: the trees gained 0.4 points
  from the last doubling, a network that reads single units is not limited
  that way, and games can be re-simulated in bulk
  ([ADR 0013](0013-re-simulate-in-bulk-on-spot-instances.md)).
- The library needs to evaluate a network. The file will be a few megabytes
  instead of 221, and the format of the trees
  ([`builder-model.md`](../reference/builder-model.md)) is replaced.
- The first policy, trained by imitation (`neural_policy_v1`,
  [`neural-policy.md`](../research/neural-policy.md)), settles how it is
  built:
  - **A place is a pointer at something that exists plus a cell**: an
    extractor points at a metal spot; any other structure points at an anchor
    (the builder, the previous order of the batch, a unit of the team or its
    allies, a metal spot), then at one cell of a 24 × 24 grid of 32 map units
    around it, then at one of four facings. There is no grid over the map.
  - **The network** encodes each of the 128 units and 256 features nearest to
    the builder and every metal spot on its own, pools them by mean and
    maximum, adds the decision table's inputs of the trees and the strategy,
    and decides with heads one after the other, the targets as pointers. It
    has no attention between entities and no memory between decisions: 0.6
    million weights, about 3.3 million multiply-adds a decision.
  - **Each metal spot's inputs include what the team knows about the danger at
    it** (`spot_danger`, in the samples from `policy_samples_v3` on): the
    enemy army near it (in sight, on radar, and seen in the last two minutes),
    the own side's army near it, and how far it lies from the nearest spot of
    the enemy and of the own side
    ([`context-dataset.md`](../reference/context-dataset.md#the-danger-at-a-spot)).
    The model learns from it which spots players avoid; no rule on top keeps
    the bot away from them.
  - **It is consulted once per step** (ADR 0016) and decides the orders of the
    batch one after the other until a stop answer, at most 16.
  - **The strategy summary** is the first ten units of the opening, the first
    four factories and which units the team had at minutes 10 and 20, dropped
    at random in training. It adds nothing measurable to predicting orders,
    and how a strategy is summarised so that it does is still open.
- On held-out games the policy predicts the next order a little better than
  the trees (62.7% against 61.8%) and the targets of jobs and spots of
  extractors far better than the nearest candidate; it places the first
  structure of a step no better than at the builder.
- **The library plays it**, trained without the strategy summary
  (`bot build --policy`): first `neural_policy_v1_no_strategy`, on the first
  20 minutes of the games; now `neural_policy_v2_no_strategy`, on 2,402 whole
  games in state format 8, which builds more by 10:00 on Supreme Isthmus and
  no less on two other maps
  ([`policy-on-whole-games.md`](../research/policy-on-whole-games.md)). It is
  a file of 32-bit weights it evaluates in plain C++, its inputs gathered from
  the game as the samples hold them, matching the state export of the same
  game ([`policy-file.md`](../reference/policy-file.md),
  [`in-game.md`](../reference/in-game.md#the-neural-policys-orders)). A
  target, metal spot or place is the one it scores highest among those the
  game allows, a place keeping the gap BARb keeps around structures that blow
  up; a batch's later orders are queued until its stop answer, drawn, up to 8.
- **An order needs what the policy does not say.** Its answer has no count, so
  a factory order makes as many units as players' orders of that unit type
  make; a structure with no site near its place goes to the nearest place
  where it can stand
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).
  Carried out with one unit per order, no shipyard and packed fields that blew
  up in chains, the policy made a third of BARb's fighters and lost nearly
  half as much to its own explosions as to the enemy.
- **With one order a decision it plays as well as the trees or better.**
  Against stock BARb with the limits off, its orders carried out as a
  player's, it has built 102% of BARb's metal value at 4:00, 100% at 10:00,
  86% at 15:00 and 56% at 20:00, against 98%, 96%, 78% and 44% for the trees,
  within intervals that overlap at 20:00
  ([`evaluation.md`](../reference/evaluation.md#orders-carried-out-as-a-players)).
  With batches of up to 8, measured before those changes, it was weaker than
  the trees (16% at 20:00 against 37%): it drags long rows of wind turbines,
  metal makers and dragon's teeth. Its jobs find targets more often than the
  trees' nearest candidate does. The trees stay in the bot by default until
  the policy plays better.
- **Its batches are not the cause.** Decided from its own earlier orders, it
  ends batches as players do on held-out steps, and the library computes its
  stop answers as PyTorch does; played with one order a decision it builds
  about what the trees build
  ([`evaluation.md`](../reference/evaluation.md#its-batches)). Like the trees,
  it builds an economy of wind and metal makers with few extractors and loses
  its front positions once BARb's army comes: it has no input for the enemy
  beyond the 128 units nearest to the builder, and the army that would hold
  the front is BARb's manager's, which keeps it home while it is weaker than
  the enemy's.
- Fights, and which areas to hold, are not part of this policy; they follow as
  models of their own or as parts of this one.
- Team play (answering help requests and raids, following a team captain's
  requests) becomes part of the policy's inputs and answers later; at first
  the policy sees its allies only as part of the state.
- Revisit if the policy does not beat the trees in the game after it reads
  places and targets: then the gap is elsewhere. Its first version, which
  reads them, plays as well as the trees and not better; what it decides past
  the opening (its batches, the economy it builds, no answer to the enemy) and
  the army it does not control are where to look next.
