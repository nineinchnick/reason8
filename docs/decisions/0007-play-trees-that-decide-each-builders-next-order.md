# 0007. Play trees that decide each builder's next order, until the policy plays better

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

The bot needs a learned model it can play today, while the policy of
[ADR 0006](0006-one-policy-decides-what-where-and-on-what.md) is built. The
decision table holds every order players gave their builders in the first 20
minutes of 2,991 re-simulated games, with the builder it went to and the
team's state, as totals
([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).

On held-out games, trees on the order history get the next step right 56.0% of
the time, 60.5% when told which builder the order is for, and 63.8% with the
team's state ([`context.md`](../research/context.md)). Trained on the whole 20
minutes rather than the openings, they get 61.8% of the steps of the first 20
minutes against 56.9%
([`whole-game-model.md`](../research/whole-game-model.md)). Prior work found
no case where a skill input changed how a model plays, and that a model fed
its own earlier answers can learn to repeat them
([`builder-model-prior-work.md`](../research/builder-model-prior-work.md)).

## Decision

The bot, as one player, decides the next order for every unit with build power
(commander, factories, construction units, build towers and the others) each
time one has nothing to do, for the whole game, with one model of the team's
state.

- **Answers:** a unit to build, or a job without a target: assist, reclaim,
  repair or resurrect.
- **Inputs:** the order history, the map and start position, the game time,
  the team's economy, its units finished and under construction, the build
  power of the builder and of the team, the kind of builder the order is for,
  and the player's skill, which in the game is a number we choose.
- **The model:** gradient-boosted trees (`builder_v2`, trained on 1,200 of the
  2,407 training games, as many as fit on the GPU), written to a data file the
  library evaluates with its own code.
- **Possible answers only:** answers the builder can never carry out are
  removed before the choice, in training and in the game; an answer that
  cannot be given now (no target for a job, no free metal spot) is removed
  when drawn, and the choice drawn again.
- **Choosing:** the bot samples among the answers with a probability of at
  least 10%. When none is left, the builder waits a few seconds and the model
  decides again; only a unit the model has no answers for is left to BARb.
- **Where and on what:** the trees do not decide it; a stand-in does, behind
  the interface a policy will take over
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)):
  extractors go to the metal spots players of that map and position usually
  take, in their order, then to the nearest free one; a builder ordered a
  structure the team is already building helps build it; any other structure
  goes on a free site near the builder, and a job to the nearest target it can
  reach.

The inputs and the file format are in
[`builder-model.md`](../reference/builder-model.md), and how the bot consults
the model in [`in-game.md`](../reference/in-game.md#when-the-model-decides).
Skill stays an input only if the bot plays better with it in the game. The
trees are replaced when the policy of ADR 0006 plays better than they do
against stock BARb. Its first version, played by the library with its own
places and targets, plays worse past the opening (16% of BARb's built metal at
20:00 against 37%,
[`evaluation.md`](../reference/evaluation.md#the-neural-policy)), so the trees
stay the default; `bot build --policy` installs the policy instead.

## Consequences

- The bot plays its own model for the whole game; there is no other mode.
  Without the model's file a stand-in that knows only the builder and the
  minute answers instead.
- It is weaker than stock BARb: with the limits off it has built 85% of BARb's
  metal value at 10:00 and 37% at 20:00, and the positions that meet the enemy
  first lose most of what they built
  ([`evaluation.md`](../reference/evaluation.md#the-bots-own-commands)). At
  15:00 it has half of BARb's extractors, fewer factories and more rezbots and
  construction turrets. With its orders given as BARb's tasks it was no
  stronger (83% and 39%): the gap is in what the trees order.
- Construction turrets and rezbots make three fifths of the decisions, and 57%
  and 67% of theirs end without an order: their jobs have no target within
  reach ([`in-game.md`](../reference/in-game.md#the-bots-own-orders)). Where
  to build and on what to work are what the trees cannot decide.
- Past first contact the model decides without seeing the enemy, and it does
  not build the army and defences BARb builds against an enemy it sees.
- The model's file is 221 MB; the library reads it in 6 to 8 s once per
  process and takes 1.7 ms a decision
  ([`in-game.md`](../reference/in-game.md#loading-and-deciding)).
- How far the bot's games drift from human ones has to be measured from its
  games: how often it falls back to BARb, how likely the model finds the bot's
  own choices, and the classifier of
  [ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md).
