# 0007. Play trees that decide each builder's next order, until the policy plays better

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

The bot needs a learned model it can play today, while the policy of
[ADR 0006](0006-one-network-decides-building-and-the-army.md) is built. The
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
(commander, factories, construction units and the others) each time one has
nothing to do, for the whole game, with one model of the team's state.
Construction turrets are not decided for: as players leave theirs on fight,
93% of them in the decision table's held-out games
([`context-dataset.md`](../reference/context-dataset.md#builders)), the bot
gives each finished turret one fight, as BAR's own widget for immobile
builders does, and the engine finds its work; the model's answers for turrets
are not consulted in the game.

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
  least 10%, in proportion to their probabilities. In the opening, until the
  team has a factory and three extractors, finished or under construction, or
  for its first 2 minutes, it samples only among those that are also at least
  half as likely as the most likely one, so that an unlikely answer cannot be
  the team's first orders
  ([`opening-draws.md`](../research/opening-draws.md)). When none is left, the
  builder waits a few seconds and the model decides again; only a unit the
  model has no answers for is left to BARb. The neural policy of ADR 0006
  draws its answers by the same rule.
- **Where and on what:** the trees do not decide it; a stand-in does, behind
  the interface a policy will take over
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)):
  extractors go to the metal spots players of that map and position usually
  take, in their order, then to the nearest free one; a builder ordered a
  structure the team is already building helps build it; any other structure
  goes on a free site near the builder, and a job to the nearest target it can
  reach.
- **Guarding a factory:** an assist guards a factory only while the factory is
  the bottleneck: it is building and the team can spend faster than it does
  ([`in-game.md`](../reference/in-game.md#when-the-model-decides)). This is a
  stopgap on top of the model, which chooses to guard a factory more often
  than that helps; it is removed when a retrained policy no longer does.

The inputs and the file format are in
[`builder-model.md`](../reference/builder-model.md), and how the bot consults
the model in [`in-game.md`](../reference/in-game.md#when-the-model-decides).
Skill stays an input only if the bot plays better with it in the game. The
trees are replaced when the policy of ADR 0006 plays better than they do
against stock BARb. Its first version, played by the library with its own
places and targets and one order a decision, plays as well as the trees or
better (56% of BARb's built metal at 20:00 against 44%, within intervals that
overlap,
[`evaluation.md`](../reference/evaluation.md#orders-carried-out-as-a-players)),
and the trees stay the default; `bot build --policy` installs the policy
instead.

## Consequences

- The bot plays its own model for the whole game; there is no other mode.
  Without the model's file a stand-in that knows only the builder and the
  minute answers instead.
- It is weaker than stock BARb, and giving its own commands did not change
  that; the numbers are in
  [`evaluation.md`](../reference/evaluation.md#orders-carried-out-as-a-players).
  The trees decide what, while where to build and on what to work are the
  stand-in's; that is why the policy of ADR 0006 decides all three.
- Past first contact the model decides without seeing the enemy, and it does
  not build the army and defences BARb builds against an enemy it sees.
- The model's file is 221 MB; the library reads it in 6 to 8 s once per
  process and takes 1.7 ms a decision
  ([`in-game.md`](../reference/in-game.md#loading-and-deciding)).
- How far the bot's games drift from human ones has to be measured from its
  games: how often it falls back to BARb, how likely the model finds the bot's
  own choices, and the classifier of
  [ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md).
