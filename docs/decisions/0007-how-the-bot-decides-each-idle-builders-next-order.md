# 0007. How the bot decides each idle builder's next order

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

The bot decides its builders' orders with a model trained on what players did
([ADR 0006](0006-one-network-decides-building-and-the-army.md)). The decision
table holds every order players gave their builders, with the builder it went
to and the team's state just before
([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).
Knowing which builder the order is for and the team's state makes the next
order much easier to predict: on held-out games 56.0% of the steps from the
order history alone, 60.5% with the builder and 63.8% with the state
([`context.md`](../research/context.md)). Prior work found no case where a
skill input changed how a model plays, and that a model fed its own earlier
answers can learn to repeat them
([`builder-model-prior-work.md`](../research/builder-model-prior-work.md)).

The policy gives a probability for every answer; how the bot turns that into
an order decides much of how it plays.

## Decision

The bot, as one player, decides the next order for every unit with build power
(commander, factories, construction units and the others) each time one has
nothing to do, for the whole game. Construction turrets are not decided for:
as players leave theirs on fight, 93% of them in the decision table's held-out
games ([`context-dataset.md`](../reference/context-dataset.md#builders)), the
bot gives each finished turret one fight, as BAR's own widget for immobile
builders does, and the engine finds its work; the model's answers for turrets
are not consulted in the game.

- **Answers:** a unit to build, or a job: assist, reclaim, repair or
  resurrect.
- **Inputs:** besides what the policy reads of single units, the decision
  table's inputs: the order history, the map and start position, the game
  time, the team's economy, its units finished and under construction, the
  build power of the builder and of the team, the kind of builder the order is
  for, and the player's skill
  ([`context-dataset.md`](../reference/context-dataset.md#the-inputs-and-answers-the-models-share)).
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
  model has no answers for is left to BARb.
- **Busy factories:** a factory with units in its queue is asked every 10 s
  after the bot's last order to it whether to come back to it now, as players
  come back to theirs to add units, take them off or switch repeat off. When
  it does, the policy says which units to take off and whether to queue
  another, decided as above. The policy learns it from the players' visits to
  busy factories against the 10 s moments they did not come back at
  ([`context-dataset.md`](../reference/context-dataset.md#coming-back-to-a-busy-factory),
  [`in-game.md`](../reference/in-game.md#coming-back-to-a-busy-factory)); a
  policy without those heads leaves a busy factory to its queue.
- **Guarding a factory:** an assist guards a factory only while the factory is
  the bottleneck: it is building and the team can spend faster than it does
  ([`in-game.md`](../reference/in-game.md#when-the-model-decides)). This is a
  stopgap on top of the model, which chooses to guard a factory more often
  than that helps; it is removed when a retrained policy no longer does.
- **Skill:** in the game it is a number we choose, the AI option `skill`;
  empty, it is the 0.9 quantile of the training players' skill, high but
  inside the range seen in training. Skill stays an input only if the bot
  plays better with it in the game.

How the bot consults the model is in
[`in-game.md`](../reference/in-game.md#when-the-model-decides).

## Consequences

- The bot plays its own model for the whole game; there is no other mode.
- It is weaker than stock BARb past the opening; the numbers are in
  [`neural-policy.md`](../research/neural-policy.md#orders-carried-out-as-a-players).
- A new model is judged against the policy the bot plays, in the game and on
  held-out games.
- How far the bot's games drift from human ones has to be measured from its
  games: how often it falls back to BARb, how likely the model finds the bot's
  own choices, and the classifier of
  [ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md).
