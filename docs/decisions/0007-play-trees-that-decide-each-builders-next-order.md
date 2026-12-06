# 0007. Decide each idle builder's next order with the neural policy

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

The bot needed a learned model it could play while the policy of
[ADR 0006](0006-one-network-decides-building-and-the-army.md) was built. The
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

The bot played those trees until the neural policy played as well or better.
Against stock BARb with the limits off, its orders carried out as a player's,
the policy has built 56% of BARb's metal value at 20:00 against the trees'
44%, within intervals that overlap
([`evaluation.md`](../reference/evaluation.md#orders-carried-out-as-a-players)).
Every game played since uses the policy, and two models meant two code paths
in the library, a default build nobody played, and docs describing both.

## Decision

The bot, as one player, decides the next order for every unit with build power
(commander, factories, construction units and the others) each time one has
nothing to do, for the whole game, with one model of the team's state: the
neural policy of ADR 0006. Construction turrets are not decided for: as
players leave theirs on fight, 93% of them in the decision table's held-out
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
  for, and the player's skill, which in the game is a number we choose.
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
- **Guarding a factory:** an assist guards a factory only while the factory is
  the bottleneck: it is building and the team can spend faster than it does
  ([`in-game.md`](../reference/in-game.md#when-the-model-decides)). This is a
  stopgap on top of the model, which chooses to guard a factory more often
  than that helps; it is removed when a retrained policy no longer does.
- **Without the policy's file** (it is built from players' data and not
  published) there is no bot: `reason8 bot build` stops. An AI folder whose
  policy cannot be read logs why and leaves every order to BARb.

**The bot no longer plays the trees.** Gradient-boosted trees on the decision
table's inputs (`builder_v2`), which answer only what, one of 489 classes,
from totals, are neither in the bot's library nor in its build. They are still
trained and scored in the repo (`reason8 model train`, `reason8 model score`),
as a score to compare models with on held-out games
([`results.md`](../results.md)), and the policy's export takes the skill
quantiles of training from their file.

The inputs are in [`builder-model.md`](../reference/builder-model.md), and how
the bot consults the model in
[`in-game.md`](../reference/in-game.md#when-the-model-decides). Skill stays an
input only if the bot plays better with it in the game.

## Consequences

- The bot plays its own model for the whole game; there is no other mode, and
  one code path in the library.
- It is weaker than stock BARb past the opening; the numbers are in
  [`evaluation.md`](../reference/evaluation.md#orders-carried-out-as-a-players).
- A policy file has to be at hand to build a bot at all; it is not published,
  so a playing bot cannot be built from the repo alone.
- A new model is judged against the policy the bot plays, in the game and on
  held-out games.
- How far the bot's games drift from human ones has to be measured from its
  games: how often it falls back to BARb, how likely the model finds the bot's
  own choices, and the classifier of
  [ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md).
