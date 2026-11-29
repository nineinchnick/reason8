# 0007. First model: trees that decide each builder's next order, played live

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

The bot plays whole human openings chosen before the game and compiled into a
table ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)). It
plays them from top to bottom whatever happens in the game.

What we measured and built since:

- The state of the game predicts the next order better than the order history
  alone. On held-out games of the 2,996 re-simulated ones, trees on the order
  history get the next order right 56.0% of the time, 60.5% when told which
  builder the order is for, and 63.8% with the inputs of this record
  ([`results.md`](../results.md), [`context.md`](../research/context.md)).
- Our build of BARb's library gives the scripts the live state and holds the
  bot to the action budget ([ADR 0004](0004-play-under-human-like-limits.md)),
  so a model can be consulted during the game.
- The commands say which units each order went to, and the re-simulated games
  say what those units are, so an order can be given to the builder that got
  it. The unit definitions have every builder's build power.
- The decision table holds every order players gave their builders in the
  first 20 minutes of the re-simulated games, with the builder, and nothing
  about the enemy or what a player could see
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)). A
  model trained on the openings only gets 62.3% of the openings' first steps
  right but 56.9% of the steps of the first 20 minutes, and from minute 12 no
  more than the n-grams; trained on the whole 20 minutes it gets 61.8% of
  them, 60.8% of the openings' first steps
  ([`whole-game-model.md`](../research/whole-game-model.md)).

Everything with build power takes the same kinds of orders, with differences a
model has to know: factories cannot move, reclaim or assist; construction
units build a few things; some other mobile units build specialised units and
structures; the commander has more build power and health; build towers can be
carried by air. Build power is a resource like metal and energy: what a team
can do with its income depends on it.

What others did with the same problems is in
[`builder-model-prior-work.md`](../research/builder-model-prior-work.md): no
source shows that setting a skill input changes how a model plays, a model fed
its own earlier answers can learn to repeat them, and the usual remedies for
drift need an expert to ask, which we do not have.

The skill we have is a rating of the account. Many things move it besides how
a person plays, it can be gamed, and an experienced player on a new account
starts low.

## Decision

The first learned model decides during the game what a builder does next. The
bot stays one player: like a person who notices an idle builder and gives it
an order, it consults one model, which sees the whole team's state, each time
a builder has nothing to do. The builder is what the decision is about, not
who makes it.

- **What it decides:** the next order of any unit with build power: the
  commander, factories, construction units, build towers and the others. The
  decision is made when a builder has nothing to do. The model is told what
  kind of builder the order is for.
- **Its answers:** a unit to build, or a job without a target: assist,
  reclaim, repair or resurrect.
- **Its inputs:** the order history, the map and start position, the game
  time, the team's economy, its own units finished and under construction, its
  build power (the idle builder's and the team's), and the skill of the
  player. In the game the skill is a number we choose. The allies and the wind
  are left out, and so are three inputs that mean something else for the bot
  than for a player: how many orders the player gave before, how many jobs of
  each kind, and the build power of the idle builders. A player's counts grow
  with every building of a drag and every reclaim of a feature their widget
  sends, while the bot gives one order per decision; and the builder an order
  is for is idle at every decision of the bot but at few of the players'
  orders. Over the whole game the three are worth 0.7 points of top-1, all of
  it on the orders widgets sent, none on those players clicked
  ([`whole-game-model.md`](../research/whole-game-model.md#the-inputs)). Only
  the first version, `builder_v1`, has them, the library giving its best
  approximation of each.
- **The model:** gradient-boosted trees, written to a data file that the
  library evaluates with its own code, without a runtime. The list of inputs
  and the form of the answer are kept independent of trees, so that a network
  can take their place. It is trained on as many of the training games as fit
  on the GPU, 1,200 of 2,407: a multi-class model keeps a gradient for every
  row and class, and more games still help, by 0.4 points from 600 to 1,200.
- **Possible answers only:** the answers the idle builder can never carry out
  (a factory cannot reclaim, a builder builds only its own list) are removed
  and the rest rescaled to sum to one. What a team cannot afford stays: the
  game lets a player start anything. Models are scored on replays with the
  same mask, so that the model chosen there is the one that plays. In the game
  an answer that cannot be given now is removed too, once it is drawn: a job
  BARb's tasks find no target for, a unit not available yet, an extractor with
  no free metal spot. The choice is then drawn again from the rest, rescaled,
  which is the same as masking every such answer before the choice without
  asking BARb for a target for each.
- **Choosing from the answer:** after the mask, the bot samples among the
  answers with a probability of at least 10%. When no answer reaches the
  threshold, none is left after the answers that cannot be given, or the
  order's task ends within a second, BARb decides. An answer that could not be
  given, or whose task ended within a second, is held back for that builder
  for 30 s of game time, so that the bot does not give the same order again
  while nothing changed. The model is consulted only for an idle builder.
- **Skill stays an input only if the bot plays better with it:** on held-out
  games the predictions must change between low and high skill and the fit per
  skill band must improve; a model that passes is then played with and without
  skill, and skill stays when the in-game measures
  ([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)) are better with
  it. The replay test alone does not decide, because it passes only narrowly
  and the rating is a weak label. In the game skill is set high but inside the
  range seen in training, because trees answer the same for every value above
  it.
- **Where:** metal extractors go to the metal spots in the order players
  usually take them from that map and start position, of those near the bot's
  own start, else to the free spot BARb would take next; a builder ordered a
  structure of a type the team is building already helps build it instead (a
  factory anywhere, another structure near the builder); BARb places every
  other structure and picks the target of every job, the way its own tasks do
  for that job.
- **Until when:** the whole game, first contact or not. The bot is to be a
  player of its own, so it does not hand its builders over to BARb at any
  time. It plays `builder_v2`, trained on the first 20 minutes the
  re-simulated games show; past them it decides with what it learned from
  them, until games re-simulated for longer give it more. The first version,
  trained on the openings only, ended at first contact
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).

## Consequences

- The bot can leave what any human played. One unusual choice leads to a state
  no player was in, and the choices after it get worse. Sampling only among
  likely answers and falling back to BARb limit this; how far the bot's games
  drift from human ones has to be measured from its games: how often it falls
  back to BARb by game minute, how likely the model finds the bot's own
  choices compared with held-out human games, how far the bot's state is from
  human states at fixed minutes, and the classifier of
  [ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md).
- In the game the order history is the model's own earlier answers that were
  carried out (their task lasted a second), with BARb's orders to the builders
  left to it, and a model can learn to repeat them: repeating the last order
  is right for 32% of steps. A model with a shorter history is played next to
  the full one to see whether it drifts less.
- The account's rating is a weak label of skill. A measure of how well someone
  played, taken from their actions in the game, would be a better input and a
  better way to choose training games; it has to be found.
- The decision table has to give every order its builder and its build power,
  hold the jobs next to the build orders, and carry the skill. It can only do
  that for re-simulated games, so the amount of training data is the number of
  games played again, and more have to be. One model learns from as many of
  them as fit on the GPU; more need training on the CPU, part of each game's
  steps, or fewer classes.
- The whole game brings more answers and fuller trees: the model's file is 221
  MB, three times the first version's. The library reads it in 6 to 8 s once
  per process, keeps 28.5 MB of it and takes 1.7 ms a decision
  ([`in-game.md`](../reference/in-game.md#loading-and-deciding)).
- A model of the whole game is 1.5 points worse on the openings than one of
  the openings. Whether the bot plays one model throughout, or the opening's
  model first and the whole game's after it, the in-game measures decide.
- The bot is weaker for now. Played for 20 minutes, past first contact, it is
  further behind stock BARb than when it played the openings' model until
  first contact and BARb took over: with the human-like limits off it has
  built 83% of BARb's metal value at 10:00 against 91%, and 39% at 20:00
  against 70%; the positions that meet the enemy first lose most of what they
  built
  ([`evaluation.md`](../reference/evaluation.md#the-models-bot-with-and-without-the-limits)).
- Construction turrets and rezbots make two thirds of the decisions, and their
  jobs mostly have nothing to do: with the choice drawn again, 62% of the
  turrets' and 43% of the rezbots' decisions still fall to BARb
  ([`in-game.md`](../reference/in-game.md#the-whole-game-models-orders)).
- The usual order of metal spots exists only for maps and positions with data.
  Elsewhere BARb places extractors too.
- The library needs an evaluator for trees and has to consult the model for
  every idle builder, and the action budget now covers all builders' orders.
- Where to build, and what to assist, reclaim or resurrect, are the next
  decisions to learn. They need the model to see the map around the builder.
  Reclaim and resurrection set new players apart from experienced ones, and
  some maps put their most valuable metal where teams fight for it, so the
  target matters more than for other jobs.
- Past first contact the model decides without seeing the enemy: it learned
  what players ordered then from their own side's state only. Reacting to the
  enemy needs what each ally team saw, which state format 7 records, as
  inputs, and a finer notion of contact than one frame: a scout seeing or
  being seen, a raid on economy buildings, an allied raid that goes around the
  enemy's defences, a fight over a choke point. Until then the model does not
  direct contested reclaim, and in the game it does not build the army,
  defences and second factory BARb builds against the enemy.
- Revisit the model when a network clearly beats the trees on the decision
  table or when what a player saw is an input, and the hand-over now that the
  bot has played the whole-game model and is weaker with it than with BARb
  after first contact.
