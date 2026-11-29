# The docs

Three folders, each answering one kind of question:

[`decisions/`](decisions/README.md)
: What is decided and why: one short record per decision, in reading order
  from the most fundamental to the most specific. Each states what holds
  today.

[`reference/`](reference/)
: How things work and how to run them: the data and its formats, the bot, the
  evaluation harness, the commands and the usual workflows.

[`research/`](research/)
: The evidence: measurements and studies behind the decisions. Each starts
  with its verdict and what can be used from it.

[`results.md`](results.md) holds the scores of the models of the next order on
held-out games.

## Where to start

A newcomer
: Read the [README](../README.md), then the decision records 0003 to 0008 (the
  goal, the limits, how the bot learns, the policy, the model it plays today,
  how the bot is built), then
  [`evaluation.md`](reference/evaluation.md#the-models-bot-with-and-without-the-limits)
  for where it stands. Go to the research a record links when you want the
  evidence.

An agent picking up a task
: Read [`AGENTS.md`](../AGENTS.md) for the conventions, the decision index for
  the records the task touches, then the reference doc of the part you change
  ([`workflows.md`](reference/workflows.md) maps tasks to commands). Check a
  claim against the code before building on it, and when the task changes a
  decision, rewrite its record.

## Decisions

The [index](decisions/README.md) lists every record under its subject.

- [0001](decisions/0001-record-decisions-as-adrs.md): how decisions are
  recorded.
- [0002](decisions/0002-license-the-project-gpl-2-0-or-later.md): the licence.
- [0003](decisions/0003-set-the-goal-and-judge-it-in-the-game.md): what the
  bot is for and how success is judged.
- [0004](decisions/0004-play-under-human-like-limits.md): the limits it plays
  under: sight, actions, attention.
- [0005](decisions/0005-start-from-human-replays-then-learn-by-playing.md):
  how it learns: replays first, then its own games.
- [0006](decisions/0006-one-policy-decides-what-where-and-on-what.md): the
  next model, one policy for what, where and on what; team games first.
- [0007](decisions/0007-play-trees-that-decide-each-builders-next-order.md):
  the model the bot plays today.
- [0008](decisions/0008-build-on-barbs-library-and-give-our-own-orders.md):
  how the bot is built on BARb's library and gives its own orders.
- [0009](decisions/0009-choose-the-games-to-learn-from.md): which games are
  learned from.
- [0010](decisions/0010-download-and-store-the-data.md): how replays are
  downloaded and the data stored.
- [0011](decisions/0011-parse-replays-into-tables.md): how replays become
  tables.
- [0012](decisions/0012-re-simulate-replays-headlessly-for-game-state.md): how
  the game state is recovered.
- [0013](decisions/0013-re-simulate-in-bulk-on-spot-instances.md): where
  re-simulation runs in bulk.
- [0014](decisions/0014-take-positions-from-the-map-metadata.md): what a start
  position is.
- [0015](decisions/0015-learn-from-orders-joined-with-the-state-before-them.md):
  the decision table, and what an opening and first contact are as data.
- [0016](decisions/0016-evaluate-on-held-out-games.md): how models are scored
  on held-out games.

## Reference

- [`commands.md`](reference/commands.md): what each `reason8` command does.
- [`workflows.md`](reference/workflows.md): which commands to run, in which
  order, for each usual task.
- [`dataset.md`](reference/dataset.md): where the data comes from, which games
  the slice holds, and how the data directory is laid out.
- [`replay-format.md`](reference/replay-format.md): what a parsed replay holds
  and the tables it is kept in.
- [`openings-dataset.md`](reference/openings-dataset.md): the opening
  dataset's rows, columns and statistics.
- [`context-dataset.md`](reference/context-dataset.md): the decision table's
  rows, inputs and size.
- [`builder-model.md`](reference/builder-model.md): the builders' model's
  inputs and the file the bot reads.
- [`policy-file.md`](reference/policy-file.md): the neural policy's file, how
  the library evaluates it and its test vectors.
- [`in-game.md`](reference/in-game.md): how a model gets into a running game,
  how the bot is built and what it does in the game.
- [`evaluation.md`](reference/evaluation.md): how the bot is measured against
  BARb, and every result so far.
- [`cloud.md`](reference/cloud.md): re-simulating replays on spot instances.

## Research

- [`barb.md`](research/barb.md): how BARb works and where a model can hook in.
- [`related-work.md`](research/related-work.md): what Apex did with BARb and
  what we take from it.
- [`state-extraction.md`](research/state-extraction.md): whether replays can
  be played again for their state, and what it costs.
- [`game-versions.md`](research/game-versions.md): how much balance patches
  move openings, and what to do after one.
- [`maps/`](research/maps/README.md): the start positions and opening meta of
  the slice's maps, with one page each for
  [All That Glitters](research/maps/all-that-glitters.md),
  [Rosetta](research/maps/rosetta.md) and
  [Supreme Isthmus](research/maps/supreme-isthmus.md).
- [`start-positions.md`](research/start-positions.md): how often players start
  elsewhere than the replay says.
- [`first-contact.md`](research/first-contact.md): when players first meet the
  enemy.
- [`automation-widgets.md`](research/automation-widgets.md): how many orders
  come from widgets that play for the player.
- [`apm.md`](research/apm.md): how many actions a minute people take.
- [`reactions.md`](research/reactions.md): how long people take to give an
  idle unit new orders.
- [`command-governor.md`](research/command-governor.md): whether holding the
  bot's commands to the budget costs anything.
- [`play-quality.md`](research/play-quality.md): whether how well a player
  played can be scored from the game itself.
- [`context.md`](research/context.md): what the game state adds to predicting
  the next order.
- [`builder-model-prior-work.md`](research/builder-model-prior-work.md): what
  prior work says about drift, skill inputs, masking and builders' jobs.
- [`whole-game-model.md`](research/whole-game-model.md): the builders' model
  for the whole game, and how it compares with the openings' model.
- [`policy-table.md`](research/policy-table.md): what the re-simulated games
  give a policy that decides places and targets, and the rules it has to beat.
- [`replay-learning.md`](research/replay-learning.md): what AlphaStar and the
  work after it say about learning a policy from replays and improving it by
  play, and what the first neural policy should take from it.
- [`player-objectives.md`](research/player-objectives.md): which objectives
  per player, from the game's milestones and by role, tell the team's result
  beyond its economy.
- [`neural-policy.md`](research/neural-policy.md): the first neural policy,
  trained by imitation, against the trees and the nearest-candidate rules.
