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

[`results.md`](results.md) holds the held-out scores of every model of the
next order, from the counting baselines to the trees and the neural policy.

## Where to start

A newcomer
: Read the [README](../README.md) for what the bot is, where it stands and the
  roadmap, and [`architecture.md`](reference/architecture.md) for the parts
  and how they fit. Then read the decision records 0003 to 0008: the goal, the
  limits, how the bot learns, the policy it plays, how it decides each idle
  builder's next order, and how it is built on BARb's library. Then
  [`in-game.md`](reference/in-game.md#when-the-model-decides) for what the bot
  does in a game and [`evaluation.md`](reference/evaluation.md) for how it
  measures up against BARb. Go to the research a record links when you want
  the evidence.

An agent picking up a task
: Read [`AGENTS.md`](../AGENTS.md) for the conventions, the decision index for
  the records the task touches, then the reference doc of the part you change
  ([`workflows.md`](reference/workflows.md) maps tasks to commands). Check a
  claim against the code before building on it, and when the task changes a
  decision, rewrite its record.

Which doc owns what
: Decision records own the decisions; the reference docs own how things work
  and the current numbers ([`evaluation.md`](reference/evaluation.md) the
  bot's games, [`results.md`](results.md) the held-out scores); research docs
  own the evidence. A fact is written once and linked from elsewhere.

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
- [0006](decisions/0006-one-network-decides-building-and-the-army.md): one
  network reads the game and decides, with separate heads, the builders'
  orders (what, where and on what) and the army's answers to threats; team
  games first.
- [0007](decisions/0007-play-trees-that-decide-each-builders-next-order.md):
  when the bot decides a builder's next order and how the neural policy
  chooses it.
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
- [0017](decisions/0017-ping-the-team-about-big-fights.md): the bot's map
  pings to its team about big fights, and their limits.
- [0018](decisions/0018-report-through-an-event-file.md): how the bot reports
  what it did in a game, and what the engine log is for.
- [0019](decisions/0019-check-fixed-situations-with-scripted-scenarios.md):
  short games from fixed situations as local checks next to the 20 games.
- [0020](decisions/0020-look-for-the-cheapest-cause-before-changing-the-model.md):
  the model's size and design come first while it is underfitted; after that,
  the order in which the causes of a failure are looked for, and the checks a
  change passes.
- [0021](decisions/0021-share-second-tier-builders-and-pay-for-them.md): the
  bot gives second-tier builders to its team, pays for its own, and takes the
  tech role of a side without one.
- [0022](decisions/0022-compute-what-teams-knew-with-duckdb-sql.md): what
  teams knew at the many moments of whole games comes from DuckDB SQL, and how
  such a step is checked.

## Reference

How to run things:

- [`workflows.md`](reference/workflows.md): which commands to run, in which
  order, for each usual task.
- [`commands.md`](reference/commands.md): what each `reason8` command does.
- [`cloud.md`](reference/cloud.md): re-simulating replays on spot instances.

The data:

- [`dataset.md`](reference/dataset.md): the match data, the games of the
  slice, and the layout of the data directory.
- [`replay-format.md`](reference/replay-format.md): what a parsed replay holds
  and the tables it is kept in.
- [`openings-dataset.md`](reference/openings-dataset.md): the opening dataset,
  which gives the players, splits, counting baselines and usual metal spots,
  with its rows, columns and statistics.
- [`context-dataset.md`](reference/context-dataset.md): the decision table and
  the policy table: rows, inputs and size.
- [`army-dataset.md`](reference/army-dataset.md): the army table: army steps,
  threats, players' answers and the points where a model decides, with its
  loader.

The whole, top down:

- [`architecture.md`](reference/architecture.md): the system in four levels,
  from what surrounds it down to the policy network, each linking its detail,
  and the machine-learning and project terms in plain words.

The models and the bot:

- [`builder-model.md`](reference/builder-model.md): the decision table's
  inputs, which the policy reads and the library computes, and the builders'
  trees, which the bot no longer plays, with their file.
- [`policy-file.md`](reference/policy-file.md): the neural policy's file, how
  the library evaluates it and its test vectors.
- [`army-model-file.md`](reference/army-model-file.md): the army model's file,
  how the library evaluates it and its test vectors.
- [`event-file.md`](reference/event-file.md): the file in which the bot
  reports what it did in a game, its schema and how it is read.
- [`in-game.md`](reference/in-game.md): how the bot is built on BARb's library
  and what it does in the game.
- [`evaluation.md`](reference/evaluation.md): how the bot is measured against
  BARb, and the results.

## Research

The game and BARb:

- [`barb.md`](research/barb.md): how BARb works and how Reason8 hooks into it.
- [`state-extraction.md`](research/state-extraction.md): whether replays can
  be played again for their state, what it costs, and the state format.
- [`game-versions.md`](research/game-versions.md): how much balance patches
  move what players build, and what to do after one.
- [`maps/`](research/maps/README.md): the start positions and what players
  build at each on the slice's maps, with one page each for
  [All That Glitters](research/maps/all-that-glitters.md),
  [Rosetta](research/maps/rosetta.md) and
  [Supreme Isthmus](research/maps/supreme-isthmus.md).
- [`start-positions.md`](research/start-positions.md): how often players start
  elsewhere than the replay says.
- [`first-contact.md`](research/first-contact.md): when players first meet the
  enemy, the end of an opening in the data.
- [`automation-widgets.md`](research/automation-widgets.md): how many orders
  come from widgets that play for the player.

How people play, and the limits the bot keeps:

- [`apm.md`](research/apm.md): how many actions a minute people take.
- [`reactions.md`](research/reactions.md): how long people take to give an
  idle unit new orders.
- [`command-governor.md`](research/command-governor.md): whether holding the
  bot's commands to the budget costs anything, and what one action holds.
- [`play-quality.md`](research/play-quality.md): whether how well a player
  played can be scored from the game itself.
- [`player-objectives.md`](research/player-objectives.md): which objectives
  per player, from the game's milestones and by role, tell the team's result
  beyond its economy.
- [`answering-the-enemy.md`](research/answering-the-enemy.md): how players
  command their army and answer threats, what fights look like, and the rules
  a model has to beat.
- [`army-baselines.md`](research/army-baselines.md): how far simple rules get
  at answering a threat: whether to send army, which units, where, and when to
  pull back.

The models:

- [`context.md`](research/context.md): what the game state adds to predicting
  the next order.
- [`whole-game-model.md`](research/whole-game-model.md): the builders' trees
  for the whole game, against the model of the openings.
- [`policy-table.md`](research/policy-table.md): what the re-simulated games
  give a policy that decides places and targets, and the rules it has to beat.
- [`tables-of-format-8.md`](research/tables-of-format-8.md): the decision,
  policy and army tables of whole games in state format 8 against those of
  format 7, what rebuilding them costs, and what format 8 allows that they do
  not use.
- [`neural-policy.md`](research/neural-policy.md): the neural policy, trained
  by imitation, against the trees and the nearest-candidate rules.
- [`policy-on-whole-games.md`](research/policy-on-whole-games.md): the policy
  trained on whole games of state format 8, three trainings of it against the
  first policy in the game, and what more games add.
- [`opening-draws.md`](research/opening-draws.md): which answers the opening's
  orders are drawn among, and when the opening ends.
- [`army-model.md`](research/army-model.md): the first army model, trained by
  imitation to answer threats one at a time, against the army table's rules.
- [`answering-threats-together.md`](research/answering-threats-together.md):
  the army model that answers all open threats at once, from what the team
  could know, against rules, the model of single threats and in the game.
- [`army-targets.md`](research/army-targets.md): the army model without the
  gestures that only pass by a threat, with a memory of its answers and with
  moves in formation, on held-out games and in the scripted scenarios.
- [`army-outcomes.md`](research/army-outcomes.md): how the fight goes after
  each moment of the army table, how much of it the state and the player's
  answer tell, and answered moments beside those left alone.
- [`measuring-fights.md`](research/measuring-fights.md): why runs of the same
  bot differ, and which measures (the fights at threats, the economy at 10:00)
  tell two runs apart in how many games.
- [`team-pings.md`](research/team-pings.md): how often players ping the map,
  their labels, and how pings follow threats and fights.
- [`sharing-second-tier-builders.md`](research/sharing-second-tier-builders.md):
  who of a team builds the second-tier factory, whom it gives builders to and
  in what order, and who pays for them.

Prior work:

- [`related-work.md`](research/related-work.md): what Apex did with BARb and
  what Reason8 takes from it.
- [`builder-model-prior-work.md`](research/builder-model-prior-work.md): what
  prior work says about drift, skill inputs, masking and builders' jobs.
- [`replay-learning.md`](research/replay-learning.md): what AlphaStar and the
  work after it say about learning a policy from replays and improving it by
  play, and what the neural policy took from it.
