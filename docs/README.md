# Reason8 docs: how the bot plays, where it stands, and where to read more

This page starts with a plain-English summary for Beyond All Reason players
who do not want to wade through machine-learning papers to see what Reason8
does, how strong it is today, and what holds it back. The full map of
decisions, reference docs and research follows below.

## What Reason8 controls today

Reason8 runs on top of BARb's library and replaces parts of it step by step
([ADR 0008](decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)).
In the default build:

| area of play                         | who decides today                                     |
| ------------------------------------ | ----------------------------------------------------- |
| builders and commander build orders  | Reason8's neural network (trained from human replays) |
| factories (which unit to build next) | Reason8's neural network + unit-count table           |
| army (raids, defence, pushes)        | Reason8's army general, a second neural network       |
| pings to teammates                   | the army general                                      |
| sharing T2 builders                  | small hand-written rules                              |
| action speed and reaction delays     | command governor (limits off or on, see below)        |

Reason8 learns from human replays and can queue several orders at once. When a
constructor or factory runs out of orders, the model uses the team's
resources, recent orders, nearby units, wrecks and metal spots to pick more
work. The player can give orders elsewhere while a queue runs.

## How it compares to BARb right now

**Reason8 won 17 of 48 full games against BARb at full strength and lost
one.** The other 30 were still undecided after 45 minutes and count as draws.
On the same starts an army general without pushes won 5 and lost 4. That
passes the [second milestone](../README.md#roadmap) of 35% wins, but only
just: one win fewer would have missed it. The goal of this phase is half of
all games.

- It is ahead more often than it wins. After 30 minutes its side owned 1.6
  times as much as BARb's. In 16 of the 30 draws it still had not killed a
  single enemy commander.
- It won 9 of 16 games on All That Glitters, 4 of 16 on Rosetta and 4 of 16 on
  Supreme Isthmus. Rosetta is where it loses the most commanders.
- The bot plays the two networks that played these games
  ([details](reference/evaluation.md#phase-3-against-stock-barb)). On other
  maps, or when the larger side does not have exactly eight players, BARb
  commands its army.

The numbers below are from before Reason8 commanded its own army. It passed
the [three-map production check](reference/evaluation.md#phase-2-production).
Ten minutes in, the player owned about as much as stock BARb but had made a
smaller army on every map. By twenty minutes the factories had nearly caught
up. Much of the early army had already been lost, and the player had far fewer
extractors left.

Imagine two players who each finish ten identical tanks. One loses all ten
defending an expansion. Their factories delivered the same amount, but only
one player still has tanks. That is why we check production, losses and the
extractors left on the map together.

## Who orders an attack?

Reason8 does, for its whole army. Every 30 seconds, and after events such as a
sighting or a loss, it decides how much of each kind of unit goes to each part
of the map.

When its side has a clear lead, it can decide to push: it then sends the army
to one enemy start position. Its teammates usually pick the same one, because
each judges by what the whole side knows. The first push comes at about 21
minutes.

A unit that is hit goes back for repairs when it has at least an even chance
of dying in the next 20 seconds.

The AI option `army_control=barb` gives the army back to BARb's military
manager.

Reason8's experimental threat responder can respond to a threat, send a group
or pull it back. It cannot start a push on a quiet front. Turning it on cost
more fighters in a
[defensive test](reference/evaluation.md#phase-3-army-control) without a clear
increase in enemy losses.

With BARb in command, most of Reason8's early combat units did fight. A
smaller share than BARb's own damaged enemy buildings, and a larger share
died. The [opening test](reference/evaluation.md#human-likeness) also shows
that the player's early builds are harder to distinguish from human builds
than BARb's. It cannot tell us how a human would use that army.

Human players sometimes send a group forward before a nearby fight and then
give it more orders as the situation changes. We are testing how to keep track
of that group, verify which orders reach it and measure what it saves or
destroys.

## How the docs are organized

Three folders, each answering one kind of question:

[`decisions/`](decisions/README.md)
: What is decided and why: one short record per decision. Each states what
  holds today.

[`reference/`](reference/)
: How things work and how to run them: the data and its formats, the bot, the
  evaluation harness, the commands, the two hosts and the usual workflows.

[`research/`](research/)
: The evidence: measurements and studies behind the decisions. Each starts
  with its verdict and what can be used from it.

[`results.md`](results.md) holds the shipped policy's held-out replay scores;
earlier comparisons live with their studies.

[`assets/`](assets/) holds the banner and the icons, each for dark and light
backgrounds. At 48 pixels or less, use the `-small` icon: the rings around the
8 blur at that size.

A newcomer (especially a BAR player)
: Read the [README](../README.md) and the sections above first. Go to
  [`architecture.md`](reference/architecture.md) for how the parts fit
  together and for plain-English definitions of the machine-learning terms,
  and to [`evaluation.md`](reference/evaluation.md) for the full game
  measurements. Read individual decision records and research docs only when
  you want the evidence behind a specific choice.

An agent picking up a task
: Read [`AGENTS.md`](../AGENTS.md) for the conventions, the decision index for
  the records the task touches, then the reference doc of the part you change
  ([`workflows.md`](reference/workflows.md) maps tasks to commands, and
  [`machines.md`](reference/machines.md) covers two-host budgets and the
  fast-fail funnel). Check a claim against the code before building on it, and
  when the task changes a decision, rewrite its record.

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
- [0004](decisions/0004-play-under-human-like-limits.md): the human-like
  limits it plays under (fog of war, camera viewport, zero waiting queue, and
  single-place difficulty and muscle-memory parameters).
- [0005](decisions/0005-start-from-human-replays-then-learn-by-playing.md):
  how it learns: replays first, moving to outcome-driven learning (value head,
  reweighting, mid-game branches) without waiting for pure imitation to beat
  BARb.
- [0006](decisions/0006-one-network-decides-building-and-the-army.md): one
  unified neural network running one player action loop across all unit types
  (viewport, minimap, alerts, strategic memory, universal unit selection, and
  full BAR command set with zero waiting queue).
- [0007](decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md):
  superseded by ADR 0006 (builder-only command sequence folded into the
  unified player loop).
- [0008](decisions/0008-build-on-barbs-library-and-give-our-own-orders.md):
  how the bot is built on BARb's library, gives its own orders, and runs the
  unified model via ONNX Runtime.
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
  diagnose concrete in-game failures and train-play mismatches before chasing
  small offline accuracy gains; exempt outcome-driven learning from the
  replay-loss gate.
- [0021](decisions/0021-share-second-tier-builders-and-pay-for-them.md):
  superseded by ADR 0006 (rule-based T2 builder sharing folded into learned
  unit sharing inside the unified player loop).
- [0022](decisions/0022-compute-what-teams-knew-with-duckdb-sql.md): what
  teams knew at the many moments of whole games comes from DuckDB SQL, and how
  such a step is checked.

## Reference

How to run things:

- [`workflows.md`](reference/workflows.md): which commands to run, in which
  order, for each usual task.
- [`shipped-models.md`](reference/shipped-models.md) lists the model choices
  for a release and how to override them for a test.
- [`machines.md`](reference/machines.md): how to split training, headless
  re-simulation and evaluations across the two GPU hosts without wasting
  compute.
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

- [`policy-file.md`](reference/policy-file.md): the neural policy's file, how
  the library evaluates it and its test vectors.
- [`army-model-file.md`](reference/army-model-file.md): the experimental army
  model's file, how the library evaluates it and its test vectors.
- [`army-general-file.md`](reference/army-general-file.md): the army general's
  files, what the library reads from them and how they are exported.
- [`event-file.md`](reference/event-file.md): the file in which the bot
  reports what it did in a game, its schema and how it is read.
- [`in-game.md`](reference/in-game.md): how the bot is built on BARb's library
  and what it does in the game.
- [`evaluation.md`](reference/evaluation.md): how the bot is measured against
  BARb, and the results.
- [`recoil-traps.md`](reference/recoil-traps.md): the engine, BARb and
  game-checking traps to check before a review.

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
- [`clean-games.md`](research/clean-games.md): why dropping whole games cost
  builders useful examples and how many players the filter keeps.

How people play, and the limits the bot keeps:

- [`apm.md`](research/apm.md): how many actions a minute people take.
- [Following construction commands](research/player-construction-commands.md)
  shows when players queue ahead or switch groups.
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

- [`unified-player-loop.md`](research/unified-player-loop.md): replay evidence
  from 600 balanced games (viewport coverage, unit-kind selection, area
  reclaim) and the stand-alone design of the unified player action loop.
- [`openings-baselines.md`](research/openings-baselines.md): counting
  baselines (n-grams) on openings before any game state.
- [`context.md`](research/context.md): what the game state adds to predicting
  the next order.
- [`whole-game-model.md`](research/whole-game-model.md): a model of the next
  order for the whole game against the model of the openings, on held-out
  games and in the game.
- [`policy-table.md`](research/policy-table.md): what the re-simulated games
  give a policy that decides places and targets, and the rules it has to beat.
- [`tables-of-format-8.md`](research/tables-of-format-8.md): the decision,
  policy and army tables of whole games in state format 8 against those of
  format 7, what rebuilding them costs, and what format 8 allows that they do
  not use.
- [`neural-policy.md`](research/neural-policy.md): the neural policy, trained
  by imitation, against the earlier models and the nearest-candidate rules.
- [`policy-on-whole-games.md`](research/policy-on-whole-games.md): the policy
  trained on whole games of state format 8, three trainings of it against the
  first policy in the game, and what more games add.
- [`opening-draws.md`](research/opening-draws.md): which answers the opening's
  orders are drawn among, and when the opening ends.
- [`army-model.md`](research/army-model.md): what changed when the army model
  answered all open threats together, with the first model as a comparison.
- [`learned-retreat.md`](research/learned-retreat.md) covers the general that
  places each army class and when to send hit units back.
- [The model review](research/model-architecture-review.md) ranks three
  proposed tests for placing buildings, cutting decision time and keeping an
  army together.
- [Learning from the bot's own games](research/own-game-army-general.md)
  explains how to test which changes to an army plan help win a fight before
  training the general to use them.
- [Gunships and builder v5](research/aircraft-retreat-and-v5-builder.md)
  explains why gunships suit the retreat model and what pausing factories and
  reclaiming bot labs could change for Cortex.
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
- [`ruled-out.md`](research/ruled-out.md): ideas and negative experiments that
  were tested and dropped, with the measured result and what would reopen
  each.

Prior work:

- [`related-work.md`](research/related-work.md): what Apex did with BARb and
  what Reason8 takes from it.
- [`builder-model-prior-work.md`](research/builder-model-prior-work.md): what
  prior work says about drift, skill inputs, masking and builders' jobs.
- [`replay-learning.md`](research/replay-learning.md): what AlphaStar and the
  work after it say about learning a policy from replays and improving it by
  play, and what the neural policy took from it.
