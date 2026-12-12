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
| army (raids, defence, fights, micro) | stock BARb's military manager                         |
| sharing T2 builders & fight pings    | small hand-written rules                              |
| action speed and reaction delays     | command governor (limits off or on, see below)        |

The neural network — called the *policy* (a model that picks the next action
from the current game state) — wakes up whenever a builder or factory goes
idle. It reads the team's resources, recent orders, nearby units, wrecks and
metal spots, then chooses what to build (or repair/reclaim/assist) and where.

An experimental army model exists in the codebase, trained by copying human
army orders from replays, but it is turned off by default because it loses
more fights than BARb's built-in military manager.

## How it compares to BARb right now

The single source of truth for game scores is
[`evaluation.md`](reference/evaluation.md#the-shipped-policy-against-barb).
The main yardstick is **built metal**: the total metal cost of finished units
and structures still standing at a given minute, shown as a percentage of
stock BARb's built metal in the same 8v8 Supreme Isthmus games (100% means
even).

| setup                                                         | 5:00  | 10:00  | 15:00  | 20:00  | what it measures                 |
| ------------------------------------------------------------- | ----- | ------ | ------ | ------ | -------------------------------- |
| **Default lobby setup** (human limits on, 16-order batch cap) | 98.4% | 102.1% | 114.9% | 124.4% | playable lobby bot vs stock BARb |
| **Previous imitation-only policy** (same limits, pre-Phase 1) | 98%   | 95%    | 82%    | 50%    | before Phase 1 fixes & Stage 2   |

In the 20-game confirmation on Supreme Isthmus (`seeds 11–20`, 20.5 minutes,
default options), the shipped policy
(`neural_policy_v4_attention_stage2_opt1_v4`) cleared all four Phase 1 exit
gates: **102.1%** built metal at 10:00, **124.4%** at 20:00 (with **149.2%**
metal income, **225.7%** energy income, **168.5%** unit count, and **2.28×**
BARb's extractor value made), **7.53%** metal full-storage time in minutes
15–20 (Armada 10.22%, Cortex 4.83%), and **85.2%** of BARb's fighter metal
made at 20:00 (standing fighters **97.2%**, fighter K/D **1.39**).

What those numbers hide:

- **Strong backline/eco/air positions carry the average.** Backline, eco and
  air positions strongly beat BARb at 20:00 (105%–247% of BARb's built metal),
  while front-line positions still suffer heavy combat losses (`P5` 38.6%,
  `P13` 26.4%, `P14` 46.3%) because BARb's military manager still controls the
  army.
- **Pure-sea openings are still late.** On sea positions (`P8` and `P16`), the
  first shipyard starts late (119–134 s) and mid-game sea metal float remains.
- **Lower replay accuracy produced a much stronger bot.** The shipped policy
  starts from the imitation-only checkpoint
  (`neural_policy_v4_attention_seed1`) and applies Stage 2 *fine-tuning*
  (continued training with a different objective) weighted by match outcome
  and high-leverage actions, held close to human play by a 0.05 *forward KL
  anchor* (a small penalty keeping the updated probabilities near the starting
  imitation policy). That trades −0.6 percentage points of replay accuracy
  (68.2% vs 68.8%) for +74 percentage points of 20:00 built metal in live
  games.
- **Full-game win rate across all three maps is not confirmed yet.** Phase 1
  was judged to 20:30 on Supreme Isthmus; playing games to elimination on
  Supreme Isthmus, All That Glitters and Rosetta against `BARbLimited` and
  stock BARb is the focus of Phase 2.

## What Phase 1 fixed, and what holds Phase 2 back

Phase 1 cleared the mid-game collapse (50% → 124.4% built metal at 20:00) by
fixing five concrete bottlenecks:

1. **Command governor starvation and refill math.** Priority queueing stopped
   BARb's army micro spam from drowning builder and factory orders, and fixing
   the token-bucket refill restored the full human-like action budget.
2. **Factory idle delays.** Factories no longer sit through long human-like
   idle pauses between batches, keeping fighter production near BARb parity
   (85.2% made, 97.2% standing).
3. **Builder and commander retreat under fire.** Commanders and constructors
   now pull back when attacked instead of walking into raids on the way to
   expansions.
4. **Train/play input parity.** Radar blips, dying units and remembered enemy
   extractors now match what the policy saw during training.
5. **Outcome- and action-weighted fine-tuning.** Re-weighting training steps
   toward winning games and high-leverage orders (fighters, defences,
   extractors, factories) steered the policy away from passive average play
   without forgetting human openings.

With the Phase 1 economy gate passed, four things hold Phase 2 back:

1. **Full-game win rate across all three maps.** The harness now supports
   `--maps all` and `--full-game` elimination matches; Reason8 needs to close
   out full games against `BARbLimited` (≥ 50% win rate) and stock BARb (≥
   35%) on Supreme Isthmus, All That Glitters and Rosetta.
2. **Front-line survival.** Front positions (`P5`, `P13`, `P14`) still lose
   heavy metal in mid-game pushes while stock BARb's military manager commands
   the army.
3. **Pure-sea openings.** Late first shipyards (119–134 s at `P8`/`P16`) and
   mid-game sea metal float hurt water positions.
4. **Remaining hand-written rules and frame-time checks.** Pruning override
   rules that fight the policy, verifying zero bot-side decision stalls above
   50 ms, and measuring human-likeness on the shipped policy finish Phase 2.

See the [four-phase roadmap](../README.md#roadmap) for how work is ordered and
what exit gate ends each phase.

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
- [0004](decisions/0004-play-under-human-like-limits.md): the limits it plays
  under (fog of war always on; limits-off for inner-loop R&D, limits-on vs
  `BARbLimited` for fair lobby checks).
- [0005](decisions/0005-start-from-human-replays-then-learn-by-playing.md):
  how it learns: replays first, moving to outcome-driven learning (value head,
  reweighting, scenario RL) without waiting for pure imitation to beat BARb.
- [0006](decisions/0006-one-network-decides-building-and-the-army.md): keep
  the builder and army models decoupled until both beat BARb independently,
  sharing live state extraction rather than forcing a single backbone early.
- [0007](decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md):
  learn when the player moves a group, where it goes and what to build or
  queue next. The default bot still starts from idle units.
- [0008](decisions/0008-build-on-barbs-library-and-give-our-own-orders.md):
  how the bot is built on BARb's library, gives its own orders, and moves
  model execution to ONNX Runtime instead of hand-writing layers in C++.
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
