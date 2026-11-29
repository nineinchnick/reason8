# The first neural policy, trained by imitation

## Summary

A small network trained to imitate players decides what a builder does next as
well as the trees the bot plays, a little better, and picks the targets of
jobs and the spots of extractors far better than the nearest-candidate rules;
where to put the first structure of a step it does not yet decide well. On the
285 held-out test games it gets 62.7% of the steps right against 61.8% for
`builder_v2` (+0.9 points, paired interval +0.7 to +1.0) with a lower log-loss
(1.141 against 1.196 nats), from 0.6 million weights in a 2.4 MB file instead
of 221 MB of trees. It is better from the fourth minute on and for the
commander (+3.9 points) and worse for factories (−3.6) and on clicked orders
(−0.3). Given the player's answer, it points at the player's target 84% of the
time for help with a unit being built (the nearest one: 55%), 56% for a guard
(10%), 51% for a repair (21%), 54% for a resurrection (38%) and 51% for the
spot of an extractor (25%). The first structure of a step lands a median 225
map units from the player's place, about where building at the builder would
(246); later structures of a drag land a median 80 away. Whether a batch goes
on is right 92% of the time against 82% for the rate of its kind of order.

The single entities are what helps: without them the network is 1.2 points
worse at the answer and cannot point at anything. The strategy summary adds
nothing measurable: a network trained without it scores the same, and one
trained with it scores 0.4 points less when told another player's strategy, as
the bot would be.

Played by the bot's library against stock BARb, it is worse than the trees
past the opening: 16% of BARb's built metal at 20:00 against 37%, with long
drags of wind turbines, metal makers and dragon's teeth and few extractors
([`evaluation.md`](../reference/evaluation.md#the-neural-policy)). The scores
here are offline, and the heads after the answer are given the player's
answer; in the game they follow the policy's own.

What can be used:

- `reason8 policy prepare|train|score` and the samples in
  `data/cache/policy_samples_v1` (54 GB): every step of the decision table
  with its vector, strategy, entities and the orders of its batch, read fast
  enough that a run of 10 epochs takes 52 minutes on the RTX 4090.
- `data/models/neural_policy_v1.pt` and the two ablations: the first policy of
  [ADR 0006](../decisions/0006-one-policy-decides-what-where-and-on-what.md);
  the one without the strategy runs in the bot's library
  ([`policy-file.md`](../reference/policy-file.md)).
- The design points ADR 0006 left open, as the record now states them: a place
  as an anchor and a cell, the network's shape, the strategy summary, and one
  decision per step for the orders of its batch.
- What to improve next: the place of the first structure of a step, factory
  answers, and a strategy summary that does help.

## What was built

The design is the one the research on learning from replays recommends
([`replay-learning.md`](replay-learning.md#recommendations-for-reason8s-first-neural-policy)),
with two sizes changed by measurement (below).

```mermaid
flowchart LR
    vector["the trees' inputs"]
    strategy["strategy"]
    entities["128 units, 256 features,<br/>every metal spot"]
    torso["torso"]
    what["what"]
    pointers["target, spot,<br/>anchor, cell, facing"]
    stop["another order?"]

    vector --> torso
    strategy --> torso
    entities -- "network per entity,<br/>pooled" --> torso
    torso --> what
    what --> pointers
    entities -. "keys" .-> pointers
    pointers --> stop
    stop -. "next order<br/>of the batch" .-> what
```

The samples
: One per step of the decision table (ADR 0016), in the order view: 6,435,639
  for training, 787,217 for validation and 773,483 for test, the same steps
  the trees are scored on. Each holds the inputs of `builder_v2` (the order
  history, the builder, time, economy, units and build power, skill); the
  player's strategy from `strategies.parquet`; the entities the team had at
  the state frame, placed relative to the builder; and the orders of the batch
  the step starts, from it to the batch's end, at most 16
  (`reason8.policy.samples`).

The heads
: The answer, over the trees' 561 answers, masked to what the builder can give
  as ADR 0007 masks; for a job a pointer at a unit or feature; for an
  extractor a pointer at a metal spot; for any other structure a pointer at an
  anchor (the builder, the previous order of the batch, a unit of the team or
  its allies, a metal spot), then one cell of a 24 × 24 grid of 32 map units
  around it, then one of four facings; and whether another order of the batch
  follows. The next order of the batch is decided from the same torso and the
  previous order's answer and place. The heads after the answer are trained
  and scored given the player's answer, the cell given the labelled anchor.

The network
: A two-layer network per unit, feature and spot (to 64 numbers), pooled by
  mean and maximum per group; with the vector and the strategy into a torso of
  two layers of 192; pointers as dot products of a query with a key per
  entity, the target pointer with a learned bias for being near the previous
  order of the batch. No attention between entities and no memory between
  decisions. 603,315 weights; about 3.3 million multiply-adds a decision with
  every entity slot full, of which 2.9 million are the per-entity networks and
  keys (`reason8.policy.network`).

Training
: Cross-entropy for every head where it applies, summed; AdamW at 1e-3 with a
  warm-up and a cosine schedule, batches of 1,024, bfloat16 on the GPU, 10
  epochs. The strategy is dropped at random: the opening and factories are
  kept with probability 0.8, the roles at minutes 10 and 20 with 0.5. The
  weights at the end of the schedule are kept; the lowest sum of validation
  losses came between epochs 3 and 8.5, because the facing's loss swings by
  half a nat between evaluations while the answer's still falls.

### Two sizes changed

Measured on 8 validation games before the samples were made:

| entities kept nearest to the builder | features reclaimed or resurrected among them |
| ------------------------------------ | -------------------------------------------- |
| 64                                   | 33%                                          |
| 128                                  | 45%                                          |
| 256                                  | 65%                                          |
| 512                                  | 85%                                          |

| grid around the nearest anchor | places it reaches |
| ------------------------------ | ----------------- |
| 16 × 16 cells of 32 (±256)     | 74%               |
| 24 × 24 cells of 32 (±384)     | 86%               |
| 32 × 32 cells of 32 (±512)     | 92%               |

So the samples keep 256 features instead of 64 and the grid has 24 × 24 cells.
The 128 nearest units hold 99.4% of the units jobs are done on. With the
previous order of a batch as an anchor, 98.3% of the places in the samples are
within a grid (94.2% of the first structures of a step).

## The answer

Top-1 of the step's answer, masked, on the same steps as the trees; test split
(285 games, 773,483 steps), paired differences:

| model                                | top-1             | log-loss            | top-1 vs trees      | clicked: vs trees   | openings: vs trees  |
| ------------------------------------ | ----------------- | ------------------- | ------------------- | ------------------- | ------------------- |
| trees (`builder_v2`)                 | 61.8% (61.4–62.2) | 1.196 (1.185–1.207) |                     |                     |                     |
| policy                               | 62.7% (62.3–63.0) | 1.141 (1.130–1.152) | +0.9 (+0.7 to +1.0) | −0.3 (−0.5 to −0.2) | +0.3 (+0.1 to +0.6) |
| policy, strategy not shown           | 62.5% (62.2–62.9) | 1.145 (1.134–1.155) | +0.7 (+0.6 to +0.9) | −0.5 (−0.7 to −0.4) | −0.3 (−0.6 to −0.1) |
| policy, another player's strategy    | 62.1% (61.8–62.5) | 1.157 (1.146–1.168) | +0.3 (+0.1 to +0.5) | −0.7 (−0.9 to −0.6) | −1.2 (−1.4 to −0.9) |
| trained without the strategy         | 62.6% (62.2–62.9) | 1.145 (1.134–1.156) | +0.8 (+0.6 to +0.9) | −0.2 (−0.3 to −0.1) | −0.3 (−0.5 to −0.0) |
| trained without entities             | 61.5% (61.1–61.8) | 1.203 (1.193–1.213) | −0.3 (−0.5 to −0.2) | −0.6 (−0.8 to −0.5) | +1.2 (+1.0 to +1.4) |
| without entities, strategy not shown | 61.1% (60.8–61.5) | 1.215 (1.205–1.226) | −0.7 (−0.8 to −0.6) | −0.9 (−1.0 to −0.8) | −0.2 (−0.4 to −0.0) |
| without entities, another player's   | 60.5% (60.1–60.8) | 1.247 (1.236–1.258) | −1.3 (−1.5 to −1.2) | −1.4 (−1.5 to −1.3) | −2.0 (−2.2 to −1.7) |

- **The policy is a little better than the trees**, the same on validation
  (+0.8, 62.8% against 61.9%), and better calibrated (−0.055 nats). It gains
  on the orders widgets send and loses 0.3 points on clicked ones.
- **The entities are worth 1.2 points** (62.7% against 61.5%), and 2.0 for the
  commander, who works among many units and features.
- **The strategy is worth nothing measurable.** Trained without it, the policy
  scores the same; trained with it, it gains 0.2 points when shown the
  player's own and loses 0.4 when shown another player's of the same map and
  position. The player's own summary holds the first ten units of their
  opening, which are the answers of the opening's first steps: the network
  without entities leans on it (+1.2 points on the openings, −2.0 with another
  player's), so the gain with the own summary is hindsight, not a plan.

By game minute (test, top-1):

| model  | 0–4   | 4–8   | 8–12  | 12–16 | 16–20 |
| ------ | ----- | ----- | ----- | ----- | ----- |
| trees  | 59.8% | 59.2% | 61.8% | 63.5% | 66.3% |
| policy | 60.4% | 61.2% | 62.9% | 63.6% | 66.8% |

By kind of builder (test, top-1):

| model                    | commander | factory | construction | tower | other |
| ------------------------ | --------- | ------- | ------------ | ----- | ----- |
| trees                    | 58.1%     | 45.7%   | 57.3%        | 88.7% | 81.9% |
| policy                   | 62.0%     | 42.1%   | 57.6%        | 89.7% | 83.7% |
| trained without entities | 60.0%     | 43.0%   | 56.2%        | 89.0% | 81.6% |

Factories are where the trees stay ahead, by 3.6 points. A factory's answer is
a unit to build, which hangs on the team's counts more than on what stands
near the factory; the trees split on those counts directly.

The later orders of a batch, given the orders before them: the policy names
the answer for 91.2%, repeating the order before for 88.5%.

## Targets and spots

Given the player's answer, whether the pointer picks the player's target,
against the nearest candidate of the same kind (`nearest`), on the same orders
(every order of the sampled batches; test). A target that is not among the
entities the policy sees counts as missed.

| order                        | orders  | among the entities | policy top-1      | policy top-3 | nearest           |
| ---------------------------- | ------- | ------------------ | ----------------- | ------------ | ----------------- |
| extractor (spot)             | 108,251 | 99.9%              | 50.7% (49.5–51.8) | –            | 25.2% (24.7–25.8) |
| help with a unit being built | 107,809 | 99.8%              | 84.0% (83.6–84.4) | 97.8%        | 55.3% (54.9–55.8) |
| guard                        | 54,420  | 98.0%              | 55.5% (54.9–56.1) | 82.3%        | 10.3% (9.9–10.7)  |
| repair                       | 91,150  | 99.0%              | 51.3% (50.1–52.5) | 79.0%        | 20.6% (19.6–21.6) |
| reclaim of a feature         | 77,884  | 91.0%              | 38.5% (37.7–39.2) | 67.3%        | 8.3% (7.7–9.0)    |
| … the first of a step        | 15,351  | 95.6%              | 37.9% (36.3–39.3) | 57.6%        | 37.0% (35.3–38.7) |
| reclaim of a unit            | 39,662  | 97.7%              | 34.3% (33.3–35.4) | 57.5%        | 3.8% (3.5–4.1)    |
| resurrection                 | 2,903   | 98.7%              | 54.0% (51.0–57.1) | 79.8%        | 38.1% (35.6–40.6) |

- **Every target is picked far better than by the nearest rule**, by 16 to 45
  points, and the gain holds in every 4-minute window (54 to 58% against 22 to
  29%).
- **The first reclaim of a step is no better than the nearest feature** (38%
  against 37%); the gain on reclaims comes from the later orders of a batch,
  where the feature near the previous one is next. 9% of the reclaimed
  features are beyond the 256 the policy sees.
- **The extractor's spot** is the player's for 51%, 47% for the first of a
  step; the nearest free spot for 25% and 30%.

The nearest rules here score differently from the same rules in
[`policy-table.md`](policy-table.md#baselines) (extractor 41%, help with a
unit being built 67%, reclaim 1.7%): those counted every order of the split
and are not reproducible from the repository; these count the orders of the
batches the samples hold (the step's order and the rest of its batch, at most
16), leave out the builder itself, and take the nearest spot with the team's
own extractor for upgraded extractors. The comparison that counts is the one
on the same orders, above.

## Places

Structures other than extractors, given the player's answer (test). The
policy's place is the centre of the cell it finds most likely around the
anchor it finds most likely; "in the cell" means the player's place is in that
32-unit cell.

| orders              | count   | reachable | policy: median distance | 90% | in the cell | at the builder: median distance |
| ------------------- | ------- | --------- | ----------------------- | --- | ----------- | ------------------------------- |
| all                 | 896,406 | 98.4%     | 86                      | 340 | 26.1%       | 397                             |
| the first of a step | 239,232 | 94.2%     | 225                     | 904 | 7.7%        | 246                             |
| later in the batch  | 657,174 | 99.8%     | 80                      | 144 | 32.8%       | 467                             |

- **The first structure of a step is placed poorly**: a median 225 map units
  off, about as far as the builder's own place (246), and in the right cell
  for 7.7%. Which of several hundred anchors a player builds next to is the
  hard part; the cell given the right anchor is learned (the cell's validation
  loss falls to 2.7 nats out of 6.4 for 576 cells).
- **Later structures of a batch are placed well**: a median 80 away, in the
  cell for a third, mostly next to the previous one of the drag.
- **Facing** is right for 73.7% against 33.7% for the most common one.

## The stop answer

Whether an order is the last of its batch (test):

| orders              | count     | last of batch | policy | rate of the kind of order |
| ------------------- | --------- | ------------- | ------ | ------------------------- |
| all                 | 1,544,235 | 48.4%         | 92.0%  | 81.5%                     |
| the first of a step | 773,483   | 86.9%         | 93.5%  | 76.5%                     |
| extractors          | 108,251   | 71.2%         | 88.7%  | 71.2%                     |
| other structures    | 896,406   | 24.4%         | 89.6%  | 75.6%                     |
| factories           | 112,966   | 95.7%         | 98.5%  | 95.7%                     |

Its log-loss is 0.211 nats against 0.427. The batches the bot gives could so
be as long as players' drags; how long they should be under the action budget
of ADR 0004 is for the game to show.

### Batches from its own orders

In training and scoring the later orders of a batch see the player's earlier
orders (teacher forcing); in the game they see the policy's own. Decided as
the library decides them (`reason8 policy rollout`: the answer drawn among
those of 10%, the most likely target, spot or anchor and cell given to the
next order as its place, the stop drawn, up to 16), on 60,000 validation
steps, the policy's batches are the players':

| batches                              | players | policy, own orders |
| ------------------------------------ | ------- | ------------------ |
| steps with a second order            | 16.3%   | 16.0%              |
| … with an eighth                     | 8.3%    | 7.8%               |
| … with a sixteenth                   | 5.0%    | 4.6%               |
| orders a step                        | 2.29    | 2.22               |
| a later order repeats the one before | 88.8%   | 93.0%              |

| order of the batch | players' last | stop, teacher forcing | stop, own orders |
| ------------------ | ------------- | --------------------- | ---------------- |
| 1                  | 83.7%         | 84.0%                 | 84.2%            |
| 2                  | 12.4%         | 13.1%                 | 14.6%            |
| 3                  | 12.0%         | 12.6%                 | 13.4%            |
| 4                  | 14.8%         | 14.5%                 | 15.5%            |
| 8                  | 10.7%         | 10.6%                 | 11.0%            |

The later orders are wind turbines 42% (players 37%), Cortex wind 18% (16%),
reclaims 11% (13%) and metal makers 8% (9%). Teacher forcing hides no mismatch
here: fed its own orders, the stop head ends batches as players do, and the
drags the bot builds in the game come from the states it gets into (below and
in [`evaluation.md`](../reference/evaluation.md#the-neural-policy)), not from
how a batch goes on.

## Cost

- **Preparing the samples**: about 1.5 ms a step on one core (the entities 0.5
  ms, choosing and encoding them the rest); about 30 minutes for the 8 million
  steps with 6 processes on a quiet machine, plus 2 minutes to write the
  trees' steps and 5 to score the trees on the held-out steps. 54 GB on disk,
  7 KB a step, most of it the features. The run was resumed after two crashes
  of the machine; `prepare --steps` keeps the finished chunks.
- **Training**: 52 minutes for 10 epochs of the full policy (about 21,000
  steps a second, held back by reading the samples from disk; the GPU was
  under half busy, with 5 GB of its memory and 5.5 GB of RAM), 32 minutes
  without the strategy, 17 without entities. A run resumes from the checkpoint
  it writes every half epoch.
- **Scoring** all three models on a split: about 5 minutes.
- **In the bot**: about 3.3 million multiply-adds a decision with every slot
  full, mostly the per-entity networks over 128 units, 256 features and up to
  160 spots. That is an estimate of a few tenths of a millisecond on one core
  in plain C++ with vectorised loops; measured in the library, 0.65 ms on
  validation steps and 0.86 ms in 8v8 games, plus 0.8 ms to read the game
  ([`policy-file.md`](../reference/policy-file.md)).

## What it does not do yet

- Better targets and the same answers did not make a better player in the
  paired games of ADR 0003
  ([`evaluation.md`](../reference/evaluation.md#the-neural-policy)).
- No "wait" answer: the table has no rows where a player left a builder idle.
- Jobs on an area (a reclaim or repair of a circle, 4% of jobs) are trained
  for the answer and the stop answer only, not for their centre or radius.
- The heads after the answer are scored given the player's answer; in the game
  they follow the policy's own, whose mistakes carry on.
- The facing of the previous order is not an input, which may be why the
  facing's loss is unsteady.
- The samples are one per step: the batches that make up the rest of a step
  (quick runs of clicks) and the orders after the 16th of a batch are not
  learned from.

## Reproducing it

```sh
uv run reason8 policy prepare             # about 35 min with 6 processes
uv run reason8 policy train --epochs 10   # -> data/models/neural_policy_v1.pt
uv run reason8 policy train --epochs 10 --no-entities --name neural_policy_v1_no_entities
uv run reason8 policy train --epochs 10 --no-strategy --name neural_policy_v1_no_strategy
uv run reason8 policy score data/models/neural_policy_v1*.pt --split validation
uv run reason8 policy score data/models/neural_policy_v1*.pt --split test
uv run reason8 policy rollout data/models/neural_policy_v1_no_strategy.pt
```
