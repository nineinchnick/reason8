# Context: what the game state adds to predicting the next order

## Summary

The game state helps to predict a builder's next order, but only by a few
points; knowing which builder the order is for helps more. On the openings of
2,996 re-simulated games, scored on the held-out test split, trees given only
the order history predict the next answer (a unit to build or a job) right
56.0% of the time. Told what kind of builder the order is for and what it did
last, they reach 60.5%; adding the game time, the team's economy, its own
units, build power and skill gives 63.8%, another 3.3 points. Economy and own
units add the most; allies and wind add little; skill passes ADR 0007's test,
but only narrowly. The commander gains the most from the state, factories the
least. The time since the player's previous order would add more than all the
state together, but it describes how the order was clicked, not the game.
[Machine-learning terms](../reference/architecture.md#the-terms).

What can be used:

- The inputs of the builders' trees: the order history of one step, the
  builder, the game time, the economy, own units, build power and skill
  ([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md),
  [`context-dataset.md`](../reference/context-dataset.md#the-inputs)). A
  history of one step scores as well as three and repeats the previous answer
  a little less; the trees still repeat it more often than players do (36.5%
  of steps against 30.7%).
- The mask of answers a builder can never give removes under 1% of the
  probability and changes no top answer: cheap insurance, kept in the game.
- The size of the trees' file is best cut by rounds, not by fewer classes or
  shallower trees: 100 rounds cost 1.3 points of top-1 against 400, at a
  quarter of the size.
- Three inputs mean something else for the bot than for a player and are left
  out of the trees; on the openings they were worth 0.1 point.
- The decision table and its groups of state
  ([ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md),
  [`context-dataset.md`](../reference/context-dataset.md)); the time since the
  previous order stays out of every model.

The same trees trained on the whole game, on `context_v3`, are measured in
[`whole-game-model.md`](whole-game-model.md). Code: `reason8/context/`.

## The sample

The table measured is `context_v2`: the build orders and jobs of the openings
(up to first contact, at most 8 minutes) of 2,996 of the 3,000 games of a
sample of the slice, drawn with a fixed seed from the `ok` games of
`openings_v2` (1,350 Supreme Isthmus, 1,350 All That Glitters and 300
Rosetta), re-simulated for their first 10 minutes in state formats 5 and 6.
2,411 of the games are in training, 299 in validation and 286 in test, by the
split of [ADR 0016](../decisions/0016-evaluate-on-held-out-games.md). The
numbers are on the test split, 129,525 scored steps, unless said otherwise.

## Findings

- **Almost every order has its builder.** 99.98% of the structure orders and
  99.5% of the factory orders of the openings reached a unit that can build
  what was ordered. On 20 games, the unit that started a structure was one of
  the order's builders for 98.7% of the commander's orders and 95.7% of the
  construction units', and every factory order's units came from its factory.
- **An order is almost always one builder's.** 98.8% of the scored steps went
  to one builder. Scored once per step (the player's decision) or once per
  builder (as the bot decides), the models score within 0.1 point of each
  other.
- **Jobs are a fifth of the steps.** 21% of the scored steps are jobs: assist
  12%, reclaim 9%, repair and resurrect a few thousand steps. A third of all
  scored steps come from widgets, almost all of the construction turrets'
  among them.
- **The builder is the biggest input.** Told what kind of builder the order is
  for, its type and the answer it got before, the trees predict 4.5 points of
  top-1 better than with the order history alone (56.0% to 60.5%), 13.7 points
  for construction units. With the inputs of ADR 0007 (time, economy, own
  units, build power, skill) they reach 63.8%, another +3.3 points (3.1 to
  3.5) and 0.092 nats; economy and own units add the most, +1.9 each, build
  power and time +0.9 each.
- **Build or job is right 92% of the time**, against 79% for always guessing a
  build. Factories, turrets and resurrection bots have only one kind of
  answer; for the commander it is 88%, for construction units 87% (86% for
  always a build).
- **Skill changes the answers and the fit, a little.** Set to the 10th and the
  90th percentile, the predictions for the same rows differ by a total
  variation of 0.096. Against the same model without skill the fit improves by
  0.009 and 0.013 nats in the lowest and highest skill bands and not in the
  middle one; top-1 by +0.3 points in the highest band only. ADR 0007's test
  is met, narrowly.
- **The mask removes little.** The answers a builder cannot give hold 0.06% to
  0.6% of the probability, and no true answer of the test steps is one its
  builder cannot give by the unit files. Masked and unmasked top-1 are the
  same; log-loss improves by up to 0.006 nats.
- **The trees repeat more than players.** Their most likely answer repeats the
  previous step's 36.5% of the time, against 30.7% for the players. A history
  of one step instead of three is as good (-0.2 points, -0.4 to +0.0; 0.002
  nats better) and repeats a little less (35.9%).

## Builders

A clicked command goes to the player's selection, the last `select` event of
the player before it in the replay's stream; a widget's command lists its
units, as `reason8.analysis.apm` and `reason8.analysis.reactions` resolve
them. The re-simulated game is the replay played again, so its unit ids are
the replay's, and its unit events say what each id was in the order's frame.
The unit files of the game version say what each type builds and which jobs it
can do. An order's builders are the units it went to that were the player's,
alive, and can carry it out.

On the 2,996 games (8.2 million orders and 8.9 million rows):

| orders    | count     | with a builder | to several builders | to a selection with army units |
| --------- | --------- | -------------- | ------------------- | ------------------------------ |
| structure | 3,517,752 | 99.98%         | 12.2%               | 0.02%                          |
| factory   | 753,645   | 99.49%         | 0.01%               | 0.53%                          |
| job       | 3,946,472 | 100%           | 1.3%                | 0.01%                          |

Most orders to several builders are later parts of long queues given to a
group of construction units; within the scored steps, 1.2% went to more than
one builder. The build orders without a builder (4,692) went mostly to units
whose unit file, as written, does not list the unit: the game changes some
build lists when it loads the files (`alldefs_post`), which the unit files do
not show. 14,648 jobs reached no builder: they went to army units only and are
not in the table.

Builders by kind, among the scored steps:

| kind         | steps   | jobs | sent by a widget |
| ------------ | ------- | ---- | ---------------- |
| commander    | 619,518 | 21%  | 39%              |
| factory      | 350,762 | 0%   | 10%              |
| construction | 253,993 | 13%  | 47%              |
| other        | 99,265  | 100% | 23%              |
| tower        | 22,292  | 100% | 95%              |
| none         | 2,065   | 0%   | 15%              |

"Other" builders are resurrection bots; "tower" are construction turrets.

## Jobs

The commands that give a builder a job and what the table makes of them:

| job       | command                    | orders    | steps   | scored steps |
| --------- | -------------------------- | --------- | ------- | ------------ |
| assist    | `GUARD`, `REPAIR` building | 466,815   | 369,027 | 162,523      |
| reclaim   | `RECLAIM`                  | 3,458,760 | 253,031 | 117,827      |
| repair    | `REPAIR` finished, area    | 17,631    | 15,587  | 3,448        |
| resurrect | `RESURRECT`                | 3,266     | 3,033   | 520          |

- `REPAIR` of a unit still being built is helping to build it, so it is
  assist, as `GUARD` of a builder is; 7,673 of the clicked `REPAIR` orders are
  of finished units or areas and stay repair.
- Area versions (reclaim, repair and resurrect of an area, 169,000 orders) are
  the same jobs as their single-target versions: the model answers the job,
  and BARb picks the target.
- Widgets turn one reclaim of an area into one `RECLAIM` per feature, all in
  one frame: 3.2 million of the reclaim orders. The rule that forms steps
  makes such a burst one step; 53,000 steps of widgets' reclaims remain.
- An order to a selection of builders and army units goes to the builders
  only; that is 0.01% to 0.5% of the orders.
- Moves, fights, patrols, attacks and the like are not answers of the model
  and are not rows. They count for whether a builder is busy.

## The join

Every row gets the state the game wrote at the end of the frame before the
order: the last resources line (at most a second old) and the units standing
after that frame's events, of the player's team and, summed, of its allies.
`reason8 context check` compares the rows of some games with the state tables
directly: on 20 games every row has the resources line of the second before
its order with the same values, and the same units for the team and its allies
as `standing_units()`. The tests (`tests/context/`) check the same on made-up
games, units given to an ally and unit ids used again included.

`reason8 context check --games 20` (27,774 rows of build orders): the
resources and units of every row equal the state tables, as for the first
table.

Whether the unit that built what was ordered is one of the order's builders:

| order     | builder      | orders | built for it | by one of its builders | the same, one builder |
| --------- | ------------ | ------ | ------------ | ---------------------- | --------------------- |
| factory   | factory      | 4,576  | 99.4%        | 100%                   | 100%                  |
| structure | commander    | 8,269  | 77.8%        | 98.7%                  | 98.7%                 |
| structure | construction | 14,464 | 53.9%        | 95.7%                  | 95.5%                 |

A structure counts as built for an order when the team created a unit of its
type within 16 map units of its spot after it, and the unit that started it is
in its `created` line. Many orders are never built in the 10 minutes: later
parts of long queues, and orders replaced later. Which unit started the 4% to
5% that another unit built was not looked into.

## How it is measured

The protocol is [ADR 0016](../decisions/0016-evaluate-on-held-out-games.md) on
the table's rows: the steps of each player are formed from all their
decisions, build orders and jobs, the first 30 steps of every opening of the
held-out games are scored, and the intervals are 95% from resampling whole
games; differences are paired. Two views of a step:

builder
: one row per builder that got the step's order: what the bot does, deciding
  for each builder.

order
: one row per step, the builder with the most build power standing for it: the
  player's decision.

The trees (XGBoost, one class per answer seen at least 20 times in training
and one for the rest, depth 6, learning rate 0.15, 64 bins, at most 400
rounds, stopped when the validation log-loss has not improved for 20 rounds)
are trained on the builder view of the training games and scored with the mask
of ADR 0007: the answers the builder can never give (not in its build list, a
job it cannot do) are removed and the rest rescaled. Every variant sees the
**order history**: faction, map, position and its role, the step number, the
number of orders so far, the answers of the three previous steps, and how many
units of each type and jobs the player has ordered so far. The reference for
the context groups is the history with the **builder** group: its kind, type,
whether it moves and the answer it got before, which the bot knows when it
decides for a builder. Each other group is added to the reference on its own,
and those of ADR 0007 together.

A leaf needs a weight of at least 50 rows. With 5, on the 1.9 million training
rows of this table, the boosting diverged from the second round (the training
loss rose) through leaves of a few rows on splits of the categorical history
columns; on 500,000 rows it did not.

## Results

| model                                | top-1             | top-3             | log-loss            | top-1 vs reference  | log-loss vs reference     |
| ------------------------------------ | ----------------- | ----------------- | ------------------- | ------------------- | ------------------------- |
| history                              | 56.0% (55.6–56.4) | 85.5% (85.2–85.9) | 1.260 (1.247–1.272) | -4.5 (-4.7 to -4.3) | +0.129 (+0.125 to +0.133) |
| history + builder (reference)        | 60.5% (60.1–60.9) | 88.2% (87.9–88.5) | 1.131 (1.118–1.145) |                     |                           |
| + time                               | 61.4% (61.0–61.8) | 88.6% (88.4–89.0) | 1.107 (1.094–1.120) | +0.9 (+0.8 to +1.0) | -0.025 (-0.026 to -0.023) |
| + economy                            | 62.4% (61.9–62.8) | 89.2% (88.9–89.5) | 1.080 (1.067–1.094) | +1.9 (+1.7 to +2.1) | -0.052 (-0.054 to -0.049) |
| + own units                          | 62.4% (62.0–62.8) | 89.1% (88.8–89.4) | 1.081 (1.068–1.095) | +1.9 (+1.7 to +2.1) | -0.050 (-0.052 to -0.048) |
| + build power                        | 61.4% (60.9–61.8) | 88.6% (88.3–88.9) | 1.107 (1.093–1.120) | +0.9 (+0.7 to +1.0) | -0.025 (-0.026 to -0.023) |
| + skill                              | 60.9% (60.4–61.3) | 88.4% (88.1–88.7) | 1.122 (1.109–1.136) | +0.4 (+0.2 to +0.5) | -0.009 (-0.011 to -0.008) |
| + allies                             | 61.2% (60.7–61.6) | 88.7% (88.4–89.0) | 1.109 (1.097–1.122) | +0.7 (+0.5 to +0.8) | -0.022 (-0.024 to -0.020) |
| + wind                               | 60.8% (60.4–61.2) | 88.4% (88.1–88.7) | 1.123 (1.110–1.136) | +0.3 (+0.1 to +0.4) | -0.009 (-0.010 to -0.007) |
| + pace (not context)                 | 62.9% (62.4–63.3) | 89.1% (88.8–89.4) | 1.051 (1.039–1.064) | +2.4 (+2.2 to +2.5) | -0.080 (-0.083 to -0.078) |
| ADR 0007 inputs                      | 63.8% (63.3–64.2) | 89.9% (89.6–90.1) | 1.039 (1.026–1.053) | +3.3 (+3.1 to +3.5) | -0.092 (-0.095 to -0.089) |
| ADR 0007 inputs without skill        | 63.6% (63.2–64.1) | 89.7% (89.4–90.0) | 1.047 (1.034–1.061) | +3.1 (+3.0 to +3.3) | -0.085 (-0.087 to -0.082) |
| ADR 0007 inputs, one step of history | 63.6% (63.1–64.0) | 89.9% (89.6–90.2) | 1.036 (1.024–1.051) | +3.1 (+2.8 to +3.3) | -0.095 (-0.099 to -0.091) |

The ADR 0007 inputs are the history, the builder, time, economy, own units,
build power and skill. The pace of the orders still adds the most of any
single group ([below](#the-pace-of-the-orders-is-not-context)), and stays out
of the models.

### By kind of builder

Top-1 of the reference, and what each group adds to it (points, paired
intervals), per kind of builder the order is for:

| model                                | commander (59,186)  | factory (34,075)    | construction (26,656)  | tower (2,123)       | other (9,154)       |
| ------------------------------------ | ------------------- | ------------------- | ---------------------- | ------------------- | ------------------- |
| history                              | -3.5 (-3.8 to -3.1) | -0.2 (-0.5 to +0.2) | -13.7 (-14.4 to -13.0) | -4.7 (-5.9 to -3.4) | -0.1 (-0.2 to +0.0) |
| history + builder (reference)        | 60.2% (59.7–60.7)   | 50.8% (50.2–51.5)   | 57.6% (56.6–58.5)      | 96.5% (95.6–97.4)   | 99.2% (98.9–99.4)   |
| + time                               | +1.4 (+1.2 to +1.6) | +0.4 (+0.0 to +0.7) | +0.8 (+0.5 to +1.1)    | +0.1 (-0.1 to +0.5) | -0.0 (-0.1 to +0.0) |
| + economy                            | +3.3 (+3.0 to +3.6) | +0.5 (+0.2 to +0.9) | +1.1 (+0.7 to +1.4)    | +0.3 (-0.1 to +0.8) | +0.0 (-0.1 to +0.1) |
| + own units                          | +2.9 (+2.6 to +3.2) | +0.4 (+0.1 to +0.8) | +2.3 (+2.0 to +2.7)    | +0.7 (+0.0 to +1.3) | -0.0 (-0.1 to +0.0) |
| + build power                        | +1.3 (+1.1 to +1.5) | +0.5 (+0.2 to +0.8) | +0.9 (+0.6 to +1.2)    | +0.2 (-0.3 to +0.9) | +0.0 (-0.0 to +0.1) |
| + skill                              | +0.3 (+0.1 to +0.5) | +0.7 (+0.4 to +1.1) | +0.2 (-0.1 to +0.4)    | +0.0 (-0.2 to +0.4) | -0.0 (-0.1 to +0.0) |
| + allies                             | +1.1 (+0.9 to +1.4) | +0.2 (-0.1 to +0.6) | +0.4 (+0.1 to +0.8)    | +0.0 (-0.1 to +0.2) | +0.0 (-0.1 to +0.1) |
| + wind                               | +0.5 (+0.3 to +0.7) | +0.1 (-0.2 to +0.4) | +0.1 (-0.2 to +0.4)    | +0.0 (-0.1 to +0.2) | -0.0 (-0.1 to -0.0) |
| + pace (not context)                 | +2.9 (+2.6 to +3.2) | +2.2 (+1.8 to +2.5) | +2.4 (+2.0 to +2.8)    | +0.1 (-0.1 to +0.4) | -0.0 (-0.1 to +0.0) |
| ADR 0007 inputs                      | +5.5 (+5.1 to +5.8) | +1.0 (+0.6 to +1.4) | +2.5 (+2.1 to +2.9)    | +1.2 (+0.5 to +2.0) | -0.0 (-0.2 to +0.1) |
| ADR 0007 inputs, one step of history | +5.5 (+5.1 to +5.9) | +0.3 (-0.2 to +0.8) | +2.5 (+2.1 to +2.9)    | +1.2 (+0.6 to +1.9) | +0.0 (-0.1 to +0.1) |

- **The commander gains the most from the state**: +5.5 points with the ADR
  0007 inputs, the economy and own units most.
- **Factories gain the least**, a point at most from any group of state. What
  a factory builds next follows its own previous unit (the builder's previous
  answer) and the history; 51% top-1 is the lowest of the kinds. Skill helps
  factories most of all kinds (+0.7 points).
- **Construction units need the builder most**: without it they are predicted
  14 points worse, because the player's last steps are often another
  builder's.
- Turrets and resurrection bots are near 100%: their answers are almost all
  assist or reclaim, much of it sent by widgets.

### Build or job

Whether the answer is a job, taking the masked probability of the four jobs
together, a job at one half or more:

| model                  | commander | construction | all   | log-loss |
| ---------------------- | --------- | ------------ | ----- | -------- |
| share of jobs          | 20.8%     | 14.3%        | 20.9% |          |
| always the more common | 79.2%     | 85.7%        | 79.1% |          |
| history                | 83.0%     | 76.3%        | 87.5% | 0.259    |
| history + builder      | 84.0%     | 86.1%        | 90.0% | 0.215    |
| ADR 0007 inputs        | 88.3%     | 86.7%        | 92.0% | 0.181    |

Factories never get a job; turrets and resurrection bots get nothing else, so
both are right by construction. For construction units, the trees hardly beat
always answering a build: when a construction unit is sent to assist or
reclaim is what the inputs do not show (where the reclaimable metal is, what
is being built nearby).

### The mask

For the ADR 0007 inputs, per kind of builder:

| kind         | rows   | probability removed, mean | p90   | true answers removed | log-loss masked vs unmasked |
| ------------ | ------ | ------------------------- | ----- | -------------------- | --------------------------- |
| commander    | 59,186 | 0.22%                     | 0.38% | 0                    | -0.002 (-0.002 to -0.002)   |
| factory      | 34,075 | 0.32%                     | 0.23% | 0                    | -0.005 (-0.007 to -0.003)   |
| construction | 26,656 | 0.57%                     | 0.76% | 0                    | -0.006 (-0.007 to -0.006)   |
| tower        | 2,123  | 0.12%                     | 0.28% | 0                    | -0.001 (-0.002 to -0.001)   |
| other        | 9,154  | 0.06%                     | 0.11% | 0                    | -0.001 (-0.001 to -0.001)   |

The trees already know the builder's kind and type, so they rarely put weight
on answers it cannot give; the mask changes no top-1 answer here. On the 60
games of a first trial, with fewer training games, it removed 1% to 9%.
[ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md)
records how the bot excludes impossible orders.

### The two views

| model                                | scored on | top-1             | top-3             | log-loss            |
| ------------------------------------ | --------- | ----------------- | ----------------- | ------------------- |
| ADR 0007 inputs, trained on builders | builders  | 63.8% (63.3–64.2) | 89.9% (89.6–90.1) | 1.039 (1.026–1.053) |
| ADR 0007 inputs, trained on builders | orders    | 63.8% (63.4–64.2) | 90.0% (89.7–90.2) | 1.036 (1.023–1.049) |
| ADR 0007 inputs, trained on orders   | builders  | 64.0% (63.5–64.4) | 89.8% (89.6–90.1) | 1.036 (1.023–1.050) |
| ADR 0007 inputs, trained on orders   | orders    | 64.0% (63.6–64.5) | 89.9% (89.7–90.2) | 1.032 (1.019–1.046) |

1.2% of the scored steps went to more than one builder, so the two views
differ by 1.4% of their rows and the scores by less than their intervals.
Trained on the order view, the trees are 0.2 points better on both views, at
the edge of the intervals.

### Skill

ADR 0007 keeps skill as an input only if the predictions change between low
and high skill and the fit per skill band improves. With skill set to the 10th
and the 90th percentile of the training rows (18.0 and 44.1) for every test
row, the masked predictions differ by a total variation of 0.096 on average
(median 0.075, 90th percentile 0.212), and the most likely answer is the same
in 88.0% of the rows; the trees predict 20.2% jobs at low skill and 22.0% at
high skill. Against the same model without skill, by skill band of the test
rows:

| skill band   | games | rows   | top-1 with skill  | top-1 vs without skill | log-loss vs without skill |
| ------------ | ----- | ------ | ----------------- | ---------------------- | ------------------------- |
| 3.0 to 24.0  | 256   | 43,773 | 60.5% (59.8–61.2) | +0.0 (-0.2 to +0.3)    | -0.009 (-0.012 to -0.007) |
| 24.0 to 32.5 | 282   | 43,780 | 64.7% (64.0–65.4) | -0.0 (-0.2 to +0.2)    | -0.001 (-0.003 to +0.001) |
| 32.5 to 83.5 | 253   | 43,817 | 66.1% (65.5–66.8) | +0.3 (+0.1 to +0.6)    | -0.013 (-0.016 to -0.011) |

Both conditions hold, narrowly: the predictions move, and the fit improves in
the lowest and the highest band by about 0.01 nats, not in the middle one.
Skill has 0.5% of the trees' gain. On the first 800 games (633 in training)
the fit improved in no band, so the gain shows only with the larger data.

### Repeating the previous answer

In the game the order history is the model's own earlier answers
([`builder-model-prior-work.md`](builder-model-prior-work.md)). How often an
answer is the previous step's answer, and the previous answer of the builder
the order is for:

|                                      | same as the previous step | same as the builder's previous | top-1             |
| ------------------------------------ | ------------------------- | ------------------------------ | ----------------- |
| the players                          | 30.7%                     | 32.7%                          |                   |
| ADR 0007 inputs, top answer          | 36.5%                     | 39.1%                          | 63.8% (63.3–64.2) |
| ADR 0007 inputs, one step of history | 35.9%                     | 38.4%                          | 63.6% (63.1–64.0) |

The trees' most likely answer repeats a fifth more often than players do. The
bot samples among likely answers rather than taking the top one, which brings
the rate closer to the players'; whether its games drift is measured from its
games (ADR 0007). A history of one step loses nothing measurable on replays
(-0.2 points, -0.4 to +0.0; 0.002 nats better) and repeats slightly less, so
it is the safer of the two to play.

### What the trees use

The builder group has 51% of the gain of the model with the ADR 0007 inputs:
the builder's previous answer 28% and its type 19%. The history has 37% (the
previous step 12%), build power 5.0% (the builder's own 3.1%), economy 3.0%,
own units 2.3%, time 0.9% and skill 0.5%.

Clicked orders are harder than widgets' (57.0% top-1 against 77.6%); orders to
builders that were idle, the situation in which the bot decides, are predicted
about as well as all (62.7%).

## The size of the model

The first file the game library read, `builder_v1`, is these trees with the
inputs of ADR 0007 and a history of one step, trained on the order view for
100 rounds; on test it scored 62.2% top-1 against 52.8% for the best n-gram
over the same answers. The trials below set its size.

Trained with the settings of the measurement, the boosting does not stop by
itself within its 400 rounds: the model is 293 MB of JSON (26 MB gzipped),
with 115,600 trees and 2.1 million nodes, too large to load in the game. The
nodes are spread evenly over the rounds and the classes (about 18 per tree),
so a smaller file needs fewer rounds, fewer classes or shallower trees. On the
validation split (299 games, 120,000 steps, order view, masked), the first
rounds of the full model against models trained smaller:

| model                          | classes | rounds | nodes     | top-1 | top-3 | log-loss |
| ------------------------------ | ------- | ------ | --------- | ----- | ----- | -------- |
| depth 6                        | 289     | 400    | 2,098,074 | 64.1% | 90.1% | 1.022    |
| depth 6                        | 289     | 300    | 1,559,316 | 63.9% | 90.1% | 1.026    |
| depth 6                        | 289     | 200    | 1,025,544 | 63.7% | 89.9% | 1.035    |
| depth 6                        | 289     | 150    | 757,062   | 63.4% | 89.7% | 1.045    |
| depth 6 (shipped)              | 289     | 100    | 489,020   | 62.8% | 89.3% | 1.065    |
| depth 6                        | 289     | 50     | 241,424   | 61.8% | 88.6% | 1.103    |
| depth 6, classes of 2,000 rows | 86      | 100    | 319,034   | 62.2% | 88.1% | 1.138    |
| depth 5, classes of 2,000 rows | 86      | 100    | 226,122   | 61.6% | 87.8% | 1.162    |
| depth 4, classes of 2,000 rows | 86      | 100    | 153,052   | 60.9% | 87.2% | 1.191    |
| depth 4, classes of 5,000 rows | 50      | 200    | 204,562   | 60.6% | 85.5% | 1.253    |
| depth 4, classes of 5,000 rows | 50      | 60     | 54,158    | 58.3% | 84.1% | 1.341    |

- **Rounds are the cheapest to give up.** Of the same size, the full model cut
  to fewer rounds beats every model with fewer classes or shallower trees: 50
  rounds (241,000 nodes) predict better than depth 4 with 86 classes (153,000)
  or 50 classes (205,000). Merging rare answers into a shared class costs the
  most log-loss, because they then share its probability by fixed weights.
- **The shipped 100 rounds cost 1.3 points of top-1 and 0.043 nats** against
  400 rounds, for a quarter of the size; 200 rounds would cost 0.4 points and
  0.013 nats at twice the shipped size.
- **A learning rate of 0.3 or more diverges** on this table: the validation
  loss rises from the second round, as it did with small leaves
  ([above](#how-it-is-measured)). 0.2 trains, and scores as 0.15 does at the
  same size.
- The models with fewer classes are trained with those settings and stopped on
  validation; the rows with 289 classes are the first rounds of the 400-round
  model, which equal the same model trained to that many rounds.

### Scores from the saved trees

On the opening decision table `context_v2` (286 test games, 129,525 steps),
scored in the view with one row per order:

| model                             | top-1             | top-3             | log-loss            | top-1, clicked    |
| --------------------------------- | ----------------- | ----------------- | ------------------- | ----------------- |
| repeat the previous step          | 39.7% (39.3–40.1) | 66.5% (66.1–66.8) | 2.165 (2.150–2.180) | 40.1% (39.6–40.6) |
| trigram, faction                  | 50.3% (49.9–50.6) | 79.6% (79.3–79.9) | 1.518 (1.508–1.529) | 46.8% (46.3–47.2) |
| 4-gram, faction, map and position | 52.8% (52.4–53.2) | 81.8% (81.4–82.1) | 1.527 (1.510–1.544) | 47.0% (46.5–47.5) |
| trees `builder_v1`                | 62.2% (61.8–62.6) | 89.2% (88.9–89.4) | 1.075 (1.063–1.089) | 55.2% (54.5–55.8) |
| trees `builder_v1_no_skill`       | 62.1% (61.7–62.5) | 89.0% (88.8–89.3) | 1.081 (1.068–1.095) | 55.1% (54.4–55.6) |

## Inputs the game cannot give exactly

The library computes most inputs exactly as the table has them
([`context-dataset.md`](../reference/context-dataset.md#the-inputs)). Three it
cannot:

`decision_index`
: A player's count of orders grows with every building of a drag and every
  reclaim of a feature a widget sends; the bot gives one order per decision.

`ordered_assist`, `ordered_reclaim`, `ordered_repair`, `ordered_resurrect`
: The same for the count of jobs: a widget's reclaim of an area counts once
  per feature.

`idle_build_power` and its five kinds
: The rule can be followed in the game, but the builder the order is for is
  idle at every decision of the bot and at 7% of the table's rows.

Each left out of the model with skill, trained the same way, on the validation
split (299 games, 133,469 steps, order view), against the model with them:

| left out            | top-1               | log-loss                  | top-1, clicked      |
| ------------------- | ------------------- | ------------------------- | ------------------- |
| `decision_index`    | +0.1 (-0.1 to +0.2) | +0.001 (-0.000 to +0.002) | +0.1 (-0.1 to +0.3) |
| the four job counts | +0.1 (+0.0 to +0.3) | +0.001 (-0.001 to +0.002) | +0.1 (-0.1 to +0.3) |
| idle build power    | -0.0 (-0.1 to +0.1) | +0.002 (+0.001 to +0.003) | -0.0 (-0.2 to +0.1) |
| all three           | -0.1 (-0.2 to +0.0) | +0.006 (+0.005 to +0.007) | -0.0 (-0.3 to +0.1) |

The model with them scores 62.8% (62.4–63.2) and 1.065 nats there. None of the
three is worth keeping on its own, and together they hold 0.006 nats: the
other inputs carry the same. No kind of builder loses more than 0.1 point of
top-1 without all three; the 176 orders that reached no builder lose 3.9 (1.1
to 7.0).

## The pace of the orders is not context

The time since the player's previous order adds more than any group of state:
+2.4 points of top-1 on this table, and on the first table, of build orders
only ([below](#build-orders-only)), 5.1 points, more than all the state
together. It does not come from the game; the numbers that follow are from
that first table:

- Orders of one frame are given at once, and an order that repeats the unit of
  the order before it at most 0.2 s (6 frames) later is part of its step
  ([ADR 0016](../decisions/0016-evaluate-on-held-out-games.md)). So a step
  that follows an order within that time is a different unit, and the time
  since the order before gives that away. The table takes the time since the
  player's last order in an earlier frame, which hides the orders of one
  frame, but not the quick clicks: 1.5% of the steps after the first follow
  the previous order by 1 to 6 frames, and 0.2% of them repeat the unit of the
  step before, against 34% of all steps.
- The time still describes the order being predicted. A step that follows the
  previous order by a quarter of a second to 3 seconds repeats the unit of the
  step before 50 to 57% of the time: a run of the same building with short
  pauses, placed one by one. After 10 seconds, 15% do.

Before quick runs of clicks were merged into one step, the pace added 7.7
points of top-1 on test, most of it from those runs: a step 0.05 to 0.2 s
after the one before repeated its unit 94% of the time. With them merged it
adds 5.1 points (4.4 to 5.7), 5.4 on validation: about two thirds of the
effect remains, from the two reasons above.

The table keeps that time (`since_previous_s`, the `pace` group) and the
measurement reports it, but the model with all context leaves it out: the bot
will not click like that, and a gain from it would not be a gain from the
state.

## Build orders only

A first table, `context_v1`, held the build orders of the openings only, with
the unit as the answer, on the first 503 games of the sample (45 in test,
18,943 steps). It told the same story with wider intervals: the state (time,
economy, own units, allies, wind) added 3.2 points of top-1 (2.6 to 3.8) and
0.135 nats over trees on the order history alone (51.4% against 48.1%), the
economy and own units most and overlapping, the wind nothing. Trees on the
order history of 411 training games (48.1%) matched the saved 4-gram trained
on the 33,657 games of `openings_v2` (48.3%): the n-gram needs the data, the
trees use it better.

## In the game

`builder_v1`, the trees of the openings, was the first learned model the bot
played, until first contact or 8:00, with BARb's tasks carrying its orders
out; before it, a table of answers stood in. The measurements below were made
then, in the bot's library of the time.

### Before the trees: a table of answers

Before the trees, the bot played a stand-in, a table of how often players'
builders of each unit got each answer in each minute. 10-minute 8v8 games on
Supreme Isthmus, seed 1, Reason8 as Armada against stock BARb as Cortex, one
at a time on a machine running six other engines, each taking 2 to 3.5 minutes
of wall time.

What came of the idle builders in a game with the model's orders, the 8 teams
together:

| outcome                                          | idle builders |
| ------------------------------------------------ | ------------: |
| needed an order                                  |           452 |
| decided by the model and given to the builder    |           409 |
| chosen by the model, but BARb had no task for it |            43 |
| left to BARb before a choice                     |             0 |
| given, but the task ended unfinished             |            41 |

- Of the 43 orders not given, 21 were `assist` with no factory to assist and
  22 `reclaim` for which BARb had no task (no feature in reach, or enough
  reclaim tasks already). No order was left to BARb before a choice: the
  stand-in always had an answer for the builder, one the builder could carry
  out and of at least 10%.
- The model decided 214 times for commanders, 163 for construction units, 44
  for factories and 31 for resurrection bots. The share decided by the model
  ranged from 73% to 98% per team.
- 35 of the 51 extractors went to a usual metal spot of the team's position,
  16 to BARb's when the position's usual spots were taken.
- The model's orders ended at first contact for 7 teams (from 2:26 to 5:57)
  and at the end of the window for one. `reason8 bot check` passed: no script
  error, and every governor sent all commands within the budget.

The stand-in drew its orders at random, so games differ: in an earlier game
with the same seed the model decided 168 of 205 orders, and no construction
unit was built before its orders ended, because the stand-in seldom ordered a
factory (a lab is 6% of the commander's answers in its first minute).

The teams' economy as the live state logged it, the mean of the 8 teams. The
first game was played before the usual order of metal spots left out the
openings built away from their start; the second one after:

| game                      | metal income at 5:00 | at 8:00 | extractors at 8:00 | factories at 8:00 | units at 10:00 |
| ------------------------- | -------------------: | ------: | -----------------: | ----------------: | -------------: |
| the model's orders        |                  8.1 |    10.6 |                3.5 |               0.9 |             40 |
| the model's orders, after |                  7.4 |    10.8 |                3.2 |               1.0 |           49.5 |

*The stand-in played a weak economy, as a table that knows nothing of the game
should: more wind, fewer extractors.*

### The learned model's orders

**Summary.** The learned model plays: in 8v8 games every team's orders were
decided by it, 93% of them with skill and 86% without, the rest left to BARb
when BARb had no task for the order. The inputs the library computes are the
ones the decision table has: all 240 logged decisions of the game with
`builder_v1` and 190 of 191 with `builder_v1_no_skill` gave exactly the row
computed again from the state export. No script error, and every team kept the
action budget. Its metal income at 8:00 was 11.0 and 12.3. One finding held it
back: about half the model's orders ended at once, mostly `assist` and
extractors for the commander, and the builder was idle again within half a
second. That was how BARb's tasks carried the orders out, not the model; it is
fixed in [Orders that turn into work](#orders-that-turn-into-work), and these
games were played before.

10-minute 8v8 games on Supreme Isthmus, seed 1, Reason8 as Armada against
stock BARb as Cortex, one game per row, one at a time on a machine running six
other engines. Each game was played again with the state export for the check.
The model draws its orders at random, so one game per model shows how it
plays, not which of the two is better.

What came of the idle builders, the 8 teams together:

| outcome                                         | `builder_v1` | `builder_v1_no_skill` |
| ----------------------------------------------- | -----------: | --------------------: |
| needed an order                                 |          946 |                   753 |
| decided by the model and given to the builder   |          882 |                   650 |
| chosen by the model, but not carried out        |           64 |                   103 |
| left to BARb before a choice                    |            0 |                     0 |
| given, but the task ended unfinished            |          208 |                   161 |
| the same answer to the same builder within 1 s  |          443 |                   274 |
| orders BARb gave the builders left to it        |          159 |                   183 |
| decisions whose inputs were logged and compared |          240 |                   191 |
| of them, the same row as from the state export  |          240 |                   190 |

- No order was left to BARb before a choice: for every idle builder an answer
  it could carry out reached 10%. The orders not carried out were units not
  available to build (24 and 47), jobs BARb had no task for (`repair`,
  `reclaim`, `resurrect`: 33 and 53), and extractors with no metal spot left
  (7 and 3).
- The repeats: the task given for the order ends at once and the builder is
  idle again. With `builder_v1`, 218 of the 443 were `assist`, 102 an
  extractor and 35 a lab, 286 for commanders. Each repeat is an order of the
  bot, so it also counts in the model's order history.
- The one input that differed: an energy income of 364 against 365 in the
  export, at 7:56.
- The model's orders ended at first contact for 6 and 7 teams (from 2:07 to
  7:43) and at the end of the 8-minute window for the others.
  `reason8 bot check` passed for both games: no script error, no command
  dropped, and every team kept every window of the budget (the busiest
  5-minute window had 249 actions of 250).

The teams' economy from the state export, the mean of the 8 teams:

| game                  | metal income at 5:00 | at 8:00 | energy income at 8:00 | extractors at 8:00 | factories at 8:00 | units at 10:00 |
| --------------------- | -------------------: | ------: | --------------------: | -----------------: | ----------------: | -------------: |
| `builder_v1`          |                  7.9 |    11.0 |                   214 |                3.4 |               1.2 |             49 |
| `builder_v1_no_skill` |                  8.5 |    12.3 |                   354 |                3.2 |               1.1 |             43 |

Loading and deciding, with the 73 MB `builder_v1`:

| measure                                            | Linux | Windows |
| -------------------------------------------------- | ----: | ------: |
| reading the file, in the game (s)                  |   2.8 |         |
| reading the file, `test_trees` (s)                 |   4.1 |    14.6 |
| the model's arrays (MB)                            |  13.7 |    13.7 |
| resident memory after reading (MB)                 |    25 |         |
| peak memory of `test_trees`, with the vectors (MB) |   146 |         |
| one decision (ms)                                  |   1.7 |     1.9 |

The file is read once per process; the other seven AIs of a game share it.
Parsed whole by jsoncpp it took 1.9 GB, so the library parses the file without
its trees and then each tree alone. On Windows `test_trees.exe` read the file
over WSL's file share, which makes its time an upper bound; its memory is not
measured there. A decision walks all 28,900 trees and takes 1.7 ms, on a
machine running six other engines.

### Orders that turn into work

**Summary.** The model's orders now turn into work or are left to BARb once.
In an 8v8 game with `builder_v1`, 8% of the decisions ended at once, against
67% before; nearly every build order ends with the structure built. Most
orders that had ended at once were not ended at all: BARb asks the script for
a task while it reevaluates the task a builder is on, and the model was
consulted again each time, so a builder walking to its site got the same order
over and over. The model is now consulted only for an idle builder. More
decisions are left to BARb (37% against 5%): jobs with nothing to do, mostly
`repair` and `reclaim` by rezbots and turrets, held back for 30 s and then
left to BARb. The economy at 8:00 is stronger: 10.9 metal income against 9.4
before, 3.8 extractors against 2.9. One game each: a first look, not a
ranking.

What the orders that ended at once were, in the game before the change, from
the end of every order's task that the log now has:

`assist`, factories, other structures, extractors
: The builder was still on the task. BARb's `IBuilderTask::Reevaluate` asks
  the script for a task for a builder on its way to the site, and all the time
  for one guarding a factory; each call consulted the model, logged a
  decision, entered the order history and enqueued a new task nobody took. Of
  207 `assist` orders, 176 were such repeats, of 90 factories 83, of 211 other
  structures 101 and of 88 extractors 57. Labs chosen again while the first
  was being built came from the same cause.

Extractors
: Besides the repeats, 9 tasks ended unfinished within a second: the spot was
  in an ally's area, where BARb's extractor task drops itself, or taken.
  BARb's fallback could also give an energy, reclaim or converter task in
  place of an extractor.

Jobs
: `repair`, `reclaim` and `resurrect` often had no target near the builder (19
  of 39 not given). A construction turret's job went the way of a factory's
  order and was never given (17). A rezbot's reclaim often ends within a few
  frames: BARb's reclaim task drops itself at the builder's first idle event
  (`IReclaimTask::OnUnitIdle`); why the rezbot is idle again so soon is not
  known. Neither a single feature nor an area around the builder kept it
  reclaiming, so the bot keeps BARb's choice of target and holds the answer
  back.

What came of the idle builders, the 8 Reason8 teams together:

| outcome                                         | before | after |
| ----------------------------------------------- | -----: | ----: |
| decisions                                       |    682 |   446 |
| ended at once                                   |    458 |    34 |
| left to BARb                                    |     36 |   167 |
| of them, could not be given                     |     36 |   111 |
| of them, every likely answer held back          |      0 |    56 |
| orders carried out (in the order history)       |        |   245 |
| decisions whose inputs were logged and compared |    172 |   116 |
| of them, the same row as from the state export  |    172 |   116 |

By kind of answer, chosen / could not be given / ended at once:

| answer          |     before |    after |
| --------------- | ---------: | -------: |
| `assist`        | 207/13/174 |   69/8/3 |
| `reclaim`       |     20/9/6 | 62/36/12 |
| `repair`        |    12/12/0 |  53/53/0 |
| `resurrect`     |      7/2/2 | 48/14/13 |
| extractor       |    88/0/75 |   33/0/1 |
| factory         |    90/0/83 |    9/0/0 |
| other structure |  211/0/117 |   44/0/0 |
| unit            |     47/0/1 |   72/0/5 |

The teams' economy at 8:00 from the state export, the mean of the 8 Reason8
teams, and of the 8 stock BARb teams they played against:

| game                 | metal income | extractors | BARb's metal income | BARb's extractors |
| -------------------- | -----------: | ---------: | ------------------: | ----------------: |
| `builder_v1`, before |          9.4 |        2.9 |                14.3 |               4.8 |
| `builder_v1`, after  |         10.9 |        3.8 |                15.4 |               5.0 |

- 10-minute 8v8 games on Supreme Isthmus, seed 1, Reason8 as Armada against
  stock BARb as Cortex, played one at a time on a machine running six other
  engines; each game played again with the state export for the check. The
  model draws its orders at random, so the two model games went different
  ways: the second made more rezbots and turrets, whose jobs are most of what
  is left to BARb.
- The model's orders ended at first contact, from 3:04 to the end of the
  window before and from 1:25 after, so the economy at 8:00 is partly BARb's.
- After the change, every logged decision's inputs were the row computed again
  from the state export: the order history counts what was carried out the
  same way in the library and in the check.
- The extractors chosen all went to usual spots (32 of 32); BARb's spot was
  not needed.
- The lobby case, two teams of four on a map of 16 positions with the bots
  away from the positions, cannot be set up with `reason8 bot game`: the map
  list has no layout for two teams of four on Supreme Isthmus. The usual spots
  are now measured from the AI's own start, which is where the lobby game went
  wrong.

## Cost

The build of the 2,996 games took 7 minutes. The measurement fits 15 tree
models on the GPU (`xgboost`, an RTX 4090), 8 to 21 minutes each with 24
threads for the data, 3 hours for one split and at most 33 GB of memory. On
800 games it fitted in 10 GB.

What the state export did not hold for this table (whether a builder is busy,
what a job is done to, the unit files as the game loaded them) later formats
added; what format 7 still lacks is in
[`policy-table.md`](policy-table.md#what-state-format-7-lacks).
