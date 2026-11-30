# The first army model, trained by imitation

## Summary

**A small network trained to imitate players answers threats far better than
the army table's rules on every measure, scored offline on held-out games. But
it scores the player's orders as given: when it decides from its own orders,
its most likely answer sends to nine threats in a hundred where players send
to forty-six, and only drawing its answers from its probabilities makes it
send about as often as players do. Leaving out the enemy seen, the remembered
enemy or the hurt units changes nothing measurable.**

On the 285 test games (ADR 0016), against the best rule on the same rows:

| measure                                     | model         | rule          | rule                        |
| ------------------------------------------- | ------------- | ------------- | --------------------------- |
| whether to send: log-loss                   | 0.237         | 0.355         | by kind, enemy seen, time   |
| whether to send: AUC                        | 0.897         | 0.669         | by kind, enemy seen, time   |
| whether to send: precision / recall at 0.29 | 54.4% / 61.7% | never sends   |                             |
| which units: Jaccard                        | 72.4%         | 60.2%         | every unit                  |
| where: within 200 / 400                     | 46.2% / 77.8% | 23.3% / 53.6% | the threat's latest event   |
| when to pull back: within 10 s / 30 s       | 39.0% / 51.6% | 36.1% / 57.8% | the training median by kind |

Validation gives the same numbers to within half a point. The model is better
at whether, which and where in every threat kind, position role, minute and
skill band; at when to pull back it is better within 10 s and worse within 30
s, because it is consulted only while a threat is open and cannot pull back
after that.

Deciding 11,617 held-out threats from its own earlier orders (the rollout),
drawing its answers, it sends to 48% of threats (players: 46%), first after a
median of 15 s (players: 10 s), and pulls back 47% of those it sent to after a
median of 20 s (players: 52% after 20 s). Taking the most likely answer
instead, it sends at 2.5% of decision points, against 10.9% when the same
answer is scored offline: much of the offline "whether" comes from the army's
current orders, which offline are the player's.

What can be used:

- `reason8 army prepare|train|score|rollout`
  ([commands](../reference/commands.md)) and the samples in
  `data/cache/army_samples_v1` (12.3 GB): every decision point of the army
  table with the threat, the team's vector, the entities near the threat and
  the player's answer.
- `data/models/army_v1.pt` and its three ablations: 414,776 weights and 1.34
  million multiply-adds a decision, from the building blocks of the builders'
  policy, so the bot's library can evaluate it with the same code; in PyTorch
  on one CPU thread a decision takes 1.7 ms with every entity slot it uses.
- The design points ADR 0017 left open, as the record now states them: the
  anchors and grid of "where", and the answer drawn from the model's
  probabilities in the game rather than the most likely one.
- Where it is weak: deciding from its own orders, pull backs after a threat
  closes, air positions and late minutes.

## What was built

The design is ADR 0017's, with two measured changes (below).

```mermaid
flowchart LR
    threat["threat, minute,<br/>base"]
    vector["team vector"]
    entities["own army, enemy seen,<br/>hurt, remembered, allies"]
    torso["torso"]
    what["what to do"]
    units["which units"]
    where["anchor, cell"]
    command["move or<br/>attack-move"]

    threat --> torso
    vector --> torso
    entities -- "network per entity,<br/>pooled" --> torso
    torso --> what
    what --> units
    units --> where
    where --> command
    entities -. "keys" .-> units
    entities -. "keys" .-> where
```

The samples
: One per decision point of the army table (`reason8.army.samples`): 9,070,706
  for training, 1,112,787 for validation and 1,087,790 for test, the same
  points the rules are scored on. Each holds the threat's features (kind, age,
  events so far, the enemy seen and own army near it), whether the point is at
  a quiet moment, the minute and where the base is; the team's vector as the
  builders' policy has it (economy, units by role done and being built, build
  power, skill, faction, map, position and role), from the last builder order
  of the player at or before the point (a median of 6.5 s before; 1.2% of
  points have none); and the entities the team knew at the point, placed
  relative to the threat's latest event and nearest to it: the own army with
  each unit's current order and kept group (64), the enemy in sight or radar
  (32), own units and structures hurt in the last 30 s (24), the remembered
  enemy (24) and the allies' army (16). The labels are what the player did by
  hand in the next 5 s, and for a send, pull back or move in place the units,
  place and command of the step that did it. The entities are stored ragged, 1
  KB a point.

The heads
: What to do, of five (send, pull back, move in place, other, nothing); for a
  send, pull back or move in place, one yes or no per own army unit, given the
  answer, from a dot product of a query with a key per unit that holds the
  mean of the unit's kept group; then a pointer at an anchor (the threat's
  latest event, the base, the chosen units' middle, the middle of their
  current orders, an own unit or structure hurt, an enemy seen, a remembered
  enemy) and one cell of a 16 × 16 grid of 64 map units around it, given the
  answer and the units; then move or attack-move. Each head after the first is
  trained given the player's answer and units, and the cell given the anchor
  the place is labelled with.

The network
: A two-layer network per entity (to 64 numbers), its place given relative to
  the threat and to the base, pooled by mean and maximum per group; with the
  vector and the threat into a torso of two layers of 192. No attention
  between entities and no memory between decisions (`reason8.army.network`).

Training
: Cross-entropy for the answer, the anchor, the cell and the command, binary
  cross-entropy for each unit, summed; AdamW at 1e-3 with a warm-up and a
  cosine schedule, batches of 1,024, bfloat16 on the GPU, 4 epochs, the
  weights at the end kept. The validation losses still fell a little in the
  last epoch (the answer's from 0.820 to 0.818 nats).

### Two choices changed

Measured on 10 validation games before the samples were made:

| own army units kept nearest the threat | of the units players move, among them |
| -------------------------------------- | ------------------------------------- |
| 16                                     | 87.8%                                 |
| 32                                     | 92.5%                                 |
| 64                                     | 93.7%                                 |
| every unit at the point                | 93.9%                                 |

| anchors, half-width of the grid      | sends | moves in place | pull backs |
| ------------------------------------ | ----- | -------------- | ---------- |
| the record's anchors, ±384           | 90.4% | 96.9%          | 61.7%      |
| the record's anchors, ±512           | 96.8% | 99.2%          | 74.4%      |
| with the units' orders' middle, ±384 | 94.9% | 98.4%          | 73.8%      |
| with the units' orders' middle, ±512 | 98.4% | 99.7%          | 83.2%      |

So the model keeps 64 units, adds the middle of the chosen units' current
orders as an anchor, and uses a grid of 16 × 16 cells of 64 map units (±512)
instead of the builders' 24 × 24 of 32: a send moves a group about 1,000 map
units, and a cell of 64 still places it well within the 200 the scores ask
for. The units not among the 64, or made after the point, count as missed.

## Whether to send

Every decision point of the test games, 12.5% of them sends. Intervals are 95%
from resampling whole games.

| model or rule                | log-loss             | AUC                 |
| ---------------------------- | -------------------- | ------------------- |
| model                        | 0.2374 (0.232–0.242) | 0.897 (0.895–0.899) |
| by kind, enemy seen and time | 0.3554 (0.348–0.363) | 0.669 (0.666–0.673) |
| by kind and enemy seen       | 0.3563 (0.349–0.363) | 0.664 (0.661–0.668) |

The model's log-loss is 0.118 lower (paired interval 0.114 to 0.121). As
decisions:

| the model sends when                 | sends | accuracy | precision | recall |
| ------------------------------------ | ----- | -------- | --------- | ------ |
| the most likely answer is a send     | 11.1% | 89.7%    | 59.8%     | 53.2%  |
| p > 0.5                              | 7.3%  | 90.4%    | 69.6%     | 40.9%  |
| p > 0.33 (sends as often as players) | 12.5% | 89.4%    | 57.5%     | 57.5%  |
| p > 0.29 (the best F1 on validation) | 14.2% | 88.7%    | 54.4%     | 61.7%  |
| never (every rule)                   | 0.0%  | 87.5%    |           | 0.0%   |

Of all five answers the most likely is the player's at 66.9% of points
(log-loss 0.825 nats); it gives "nothing" at 53.4% of points where players do
nothing at 48.0%.

## Which units and where

The 135,890 test sends, given the answer "send". Players send a median of 7
units of 11; the model picks a median of 7 (those it gives more than a half).

| model or rule | Jaccard           | precision | recall | exact |
| ------------- | ----------------- | --------- | ------ | ----- |
| model         | 72.4% (71.8–73.0) | 81.6%     | 78.8%  | 26.0% |
| every unit    | 60.2% (59.4–60.9) |           |        |       |

The paired difference is +12.2 points (+11.9 to +12.6). Where, the centre of
the most likely cell around the most likely anchor:

| model or rule                    | within 200        | within 400        | median distance |
| -------------------------------- | ----------------- | ----------------- | --------------- |
| model, its own units             | 46.2% (45.4–47.0) | 77.8% (77.2–78.4) | 217             |
| model, the player's units        | 48.4% (47.6–49.2) | 79.8% (79.2–80.4) | 207             |
| the threat's latest event (rule) | 23.3% (22.8–23.7) | 53.6% (53.0–54.1) | 374             |

The model's own units cost it two points against the player's. Its lead is
largest where players go to meet the enemy rather than to where it was seen:
sightings and massing armies, 80% and 78% within 400 against 36% and 34%.

Move or attack-move barely matters: 8.9% of sends are attack-moves, and the
model is right 91.9% of the time against 91.1% for always moving.

## When to pull back

The 26,851 test threats with a send in their first minute. The model's guess
is the first decision point after the send at which its probability of pulling
back passes 0.15 (chosen on validation), or at which pulling back is its most
likely answer; the point stands for the middle of the 5 s after it.

| model or rule             | within 10 s       | within 30 s       | median error (s) | pulled back or not |
| ------------------------- | ----------------- | ----------------- | ---------------- | ------------------ |
| model: p > 0.15           | 39.0% (38.3–39.7) | 51.6% (50.9–52.5) | 26.2             | 62.8%              |
| model: most likely answer | 37.4% (36.7–38.2) | 47.3% (46.7–48.0) | 40.4             | 54.9%              |
| training median by kind   | 36.1% (35.2–37.0) | 57.8% (56.7–59.0) | 17.4             | 72.8%              |
| no event for 10 s         | 28.3% (27.4–29.1) | 49.1% (47.9–50.3) | 31.5             | 72.5%              |
| never                     | 27.4% (26.5–28.5) | 28.3% (27.3–29.4) | 152.5            | 27.2%              |

A threat's decision points end 30 s after its last event, at most 2 minutes
after its first, and 15% of these threats are pulled back later than that; the
model cannot answer those. On the other 22,706 the model is within 10 s for
45.7% against 39.5% for the median, and within 30 s for 59.2% against 61.2%.

## By threat kind, role, minute and skill

Test split. The rule for "whether" is the rates by kind, enemy seen and time;
for "when to pull back" the model is p > 0.15.

| by          | value      | sends | log-loss: model | rule  | Jaccard: model | every unit | within 400: model | latest event | pull back within 10 s: model | median |
| ----------- | ---------- | ----- | --------------- | ----- | -------------- | ---------- | ----------------- | ------------ | ---------------------------- | ------ |
| threat kind | away       | 14.5% | 0.266           | 0.397 | 70.5%          | 56.7%      | 68.8%             | 51.5%        | 44.7%                        | 56.7%  |
| threat kind | commander  | 16.8% | 0.302           | 0.443 | 74.0%          | 63.3%      | 81.9%             | 71.5%        | 38.5%                        | 12.7%  |
| threat kind | economy    | 7.6%  | 0.164           | 0.242 | 71.8%          | 61.1%      | 77.8%             | 61.9%        | 39.0%                        | 21.0%  |
| threat kind | front      | 13.6% | 0.251           | 0.377 | 72.8%          | 60.2%      | 80.3%             | 70.2%        | 38.6%                        | 21.2%  |
| threat kind | massing    | 12.0% | 0.238           | 0.364 | 72.5%          | 60.4%      | 77.7%             | 34.1%        | 32.8%                        | 56.3%  |
| threat kind | sighted    | 15.9% | 0.284           | 0.427 | 73.2%          | 60.3%      | 80.1%             | 35.9%        | 38.9%                        | 54.6%  |
| role        | air        | 5.3%  | 0.140           | 0.203 | 60.3%          | 38.9%      | 53.1%             | 42.5%        | 45.4%                        | 53.9%  |
| role        | front      | 14.7% | 0.269           | 0.401 | 73.4%          | 62.4%      | 80.8%             | 55.6%        | 37.5%                        | 32.1%  |
| role        | front/tech | 10.2% | 0.201           | 0.302 | 66.2%          | 52.3%      | 69.2%             | 46.8%        | 39.2%                        | 43.3%  |
| role        | sea        | 10.0% | 0.204           | 0.314 | 73.6%          | 56.9%      | 70.8%             | 47.9%        | 43.9%                        | 49.1%  |
| role        | tech       | 5.6%  | 0.136           | 0.211 | 72.2%          | 59.1%      | 69.7%             | 46.9%        | 41.3%                        | 30.9%  |
| minute      | 0-4        | 14.9% | 0.256           | 0.386 | 73.4%          | 64.9%      | 82.2%             | 57.9%        | 42.6%                        | 35.0%  |
| minute      | 4-8        | 17.7% | 0.297           | 0.455 | 76.4%          | 63.8%      | 84.2%             | 57.6%        | 36.1%                        | 30.2%  |
| minute      | 8-12       | 10.1% | 0.212           | 0.311 | 72.9%          | 60.6%      | 75.4%             | 52.3%        | 39.4%                        | 38.0%  |
| minute      | 12-16      | 9.5%  | 0.202           | 0.299 | 67.7%          | 55.5%      | 70.2%             | 47.9%        | 39.5%                        | 41.8%  |
| minute      | 16-20      | 9.6%  | 0.208           | 0.306 | 64.4%          | 50.4%      | 67.3%             | 46.7%        | 41.0%                        | 42.6%  |
| skill band  | below 10   | 5.7%  | 0.142           | 0.228 | 71.6%          | 64.0%      | 73.2%             | 58.5%        | 53.9%                        | 38.2%  |
| skill band  | 10-20      | 8.4%  | 0.193           | 0.284 | 73.5%          | 62.2%      | 80.1%             | 55.6%        | 41.5%                        | 30.9%  |
| skill band  | 20-30      | 11.1% | 0.223           | 0.329 | 73.6%          | 61.8%      | 78.9%             | 54.2%        | 39.5%                        | 34.9%  |
| skill band  | 30-40      | 14.2% | 0.256           | 0.387 | 72.6%          | 59.8%      | 77.4%             | 53.2%        | 37.6%                        | 37.1%  |
| skill band  | 40 and up  | 17.6% | 0.292           | 0.446 | 70.1%          | 57.4%      | 75.7%             | 52.0%        | 38.1%                        | 40.5%  |

Units and places are hardest for air positions and late in the game, when
armies are larger and split, as for the rules. The pull back is better than
the median where units stay long (the commander, the economy, the front) and
worse where they come back fast (armies hurt away, massing armies, sightings):
the median by kind is a strong rule there, and a threat's decision points come
only every 5 s.

## Deciding from its own orders

Offline, each point shows the own army's current orders as the player gave
them, so a point after a send shows the units on their way. The rollout
(`reason8.army.rollout`) decides every threat of 50 validation games as the
bot would: a player's threats together and in time, the own army's current
orders the model's own where it gave one, and other units' orders as they were
when the player's run of overlapping threats began, so the player's orders in
it are taken out. The units' places, the hurt events, the threat's features
and the team vector stay the player's.

| over 11,617 threats           | players | model, drawn | model, most likely |
| ----------------------------- | ------- | ------------ | ------------------ |
| threats with a send           | 45.8%   | 48.0%        | 8.8%               |
| first send after (median, s)  | 10      | 15           | 0                  |
| sends per threat              | 1.74    | 1.58         | 0.37               |
| of those, pulled back         | 52.3%   | 47.2%        | 31.9%              |
| pulled back after (median, s) | 20      | 20           | 20                 |
| points: send                  | 11.8%   | 10.7%        | 2.5%               |
| points: pull back             | 9.4%    | 8.9%         | 3.5%               |
| points: in place              | 10.3%   | 9.8%         | 4.6%               |
| points: other                 | 20.7%   | 15.2%        | 3.1%               |
| points: nothing               | 47.8%   | 55.5%        | 86.2%              |

Drawn, the model answers about as often and as soon as players. Its most
likely answer, which offline is a send at 10.9% of points, is a send at only
2.5% once the orders are its own: the offline "whether" leans on seeing that
the player has just started to answer. How much better than the rules the
model decides in a game is not known from these scores.

## Ablations

Three models trained the same way without one group of entities each, on the
validation split:

| model                  | whether: log-loss | AUC   | which: Jaccard | where: within 400 | pull back within 10 s |
| ---------------------- | ----------------- | ----- | -------------- | ----------------- | --------------------- |
| every input            | 0.2349            | 0.897 | 72.2%          | 78.0%             | 38.3%                 |
| without the enemy seen | 0.2352            | 0.897 | 72.1%          | 77.5%             | 38.4%                 |
| without the remembered | 0.2344            | 0.898 | 72.1%          | 77.6%             | 38.4%                 |
| without the hurt units | 0.2348            | 0.897 | 72.1%          | 78.4%             | 38.3%                 |

Every difference is within the intervals (about ±0.005 in log-loss and ±0.8
points elsewhere). Each group's information is held elsewhere: the threat's
features count the enemy seen near it and its events, the own army's places
and orders show where the fight is. Without hurt units the model has fewer
anchors and still places sends as well. A model without all three groups at
once was not trained.

## Run times

On the machine shared with game simulations (6 processes, the RTX 4090):

| step                             | time                                                      |
| -------------------------------- | --------------------------------------------------------- |
| `army prepare`                   | 93 min (1.5 ms a point to rebuild, 2 ms with the sample)  |
| `army train`                     | about 25 min for 4 epochs alone (27,000 samples a second) |
| `army score`, one model, a split | about 2 min                                               |
| `army rollout`, 50 games         | 26 min                                                    |

The four models were trained side by side for a while, and the load of other
work then cut each to 3,500 samples a second; their files record about 2 hours
each.

## What this does not show

The game
: Every number here is offline or from the rollout, whose units do not move as
  the model sends them. Whether the bot keeps what it builds is the record's
  measure and needs the model in the library.

The answer drawn or the most likely
: The rollout shows the most likely answer does not send enough once the
  orders are the model's own; drawing does. A threshold on the probability of
  a send was not rolled out.

Pull backs after a threat closes
: The model is consulted only while a threat is open; BARb's military manager
  keeps the units after that.
