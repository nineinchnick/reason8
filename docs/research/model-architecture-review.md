# What the builder and the army general can see and decide

**The site model lacks a map of occupied ground. The army general gives one
plan even when players choose different fronts.** An earlier sixfold increase
in army computation cut placement error by only **1.8%**. *Test what the
models can see and express before making them larger.* None of the three
proposals below has demonstrated a gain in wins.

*First test construction sites and missing targets for assistance. Next reduce
the cost of placing the army. Then test whether the player can pick a plan and
stick to it.* These are research priorities for
[Phase 3](../../README.md#roadmap). The version names describe proposals.
Builder v6 here is separate from the
[historical v6 sample format](aircraft-retreat-and-v5-builder.md).

*The study estimated two weeks for the builder, three days for v7 and two to
three weeks for v8.* The builder targets the largest observed loss of army
leads. The cheaper general leaves time for extra work under the 50 ms decision
limit. The last proposal depends on evidence of split attacks.

## What the two networks learned

A weight is a number the network learns. Loss measures prediction error, with
lower scores better. Games held out of training show how well the network
handles unfamiliar positions. Distance measures how far the predicted army
metal would have to move to match the player's placement.

**Builder v4 learned from 9,594,858 examples for 666,203 weights.** After ten
passes copying players, loss was 0.582 in training and 0.625 on held-out
games, still falling. Two more passes gave some outcomes and orders more
weight. Held-out loss still fell, but the different weights make a direct
comparison with training loss misleading. The audit found no controlled test
of width, depth or longer training.

**Three [earlier builder models](policy-on-whole-games.md) predicted 67.1% to
67.2% of orders correctly. At 20:00 they built 38% to 88% of BARb's metal with
limits off.** *Judge each change on the failure in the game that prompted it.*

**Army general v6 learned from 6.31 million early positions and 2.44 million
late positions from winners for 3,255,600 weights.** Nearby moments overlap.
The held-out scores cover only play before 18:00. Training hid the player's
army half the time to test what the rest of the map could tell it.

| Army positions | Training loss | Held-out loss | Best pass of 8 |
| -------------- | ------------: | ------------: | -------------: |
| Shown          |        5.2450 |        5.3813 |              8 |
| Hidden         |        6.2203 |        6.7449 |              5 |

**With the army visible, the last pass improved loss by 0.010.** With it
hidden, training kept improving while held-out loss rose after pass five. At
60 seconds, placement missed by 909 map units against 1,231 for staying put.
The gain ranged from 40% for assault units to 5% for fighters. *An aircraft's
location a minute later may say little about its mission.*

**The [earlier size comparison](learned-retreat.md) included where orders
pointed, an input v6 omits.** On the full set, widening from 64 to 128 numbers
per cell and going from six to ten processing blocks cut distance from 904 to
888 map units. On 1,738 games the larger model had worse loss. The study did
not vary size or training length for v6 itself.

## 1. Builder v6 would see occupied ground and distant projects

**In four of ten audited draws, Reason8 lost an army lead to BARb's third-tier
units.** A gantry builds those units. In 16 of 19 cases the player needed a
wider site search after 64 failed cells. Of those 16 foundations, 14 landed
more than 450 map units from a construction turret. Mobile builders helped
within a minute in **2 of 13 cases versus BARb's 20 of 32** in the assistance
audit.

The player picks what to build, a reference point, then a cell on a 24 by 24
grid around it. Each cell spans 32 map units. The part that scores sites sees
no layout of nearby buildings. For assistance the player can point only at the
nearest 128 units. A count of unfinished projects gives no target for an
order.

*Test the two explanations independently before changing the inputs.*

- If fewer than half the 64 highest-ranked gantry cells are clear of other
  units' footprints, place the nearby units' learned features in their cells
  and score each site with its neighbours. Otherwise check the reference point
  and terrain first. Even the new layout would miss cliffs and water.
- If at least 10% of human help or repair orders on unfinished structures
  worth 2,000 metal or more fall outside the 128 slots, show costly unfinished
  projects across the team as selectable targets. Below that share, look at
  busy builders and the probability of giving help. Adding targets requires
  new training samples and matching live inputs.

The builder network averaged **1.8 ms** per decision in six games. The new
layout would cost an estimated 1 to 2 ms per reference point tried. *On 600
games over three passes, require twice the baseline's exact first-site
accuracy and at most half a percentage point lost on what to order.* The
[earlier policy](neural-policy.md) got 7.7% of first cells right. Use the same
slice for both models. Check live inputs, then judge wide searches, help
within a minute and time to the first third-tier unit in full games.

## 2. General v7 would cut the arithmetic fourfold

**Twenty layers that mix neighbouring cells account for 96% of the
arithmetic.** The general reads 115 numbers per cell on a 12 by 12 map. It
places nine classes at 30, 60 and 120 seconds. Play uses only the 60-second
plan. Keep those inputs and outputs so the comparison isolates the shared
layers that process the map, called the backbone.

A bottleneck keeps 128 numbers per cell but narrows them to 48 to mix each
cell with its eight neighbours. After blocks four and eight, attention lets a
cell weigh particular distant cells by content and position. *That lets a
front respond to one distant threat that a map average can obscure.* Count
each multiplication followed by an addition as one multiply-add.

| Backbone             | Million multiply-adds | Median ms |
| -------------------- | --------------------: | --------: |
| Ten full blocks      |                   444 |     13.61 |
| Ten bottlenecks      |                    67 |      3.03 |
| Eight plus attention |                   106 |      4.99 |

**The proposed model used 24% of the arithmetic and ran 2.7 times as fast**
over 60 PyTorch runs on one busy CPU thread. Across 89,189 placements in 48
games on a MacBook virtual machine, the **whole v6 decision averaged 18.25 ms
and peaked at 48.5 ms**. One timer covered inputs, the network, unit
assignment and orders. *Time those parts separately in the game before relying
on the projection of about 10 ms for v7.*

To limit memorization, rescale each cell's numbers before each block, randomly
switch off 10% of its features during training and include a copy of each map
with its axes exchanged. Keep the pass with the smallest held-out distance.

*Use 600 games to check learning and export only.* On the full set, allow at
most 0.03 extra loss and 8 extra map units against the large model, half the
earlier size gap. If it misses, try narrowing 160 numbers to 64. Otherwise
check scenarios and 24 starts against `BARbLimited` alongside v6. Require no
clear drop in wins and no placement over 50 ms.

## 3. General v8 would choose a plan and remember it

If half the players mass left and half mass right, copying the average can
split the army. *Measure this before adding plans.* On unseen positions where
the army moves over one cell in a minute, compare how widely the model and
players spread their metal. Use entropy, a measure of spread in units called
nats. Two equal, disjoint plans add 0.69 nats. If the excess is below 0.5,
skip the first test.

Test each change separately against v7.

1. **Four plans.** Give each plan a complete placement for every class and
   time. A mixture head assigns each plan a probability. Draw one plan for the
   whole army. Show the previous plan to learn when to keep it, hiding it in
   half the training examples to discourage copying. Require loss to fall by
   0.05 and average plan entropy of at least 0.3 nats to check that the model
   still offers alternatives.
2. **Two ticks of memory.** Show changes in armies, sightings and structures
   since each of the last two 30-second ticks, with their ages. Require a gain
   of 0.03 in loss or 8 map units. Unlike a running internal memory, these
   inputs can be checked against logs one decision at a time.
3. **Outcomes and training from a parent.** During training predict the game
   winner and local enemy metal lost minus friendly losses over the next 120
   seconds. Require winner accuracy above the builder's 72% and at most 0.01
   extra placement loss. Let training start from an existing model, weight
   examples and penalize departures from its plans. This penalty is the anchor
   in the [own-game proposal](own-game-army-general.md).

*Check concentration before pushes and commander kills alongside wins in 24
starts against `BARbLimited`, then 48 against stock BARb.* Drawing units
independently cannot coordinate a push. Trying several plans in play costs
extra network runs. Doubling grid resolution quadruples the cells before we
know how often units die in range of a tower while the cell centre is safe.

*Keep the networks separate under
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md).*
The player gives local construction orders far more often than it places the
whole army. Sharing a network would repeat the map work or rely on stale
results. Neither audit showed a need to share weights. Widening the builder or
showing it every nearby unit still leaves distant projects out of reach.
