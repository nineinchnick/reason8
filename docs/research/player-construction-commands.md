# Following a player's construction commands across the team

Players often queue work while the previous order is still running. In 298
human games the next direct command after a matched building completion went
to other units first in 78% of cases. We can predict some changes of
selection, but finding when the player starts a new sequence is much harder.
The [combined test](#putting-timing-and-selection-together) anticipated just
97 of 38,268 switches. Keep the current bot while testing how to start a new
sequence under
[the construction decision](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md).

## Two wind turbines, two clicks

In All That Glitters replay 9809054, player 12 gave commander 6255 these
orders. The game runs at 30 simulation frames per second.

| Frame | What happened                        |
| ----: | ------------------------------------ |
|  2268 | The player ordered a wind turbine.   |
|  2339 | The player added another with Shift. |
|  2550 | Work on the first turbine began.     |
|  2719 | The first turbine finished.          |

The orders belong to the same queue but different batches. The training record
correctly ends the first batch. That says nothing about whether the player
will add work two seconds later. Waiting for the queue to empty misses the
second click. Issuing both orders immediately would remove the time between
them and the chance to change the plan.

We could trace 17,349 such pairs to separate single-order batches in the same
queue in the v4 samples. The second order came before or at the start of
construction in 13,377 pairs and later in 3,972. The player changed building
type in 4,874 pairs. These deliberately selected examples show what the batch
boundary means. They cannot estimate a rate of bad labels.

## Redirecting a move or queuing a route

In the same replay, player 0 redirected constructor 12470 at frames 8501, 8507
and 8512. Each click replaced the previous destination in the queue. The last
point was 375 map units from the first. Scoring each correction separately
would let the model see where the player had just clicked before predicting
the next point.

Player 11 used Shift at frames 14975 and 14977 with constructor 20869. Both
clicks added waypoints. Combining those clicks would lose part of the route.

## How often the queue carries on

We followed completed structures through minute nine, leaving a minute to
observe what happened next. In 238,212 of 250,688 cases the mobile unit that
started the project was still working on it just before completion and its
first order matched the structure and site. In 198,214 cases the next queued
order reached the front within a second. For 197,499 of those we saw no direct
command to that unit before or during the transition.

In 185,452 of the 238,212 cases the player's next direct command went to other
units first. Even when the queue emptied, that happened in 17,251 of 27,500
cases. This describes orders, not camera movement.

Using the same queue test for Cortex commanders, the next order took over in
81.6% of matched human completions, 42.0% for v4, 46.1% for v5 and 45.7% for
v5.1. The human and v4 rates were 83.9% and 41.4% before minute five, then
75.5% and 43.3% through minute nine. Each bot version played nine Cortex
openings across the three maps against stock BARb. Differences in starting
positions, opponents and projects could explain some of the gap.

Counting orders instead of completions gives a different view. Through minute
ten, every selected mobile constructor already had work in 107,211 of 126,200
direct structure-order groups. We grouped by player, frame and recipients. We
excluded stationary factories even when their unit files say they can move. A
matching placement appeared in the queue within two frames in 101,565 of those
busy cases. A command in a replay does not guarantee that the engine accepted
it.

## Learning when and who

[Earlier work](replay-learning.md) describes how AlphaStar learned timing and
unit selection alongside the command. We first tested the two questions
separately so one error could not hide the other. We used small decision
trees, which split examples by questions such as how recently a player gave an
order. Each round adds a tree to correct earlier mistakes. Prediction error
here is log loss, which penalises confident wrong answers. Lower is better.
These scores do not measure wins.

We used the first ten minutes of games with at least that much trusted state.
We sorted each split by match ID and shuffled with seed 314. The first 480
training games taught the models. The next 120 checked settings. All 298
validation games measured the first results. We reserved the next 298 games
from the shuffled training pool for confirmation. Neither model trained on
those games. We left the final test split untouched.

### When the player gives a construction order

We used 1,294,074 sampled seconds from the 480 games. Error was still falling
at 80 rounds, ending at 0.1490 in training and 0.1465 on the 120 other games.
At 40 rounds, increasing the possible answers per tree from seven to fifteen
reduced the latter error from 0.1494 to 0.1478.

We ranked seconds using earlier orders, selection changes and queued work. The
simple rule used game minute and time since the last direct command and last
construction order. Given 118,401 guesses each, the model found 19.94% of
seconds with construction and the rule found 17.19%. The model found only 620
of 41,127 seconds containing a switch and 204 of 55,298 construction seconds
after at least ten seconds without construction. This test includes any
qualifying command in a second, even a later click.

### Who receives the next construction order

We supplied the command frame and hid its orders and selection. We scored the
exact set of completed mobile constructors on that team. The choices were
individuals and previously commanded groups still available. A new group the
model could not propose counted as a miss. Ties split credit. The simple rule
reused the previous direct command's recipients if possible, then preferred an
empty queue and recent activity.

The first 40 trees had 320 final groups across 828,287 candidate rows.
Training and validation error were 0.201 and 0.203. Halving the size of the
trees raised them to 0.217 and 0.219. Error was still falling, so we tested 80
rounds with and without comparing the previous group's workload with the rest
of the team. With those comparisons the 640 final groups reached 0.186 in
training and 0.188 on validation, still improving.

| Validation check                | All orders | Changed recipients |
| ------------------------------- | ---------: | -----------------: |
| Simple rule                     |     79.05% |             46.36% |
| 40 rounds                       |     79.74% |             46.14% |
| 80 rounds                       |     81.02% |             49.69% |
| 80 rounds with team comparisons |     81.36% |             51.36% |

Most of the gain came from longer training. Simply increasing the frequency of
switches hurt correct repeats. On the 298 additional games the model with team
comparisons got 81.08% of 120,264 orders and 51.41% of 38,385 switches right.
The simple rule got 78.81% and 46.73%. Both gains held on each map. When the
old group was still available, the model proposed 28,276 switches against the
players' 37,333. It still repeats too often.

## Putting timing and selection together

The first combined test mostly recognised a run of placements after it had
started. Keep it offline. On the 298 additional games we hid the entire second
from both models. We scored the first direct structure order to completed
mobile construction units in each second. Both the second and the exact group
had to match. We used the earlier timing model, which also counted orders to
unfinished units during training. We excluded them from the combined score.

Both methods could pick 112,488 of 2,860,800 player-seconds, equal to the
number containing an eligible order. This compares rankings using the known
total. A live player would have to decide without knowing that total.

| First order in the second | Opportunities | Simple rules | Both models |
| ------------------------- | ------------: | -----------: | ----------: |
| All                       |       112,488 |       15.83% |      18.46% |
| First five minutes        |        62,385 |       21.12% |      20.79% |
| Next five minutes         |        50,103 |        9.24% |      15.56% |
| Same construction group   |        69,453 |       25.61% |      29.65% |
| Changed group             |        38,268 |        0.05% |       0.25% |
| After a ten-second pause  |        53,072 |        0.00% |       0.33% |

The pause row can overlap other rows. A player's first order has no previous
group to compare with. The timing model found 709 seconds when the player
changed groups. The recipient model got 97 of those right. Reusing the simple
recipient rule with the learned timing still got 70 right. Holding the timing
fixed, the learned recipients added only about 38 correct predictions overall.

Allowing two seconds either side looks much better until we check the
direction. Of 20,543 switches with a nearby timing guess, 18,249 had one only
**after** the command. By then the history already contained the player's new
order. Nearby guesses can be reused in this diagnostic and receive no credit
in the main score.

The ranking gave only 714 guesses to periods after ten seconds without
construction. Reserving the share observed on the 120 calibration games gave
those periods 54,313 guesses. That raised correct switches from 97 to 1,849
but cut total correct orders from 20,761 to 17,361. Drawing seconds in
proportion to their predicted chances did worse still, averaging 8,822 correct
orders across ten draws with the same budget.

## The move that comes before construction

In All That Glitters replay 9808819, team 0 sent unit 18435 to (1907, 9345) at
frame 8190. About 2.6 seconds later the player ordered a construction turret
at (1896, 9384) without Shift. A model that can only order the turret has to
know what to build before it can start walking.

We tried predicting from the player's last direct command frame. Would the
next one include construction within ten seconds? Would it change construction
groups? The player might instead issue orders elsewhere. We used two separate
rankings to isolate those questions. We supplied the past human commands and
the number of guesses for each ranking. This test does not predict the exact
second or the destination.

The two models trained on the same 480 games as before. We kept each positive
example and one in four others, weighting each sampled other by four. That
left 745,438 training examples for construction and 658,907 for switches. Both
models still improved at 80 trees with up to 15 leaves each. At 40 trees they
beat the smaller seven-leaf fits. Log loss on every fifth training frame and
on the 120 calibration games was 0.1572 and 0.1571 for construction, 0.0769
and 0.0772 for switches.

We checked the 298 validation games and confirmed on a further 298 games
unused by either earlier fit or confirmation. The simple rule used the minute,
last order type, time since construction and whether the last order went to
the previous construction group. On the new games the model found 50.67% of
next construction orders against 48.02% for the rule. For switches it found
19.40% against 6.51%. Both improved on all three maps.

**The human player had already changed groups on every successful switch
prediction.** Of 6,070 correct switch forecasts, 5,687 followed a move. The
model missed every one of the 11,600 switches where the previous mobile
recipients had not changed. This explains why the first sequence model needs
the move itself as an answer. It still has to choose the group and the
destination before seeing that move. Nothing here establishes that moving
first wins more games.
