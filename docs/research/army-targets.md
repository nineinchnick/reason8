# Cleaner targets and a memory for the army model

## Summary

**Leaving the gestures that only pass by a threat out of what the army model
learns from stops the bot from sending its scouts into the enemy and cuts the
fighters it loses in a push on its front from 22 to 13 a game. Showing the
model its own last answers changes nothing, and neither does moving units in
place in formation. With the cleaned targets the model is level with BARb's
own army in a raid and when the commander is in danger, within the intervals
of 10 games, and still loses 9 fighters more than BARb's army in the push (13
against 4): an army model that imitates players' gestures does not reach
BARb's army there. Players answer with plain moves, 90% of their sends, and
what a move does to the fight is not in what the model learns from.**
[Machine-learning terms](../reference/architecture.md#the-terms).

What can be used:

- The cleaned targets, now what `reason8 army prepare` writes
  ([reference](../reference/army-dataset.md#the-samples-and-their-targets)),
  with every gesture still available to compare with (`--targets all`).
- The steadiness measures of `reason8 army rollout`: the moments without an
  answer and how often an answer turns a unit to another kind of answer within
  7 s, for a model and for the players of the same games. Players turn a unit
  round at 19% of their unit orders, so a model at 20% is not unsteady by
  players' measure.
- What players' gestures are (below): how long a unit keeps an answer, how
  scouts are used, and what a move in place is.
- The verdict on imitation for the army, which
  [ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
  records.

## What was tried

Three changes, each on its own and together, to an army model that otherwise
is the one that answers all open threats together
([`answering-threats-together.md`](answering-threats-together.md)):

cleaner targets
: Gestures of units that only pass by a threat are not learned as answers to
  it. *Kind of cause:* a wrong objective, the labels say "send" where the
  player did not answer.

a memory of the answers
: Each own unit with the kind of its last answer (send, pull back, in place)
  and its age, each open threat with the last answer given to it, for a
  minute; in the samples from the player's own earlier gestures, in a rollout
  and in the game from the model's own. *Kind of cause:* missing information,
  the model draws each answer without knowing the one before.

a move in place in formation
: The bot's library carried out a move in place as a move of every unit to one
  point; the variant keeps each unit's place relative to the group's middle.
  *Kind of cause:* how an answer is carried out, not the model.

The trial used 629 games, 30% of the 2,097 games of the tables of state format
8 built at the time (about 503 for training, 65 for validation, 61 for
testing; 3.0 million training samples), the same games for every model, and 8
epochs. The models are `a` (nothing new), `m` (memory), `c` (cleaned targets)
and `mc` (both).

## What players do

From the validation games of the army table of whole games.

**A unit keeps its answer for seconds, and players turn units round too.** The
next order to the same unit comes after a median of 0.7 s, but three quarters
of consecutive answers to a unit repeat the kind. With the repeats folded in,
a unit keeps a kind of answer for a median of 4.5 s (quartiles 1.5 and 13.6);
units that were sent and then pulled back had kept the send for a median of
7.1 s (quartiles 2.5 and 20.5). In the rollout's test games, 64% of players'
unit orders go to a unit answered within 7 s before, and 19% turn it to
another kind of answer (299 validation games for the first numbers, 25 test
games for the last). Players give no answer at 74% of moments.

**Scouts are used less, and often alone.** A player picks 27% of their scouts
for an answer's gesture and 42% of their other army units; scouts are 6.3% of
the units of gestures and 9.4% of the army (100 games). Half of the gestures
with a scout are of scouts alone. A send is told by where its order points, so
a scout on its way past a threat counts as sent to it.

**Many sends are taken back at once.** 13.6% of players' sends are followed
within 20 s, a median of 1.6 s later, by another order by hand to at least
half of their units that points more than 800 map units from the threat (40
games, 51,951 gestures). What is dropped, and what it does to the share of
scouts, is in the
[reference](../reference/army-dataset.md#the-samples-and-their-targets).

**A move in place is a move.** Of players' gestures in place, 94.5% are plain
moves, 2.9% attacks and 2.6% attack-moves; none are stops or holds. A gesture
has a median of 5 units and points a median of 266 map units from their
middle; 56% are drawn as a formation, 52% point toward the enemy and 28% away.
Sends are 90.5% plain moves and pull backs 91.6% (218 validation games,
291,892 gestures).

## On held-out games

61 test games. `c` and `mc` are scored on the cleaned targets, `a` and `m` on
every gesture, so the two pairs are not set against each other in the loss.

| model | to answer, log-loss | AUC   | which answer, log-loss | units, Jaccard | threat right | place within 400 |
| ----- | ------------------- | ----- | ---------------------- | -------------- | ------------ | ---------------- |
| `a`   | 0.3728              | 0.880 | 0.5597                 | 72.7%          | 89.1%        | 70.5%            |
| `m`   | 0.3718              | 0.881 | 0.5536                 | 72.9%          | 89.7%        | 70.4%            |
| `c`   | 0.3584              | 0.883 | 0.5327                 | 73.1%          | 89.9%        | 71.3%            |
| `mc`  | 0.3563              | 0.884 | 0.5252                 | 73.6%          | 90.7%        | 71.4%            |

The memory gains about 1% in the loss of which answer and nothing in whether
to answer.

Deciding 25 test games from their own orders (9,048 threats), with the
intervals over games:

| who             | moments without an answer | unit orders that turn a unit within 7 s | threats sent to | sends pulled back |
| --------------- | ------------------------- | --------------------------------------- | --------------- | ----------------- |
| players         | 74.6%                     | 19.4% (17.8–20.7)                       | 41.8%           | 45.1%             |
| `a`, drawn      | 82.9%                     | 22.7% (21.2–24.3)                       | 36.1%           | 39.1%             |
| `m`, drawn      | 82.2%                     | 20.8% (19.5–22.2)                       | 35.6%           |                   |
| `c`, drawn      | 84.0%                     | 23.4% (22.2–24.8)                       | 31.9%           | 41.7%             |
| `mc`, drawn     | 83.4%                     | 20.0% (18.7–21.3)                       | 31.6%           | 35.9%             |
| `a`, likeliest  | 97.2%                     | 6.4%                                    | 2.4%            |                   |
| `mc`, likeliest | 97.7%                     | 4.7%                                    | 1.7%            |                   |

A drawn model answers less often than players, not more, and turns units round
about as often as they do; the memory takes 2 to 3 points off that, down to
the players' share. The players' numbers count every gesture of the table. The
most likely answer is almost always none: a model that takes it does not
answer.

## In the game

The three scripted scenarios
([reference](../reference/evaluation.md#scripted-scenarios)), 10 games a cell,
the human-like limits off, the neural policy deciding one order at a time.
Fighters the bot lost, mean and 95% interval:

| army                          | raid on extractors | push on the front | commander in danger |
| ----------------------------- | ------------------ | ----------------- | ------------------- |
| BARb's own (the model off)    | 3.3 ± 1.5          | 4.0 ± 1.9         | 2.6 ± 0.8           |
| `army_v2`                     | 7.8 ± 3.0          | 20.3 ± 6.6        | 6.5 ± 5.2           |
| `army_v2`, in place formation | 6.6 ± 2.2          | 19.8 ± 10.4       | 6.0 ± 1.8           |
| `a`, nothing new              | 4.3 ± 1.6          | 21.7 ± 11.3       | 5.7 ± 3.1           |
| `m`, memory                   | 5.1 ± 3.7          | 19.6 ± 9.8        | 5.9 ± 2.5           |
| `c`, cleaned targets          | 5.3 ± 2.0          | 12.6 ± 5.6        | 3.7 ± 1.1           |
| `mc`, both                    | 5.5 ± 1.9          | 13.8 ± 6.7        | 3.4 ± 0.5           |
| `mc`, in place formation      | 4.4 ± 1.4          | 15.6 ± 5.6        | 3.0 ± 0.5           |

Against BARb's own army, with the interval of the difference:

| model | raid on extractors  | push on the front     | commander in danger |
| ----- | ------------------- | --------------------- | ------------------- |
| `a`   | +1.0                | +17.7 (+6.4 to +29.0) | +3.1                |
| `m`   | +1.8                | +15.6 (+5.7 to +25.5) | +3.3 (+0.7 to +5.9) |
| `c`   | +2.0 (−0.4 to +4.4) | +8.6 (+2.8 to +14.4)  | +1.1 (−0.2 to +2.4) |
| `mc`  | +2.2 (−0.1 to +4.5) | +9.8 (+2.9 to +16.7)  | +0.8 (−0.1 to +1.7) |

- **Cleaned targets.** In the push, scouts are 122 of the 217 fighters lost in
  10 games with `a` and 22 of 138 with `mc` (10 of 40 with BARb's army). The
  model had learned to send scouts at threats from the gestures of scouts
  passing by.
- **Memory.** No difference in fighters lost. In the games 25% to 41% of the
  unit orders of every model turn a unit to another kind of answer within 7 s,
  with the memory as without: the bot's units turn round more than the same
  model's in a rollout, where the units and the enemy are the player's.
- **Formation.** No difference, with `army_v2` or with `mc`.
- **What is left in the push.** With `mc` the fighters lost that are not
  scouts are 11.6 a game against 3.0 with BARb's army, 90% of them on an
  answer of the model (sends, moves in place and pull backs alike), on a move
  order. BARb's army fights with attack orders and falls back by its own
  measure of the enemy. Enemy units killed are the same in every cell (about
  8).
- **Other measures.** Value lost, enemy killed and whether the commander lives
  do not differ beyond the intervals between any two cells. In the raid, `c`
  ends with 3.0 fewer extractors than BARb's army (−5.8 to −0.2), `mc` with
  1.5 fewer (−4.0 to +1.0).

Three rules on top of the model's answers were measured before, in the same
scenarios with `army_v2`: a unit keeps its kind of answer for 7 s, a scout is
never taken, and no send goes at an enemy in sight that outvalues it. All
three together lost 5.1, 9.6 and 2.7 fighters; one alone did not differ from
none. The cleaned targets reach about the same from the data, without a rule,
and neither reaches BARb's army in the push.

## Why imitation stops here

The model learns which units a player moves where at a threat. A player's send
is a plain move nine times in ten, and the player then fights with the units
by hand: orders to single units and what comes after the move are not part of
an answer. The bot gives the move and nothing after it, so its units walk into
the enemy; BARb's manager, which has them otherwise, would have fought. Making
the model steadier, or its targets cleaner, does not add what the fight needs.
Carrying out sends as attack-moves would be the bot's rule, not what players
do. What an answer wins or loses is what a model of the army has to learn
from, and the bot's own games have it.

## What it costs

Measured beside another training on the same machine:

| step                                     | time                              |
| ---------------------------------------- | --------------------------------- |
| `army prepare`, 629 games, 5 processes   | 37 min                            |
| `army prepare`, 2,097 games, 4 processes | 3.5 h                             |
| `army train`, 629 games, 8 epochs        | 26 min (two on the graphics card) |
| `army train`, 2,097 games                | 64 min                            |
| `army rollout`, 25 games                 | about 40 min                      |
| the three scenarios, 10 games each       | 23 min a cell alone               |

The cleaning is done when the samples are written; the army table is not
rebuilt for it.

## Reproduce

```sh
# samples of a share of the games, cleaned and with every gesture
uv run reason8 army prepare --share 0.3 --out data/cache/army_samples_trial_clean
uv run reason8 army prepare --share 0.3 --targets all \
    --out data/cache/army_samples_trial_all
uv run reason8 army train --samples data/cache/army_samples_trial_clean \
    --name army_trial_clean --epochs 8
uv run reason8 army score data/models/army_trial_clean.pt \
    --samples data/cache/army_samples_trial_clean --split test
uv run reason8 army rollout data/models/army_trial_clean.pt \
    --samples data/cache/army_samples_trial_clean --split test --games 25 \
    --out rollout.json
# in the game: export, build the bot with it, play the scenarios with the
# model on and off, compare
uv run reason8 army export data/models/army_trial_clean.pt \
    --samples data/cache/army_samples_trial_clean
uv run reason8 eval scenario all ... --ai-option army_model=on --out DIR
uv run reason8 eval scenario-compare OFF_DIR DIR
```

The memory inputs and the formation move are not in the code: they were
measured and left out.
