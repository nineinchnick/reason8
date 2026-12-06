# Drawing the opening's orders close to the most likely one

## Summary

Drawing an order only among the answers of at least half the most likely one
removes every outlier from the opening and keeps the openings players play. On
the 4,741 player openings of the validation split, the neural policy's first
orders drawn the library's way (every answer of 10% or more) are an answer
below half the most likely one 13% of the time in the opening; with the cut at
half, never. The answer drawn is the player's more often (62.6% against 58.6%
of the opening's steps) and the kinds of the commander's first orders
(extractor, energy, factory, job) stay within a few points of the players' and
of the loose draw's. The price is variety: the player's answer is among those
drawn from at 78% of the steps instead of 89%. The opening, by the same data,
ends when the team has a factory and three extractors, or at 2 minutes:
players have ordered them by 1.4 minutes in nine games of ten and by 2 minutes
in nineteen of twenty, and the fourth extractor comes a minute later.
[Machine-learning terms](../reference/architecture.md#the-terms).

What can be used:

- the measured trade-off between agreement with players and variety. The
  chosen rule is in
  [ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md);
- `reason8 policy draws MODEL` (`reason8/policy/draws.py`) to measure another
  rule, policy or window the same way.

Past the opening the same cut raises agreement by as much (58.8% against
54.3%) at the same loss of variety (73% against 85%); that is not measured in
the game here.

## How it was measured

`uv run reason8 policy draws data/models/neural_policy_v1_no_strategy.pt`, on
the samples of `policy_v1`, which are no longer kept (the command now reads
the current samples, which need a model trained on them), takes every step of
the validation split in the first 8 minutes (360,590 steps of 4,741 players),
the policy's probabilities of its first order masked as the library masks
them, and for each rule which answers it draws among. Each step is a decision
as the library makes it with one order a decision (`batch_cap` 1); the later
orders of a batch are drawn by the same rule. For each rule:

agree
: the chance that the answer drawn is the player's.

covered
: how often the player's answer is among those drawn from.

outlier
: the chance of drawing an answer below half the most likely one.

answers
: how many answers are drawn from, on average.

A step is in the opening when its player had not yet ordered a factory and
three extractors in earlier steps, every order of their batches counted (the
library counts what the team has instead).

## The rules

The opening's 23,756 steps:

| rule                        | agree | covered | outlier | answers |
| --------------------------- | ----: | ------: | ------: | ------: |
| 10% (the rule past it)      | 58.6% |   89.3% |   12.6% |    2.19 |
| 10%, top-p 0.8              | 59.0% |   88.2% |   11.6% |    2.09 |
| 10%, a quarter of the top   | 59.8% |   86.8% |   10.1% |    1.99 |
| 10%, a third of the top     | 60.9% |   83.7% |    7.0% |    1.80 |
| **10%, half the top**       | 62.6% |   77.8% |    0.0% |    1.49 |
| 10%, three quarters the top | 64.1% |   70.5% |    0.0% |    1.19 |
| the most likely only        | 64.5% |   64.5% |    0.0% |    1.00 |

A top-p cut at 0.9 draws the same as 10% alone. Half the most likely is the
loosest cut that leaves no outlier, by definition of the outlier; a third
still draws one in fourteen times, three quarters and the most likely alone
lose another 7 and 13 points of the players' answers for 1.5 and 1.9 points of
agreement.

The commander's first decisions of each game, the kinds of answer drawn:

| decision | minute | kind      | players | 10% | half the top |
| -------: | -----: | --------- | ------: | --: | -----------: |
|        1 |   0.01 | extractor |     91% | 93% |          94% |
|        1 |   0.01 | factory   |      2% |  1% |         0.3% |
|        1 |   0.01 | energy    |      7% |  6% |           6% |
|        2 |   0.01 | energy    |     77% | 77% |          77% |
|        2 |   0.01 | extractor |     13% | 16% |          16% |
|        2 |   0.01 | factory   |      7% |  7% |           7% |
|        3 |   0.01 | factory   |     36% | 40% |          42% |
|        3 |   0.01 | energy    |     30% | 32% |          31% |
|        3 |   0.01 | extractor |     22% | 20% |          21% |
|        4 |   0.38 | energy    |     48% | 52% |          54% |
|        4 |   0.38 | factory   |     22% | 20% |          19% |
|        4 |   0.38 | job       |     14% | 13% |          14% |

At these decisions the cut raises agreement by 0.5 points at the first (97.1%
against 96.6%), where the policy is nearly sure, and by 5 to 7 points at the
second to the sixth, where loose draws were outliers 13 to 17% of the time.
The kinds hardly move: the cut takes away the unlikely answer of a step, not a
kind of opening. A first order that is a factory, as in a game where the
policy gave a bot lab 22% and an extractor 74%, is drawn a third as often as
players order one (0.3% against 2%).

## The window

When players had ordered, from every order of their batches (minutes of game
time):

| ordered                        | median | 75% | 90% | 95% |
| ------------------------------ | -----: | --: | --: | --: |
| the first extractor            |   0.01 | 0.0 | 0.0 | 0.1 |
| the first energy structure     |   0.01 | 0.2 | 0.5 | 0.9 |
| the first factory              |   0.01 | 0.7 | 1.1 | 1.7 |
| a factory and two extractors   |   0.10 | 0.7 | 1.2 | 1.8 |
| a factory and three extractors |   0.27 | 0.8 | 1.4 | 2.1 |
| a factory and four extractors  |   1.49 | 2.0 | 2.7 | 3.2 |

The third extractor belongs to the opening's first queue, the fourth comes a
minute later as the team expands. By the minute alone the cut changes the
draws alike from the first minute to the eighth (agreement +3.9 to +5.4
points, covered −10 to −14, outliers 12 to 15% at 10%), so the data gives no
minute at which to stop; what the team has does: the opening is in place with
a factory and three extractors. The bot gives one order at a time and can take
longer than players to get there, so the library counts what the team has.

What the team has cannot be the only end: the cut can keep a team from ever
getting there. In the game a sea position's commander drew wind turbines for
the whole game, its most likely answer staying a wind turbine near 50% and its
shipyard at 15%, and the team never built a factory; steps of players' games
cannot show that, since they follow what players built. So the opening also
ends at 2 minutes, by which players have ordered a factory and three
extractors in nineteen games of twenty.
