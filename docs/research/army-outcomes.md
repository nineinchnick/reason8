# How the fight goes after an army moment, and what tells it

## Summary

**The outcome of the fight after a moment is too noisy, and too little tied to
the player's answer, to train the army model on from replays. What the model
is shown at a moment explains 12% of how the fight goes for the player's side,
and knowing the player's answer as well explains 0.2 points more. Moments a
player answered do go a little better than moments alike that were left alone,
by 0.03 to 0.06 of an exchange that runs from -1 to 1, but a pull back gains
as much as a send, which is what a player who is looking at the fight would
give, not what the order does. Weighting imitation by this outcome would
reward the states players were in, not the answers they gave.**
[Machine-learning terms](../reference/architecture.md#the-terms).

What can be used:

- **The outcome of a moment** (`reason8 army outcomes`,
  [reference](../reference/army-dataset.md#the-outcome-of-each-moment)): the
  metal the player's side destroyed and lost at the open threats from the
  moment on. It reads the army table alone, takes 7 minutes for 3.0 thousand
  games, and is defined the same way for any game the table is built for.
- **What the state predicts as the baseline of a reward.** A reward for an
  answer has to be the outcome less what the state alone predicts, or it pays
  for the state. The trees here are that baseline for players' games: they
  explain 12% of the exchange of the side and 28% of the player's own.
- **How many fights a difference needs.** The exchange of a moment has a
  standard deviation of 0.49; a gain of 0.05 from better answers is a tenth of
  that, and for it to be two standard errors of a difference takes about 800
  fights that share no threat on each side. A run of 10 bot games has about
  1,200 threats, so two runs can just find a gain of that size, as
  [`measuring-fights.md`](measuring-fights.md) found for the share of the
  value destroyed; nothing smaller.
- **Destroyed units without a destroyer.** 43% of the `lost` rows of the
  table's `hurt` name no destroyer, and most of those that are not aircraft
  were not destroyed by an enemy at all (below). The outcomes leave them out;
  the model's inputs and the moments of the army table still take them as
  losses to the enemy.
- **The player's own losses are told far better than the side's** (28% against
  12%), mostly by whether the player has units at the threat. An outcome for
  learning should be the side's: the player's own rewards staying away.

## The outcome of a moment

A moment is when a team decides about its open threats
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)).
Its outcome is three sums of metal cost over the units destroyed after it:

`killed`
: Enemy units the player's side destroyed.

`lost`
: The player's own units.

`lost_side`
: The units of the player's side, the player's among them.

The net is `killed` less what was lost, and the exchange the net as a share of
everything destroyed, from -1 (only lost) to 1 (only destroyed), 0 when
nothing was destroyed. A fight is won when the net is above 0. The exchange is
the score used here: the net in metal is dominated by a few large fights (the
trees explain 5% of it).

Which units count is defined in two ways:

until the threats close
: Units destroyed while a threat open at the moment stays open (from each of
  its events until 30 s after it, at most 120 s after its first), within 1,000
  map units of an event of that threat up to then. This is the rest, from the
  moment on, of what the army table records for a whole threat. A moment's
  threats close a median of 43 s after it (quartiles 25 and 71), so a late
  moment has little left to be scored on.

60 s after
: Units destroyed in the 60 s after the moment within 1,000 map units of where
  an open threat was at the moment: the same length for every moment, and a
  place known when deciding.

The two agree in everything below, so the choice between them is not what
limits the signal.

The units destroyed come from the `lost` rows of the table's `hurt`. Those are
every unit destroyed other than by its own side, and 43% of them name no
destroyer (the 299 validation games): 90% of the aircraft destroyed, which
crash some seconds after the hit that brings them down, but also 80% of the
structures and 64% of the builders. Of the aircraft without a destroyer, 89%
were hurt by an enemy in the 30 s before; of the structures, 6% (40 of the
games): the rest were blown up by their owner, replaced by an upgrade or taken
apart. A unit without a destroyer therefore counts for the enemy team that
last hurt it within 30 s and is left out otherwise. At the first moment of a
threat, the destroyed metal so counted correlates at 0.99 with the value the
table records as killed at the whole threat, and the lost metal at 0.90 (782
threats of 10 test games that are alone at their first moment and have no
event after 30 s; the table values a unit by metal and energy and an
unfinished one by its progress).

## What the outcomes are

The 1,316,533 moments of the 285 test games, by the kinds of the threats open
at the moment (a moment with several counts for each) and by the first gesture
the player gave at it. Exchange, destroyed and lost metal are means over the
moments; the median net is over the moments where something was destroyed.

Until the threats close:

| moments at        | moments   | nothing destroyed | won   | lost  | exchange | destroyed | lost metal | median net of fights |
| ----------------- | --------- | ----------------- | ----- | ----- | -------- | --------- | ---------- | -------------------- |
| every moment      | 1,316,533 | 14.6%             | 39.3% | 46.0% | -0.042   | 6,045     | 6,846      | -84                  |
| threat: sighted   | 498,891   | 5.4%              | 43.1% | 51.3% | -0.042   | 6,764     | 8,321      | -111                 |
| threat: massing   | 380,319   | 3.9%              | 42.8% | 53.2% | -0.054   | 7,108     | 8,622      | -175                 |
| threat: economy   | 553,748   | 17.3%             | 34.7% | 48.0% | -0.083   | 5,702     | 7,302      | -200                 |
| threat: front     | 488,331   | 11.1%             | 40.2% | 48.6% | -0.049   | 6,395     | 7,796      | -116                 |
| threat: away      | 370,334   | 7.6%              | 44.8% | 47.4% | -0.025   | 9,826     | 9,822      | -35                  |
| threat: commander | 150,732   | 8.2%              | 37.8% | 53.8% | -0.094   | 3,231     | 4,582      | -178                 |
| answer: send      | 111,129   | 4.8%              | 48.5% | 46.5% | +0.015   | 6,169     | 6,316      | +24                  |
| answer: pull back | 83,180    | 11.3%             | 43.6% | 45.0% | -0.004   | 6,892     | 6,890      | -20                  |
| answer: in place  | 153,097   | 5.2%              | 46.9% | 47.7% | +0.002   | 4,154     | 4,401      | -8                   |
| answer: none      | 969,127   | 17.6%             | 36.6% | 45.7% | -0.058   | 6,256     | 7,290      | -124                 |

In the 60 s after:

| moments at        | moments   | nothing destroyed | won   | lost  | exchange | destroyed | lost metal | median net of fights |
| ----------------- | --------- | ----------------- | ----- | ----- | -------- | --------- | ---------- | -------------------- |
| every moment      | 1,316,533 | 14.1%             | 39.8% | 46.0% | -0.047   | 3,268     | 3,556      | -75                  |
| threat: sighted   | 498,891   | 5.2%              | 45.3% | 49.3% | -0.032   | 3,660     | 4,029      | -49                  |
| threat: massing   | 380,319   | 3.0%              | 45.0% | 51.9% | -0.048   | 3,709     | 4,130      | -107                 |
| threat: economy   | 553,748   | 17.9%             | 34.5% | 47.4% | -0.091   | 3,319     | 4,075      | -197                 |
| threat: front     | 488,331   | 10.7%             | 40.9% | 48.2% | -0.054   | 3,372     | 3,934      | -89                  |
| threat: away      | 370,334   | 8.1%              | 43.3% | 48.4% | -0.043   | 4,574     | 4,662      | -59                  |
| threat: commander | 150,732   | 5.7%              | 38.7% | 55.4% | -0.103   | 2,418     | 3,189      | -209                 |
| answer: send      | 111,129   | 2.5%              | 50.6% | 46.8% | +0.023   | 3,886     | 3,788      | +44                  |
| answer: pull back | 83,180    | 10.9%             | 42.5% | 46.3% | -0.024   | 3,300     | 3,505      | -42                  |
| answer: in place  | 153,097   | 2.6%              | 48.1% | 49.1% | -0.002   | 2,807     | 2,894      | -10                  |
| answer: none      | 969,127   | 17.5%             | 37.0% | 45.4% | -0.064   | 3,268     | 3,638      | -112                 |

A threat is the enemy's doing, and the side it is a threat to loses a little
more than it destroys at every kind of threat. The moments a player answers
are the moments where something is going on: nothing is destroyed after 5% of
the moments with a send, against 18% of the moments left alone.

## How much of it can be told

Gradient-boosted trees fitted on 577 training games (2.8 million moments),
stopped early on 99 validation games and scored on the 285 test games. They
are given the model's inputs summed up, not each unit: the moment, the open
threats, the team's economy, build power and skill, and each group of entities
(own army, enemy seen, hurt, remembered, allies) as counts, metal, distances
and health, the own army and the enemy also by class; 126 numbers. The answer
adds 19: the kind of the first gesture, the gestures of each kind, how many
units and how much metal they took, and where the first pointed. Intervals are
95%, from resampling whole games.

| outcome                         | target         | measure            | state | state and answer | gain of the answer        |
| ------------------------------- | -------------- | ------------------ | ----- | ---------------- | ------------------------- |
| side, until the threats close   | exchange       | variance explained | 0.119 | 0.122            | +0.002 (+0.001 to +0.003) |
| side, until the threats close   | net metal, log | variance explained | 0.092 | 0.092            | +0.000 (-0.001 to +0.002) |
| side, until the threats close   | net metal      | variance explained | 0.051 | 0.060            | +0.009 (+0.001 to +0.017) |
| side, until the threats close   | won            | AUC                | 0.721 | 0.721            | +0.001 (-0.000 to +0.002) |
| side, until the threats close   | lost           | AUC                | 0.725 | 0.726            | +0.000 (-0.001 to +0.001) |
| player, until the threats close | exchange       | variance explained | 0.279 | 0.280            | +0.002 (+0.001 to +0.003) |
| player, until the threats close | won            | AUC                | 0.844 | 0.845            | +0.001 (+0.000 to +0.001) |
| side, 60 s after                | exchange       | variance explained | 0.130 | 0.132            | +0.002 (+0.001 to +0.003) |
| side, 60 s after                | won            | AUC                | 0.731 | 0.732            | +0.001 (+0.001 to +0.002) |
| player, 60 s after              | exchange       | variance explained | 0.303 | 0.304            | +0.001 (+0.000 to +0.002) |
| player, 60 s after              | won            | AUC                | 0.842 | 0.842            | +0.001 (+0.000 to +0.001) |

The state explains 12% of the exchange of the side and tells a fight won from
the rest at an AUC of 0.72. The answer adds 0.2 points of the variance and
0.001 of AUC: beyond the intervals, and of no use. More games would not change
that: on 27 training games the state explained 6.7% and the answer added
nothing, on 277 games 10.7% and 0.1 points, on 577 games 11.9% and 0.2 points.

The player's own exchange is told better because it turns on whether the
player has units there: a player with no army near a threat loses nothing and
has an exchange of 1 whenever an ally destroys something.

## Answered moments beside those left alone

The mean outcome of the moments whose first gesture is an answer, less that of
the moments with no gesture, on the test games (side, until the threats
close). Moments are compared within strata of moments alike, weighted by the
answered moments in each:

the exchange the state predicts
: 20 strata of equal size by what the trees predict from the state.

how likely the state makes an answer
: 20 strata by the probability of an answer that trees fitted on the state
  give (they tell an answered moment from one left alone at an AUC of 0.85).

threat kinds, own army near, enemy seen
: Every combination of the kinds of the open threats, a quarter of the own
  army's metal within 1,000 map units and a quarter of the enemy's metal seen.

| answer     | moments alike by                        | exchange                  | won, points            | net metal, log         |
| ---------- | --------------------------------------- | ------------------------- | ---------------------- | ---------------------- |
| any answer | none (every moment)                     | +0.063 (+0.058 to +0.069) | +10.0 (+9.5 to +10.7)  | +0.73 (+0.65 to +0.81) |
| any answer | the exchange the state predicts         | +0.033 (+0.029 to +0.038) | +7.3 (+6.8 to +7.9)    | +0.37 (+0.31 to +0.44) |
| any answer | how likely the state makes an answer    | +0.039 (+0.035 to +0.042) | +3.2 (+2.8 to +3.6)    | +0.44 (+0.39 to +0.50) |
| any answer | threat kinds, own army near, enemy seen | +0.060 (+0.055 to +0.065) | +6.4 (+6.0 to +6.9)    | +0.71 (+0.65 to +0.78) |
| send       | none (every moment)                     | +0.074 (+0.066 to +0.082) | +11.9 (+11.1 to +12.8) | +0.88 (+0.77 to +0.99) |
| send       | the exchange the state predicts         | +0.035 (+0.029 to +0.042) | +8.6 (+7.9 to +9.3)    | +0.43 (+0.34 to +0.52) |
| send       | how likely the state makes an answer    | +0.052 (+0.046 to +0.058) | +5.8 (+5.2 to +6.4)    | +0.64 (+0.55 to +0.72) |
| send       | threat kinds, own army near, enemy seen | +0.067 (+0.060 to +0.074) | +7.6 (+6.9 to +8.3)    | +0.85 (+0.75 to +0.95) |
| pull back  | none (every moment)                     | +0.054 (+0.047 to +0.062) | +7.0 (+6.3 to +7.7)    | +0.65 (+0.55 to +0.76) |
| pull back  | the exchange the state predicts         | +0.026 (+0.020 to +0.032) | +4.5 (+4.0 to +5.2)    | +0.32 (+0.23 to +0.41) |
| pull back  | how likely the state makes an answer    | +0.032 (+0.026 to +0.038) | +0.5 (-0.1 to +1.1)    | +0.40 (+0.31 to +0.49) |
| pull back  | threat kinds, own army near, enemy seen | +0.049 (+0.043 to +0.055) | +3.9 (+3.3 to +4.5)    | +0.57 (+0.47 to +0.67) |
| in place   | none (every moment)                     | +0.061 (+0.054 to +0.067) | +10.3 (+9.6 to +11.1)  | +0.66 (+0.56 to +0.75) |
| in place   | the exchange the state predicts         | +0.035 (+0.029 to +0.041) | +7.9 (+7.3 to +8.6)    | +0.36 (+0.28 to +0.44) |
| in place   | how likely the state makes an answer    | +0.033 (+0.027 to +0.038) | +2.7 (+2.2 to +3.4)    | +0.33 (+0.25 to +0.42) |
| in place   | threat kinds, own army near, enemy seen | +0.060 (+0.053 to +0.066) | +7.0 (+6.4 to +7.7)    | +0.70 (+0.60 to +0.79) |

Answered moments go better: by 0.06 of exchange and 10 points of fights won as
they are, and by 0.03 to 0.06 and 3 to 7 points among moments alike. This is
what players did, not a trial, and these confound it:

- **Players answer when they can win.** They see more than the 126 numbers:
  which units are which, the ground, what the allies are about to do, how the
  last fight here went. Strata on what the trees predict remove only what the
  trees found.
- **An answer marks attention.** A player who gives an order at a threat is
  looking at it and goes on to fight by hand, which the gesture of the moment
  does not hold. A pull back gains 0.03 to 0.05, about as much as a send (0.04
  to 0.07) and a move in place: three opposite orders with the same gain point
  at what they share, the player being there, not at what they do.
- **An answered moment is a fight already on.** Nothing at all is destroyed
  after 18% of the moments left alone and 5% of those with a send, and the
  share of fights won counts those as not won; that is most of the gain in
  fights won, which is why the exchange is the measure to read.
- **A moment is one of many of a fight.** The outcome from a moment on is also
  the outcome of the answers before it, which are in the state as units
  already there, and of those after it. The intervals resample whole games, so
  they allow for it; the differences do not.
- **The side's outcome is the allies' too.** 7 other players fight at the same
  threats.

So the gain of an answer is at most about 0.05 of exchange and probably much
less of it is the order's. Against a standard deviation of 0.49 that is why
the answer adds nothing to the prediction: with a quarter of the moments
answered, a gain of 0.05 is 0.2% of the variance, which is what the trees
found.

## Reproducing

```sh
uv run reason8 army outcomes                 # -> data/datasets/army_v4_outcomes/
uv run reason8 army prepare --targets all    # the samples of every gesture
uv run reason8 army outcome-scores --training-parts 24 \
    --kept data/scratch/outcome-scores --out outcome-scores.md
```

The numbers here are from the samples of every gesture of `army_v4` (18.1
million samples, 14.0 million moments) and its 2,986 games; that table is no
longer kept, and the commands above read the current one. The outcomes take 7
minutes with 2 processes, the scores an hour with 4 threads and under 8 GB: 24
of the 97 chunks of training samples are as many as fit in that, and the 23
fits are kept so that a stopped run goes on.
