# Army models that answer threats

## Summary

**Deciding all open threats of a moment together, from inputs that hold only
what the team could know, gives an army model that beats every simple rule
offline and no longer passes units from one threat's answer to the next, but
the game results did not show an improvement. The experimental model `army_v2`
decided on events and on the clock: against stock BARb the bot built 37% of
BARb's metal at 20:00 with it and 32% without it from the same build, 91%
against 90% at 10:00, all within the intervals. Deciding at moments on the
clock alone did no better: 87% against 99% at 10:00 (the intervals apart) and
38% against 50% at 20:00. Deciding from its own orders only 5% of its unit
orders take a unit from another threat's answer (7% in the game), against 49%
(42%) for the model of single threats; but in the game it still answers more
threats than players and pulls back more, and the bot keeps fewer fighters.
Leaving the units BARb's manager defends with to BARb changes nothing
measurable, and so does deciding at events as well as on the clock: offline it
scores as well, and from its own orders it answers a little more often.**
[Machine-learning terms](../reference/architecture.md#the-terms).

What can be used:

- Measured on `army_v2`, built from the first 20 minutes of state format 7.
  The current table uses the same approach to
  [decision moments](../reference/army-dataset.md#moments).
- The churn measure of both rollouts: how many unit orders take a unit from
  another threat's answer, the thing answering together was meant to fix and
  does.
- Where it is weak: in the game it answers 61% of threats where players answer
  45%, and what its answers do to the fight is not in what it learns from.

## Why together

The [first army model](#answering-one-threat-at-a-time) decided each open
threat on its own, every 5 s from its first event. Threats overlap: one raid
hurts an extractor (an economy threat), a defence (a front threat) and shows
army near the base (a sighting) at once. In the game the same units were then
passed from answer to answer, with a new order each time. The army table
([`army-dataset.md`](../reference/army-dataset.md#moments)) measures how
often, in the 299 validation games, at moments on the clock alone (when a
threat opens and every 5 s):

| a team's moments                             | share |
| -------------------------------------------- | ----: |
| with one threat open                         | 53.5% |
| with two                                     | 28.1% |
| with three or more                           | 18.4% |
| with threats close enough to be joined (800) | 27.0% |
| after joining, with one threat               | 71.5% |
| after joining, with two                      | 24.1% |
| after joining, with three or more            |  4.4% |

Of the times a threat is open, 69% fall at a moment with another threat open,
and 38% are joined with another. The joined are mostly a front attack with a
sighting (13%), an economy raid with a front attack (12%), a massing army with
a sighting (8%) and a hurt commander with an economy raid (7%). Joining is
done at each moment, on the threats' latest events, rather than in the table's
threats: the events of one threat move, and two threats that meet for a while
are one presence only while they are close.

## Answering one threat at a time

The first network trained on `army_v1` (state format 7), with 414,776 weights.
It was evaluated every 5 s while each threat was open. On the 285 test games,
it predicted players' orders more closely than rules fitted to the same data:

| measure                                     | model         | rule          | rule                        |
| ------------------------------------------- | ------------- | ------------- | --------------------------- |
| whether to send: log-loss                   | 0.237         | 0.355         | by kind, enemy seen, time   |
| whether to send: AUC                        | 0.897         | 0.669         | by kind, enemy seen, time   |
| whether to send: precision / recall at 0.29 | 54.4% / 61.7% | never sends   |                             |
| which units: Jaccard                        | 72.4%         | 60.2%         | every unit                  |
| where: within 200 / 400                     | 46.2% / 77.8% | 23.3% / 53.6% | the threat's latest event   |
| when to pull back: within 10 s / 30 s       | 39.0% / 51.6% | 36.1% / 57.8% | the training median by kind |

Giving the model its own previous orders exposed how much the held-out scores
relied on seeing players already on their way. Across 11,617 threats, drawing
from its probabilities led to sends at 48.0% of threats, versus 45.8% for
players, with a median first send at 15 s versus 10 s. Picking its most likely
order led to sends at 8.8%. A threshold tuned to send as often as players
still sent to only 21.8% of threats, by sending repeatedly to the same ones.
This is the evidence for drawing orders in the game and for checking
successive decisions on the model's own orders.

In 10 games with `army_v1_converged` and the first neural policy, both with
the limits off, the bot's built metal at 4:00, 10:00, 15:00 and 20:00 was
101%, 90%, 68% and 37% of BARb's. The same build with the army model off
reached 101%, 92%, 71% and 44%. Every interval overlapped.

Training for 16 epochs instead of four barely improved the send score (0.2353
versus 0.2374 log-loss on test), though the validation loss was still falling
by about 0.001 per epoch. Leaving out the visible enemy, remembered enemy and
recently hurt units together changed offline scores little and reduced the
share of threats with a send by about 3 points when it decided from its own
orders.

## What was built

The design is
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)'s.
It was built and measured twice, with two definitions of when a team decides:
**clock only**, when a threat opens and every 5 s after while any is open; and
**events and clock**, when something happens as well as at regular intervals.
The experimental `army_v2` used events and clock. This section and the next
three describe and measure the clock-only model;
[Moments that follow events](#moments-that-follow-events) gives what events
changed.

```mermaid
flowchart LR
    moment["moment: open threats,<br/>joined within 800"]
    inputs["threats, entities near any,<br/>team vector"]
    what["answer"]
    threat["which threat"]
    units["units, none twice"]
    where["anchor, cell,<br/>command"]
    next["next gesture,<br/>at most 3"]

    moment --> inputs
    inputs --> what
    what -- "send, pull back,<br/>in place" --> threat
    threat --> units
    units --> where
    where --> next
    next --> what
    what -- "nothing" --> done["end of the moment"]
```

Moments
: A team decides when a threat opens and 5 s after its last moment while any
  is open, with a threat open by the events known at the frame (as the bot
  knows them). 620,096 moments in the validation games against 1,076,794
  points of single threats.

Gestures
: What the player did by hand before the next moment, in order: each army step
  that sends army to one of the open threats, pulls army near one away or
  moves army within one, with the units an earlier gesture of the moment took
  left out. Players give none at 65.7% of moments, one at 27.6%, two at 5.8%,
  three or more at 0.8%; the samples keep up to 3 and a "nothing more" after
  the last. Of the gestures, 34% are sends, 21% pull backs and 45% moves in
  place.

The samples
: One per gesture of a moment and one for "nothing more"
  (`reason8.army.samples`): 7,117,148 for training, 874,069 for validation and
  856,319 for test, 9.5 GB, for the moments on the clock alone. Each has the
  open threats as entities (place, kinds joined, members, age, events, the
  enemy and own army near), the moment's features (gestures before, threats
  joined and open), the team vector as before, and the entities nearest any
  open threat, placed relative to the most recent: the own army with each
  unit's current order, kept group and whether an earlier gesture of the
  moment gave it an order (that order is then its current one), the enemy in
  sight or radar, own units hurt, the remembered enemy and the allies' army.

The network
: The first model's (a network per entity, pooled, pointer heads, no memory),
  with the threats as a sixth group, a pointer at the threat a gesture
  answers, and the units' keys given their place against that threat: 499,809
  weights, 1.48 million multiply-adds a gesture. Trained as the first, for 8
  epochs (56 minutes on the RTX 4090 beside 7 game simulations); the answer's
  validation loss fell from 0.613 nats after half an epoch to 0.579, by under
  0.001 an epoch at the end.

What the team could know
: In `army_v1` an enemy on radar only had its true health, mobility and place
  in the inputs, and a sighting began when army entered radar, which the team
  cannot tell is army. Now a radar blip has no type, no health, counts as
  moving, and its place is off by radar's error. The state export does not
  record the error radar showed; it is drawn uniformly in a disc of 72 map
  units, the same for a unit for 15 s, which matches the bot's own blips in a
  game (off by a median of 50 map units from the export's places, the units in
  sight not at all). A sighting begins when enemy army enters sight. Still
  from the export: the count of radar blips within 1,200 of a threat (true
  places, a difference only at the edge of the circle).

## Scores on held-out games

On the 285 test games (ADR 0016), the clock-only model against rules fitted on
its training moments, with `reason8 army score`. Intervals are 95% from
resampling whole games.

Whether to answer
: The first gesture of 605,769 moments, 34.6% of them an answer (a send, pull
  back or move in place). Against the rates of each answer by the kinds of the
  open threats and how many there are (up to 3):

| model or rule           | answers: log-loss      | answers: AUC        | which answer (nats)    |
| ----------------------- | ---------------------- | ------------------- | ---------------------- |
| model                   | 0.3763 (0.3714–0.3807) | 0.900 (0.898–0.902) | 0.6152 (0.6058–0.6243) |
| rates by the kinds open | 0.6045 (0.5999–0.6090) | 0.668 (0.665–0.671) | 0.9581 (0.9464–0.9695) |

The model's most likely answer is the player's at 76.0% of moments; it is an
answer at 27.6% of moments, where players answer at 34.6%.

Whether to go on
: The 250,550 samples after a gesture, 81.6% of them "nothing more": a
  log-loss of 0.388 (0.381–0.396) against 0.475 (0.466–0.485) for the rate by
  the gestures before.

Which threat
: The 91,139 gestures at moments with more than one open threat, given the
  answer: the model's most likely threat is the player's for 90.6%
  (90.3–90.9), the most recent for 57.6% (57.0–58.1), the one nearest the base
  for 45.3% (44.3–46.1).

Which units and where
: The 255,672 gestures, given the answer and the threat: a Jaccard of 72.9%
  (72.5–73.4; precision 79.0%, recall 79.6%) against 53.9% (53.4–54.4) for
  every unit no earlier gesture took. Where, the most likely cell around the
  most likely anchor given the model's own units, is within 200 map units for
  42.2% (41.5–42.9) and within 400 for 71.9% (71.3–72.6), a median of 239,
  against 16.5% and 42.4% (a median of 462) for the threat's latest event.

These are not the first model's rows, so the two are not set side by side
here: they decide at other points and the first model's labels were the first
step about one threat. They are compared deciding from their own orders on the
same threats (below).

## Deciding from its own orders

`reason8 army rollout` decides every moment of the first 50 test games from
the model's own orders, as the bot does (`reason8.army.rollout`): the units'
current orders are the model's where it gave one, else the player's from
before the team's run of moments; places, hurt events, the threats and the
team vector stay the player's. A threat (as the table numbers them) is sent to
at a moment when a gesture sends army to the joined threat it is part of. The
first model, `army_v1_converged`, decided the same 12,592 threats from its own
orders with the same inputs, leaks removed (its samples, one per point of a
single threat, made from the army table's decision points with the code of
that model). Intervals are 95% from resampling whole games.

| 12,592 test threats, drawn        | players (moments) | clock only        | players (points)  | `army_v1_converged` |
| --------------------------------- | ----------------- | ----------------- | ----------------- | ------------------- |
| threats with a send               | 45.2% (43.6–46.9) | 41.5% (40.0–43.3) | 47.4% (45.8–49.2) | 48.6% (46.9–50.6)   |
| first send after (median, s)      | 10                | 15                | 10                | 15                  |
| sends per threat                  | 1.64              | 1.17              | 1.86              | 1.56                |
| of those, pulled back             | 40.1% (37.8–42.3) | 33.8% (31.9–35.6) | 49.0% (46.7–51.1) | 47.1% (45.3–48.6)   |
| unit orders from another's answer |                   | 5.4% (4.9–5.8)    |                   | 48.9% (47.4–50.3)   |

The players' answers are counted on each model's points: at moments a gesture
about a joined threat answers all its members, and the first model's points
take the first step about one threat in 5 s, so the two columns of players
differ. A unit order is from another threat's answer when the model had
ordered the unit for a threat outside the gesture's joined threat in the 30 s
before.

Threat by threat, the clock-only model sends to 7.1 points fewer threats than
the first model (−8.2 to −6.0) and 0.39 fewer times a threat (−0.43 to −0.35).
It sends to slightly fewer threats than players and pulls back fewer of them,
but it no longer moves the same units from one threat to the next: about one
unit order in twenty does that, against one in two. Taking the most likely
answer it sends to 5.8% of threats, from their first moment, as the first
model's most likely answer did (9.3%): drawing stays the way to decide.

## In the game

The bot with the clock-only model, against stock BARb as the first model was
measured ([`evaluation.md`](../reference/evaluation.md#the-army-model)):
Supreme Isthmus, seeds 1 to 5 from both sides, the neural policy deciding one
order at a time, the limits off, the same build with the AI option
`army_model` off and on, and on with BARb's defenders near a threat left to
BARb (an AI option of that build, removed since it made no difference). Built
metal against BARb's:

| built metal, limits off           | 4:00          | 10:00        | 15:00       | 20:00       |
| --------------------------------- | ------------- | ------------ | ----------- | ----------- |
| without the army model            | 101% (99–103) | 99% (97–103) | 80% (74–87) | 50% (42–57) |
| with clock only                   | 99% (95–103)  | 87% (81–94)  | 67% (54–80) | 38% (26–51) |
| clock only, BARb's defenders left | 100% (98–101) | 89% (86–92)  | 69% (64–75) | 39% (34–46) |

In the game it sends to 62% of threats (players, at the same moments in the
rollout: 45%), first after a median of 14 s, and pulls back 57% of those; 7.5%
of its 35,210 unit orders took a unit from another threat's answer, against
41.6% of the first model's 54,260 in its run. The bot keeps 1,825 of fighters'
value at 20:00 against 3,024 without the model, and loses as many extractors
and more at home. Leaving BARb's defenders near a threat to BARb (4,028 units
the model chose stayed with it) did as well as taking them.

## Moments that follow events

The moments above come when a threat opens and then every 5 s, so a team
learns only at the next tick that a raid killed something, that more enemy
army came into sight, or that the units it sent arrived. `army_v2` decides as
well at a new event of an open threat that tells more (enemy army sighted, a
unit or structure lost) and at an answering group's own events (its units
going idle, the first of them, which is how units arrive, or one of them lost,
within 2 minutes of the gesture), with the clock as the fallback and never
sooner than 1 s after the last moment
([`army-dataset.md`](../reference/army-dataset.md#moments)). The model is told
how long since the last moment. Everything else is as for clock only: the
samples (9,713,827 for training), the network, and 8 epochs of training (84
minutes).

In the validation games there are 43% more moments (886,260 against 620,096),
52% of them sooner than 5 s after the last and 26% a second after it, at the
end of a burst; players answer at 30.5% of them (34.3% with the clock alone),
and give 19% more gestures (a gesture of a moment after an event is often the
player's next order to the same units).

Offline, on its own rows of the 285 test games (866,165 moments), against the
same rules fitted on its training moments:

| measure                     | events and clock | rule  | clock only (its rows) | rule  |
| --------------------------- | ---------------- | ----- | --------------------- | ----- |
| whether to answer: log-loss | 0.403            | 0.594 | 0.376                 | 0.605 |
| whether to answer: AUC      | 0.874            | 0.631 | 0.900                 | 0.668 |
| which answer (nats)         | 0.608            | 0.907 | 0.615                 | 0.958 |
| whether to go on: log-loss  | 0.321            | 0.383 | 0.388                 | 0.475 |
| which threat: right         | 91.1%            | 58.4% | 90.6%                 | 57.6% |
| which units: Jaccard        | 75.3%            | 54.6% | 72.9%                 | 53.9% |
| where: within 400           | 74.5%            | 42.0% | 71.9%                 | 42.4% |

The rows differ, so the two models' columns are not a paired comparison: a
moment a second after an event is harder to call answered or not (the rule
loses as much), while the units and places of its gestures are easier.

Deciding from its own orders on the same test threats (12,590), drawn:

| 12,590 test threats, drawn        | players (moments) | events and clock  | clock only        |
| --------------------------------- | ----------------- | ----------------- | ----------------- |
| threats with a send               | 46.5% (45.0–48.1) | 42.7% (41.2–44.8) | 41.5% (40.0–43.3) |
| first send after (median, s)      | 11.3              | 15.8              | 15                |
| sends per threat                  | 2.14              | 1.40              | 1.17              |
| of those, pulled back             | 42.7% (40.2–44.9) | 36.8% (34.7–38.8) | 33.8% (31.9–35.6) |
| unit orders from another's answer |                   | 5.2% (4.8–5.6)    | 5.4% (4.9–5.8)    |

Threat by threat it sends to 1.2 points more threats than clock only (+0.3 to
+2.1) and 0.23 more times a threat (+0.19 to +0.28): it decides more often and
answers a little more, but no sooner, since it rarely answers at the first
moment of a threat.

In the game, with the same build and the same setup, the bot built 100%, 91%,
70% and 37% of BARb's metal at 4, 10, 15 and 20 minutes with events and clock
and 101%, 90%, 63% and 32% without it: all within the intervals
([`evaluation.md`](../reference/evaluation.md#the-army-model)). The team
decided at 53% more moments than with clock only (18,212 against 11,936) and
gave 39% more gestures and 80% more unit orders; it sent to 61% of threats,
first after a median of 13 s against 14, and 6.9% of its unit orders took a
unit from another threat's answer. The run without the model from this build
ended 18 points below the one from the first build at 20:00 (32% against 50%),
so the game cannot tell apart differences of that size between the two
definitions of moments.

## What this does not show

Radar's true error
: The places of radar blips in training carry an error drawn to match how far
  the game's are off, not the error the player saw at that moment, which the
  state export does not record.

Training noise
: The model was trained once. The first model's ablations suggest that
  retraining moves its offline scores by about half a point.

Pull backs after a threat closes
: As before, the model decides only while a threat is open; BARb's manager has
  the units again once it closes.

The rollout's units
: They stay where the player's were. How the bot's army moves, and what that
  does to the threats that come, only the game shows.
