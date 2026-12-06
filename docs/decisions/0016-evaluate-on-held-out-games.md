# 0016. Evaluate on held-out games, split by match, one step per decision

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Models of players' orders are compared all the time: counting baselines and
neural networks. The comparison only means something if every model is scored
the same way, on the same games, with the noise known. It is a development
measure that picks which models are worth playing; whether the bot succeeds is
measured in the game
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)).

What shapes the protocol:

- The players of one game are not independent: they share a game version and a
  lobby and react to each other. Replays are downloaded in a fixed random
  order and parsed over days
  ([ADR 0010](0010-download-and-store-the-data.md)), so the data is built many
  times from a growing part of the slice.
- About half of the build orders repeat the order before them in the same
  frame: one drag places a line of buildings. Predicting the 20th wind turbine
  of a drag from the 19th says nothing about decisions; on raw orders the
  faction trigram scores 60% top-1, on steps 43%
  ([`results.md`](../results.md)).
- Quick runs of clicks are the same thing spread over a few frames: five
  clicks on a factory's unit icon a tenth of a second apart are five orders.
  Factory orders have a sharp edge after 6 frames (0.2 s): up to it the next
  order is nearly always another click on the same icon
  ([`openings-dataset.md`](../reference/openings-dataset.md#quick-runs-of-clicks)).
- Accuracy alone hides how sure a model is, and a bot that samples from a
  model needs calibrated probabilities.
  [Machine-learning terms](../reference/architecture.md#the-terms).

## Decision

**Split by match.** Games are split as a whole into train (80%), validation
(10%) and test (10%) by their match id alone: the first 8 bytes of
`sha256("reason8-openings-split/<match id>")` as a number, modulo 100. The
opening dataset writes the lists of match ids next to it, and every later
table (the decision table) takes the split from there.

**One step per decision.** A model predicts the answer of the next step. An
order that adds the same unit, or gives the same job, as the order before it
at most 6 frames (0.2 s) later is part of that order's step; a drag is one
step, and runs chain. The rule is `step_starts()` in
`reason8.openings.dataset`, used by every model, the evaluation and the
decision table.

**Scoring.** Top-1 and top-3 accuracy and log-loss in nats. A model gives
every answer a probability above zero, including an "unknown" one; ties with
the true answer rank above it. The builders' models are scored on the steps of
the decision table
([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)) with
the mask of the answers the builder can carry out, as in the game; the
counting baselines on the first 30 steps of every opening (`reason8 baseline`,
`reason8.models.evaluate`).

**Noise and selection.** 95% intervals come from 1,000 bootstrap draws of
whole games; differences between two models are paired. Models are compared
and chosen on validation; the test split is scored once per reported model,
and those are the numbers in [`results.md`](../results.md). Results are broken
down by step or game minute, map, faction, opening era and position.

## Consequences

- The players of one game stay together, and a game's split never changes as
  more replays are parsed, so later models are compared on the same held-out
  games.
- The split is not by time, so validation and test have the same mix of game
  versions as training; accuracy after a new patch is measured separately
  ([ADR 0009](0009-choose-the-games-to-learn-from.md)).
- Drags and runs of clicks no longer inflate accuracy (the rule removes 13% of
  the steps of the openings' training split). How many orders a step holds is
  not predicted.
- Rosetta has about 1,100 games, so about 110 in each held-out split, and
  results there have wide intervals.
- The baselines set the bar: on the openings, repeating the last unit is right
  for 32% of steps, and on the decision table the best n-gram scores 50.8%
  top-1 against 62.7% for the first neural policy
  ([`neural-policy.md`](../research/neural-policy.md#the-answer)).
- A model that predicts better here can still play worse: the whole-game model
  is the evidence. That is why the game decides.
