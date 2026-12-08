# 0020. Fit the model first, then look for the cheapest cause of a failure

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

The bot can be changed along many lines at once: the games it learns from,
what the tables hold about them, what the library gives a model in the game,
what a model is trained to do, the shape of the network, and the rules around
the models. Any of them can be blamed for a game played badly, and they differ
widely in cost. An input is a column of a table and a few lines of the
library. A new part of the network, such as attention between entities or
memory across decisions, has to be written a second time by hand in the
library, which evaluates the models itself
([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)), and kept
equal to the trained one.

The cheap causes have been the real ones so far. The library gave the army
model enemies its tables never had: in one game four in ten of the mobile
enemies it remembered were units the team had seen destroyed, until it was
made to forget them
([`tables-of-format-8.md`](../research/tables-of-format-8.md#checking-the-games-inputs)).
A model that predicted players' orders better built less in the game
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)). In the scripted
scenarios the army model, which imitates what players' armies did, loses more
fighters for the same result
([`evaluation.md`](../reference/evaluation.md#scripted-scenarios)).
[Machine-learning terms](../reference/architecture.md#the-terms).

## Decision

Work on the bot starts from a **concrete failure seen in a game, a scripted
scenario or a comparison**, not from chasing small offline replay-accuracy
gains. Offline next-order accuracy has decoupled from in-game strength (three
seeds at 67.1%–67.2% spanned 38% to 88% of BARb's built metal at 20:00), so
scaling network width or training length solely to lower held-out imitation
loss is no longer the default first step.

For any measured in-game failure, check causes in this order and fix the
cheapest one that explains it:

1. **Execution bugs and train/play mismatches.** Check C++ command handling
   (governor, reaction delays, retreat, site search) and live-vs-training
   input parity (`bot check --state`) first.
2. **Missing inputs or state signals.** Check whether the model lacks key game
   information (factory queues, terrain/footprint context, threat summaries).
3. **Wrong training objective or loss weighting.** Check whether uniform
   imitation cross-entropy drowns out critical macro/defence orders or lacks
   outcome feedback
   ([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)).
4. **Network capacity or architecture.** Change the architecture (attention,
   memory, spatial encoders) when a specific representational bottleneck is
   identified.

Every change passes the four-tier fast-fail funnel from cheapest to dearest
([`machines.md`](../reference/machines.md#the-four-tier-fast-fail-evaluation-funnel)),
stopping at the first gate it fails: Tier 0 (fast dev training + 1-game
`bot check --state`), Tier 1 (scripted scenarios,
[ADR 0019](0019-check-fixed-situations-with-scripted-scenarios.md)), Tier 2
(12-game 10-minute screening), and Tier 3 (interleaved 20+20 confirmation).
Held-out replay accuracy ([ADR 0016](0016-evaluate-on-held-out-games.md)) is a
sanity check for pure imitation changes; **Stage 2 outcome-driven changes**
(value heads, loss reweighting, winner fine-tuning, reinforcement learning)
are **exempt** from requiring lower held-out replay loss because shifting
probability mass toward winning choices naturally raises imitation log-loss.

## Consequences

- Do not run full-dataset size or epoch sweeps purely to chase < 2-point
  held-out accuracy gains without a concrete in-game failure hypothesis.
- Outcome-driven changes (Stage 2) are judged in scenarios and games, not
  blocked on held-out imitation log-loss.
- Decision latency in the game is measured before any larger architecture
  plays; ONNX Runtime replaces hand-written C++ math so architecture changes
  no longer pay a double-implementation tax
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).
- Failures have to be seen to be worked on: what no game, scenario or
  comparison exercises (other maps, the sea, play past 20 minutes, a human
  opponent) is not improved by the order of causes until something measures
  it.
- Revisit when full-game win rate replaces fixed-minute economy as the primary
  development signal.
