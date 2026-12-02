# 0021. Look for the cheapest cause of a failure before changing the model

- **Status:** Accepted
- **Date:** 2026-12-02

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
made to forget them ([`in-game.md`](../reference/in-game.md)). A model that
predicted players' orders better built less in the game
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)). In the scripted
scenarios the army model, which imitates what players' armies did, loses more
fighters for the same result
([`evaluation.md`](../reference/evaluation.md#scripted-scenarios)).

## Decision

Work on the bot starts from a failure seen in a game, a scripted scenario or a
comparison, not from a technique. For a failure, the causes are looked for in
this order, and the first that explains it is fixed first:

1. **The inputs in the game differ from the inputs in training.** `bot check`
   measures it.
2. **The model lacks the information.** Nothing in its inputs tells it what it
   would need to know.
3. **The model is trained to do the wrong thing.** Players do it badly on
   average, or the right answer depends on how it ended, which imitation does
   not see
   ([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)).
4. **The network cannot represent the answer.** Only here are a larger
   network, attention between entities or memory across decisions considered.

A change then passes the checks from the cheapest to the dearest, and stops at
the first it fails: prediction on held-out games
([ADR 0016](0016-evaluate-on-held-out-games.md)), which can reject a change
but not accept it; the scripted scenarios
([ADR 0020](0020-check-fixed-situations-with-scripted-scenarios.md)); and the
20-game comparison, which decides.

## Consequences

- A proposal to change the network names the failure it answers and why the
  first three causes do not explain it.
- A part of the network that does not improve prediction on held-out games is
  not written into the library.
- Failures have to be seen to be worked on: what no game, scenario or
  comparison exercises (other maps, the sea, play past 20 minutes, a human
  opponent) is not improved by this rule until something measures it.
- Revisit when a failure stays after the first three causes are ruled out more
  than once, which would say the network is the limit.
