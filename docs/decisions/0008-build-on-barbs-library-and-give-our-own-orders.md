# 0008. Build on BARb's library, give our own orders, replace it layer by layer

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

BARb, the AI that ships with BAR, already plays whole games: pathing,
placement, threat maps, production and army control
([`barb.md`](../research/barb.md)). A learned model that covers only part of
the game still needs something to play the rest. Apex replaced BARb's army
control with its own and lost to stock BARb twice before reverting
([`related-work.md`](../research/related-work.md)).

BARb decides through managers, one each for builders, factories, the economy
and the army. A manager keeps a list of tasks ("build this here", "assist
that", "reclaim around here"), hands its units to them, and reconsiders both
all the time by its own rules. The first models gave their orders as tasks of
these managers and left the place and the target to them
([ADR 0007](0007-play-trees-that-decide-each-builders-next-order.md)). That
did not hold past the opening: the managers were written for BARb's own plan.
For construction turrets and rezbots about 30% of the model's orders turned
into work, the bot had half of BARb's extractors at 15:00, and BARb took
builders off their orders ([`evaluation.md`](../reference/evaluation.md),
[`in-game.md`](../reference/in-game.md)).

The maintainer wants a bot of its own, not a BARb with a learned start.

## Decision

Reason8 keeps BARb's library as the body it plays through, and stops using its
managers for what our policy decides. For builders and factories our code
gives the engine's commands itself (build this at this place, repair this
unit, reclaim this wreck), as the policy decides them
([ADR 0006](0006-one-policy-decides-what-where-and-on-what.md)). The library's
helpers stay in use where they only answer questions: whether a site can be
built on, paths, the map's metal spots, what is visible.

Whatever no model decides yet stays with BARb's manager for it: the army and
unit micro at first. Each is replaced the same way when a model for it exists.
The bot never hands a layer back to BARb during a game.

## Consequences

- The bot can still finish a game while models cover only part of it.
- Our orders become work as given, and what the bot does can be read from its
  own commands instead of BARb's tasks.
- We own what the managers did silently for builders: retrying a blocked site,
  noticing a dead target, not sending two builders to the same job, stalling
  economy. Each has to be handled or learned.
- We depend on BARb's code for less, but still on its build: our library is a
  patched build of it
  ([ADR 0017](0017-ship-the-model-as-tables-in-a-barb-variant.md)).
- With the army still BARb's, the bot is not fully its own until fights have a
  model too.
