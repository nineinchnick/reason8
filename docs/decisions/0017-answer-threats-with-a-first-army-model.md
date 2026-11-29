# 0017. Answer threats with a first army model

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

The bot decides its builders' and factories' orders itself
([ADR 0006](0006-one-policy-decides-what-where-and-on-what.md),
[ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)); its army
is commanded by BARb's military manager. Against stock BARb the bot builds
about what BARb builds and then loses it
([`evaluation.md`](../reference/evaluation.md)): BARb's manager keeps a group
at home until it matches the strongest enemy group, which a smaller army
rarely does, and the bot's extractors die undefended. The roadmap puts
reacting to the enemy and winning fights before learning to win by playing
([`README.md`](../../README.md#roadmap)).

What players do is measured in
[`answering-the-enemy.md`](../research/answering-the-enemy.md). Half of all
player orders go to the army; 87% of those are moves, 89% point at a place,
and a clicked order moves a median of 4 units. A player meets about 14 threats
a game and answers them: after an attack on the front 52% send army within 15
s, against 22% at a quiet moment, and the first clicked answer comes after a
median of 4.5 s. Who wins a fight cannot be told from what is known before it
(an AUC of 0.64), and orders to single units are rare.

## Decision

The first army model answers threats, and BARb's military manager keeps
everything else:

- **What it decides:** for a threat to the player (an attack on the front, a
  raid on the economy, a hurt commander, an enemy seen near the base, army
  hurt away from home), whether to answer, which group of army units to send,
  where, and when to pull them back. Doing nothing is one of its answers.
- **What it does not decide:** scouting, attacking the enemy, orders to single
  units in a fight, and who to fight. Those stay with BARb's manager until
  they have a model.
- **One decision is a player's gesture** with its held-button repeats folded
  in, the action of [ADR 0004](0004-play-under-human-like-limits.md). The
  group is a set of the player's own army units, and the place is pointed at
  as something that exists (a hurt unit or structure, the enemy seen, the
  previous order's place) plus an offset, as the builders' policy points at
  places.
- **It learns from players' answers** in the re-simulated games, scored on
  held-out games ([ADR 0016](0016-evaluate-on-held-out-games.md)) against the
  simple rules, and in the game by whether the bot keeps what it builds.
- **The builders' and factories' policy answers too**, with the answers it
  has: defences where units were hurt and the enemy was seen, repairs, and
  moving the commander and builders out of danger.

## Consequences

- It learns from the army table
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)),
  and is consulted every 5 s while a threat is open. Players do nothing at 47%
  of those points and send army at 13%, twice the rate of a quiet moment.
- The rules it has to beat are weak at whether to send (an AUC of 0.67, never
  confident enough to send) and when to pull back, and fair at which units
  (sending every army unit matches 60% of the players' choice) and where (the
  threat's latest event is within 400 map units for 54% of sends)
  ([`army-baselines.md`](../research/army-baselines.md)).
- The library needs to take units from BARb's military manager for the time of
  an answer and hand them back, as it does for builders, and to count these
  commands in the action budget.
- The army model's actions come out of the same budget as the builders': a
  reaction delay for threats is drawn from players' times, by kind of threat
  and skill.
- The state of the re-simulated games limits what can be learned: hits are
  recorded once per unit and enemy team, structures' health not at all, and
  nothing after minute 20. A richer export is tried on a sample of games
  before all are re-simulated.
- Revisit when the bot holds its expansions against stock BARb: the next parts
  of the army (attacking, scouting, fights) then need their own decision.
