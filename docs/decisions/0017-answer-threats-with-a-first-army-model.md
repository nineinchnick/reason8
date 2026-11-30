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
  in, the action of [ADR 0004](0004-play-under-human-like-limits.md): what to
  do (send army to the threat, pull army back, move army already there,
  another order, nothing; the bot treats "another order" as nothing), then
  which of the player's own army units, one yes or no per unit, then where,
  then move or attack-move. Where is a pointer at an anchor (the threat's
  latest event, the player's base, the chosen units' middle, the middle of
  their current orders, an own unit or structure hurt, an enemy seen or
  remembered) plus a cell of a 16 × 16 grid of 64 map units around it, as the
  builders' policy points at places.
- **What it is shown:** the threat, the team's vector as the builders' policy
  has it, skill among it, and as single entities the own army with each unit's
  current order, the enemy in sight or radar, own units hurt in the last 30 s,
  the remembered enemy and the allies' army, placed relative to the threat and
  to the base. It has the builders' policy's building blocks (a network per
  entity, pooling, pointer heads, no memory), so that the library's evaluator
  serves both.
- **It learns from players' answers** in the re-simulated games: what they did
  by hand (clicks and formation moves), not what widgets ordered. It is scored
  on held-out games ([ADR 0016](0016-evaluate-on-held-out-games.md)) against
  the simple rules, and in the game by whether the bot keeps what it builds.
- **In the game its answer is drawn** from its probabilities, as the library
  draws the builders' answers; the units, the anchor and the cell are the most
  likely ones. Of the three ways measured from its own orders (drawn, the most
  likely, a send above a threshold), drawing is the one that sends to about as
  many threats as players and pulls back about as often.
- **The builders' and factories' policy answers too**, with the answers it
  has: defences where units were hurt and the enemy was seen, repairs, and
  moving the commander and builders out of danger.

## Consequences

- It learns from the army table
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)),
  and is consulted every 5 s while a threat is open. Players do nothing at 47%
  of those points and send army at 13%, twice the rate of a quiet moment.
- On held-out games it beats every rule
  ([`army-model.md`](../research/army-model.md)): whether to send at a
  log-loss of 0.237 against 0.355 (AUC 0.90 against 0.67), which units at a
  Jaccard of 72% against 60% for every unit, where at 78% within 400 map units
  against 54% for the threat's latest event, and when to pull back at 39%
  within 10 s against 36% for the median by kind
  ([`army-baselines.md`](../research/army-baselines.md)). Training it four
  times longer moves these by a few tenths.
- The enemy seen, the remembered enemy and the hurt units each add nothing
  measurable, and together nothing offline either: the threat's own features
  (its events and the enemy seen near it) carry the same, and only leaving out
  both costs, a little. A model without the three groups (325,528 weights
  against 414,776) sends about 3% less often when it decides from its own
  orders.
- Those scores show the player's own earlier orders. Deciding from its own,
  its most likely answer sends to 9% of threats where players send to 46%, and
  a threshold tuned to send at as many points as players to 22%, sending again
  and again to the same threats; drawn, it sends to 48%, first after a median
  of 15 s against 10 s, and pulls back 47% of them against 52%. Only a game
  can tell how much of the offline lead remains.
- It cannot pull back units after a threat closes (15% of pull backs come
  later): BARb's military manager has them again by then.
- In the game the library sees the threats and builds the inputs as the army
  table does, from what the team sees
  ([`in-game.md`](../reference/in-game.md#answering-threats)); it takes an
  answer's units from BARb's military manager into a task BARb's managers
  leave alone, gives them their order in one frame through the governor (one
  action of the same budget as the builders'), and hands them back when the
  threat closes, at most 2 minutes after it began. The first answer to a
  threat waits for a reaction delay drawn from players' times, by kind of
  threat and skill. The AI option `army_model` turns it off, and it is off by
  default.
- Measured in the game it does not help: against stock BARb, with the neural
  policy deciding one order at a time and the limits off, the bot kept 37% of
  BARb's built metal at 20:00 with the army model and 44% without (intervals
  overlapping), lost as many extractors and more at home. It sends to 69% of
  threats (players 46%), first after a median of 10 s (players 10 s), and
  pulls back 64% of those (players 52%)
  ([`evaluation.md`](../reference/evaluation.md#the-army-model)). Revisit with
  the next army model, or once threats are answered together rather than one
  by one.
- The state of the re-simulated games limits what can be learned: hits are
  recorded once per unit and enemy team, structures' health not at all, and
  nothing after minute 20. A richer export is tried on a sample of games
  before all are re-simulated.
- Revisit when the bot holds its expansions against stock BARb: the next parts
  of the army (attacking, scouting, fights) then need their own decision.
