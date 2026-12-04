# 0017. Answer threats with a first army model

- **Status:** Accepted
- **Date:** 2026-12-04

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

Threats overlap: one raid hurts an extractor, a defence and shows army near
the base at once. At 46% of the moments a player decides at, more than one
threat is open, and at 27% some lie within 800 map units of each other
([`answering-threats-together.md`](../research/answering-threats-together.md)).
A first model that decided each threat on its own passed the same units from
answer to answer: deciding from its own orders, 49% of its unit orders took a
unit from another threat's answer.

## Decision

An army model answers threats, and BARb's military manager keeps everything
else. The model is trained by imitation of players and is off by default: it
does not command the army as well as BARb's manager does, and no more is to be
gained by tuning it or by rules on top of it. The army is to be learned from
the bot's own games, by what its answers win and lose. What the model is:

- **What it decides:** for all the threats open to the player (an attack on
  the front, a raid on the economy, a hurt commander, an enemy seen near the
  base, army hurt away from home) together, which groups of the player's army
  units go where, and when to pull them back. Doing nothing is one of its
  answers.
- **What it does not decide:** scouting, attacking the enemy, orders to single
  units in a fight, and who to fight. Those stay with BARb's manager until
  they have a model.
- **It decides at moments**, while any threat is open: when something happens,
  and 5 s after the last moment otherwise. What happens is a threat opening; a
  new event of an open threat that tells more than that it goes on (enemy army
  sighted, a unit or structure lost); and an answering group's own event (the
  units of a gesture going idle, the first of them, as units do when they
  arrive, or one of them lost, within 2 minutes of the gesture). A moment
  comes no sooner than 1 s after the last, so a burst of events is one moment
  and the team decides at most once a second; a gesture costs an action of the
  budget of ADR 0004, a moment that answers nothing costs none. The army table
  and the library define them the same way. Open threats whose latest events
  lie within 800 map units of each other (linked one to the next) are one
  enemy presence, one threat to answer: an order within 800 of one is about
  the other too. They are joined at each moment, not in the table's threats,
  since threats move apart and together.
- **One decision is a player's gesture** with its held-button repeats folded
  in, the action of [ADR 0004](0004-play-under-human-like-limits.md). A
  moment's answer is a few gestures, one after the other: what to do (send
  army to a threat, pull army back, move army already there, another order,
  nothing; another order and nothing end the moment), which of the open
  threats, which of the player's own army units, one yes or no per unit, none
  that an earlier gesture of the moment took, then where and move or
  attack-move. Where is a pointer at an anchor (the threat's latest event, the
  player's base, the chosen units' middle, the middle of their current orders,
  an own unit or structure hurt, an enemy seen or remembered) plus a cell of a
  16 × 16 grid of 64 map units around it. A moment has at most 3 gestures
  (players give more at 0.8% of moments).
- **What it is shown** is what the team could know at the moment: the open
  threats, the team's vector as the builders' policy has it, skill among it,
  and as single entities, nearest any of the threats, the own army with each
  unit's current order and whether a gesture of the moment gave it, the enemy
  in sight or radar, own units hurt in the last 30 s, the remembered enemy and
  the allies' army. A unit on radar only has no type, no health, is taken to
  move, and lies where radar shows it; a sighting begins when army enters
  sight. Units are where they were in the last second, with their health, and
  a remembered enemy structure is forgotten once the team sees its place again
  after it was destroyed. Where the state export holds more than the team saw
  and cannot say what it saw, the inputs take the error radar makes rather
  than the truth. It has the builders' policy's building blocks (a network per
  entity, pooling, pointer heads, no memory), so that the library's evaluator
  serves both.
- **It learns from players' gestures** in the re-simulated games: what they
  did by hand (clicks and formation moves), not what widgets ordered, and not
  the gestures that only pass by a threat: those of scouts alone, and the
  sends whose units are ordered away within 20 s
  ([`army-dataset.md`](../reference/army-dataset.md#the-samples-and-their-targets)).
  It is scored on held-out games
  ([ADR 0016](0016-evaluate-on-held-out-games.md)) against simple rules and
  against the first army model, which decided one threat at a time, and in the
  game by whether the bot keeps what it builds.
- **In the game its answer is drawn** from its probabilities, as the library
  draws the builders' answers; the threat, the units, the anchor and the cell
  are the most likely ones. A gesture's units stay with its threat until a
  gesture moves them, and go back to BARb's manager when the threat closes (to
  an open threat joined with it, if there is one).
- **It may take the units BARb's manager has defending near the threat**:
  leaving them to BARb was measured and did no better.
- **The builders' and factories' policy answers too**, with the answers it
  has: defences where units were hurt and the enemy was seen, repairs, and
  moving the commander and builders out of danger.

## Consequences

- It learned from the army table
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md),
  `army_v2`): 8.9 million moments of the first 20 minutes of the games, of
  which players answer 31%, an eighth of those with more than one gesture. The
  next one learns from `army_v4`, the whole games of state format 8, whose
  threats also record what each side lost, killed and damaged there, as the
  bot's are measured in the game, for learning from results.
- On held-out games it beats the rules
  ([`answering-threats-together.md`](../research/answering-threats-together.md)):
  whether to answer at a moment at a log-loss of 0.403 against 0.594 (AUC 0.87
  against 0.63), the threat a gesture answers right for 91% against 58% for
  the most recent, which units at a Jaccard of 75% against 55% for every free
  unit, and where at 75% within 400 map units against 42% for the threat's
  latest event.
- Deciding from its own orders on 12,590 test threats, drawn, it sends to 43%
  of threats (players 47%), first after a median of 16 s, and pulls back 37%
  of them; 5% of its unit orders take a unit from another threat's answer,
  against 49% for the first army model, which decided each threat on its own.
- Measured in the game it does not help: against stock BARb, with the neural
  policy deciding one order at a time and the limits off, the bot kept 100% of
  BARb's built metal at 4:00, 91% at 10:00, 70% at 15:00 and 37% at 20:00 with
  it, against 101%, 90%, 63% and 32% without it from the same build, all
  within the intervals
  ([`evaluation.md`](../reference/evaluation.md#the-army-model)). Its units
  rarely go from answer to answer (7% of its unit orders, against 42% for the
  first model in its run), but it answers more threats than players (61%
  against 45%) and pulls back more, and the bot keeps fewer fighters. The AI
  option `army_model` turns it on; it is off by default.
- In scripted scenarios it loses more fighters than BARb's own army. Trained
  on every gesture it lost 22 a game in a push on the bot's front, where
  BARb's army lost 4, more than half of them scouts it had learned to send
  from scouts passing by. Trained on the cleaned targets it lost 13, and was
  level with BARb's army in a raid and with the commander in danger, within
  the intervals of 10 games
  ([`army-targets.md`](../research/army-targets.md)).
- Imitation does not reach BARb's army in a push. A player's send is a plain
  move, 90% of them, and the player then fights with the units by hand; the
  bot gives the move and nothing after it. Showing the model its own last
  answers did not change that (players turn a unit round at 19% of their unit
  orders, a drawn model at 20% to 23%), nor did moving in place in formation,
  nor rules that hold an answer, keep scouts out and refuse a send at a
  stronger enemy: those lost 10 in the push. None of these is in the code.
- How players' fights went does not add what imitation lacks. The outcome of
  the fight after a moment, the metal the side destroyed and lost at the open
  threats, is explained to 12% by what the model is shown and to 0.2 points
  more by the player's answer, so weighting players' answers by it would
  reward their states ([`army-outcomes.md`](../research/army-outcomes.md)).
- Moments on the clock alone (a threat opening and every 5 s) were measured
  first, with the same model otherwise: offline as good on their own rows;
  from its own orders 1.2 points fewer threats sent to; in the game 99%, 87%,
  67% and 38% against 101%, 99%, 80% and 50% without the model from that
  build, lower at 10:00 beyond the intervals. Deciding at events as well is
  the maintainer's choice, and keeps a team from waiting up to 5 s to see what
  a raid did; the two runs without the model differed by 18 points at 20:00,
  more than any difference between the definitions. Leaving BARb's defenders
  to BARb did no better (89% at 10:00, 39% at 20:00 on the clock alone).
- It cannot pull back units after a threat closes: BARb's military manager has
  them again by then.
- What the team could not know is left out where the state export allows, and
  drawn where it does not: radar's error on a blip's place, as large as the
  game's, which state format 8 does not record either. A model trained on
  `army_v4` sees places each second and structures' health, and no longer an
  enemy structure destroyed out of sight once the team has seen its place
  again; the bot's library gives a model of that format the same
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).
- The model stays as the starting point and the comparison for a model that
  learns from the bot's own games. Revisit this record when such a model is
  decided on: what it decides, what it is rewarded for, and the next parts of
  the army (attacking, scouting, fights) then need their own decision.
