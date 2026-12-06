# 0006. One network decides building and the army

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

A player decides what to build, where and on what at once, sees the map, and
answers what the enemy does with the army they have. None of it follows from
their previous orders alone: queues depend on the resources and the wind of
the game, a building's place matters as much as what it is, and after first
contact orders answer raids and losses.

The first model the bot played, trees over the team's totals
([ADR 0007](0007-play-trees-that-decide-each-builders-next-order.md)),
answered only what an idle builder does next. It saw no positions and no
single unit, wreck or metal spot, and could point at none; where to build and
what to work on were left to a stand-in, and the bot ended at 39% of BARb's
built metal at 20:00
([`whole-game-model.md`](../research/whole-game-model.md)).

The army was BARb's. Against stock BARb the bot builds about what BARb builds
and then loses it ([`evaluation.md`](../reference/evaluation.md)): BARb's
military manager keeps a group at home until it matches the strongest enemy
group, and the bot's extractors die undefended. What players do about the
enemy is measured in
[`answering-the-enemy.md`](../research/answering-the-enemy.md): half of all
orders go to the army, most are moves to a place with a few units, and after
an attack on the front 52% of players send army within 15 s. Threats overlap,
and a model that answered each on its own passed the same units from answer to
answer
([`answering-threats-together.md`](../research/answering-threats-together.md)).

Two networks were built, one for builders and factories and one for the army,
trained apart on tables of their own. That made each easy to train, test and
switch off, at three costs:

- **Neither knows what the other does.** Builders are sent to ground the army
  has not secured, and the army does not protect what was just built.
- **Each learns to read the game from scratch**, from its own samples.
- **Everything is built twice in the library**: two sets of inputs gathered
  from the live game, each of which has to equal its training data
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).

AlphaStar read the state with one network and decided every kind of action
from heads on top of it
([`replay-learning.md`](../research/replay-learning.md)).

Team games are where the bot is wanted and where the data is: Large Team (8
against 8) is the biggest queue, one game holds 16 players' decisions, and on
popular team maps each start position has an established opening meta
([`maps/`](../research/maps/README.md)).

## Decision

One neural network decides for the bot. Its body reads the game as a player's
side has it, and separate heads on it decide the builders' and factories'
orders and the army's answers to threats. It is trained first to predict what
players did in the re-simulated games, then improved from the bot's own games
([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)). Our
library evaluates it in the game and gives the commands itself
([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)). It is
learned and played in team games first, as one player of a team; PvE modes and
free-for-all games are out of scope for now.

**Today the two heads are still two networks**, each with a body of its own.
They become one when the body is rewritten for attention between entities
([ADR 0020](0020-look-for-the-cheapest-cause-before-changing-the-model.md)):
one set of inputs in the library, the heads trained together.

### What it reads

The team's economy and game time; the team's own and allied units and
structures one by one with type, place and state; the map's metal spots and
reclaimable features; and what the team can see or remembers of the enemy
([ADR 0012](0012-re-simulate-replays-headlessly-for-game-state.md)). Only what
the team could know: a unit on radar only has no type and lies where radar
shows it, and a remembered enemy structure is forgotten once the team sees its
place again after it was destroyed.

### The builders' head

For a builder or factory that needs an order it decides, together:

- **what**: a unit or structure to build, or a job (assist, repair, reclaim,
  resurrect), or to wait;
- **on what**: for a job, the unit, structure under construction or wreck,
  chosen among the ones that exist; for an extractor, the metal spot;
- **where**: for any other structure, a pointer at something that exists (the
  builder, the previous order of the batch, a unit, a metal spot), then a cell
  of a grid around it, then a facing. There is no grid over the map.

It is consulted once per step ([ADR 0016](0016-evaluate-on-held-out-games.md))
and decides the orders of a batch one after the other until a stop answer. It
also answers the enemy with the answers it has: defences where units were
hurt, repairs, and moving builders out of danger.

It can be told which strategy it plays, a summary of a human game's choices,
so that the choices of one game belong together. The bot plays it trained
without that summary: it adds nothing measurable to predicting orders, and how
to summarise a strategy so that it does is not settled
([`neural-policy.md`](../research/neural-policy.md)).

### The army head

It answers threats, and BARb's military manager keeps everything else. It is
off by default, behind the AI option `army_model`: trained by imitation it
does not command the army as well as BARb's manager does. It is to learn from
the bot's own games, by what its answers win and lose.

- **What it decides:** for all the threats open to the player together (an
  attack on the front, a raid on the economy, a hurt commander, an enemy seen
  near the base, army hurt away from home), which of the player's army units
  go where, and when to pull them back. Doing nothing is one of its answers.
- **What it does not decide:** scouting, attacking the enemy, orders to single
  units in a fight, and who to fight. Those stay with BARb's manager until
  they are decided here.
- **It decides at moments**, while any threat is open: when something happens
  (a threat opening, a new event of an open threat that tells more than that
  it goes on, an answering group arriving or losing a unit), and 5 s after the
  last moment otherwise, no sooner than 1 s after it. Open threats within 800
  map units of each other are one threat to answer. The army table and the
  library define moments the same way.
- **One decision is a player's gesture**, the action of
  [ADR 0004](0004-play-under-human-like-limits.md): what to do (send army to a
  threat, pull army back, move army already there, another order, nothing),
  which threat, which units, then where (a pointer at an anchor plus a cell
  around it) and move or attack-move. A moment has at most 3 gestures.
- **It learns from what players did by hand** (clicks and formation moves),
  not what widgets ordered and not the gestures that only pass by a threat
  ([`army-dataset.md`](../reference/army-dataset.md#the-samples-and-their-targets)).
- **In the game the first choice is drawn** from its probabilities; the
  threat, the units and the place are the most likely ones. A gesture's units
  stay with its threat until a gesture moves them and go back to BARb's
  manager when the threat closes. It may take the units BARb's manager has
  defending near the threat.

## Consequences

- The samples of builders' orders and of army moments have to describe the
  state the same way, so that one body can read both
  ([ADR 0015](0015-learn-from-orders-joined-with-the-state-before-them.md)).
- A head can be switched off in the game: BARb's army plays while the army
  head does not command as well as it does.
- A change to the body is checked on both heads: prediction on held-out games
  for each, and the comparison in the game. Its cost per decision is measured
  before it plays.
- More re-simulated games become useful: a network that reads single units is
  not limited as the trees were, and games can be re-simulated in bulk
  ([ADR 0013](0013-re-simulate-in-bulk-on-spot-instances.md)).
- **An order needs what the builders' head does not say.** Its answer has no
  count, so a factory order makes as many units as players' orders of that
  unit type make; a structure with no site near its place goes to the nearest
  place where it can stand
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).
- **Where the builders' head stands.** On held-out games it predicts the next
  order a little better than the trees and the targets of jobs and spots of
  extractors far better than the nearest candidate
  ([`results.md`](../results.md),
  [`neural-policy.md`](../research/neural-policy.md)). In the game, deciding
  one order at a time, it plays as well as the trees or better
  ([`evaluation.md`](../reference/evaluation.md#orders-carried-out-as-a-players),
  [`policy-on-whole-games.md`](../research/policy-on-whole-games.md)). It
  builds an economy with few extractors and loses its front positions once
  BARb's army comes.
- **Where the army head stands.** On held-out games it beats simple rules at
  whether to answer, which threat, which units and where
  ([`answering-threats-together.md`](../research/answering-threats-together.md)).
  In the game it does not help, and in scripted scenarios it loses more
  fighters than BARb's own army
  ([`evaluation.md`](../reference/evaluation.md#the-army-model),
  [`army-targets.md`](../research/army-targets.md)). A player's send is a
  plain move after which the player fights by hand; the bot gives the move and
  nothing after it. How players' fights went does not add what imitation
  lacks: the outcome is explained to 12% by what the model is shown and to 0.2
  points more by the player's answer
  ([`army-outcomes.md`](../research/army-outcomes.md)). Rules on top (holding
  an answer, keeping scouts out, refusing a send at a stronger enemy) did not
  close the gap and are not in the code.
- The army head cannot pull back units after a threat closes: BARb's manager
  has them again by then.
- Separate models coordinated by a strategist above them are not built. Which
  areas to hold, attacking, scouting and team play (answering help requests,
  following a captain) come as further heads or inputs of this network.
- Revisit if training the heads together makes either predict worse on
  held-out games than it does alone.
