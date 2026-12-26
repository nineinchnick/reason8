# 0006. One network decides building and the army

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

A player decides what to build, where and on what at once, sees the map, and
answers what the enemy does with the army they have. None of it follows from
their previous orders alone: queues depend on the resources and the wind of
the game, a building's place matters as much as what it is, and after first
contact orders answer raids and losses.

A model over the team's totals answers only what an idle builder does next. It
sees no positions and no single unit, wreck or metal spot, and can point at
none; where to build and what to work on are left to rules, and a bot playing
such a model ends at 39% of BARb's built metal at 20:00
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
answer ([`army-model.md`](../research/army-model.md)).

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
[Machine-learning terms](../reference/architecture.md#the-terms).

## Decision

Builder/factory macro and army control stay **two decoupled models** sharing a
common live-state extraction layer until both independently beat stock BARb.
Unifying them into one shared-backbone network is deferred until after both
models work on their own: building (idle-unit triggered, minute-scale economy,
imitation + offline outcome shaping) and army control (player orders,
second-scale tactics, scenario/online reinforcement learning) have different
coordinate frames, time horizons and training losses, and coupling them early
slows both tracks without proven gain.

Both models are trained from re-simulated human games first and improved from
outcomes ([ADR 0005](0005-start-from-human-replays-then-learn-by-playing.md)).
Our library evaluates them in the game and gives the commands itself
([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)). Team
games (8v8) come first; PvE modes and free-for-all games are out of scope for
now.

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

**The army general commands the whole army by default.** It is one network
that says how much of each class of unit each area of the map holds, and when
to push at which enemy start. It took the army over from BARb's military
manager after it passed the roadmap's milestone against stock BARb in full
games
([`evaluation.md`](../reference/evaluation.md#phase-3-against-stock-barb)).
Another way of commanding the army replaces it only after such games
([ADR 0003](0003-set-the-goal-and-judge-it-in-the-game.md)).

BARb's manager keeps the army in a build without a general and in BARbLimited,
which plays as BARb plays. A game can give it the army with
`army_control=barb`. The older army model, which answers threats and leaves
everything else to BARb's manager, stays off because it loses more fighters in
the front push.

For the next army model, learn the player's command sequence across the team.
An order can come before contact, return to a selection after a fight or send
a different group somewhere else. Learn the time between orders, the selected
units, the command and its targets, including a different destination for each
unit in a formation. Preserve follow-ups and queued orders. The player can
also leave the army alone.

Use [the replay commands](../reference/army-dataset.md#player-orders) as
training targets. An open threat can inform the player. Requiring one to
create an example discards advances and follow-ups. A unit's eventual queue
can also include automatic orders or miss commands that were replaced. Keep
that evidence for checking execution. Check timing, selection and destinations
separately on held-out games before testing play.

The existing threat responder works as follows.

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

- Builder and army tables can evolve their own coordinate frames and entity
  truncations while sharing the same live-state visibility and unit-tracking
  helpers in the library.
- A model can be switched off in the game: BARb's manager takes the army when
  a game asks for it.
- Changes to the builder network do not block or require retraining the army
  network (and vice versa). Revisit unification only after both models
  independently match or beat stock BARb.
- More re-simulated games become useful: the network trains on all of them,
  and games can be re-simulated in bulk
  ([ADR 0013](0013-re-simulate-in-bulk-on-spot-instances.md)).
- **An order needs what the builders' head does not say.** Its answer has no
  count, so a factory order makes as many units as players' orders of that
  unit type make; a structure with no site near its place goes to the nearest
  place where it can stand
  ([ADR 0008](0008-build-on-barbs-library-and-give-our-own-orders.md)).
- How each head predicts and plays today is not recorded here: the held-out
  scores are in [`results.md`](../results.md), the comparisons in the game in
  [`evaluation.md`](../reference/evaluation.md).
- The older army model cannot pull back units after a threat closes: BARb's
  manager has them again by then.
- Separate models coordinated by a strategist above them are not built. Which
  areas to hold, attacking, scouting and team play (answering help requests,
  following a captain) come as further heads or inputs of this network.
- Revisit combining into a single shared backbone once both the builder policy
  and army model independently beat stock BARb and show clear evidence that
  cross-domain coordination requires shared weights rather than shared inputs.
