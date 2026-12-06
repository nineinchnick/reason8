# Targets, places and entities for the policy

## Summary

The re-simulated games in state format 7 hold what a policy that decides what,
where and on what
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md))
needs, for almost every order. Every one of the 12.5 million structure orders
has its place and facing; 99.8% of the extractor orders are on a metal spot
found the way the game finds them; 99.85% of the 12.4 million job orders point
at a unit, feature or area that the state tables have at the frame before the
order. The builder's place is known for every order, at most 5 s old (median 2
s). What is missing: the health of finished structures (no snapshot has it, so
47% of repair targets have no known health), where a builder was between
snapshots, and what was in a builder's queue. State format 8 records all
three, and `policy_v2` uses the first two
([`tables-of-format-8.md`](tables-of-format-8.md)).
[Machine-learning terms](../reference/architecture.md#the-terms).

Simple baselines are weak on most targets, so there is a lot for a learned
policy to win, but the orders come in batches that make single orders hard to
score. Half of the orders (51%) are not the first of their batch: a drag of
structures or a widget's reclaim of an area is sent as many orders in one
frame. The nearest free metal spot to the builder is the one taken for 41% of
extractor orders (75% within the three nearest); the nearest structure being
built is the one assisted for 67% of the assists; the nearest feature with
metal or energy is the one reclaimed for only 1.7% of feature reclaims (8.6%
counting the first order of each batch).

The entities are stored once per game as timelines and rebuilt at the frame of
each order by a loader, in 0.5 ms per order; a copy per order would be 17
times larger (about 31 GB against 1.9 GB) for a faster read.

What can be used:

- The policy table `policy_v1`, no longer kept, and its successor built the
  same way (`reason8 context policy`,
  [`context-dataset.md`](../reference/context-dataset.md#the-policy-table-policy_v2)):
  the rows of `context_v3` with the same keys and splits, each with its target
  or place resolved, its builder's place, and its batch and queue; the
  per-game timelines of units, places, features, reclaim, sight and work; the
  metal spots; and a strategy summary per player. Built in 6 minutes, 2.4 GB.
- The loader `reason8.context.policy_loader` gives, for an order, the team's
  own and allied units, the enemy units in its sight or radar, the features
  and the metal spots with who holds them, as NumPy arrays padded for a batch.
- `reason8.game.metal_spots` finds the metal spots of any installed map.
- The baselines [below](#baselines) are what a learned policy must beat; the
  neural policy's comparison on the same orders is in
  [`neural-policy.md`](neural-policy.md#targets-and-spots).

## The data

Measured on the 299 games of the validation split (2.74 million orders), the
counts of resolution on all 2,991 games.

### Places of build orders

Every structure order has its place (`x`, `z` of the command) and its facing
(0 to 3: 32%, 18%, 30%, 19%). Factory orders have no place.

The game does not ship a list of metal spots: its spot finder groups the
squares of the map's metal map that have metal, and players' widgets and BARb
take spots from it. `reason8.game.metal_spots` does the same from the map file
in the map's archive: 90 spots on Supreme Isthmus v2.1, 152 on All That
Glitters v2.2.3. Rosetta 1.4.4 lists its 138 spots in a layout file that its
own gadget turns into metal at load; its metal map has metal too, but only 27%
of the extractor orders are within 48 map units of a spot found in it, against
99.5% within 64 of a listed spot, so a map's list is taken when it has one.
Spots are at least 167 map units apart on the three maps.

An extractor order is on a spot when it is within 80 map units of its middle:

| map               | extractor orders | on a spot | median distance |
| ----------------- | ---------------- | --------- | --------------- |
| All That Glitters | 52,426           | 99.92%    | 8               |
| Supreme Isthmus   | 39,985           | 99.89%    | 34              |
| Rosetta           | 13,384           | 99.68%    | 57              |

Over all games, 1,081,489 of 1,083,255 extractor orders (99.84%) are on a
spot. The distance comes from the widgets that snap an extractor to a place of
the spot.

### Targets of jobs

A job on one unit or feature names its id; one on an area its centre and
radius. The target is looked up at the frame before the order:

| command   | target  | orders    | resolved |
| --------- | ------- | --------- | -------- |
| REPAIR    | unit    | 5,722,958 | 99.77%   |
| RECLAIM   | feature | 4,517,825 | 99.92%   |
| RECLAIM   | unit    | 811,122   | 99.83%   |
| GUARD     | unit    | 716,217   | 99.97%   |
| RECLAIM   | area    | 412,481   | 100%     |
| REPAIR    | area    | 128,500   | 100%     |
| RESURRECT | feature | 33,667    | 99.81%   |
| RESURRECT | area    | 19,753    | 100%     |

Of the resolved targets, 7.0 million are the team's own units, 188,000 an
ally's, 37,900 the enemy's (reclaims of enemy units), 4.5 million features and
561,000 areas. The 18,759 unresolved ones are units destroyed before the order
(14,921), features gone before it (3,830) and 8 commands on a point.

Of the reclaimed features only 22% have metal; the rest are trees and rocks
with energy. 11% are wrecks.

### Where units were

Structures stay where they were created. Units that move, and structures being
built, have a place in every snapshot (every 5 s, with health and build
progress) and in every unit line (created, finished, idle, given, destroyed).
The builder's last place before the order is 2.2 s old on average (median 2.1
s, 90% within 4.4 s, never more than 5 s). In 5 s a builder moves:

| builder           | not at all | median | 90% | 99% |
| ----------------- | ---------- | ------ | --- | --- |
| construction unit | 65%        | 0      | 148 | 328 |
| commander         | 55%        | 0      | 178 | 188 |
| other (rezbots)   | 46%        | 12     | 373 | 390 |

So the builder's place can be off by up to a few hundred map units, about a
tenth of the distances orders are given at (below).

### Features, sight and work

Every reclaimable feature has its place, its metal and energy when it
appeared, when it appeared and went, and for a wreck the unit it can be
resurrected as. What was taken off it is known per stretch of reclaiming, at
the end of the stretch, so a feature being reclaimed shows its metal from
before the stretch.

The enemy units an ally team could see come from the lines written when a unit
enters or leaves its sight or radar; while in sight, its place is the
snapshot's. A unit on radar only has no type for the player, and the loader
gives it none. On 20 validation games an order has 618 units around it on
average (median 523, at most 3,019): 86 of the team's own, 54 of the enemy in
sight or radar, the rest allies'; and 1,175 features (median 926, at most
2,641) and the map's 90 to 152 spots.

What each builder works on (the `work` lines, every 5 frames) is in the
entities too.

### Batches and queues

A batch is the orders of one frame that went to the same units; a queue is a
batch given without shift and the shift-queued batches to the same units after
it.

| kind      | batches | orders per batch: mean | median | 90% | 99% | batches of more than one |
| --------- | ------- | ---------------------- | ------ | --- | --- | ------------------------ |
| structure | 312,415 | 4.0                    | 1      | 8   | 60  | 24%                      |
| job       | 826,784 | 1.5                    | 1      | 1   | 6   | 3.3%                     |
| factory   | 216,137 | 1.01                   | 1      | 1   | 1   | 0.4%                     |

The 2.74 million orders are 1.36 million batches and 1.13 million queues: 51%
of the orders are not the first of their batch, 59% not the first of their
queue. 92% of the structure orders are shift-queued, 66% of all orders. A
queue of structures has 7.2 orders on average (median 2, 99% at most 102) and
spans more than one batch in 36% of the cases; 90% of the queues last at most
5.4 s. Widgets send the long ones: an area reclaim becomes one reclaim per
feature, and a line of walls one order per piece.

The table numbers both (`batch_index`, `in_batch`, `queue_index`), so a policy
can be trained and scored per order or per batch; the neural policy decides
once per step and then the later orders of its batch one after the other
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md),
[`neural-policy.md`](neural-policy.md)).

### A strategy per player

The summary of each player's game (`strategies.parquet`): the first ten units
their build orders added, the factory types the team started in order, and the
team's finished units of each type at minutes 5, 10, 15 and 20. Over the
47,537 players, on the 48 map positions with at least 30 players:

- the first factory is the same for most players of a position (the most
  common one for a median 85% of them, 69% at the 10th percentile), the first
  two factories much less (34%);
- the first five units of the opening are the position's most common five for
  a median 44% of players (19% to 69%), with a median 75 different openings
  per position;
- the units at minute 10 tell the position apart, but less than the map: the
  nearest other player by the cosine of the log counts is of the same map and
  position for 28% of players, against 2.6% by chance, and of the same map for
  92%. The cosine between players of a position is 0.66 on average, between
  positions of a map 0.56. By minute 20 the share is down to 22%.

So players of one position share an opening and differ after it, which is what
a strategy input has to tell apart.

## Baselines

On the validation split, the target or place a simple rule picks, against the
player's. "First of batch" counts only the first order of each batch.

Places of structures
: The place is a median 285 map units from a commander that gets the order
  (90% within 1,200) and 475 from a construction unit (90% within 1,660); the
  nearest structure of the team is a median 204 to 238 away (10% within 48).
  The first order of a batch is on top of one of the team's structures (an
  upgrade or a replacement) in more than 10% of the cases.

Extractors
: 99.2% of the basic extractors go on a free spot. The nearest free spot to
  the builder is the chosen one for 40.8% (46.3% first of batch), one of the
  three nearest for 75.5%. Advanced extractors go on a spot with the team's
  own extractor (64%) or an ally's (31%); the nearest such spot of the team is
  the chosen one for 18% (21% first of batch).

Assist
: A repair of a unit being built: the nearest unfinished unit of the team or
  its allies is the target for 67%, one of the five nearest for 99.8%. A
  guard: the nearest unit is the target for 8.8%, one of the five nearest for
  39%, the median rank 7 of 585.

Repair
: The nearest finished unit is the target for 19.5%, one of the five nearest
  for 63%. The target's health is known for 53% of the orders; among the units
  known to be damaged, the nearest is the target for 40%.

Reclaim and resurrect
: The nearest feature with metal or energy is the reclaimed one for 1.7% of
  the orders, 8.6% first of batch (median rank 139 of 2,382; 31 first of
  batch); the nearest with metal for 7.3%. A reclaim of a unit: 4.6%. The
  nearest wreck is the resurrected one for 42%, one of the five nearest for
  78%. Area jobs have a median radius of 445 (reclaim), 448 (resurrect) and
  288 (repair) map units.

## Storing the entities

Two ways to give every order its set of entities were measured:

A copy per order
: The units, features and spots of each order, written as rows keyed by the
  order. On three validation games (20,794 orders) 1.14 KB per order with
  zstd, because consecutive sets hardly differ: about 31 GB for the 27 million
  orders of the table, and about 45 KB per order once read. Read back at 0.003
  ms per order.

Timelines per game
: Each entity once, with when it existed (`reason8.context.entities`): 0.62 MB
  per game, 1.9 GB for all 2,991 games. A game's timelines load in 0.05 s, and
  its set at an order's frame takes 0.5 ms (20 validation games, 178,580
  orders), so one core rebuilds 2,000 orders a second, and a loader with 16
  processes would rebuild about 30,000.

The timelines are taken: a training run reads every game many times in random
order, which fits in memory as timelines but not as copies, and a change of
what the set holds (which features, how far from the builder, what the enemy
is remembered as) needs no new build. The copy is faster to read, which would
matter only if the loader, not the network, were the bottleneck.

## What state format 7 lacks

The neural policy was trained without them. State format 8 records all of them
but the features, which need nothing
([`state-extraction.md`](state-extraction.md#damage-health-positions-queues-and-whole-games-format-8));
the policy table does not read its new tables yet.

- **The health of finished structures.** Snapshots list only units that move
  or are being built, so a damaged building's health is unknown: 47% of the
  repair targets. Format 8 writes a structure's health while it is below full.
- **Places between snapshots.** A builder can be a few hundred map units from
  its last snapshot. Format 8 writes every unit that can move every second.
- **The builders' queues.** The `work` lines say what a builder works on now,
  not what is queued after it; with 59% of orders queued behind others, the
  policy cannot see what a builder will do next. Format 8 writes each
  builder's queue when it changes.
- **What a team knew of the features.** Nothing is missing: BAR's game rules
  make every feature visible to every team from the moment it appears
  (`featureVisibility = 3`), so the loader giving every feature is what the
  player saw.
- **The rest of the game.** The re-simulations stop at 20 minutes; format 8
  games are played to their end.

The commands and the other tables have the rest.
