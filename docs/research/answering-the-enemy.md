# Answering the enemy: what the replays give the army and its answers

## Summary

**The replays give enough to learn how players command their army and how they
answer threats. They do not give enough to learn who wins a fight before it
happens.**

Half of all orders players give go to the army: 27.8 million of the 55.7
million gestures in the 2,991 games. 87% of those are moves and 45% of the
moves are a held button repeating the one before. Nearly every army order can
be resolved against the entity timelines. 89% point at a place, and 96.9 to
99.9% of those that point at a unit find it at the frame before the order.
Where a player sends the army is mostly relative to something the player can
see: within 400 map units of an enemy in sight or radar for 42.5% of moves and
attack-moves, and where the player's own units were hurt in the last 30 s for
another 24.6%. Simple rules get the place roughly right but not exactly. The
previous order's place is within 400 for 75%, and one of four rules is within
400 for 89%. The nearest visible enemy is the target of only 27% of attacks on
a unit.

Threats are frequent and can be defined from damage and sight. A player meets
about 14 a game in the first 20 minutes: a raid on the economy (3.9), an
attack on the front (2.7), enemy army massing in sight (2.0), army hurt away
from home (2.1), enemy army sighted near the base (1.9) and the commander hurt
(1.6). Players answer them, but less than one might expect, compared with the
same player at a quiet moment against the same place. After an attack on the
front, 52% send army there within 15 s, against 22% at a quiet moment. When
the commander is hurt, 36% move builders (the commander among them) away
within 15 s, against 6%. Defences are ordered near the threat after 8% of
front attacks, against 4%. Anti-air defences go up after 14.6% of air attacks,
against 5.3%. Factories hardly change what they make: anti-air comes after
14.1% of air attacks, against 11.4%. The first clicked answer comes after a
median of 4.5 s for the front and the commander and 7.5 to 8.5 s for raids and
sightings. Better players answer faster: for the front, 8.6 s in the lowest
band against 3.1 s in the highest.

The negative result is fights. There are about 50 fights a game in which both
sides lose units and 200 metal or more is lost. The side with more army near
the fight when it began loses less metal in only 52% of fights, and in 60%
when only armies of 300 metal or more each fight. The side nearer its own
start loses more (37 to 43%), likely because its buildings are at stake. A
model with army, defences, side of the map, composition and skill reaches an
AUC of 0.64 on held-out games. The orders given during the fight add 0.03. The
state does not say what decides a fight: the health of buildings, which unit
shoots at which, and where units were between 5 s snapshots.

What can be used:

- **`reason8 analysis army`** writes, per game, every gesture with its units
  by class, its resolved target and where its place lies; every threat with
  what the player did after it and at a matched quiet moment; and every fight.
  It takes 70 minutes with 6 processes for 2,991 games and fills 4.7 GB in
  `data/answering/`; `--report` prints every table below.
- **The threat definitions** ([below](#threats)), to give the builders' policy
  and a first army model the events they should answer.
- **The rules to beat** ([below](#baselines)) for an army order's target and
  place, and for where defences go.
- **A design for an army-order table** ([below](#an-army-order-table)), which
  is not built yet.
- **What the bot should decide first** ([recommendation](#recommendation)):
  send groups to threats and away from them, put defences where own units are
  hurt, and move the commander and builders out of danger.

## The data

The 2,991 re-simulated games of the policy table (`policy_v1`, state format 7,
the first 20 minutes), with their splits (2,407 train, 299 validation, 285
test; [ADR 0016](../decisions/0016-evaluate-on-held-out-games.md)), and every
command of their replays in the replay tables. 47,855 player-games, 47,682
with a skill. Code: `reason8/analysis/army.py`, `army_report.py` and
`unit_classes.py`.

```sh
uv run reason8 analysis army            # -> data/answering/parts/
uv run reason8 analysis army --report   # every table below
```

The command now reads the current policy and decision tables, whole games of
state format 8, so a run from scratch measures the first 20 minutes of the
same games from other tables, and its numbers can differ from those here. The
parts the tables here were printed from are no longer kept, so `--report`
needs a new run first. Keep `data/answering/unit_classes.parquet`, which the
army table and the evaluation read.

Unit classes
: Each unit type has a class from its unit file
  (`reason8.analysis.unit_classes`): commander; builder and factory (by build
  power, as in the decision table); defence (a structure with a weapon);
  structure; air (with transport, scout, fighter, bomber or gunship); naval
  (boats and submarines); scout (the `SCOUT` categories); support (no weapon:
  radar, jammers, spies); anti-air (the anti-air unit groups); artillery (a
  weapon reaching 700 or more); raider (speed 80 or more); assault (any other
  armed ground unit). The army is scout, raider, assault, artillery, anti-air,
  support, air and naval.

Gesture
: The commands of one kind that a player gave in one frame from one source,
  with the same shift bit. As in
  [ADR 0004](../decisions/0004-play-under-human-like-limits.md), a click to a
  selection is one gesture. So is a formation move, which BAR's widget sends
  as one command per unit. The units of a gesture are the player's own units,
  alive at the frame before it, that the commands went to: the selection for a
  click, the listed units for a widget's command
  (`reason8.context.builders.command_units`).

Origin
: `clicked` for a `COMMAND` packet; `formation` for a widget packet with the
  right-button bit (the player's right-drag, sent unit by unit: 4 of 2,598
  such gestures in one game shared a frame with a click); `widget` for every
  other widget packet (automation).

Repeat
: A gesture with the same command to the same lead unit (lowest id) at most 6
  frames after the one before. Holding the right button repeats a move every 4
  frames ([`apm.md`](apm.md#what-counts-as-an-action)). Rates of "steps" and
  the baselines leave repeats out.

Hurt event
: An enemy hurt one of a player's units, seen in three ways in the state
  tables. The first hit of a unit by each enemy team (`hits`, with the
  attacker). A drop of a mobile unit's health by 3 points or more between two
  snapshots, put at the first second in which an enemy team damaged the unit's
  team (`damage`). Or its destruction by an enemy (`destroyed`, with the
  attacker). Of 17.5 million hurt events, 31% are seen only as a health drop,
  37% as first hits and 32% as losses.

## Army orders

### What players command

| gestures             | count      | share | clicked | formation | widget |
| -------------------- | ---------- | ----- | ------- | --------- | ------ |
| to the army          | 27,817,981 | 49.9% | 56.1%   | 36.2%     | 7.8%   |
| to other units, none | 27,926,797 | 50.1% | 44.4%   | 1.3%      | 54.3%  |

The commands of army gestures (shares of army gestures; "queued" is the shift
bit, "repeat" as above):

| command                   | share  | clicked | formation | widget | queued | repeat | median units |
| ------------------------- | ------ | ------- | --------- | ------ | ------ | ------ | ------------ |
| MOVE                      | 86.95% | 59.2%   | 40.7%     | 0.1%   | 4.0%   | 44.9%  | 5            |
| UNIT_SET_TARGET           | 2.73%  | 35.8%   | 0.9%      | 63.3%  | 29.5%  | 36.6%  | 4            |
| IDLEMODE                  | 2.63%  | 0.9%    | 0.0%      | 99.1%  | 0.7%   | 0.0%   | 1            |
| UNIT_CANCEL_TARGET        | 1.98%  | 1.1%    | 0.0%      | 98.9%  | 0.0%   | 37.3%  | 2            |
| FIGHT (attack-move)       | 1.54%  | 60.5%   | 39.0%     | 0.5%   | 6.2%   | 2.8%   | 7            |
| ATTACK                    | 1.32%  | 89.9%   | 9.3%      | 0.8%   | 3.8%   | 9.8%   | 4            |
| STOP                      | 0.71%  | 7.5%    | 0.0%      | 92.5%  | 0.0%   | 0.6%   | 1            |
| LOAD_UNITS                | 0.50%  | 65.3%   | 0.4%      | 34.2%  | 5.8%   | 4.0%   | 1            |
| GUARD                     | 0.47%  | 99.0%   | 0.0%      | 0.9%   | 3.4%   | 18.1%  | 4            |
| UNLOAD_UNITS              | 0.32%  | 100.0%  | 0.0%      | 0.0%   | 77.3%  | 0.2%   | 1            |
| MOVE_STATE                | 0.29%  | 1.9%    | 0.0%      | 98.1%  | 12.6%  | 0.1%   | 1            |
| FIRE_STATE                | 0.29%  | 11.4%   | 0.0%      | 88.6%  | 2.3%   | 0.9%   | 1            |
| PATROL                    | 0.12%  | 77.2%   | 21.7%     | 1.1%   | 87.4%  | 7.6%   | 2            |
| UNIT_SET_TARGET_NO_GROUND | 0.04%  | 96.4%   | 0.0%      | 3.6%   | 13.6%  | 1.9%   | 6            |
| SELFD                     | 0.01%  | 99.9%   | 0.0%      | 0.1%   | 0.8%   | 0.5%   | 1            |
| AREA_ATTACK               | 0.00%  | 99.8%   | 0.0%      | 0.2%   | 1.0%   | 2.3%   | 17           |

- **The army is moved, not micro-managed.** Moves are 87% of army gestures.
  Attack-moves (1.5%) and attacks on one unit (1.3% clicked, plus set-target
  2.7%, mostly a widget's) are rare. Patrol, guard, transport and
  self-destruct are each under 0.5%.
- **States are automation.** Idle mode (air), cancelled targets, stops, move
  and fire states come 89 to 99% from widgets, often one unit at a time as it
  is made. Players almost never set them by hand.
- **Queues are rare** for the army (4% of moves). Patrol routes and unloads
  are the exception.

By the class of the units ("unit orders" counts every unit a gesture went to;
"per unit-minute" divides by the minutes the player's finished units of the
class existed):

| class     | share of army gestures | unit orders per unit-minute | clicked | median units (clicked) | moves |
| --------- | ---------------------- | --------------------------- | ------- | ---------------------- | ----- |
| assault   | 40.6%                  | 27.2                        | 53.5%   | 5                      | 92%   |
| raider    | 23.3%                  | 22.8                        | 54.6%   | 5                      | 96%   |
| artillery | 13.5%                  | 23.1                        | 59.1%   | 3                      | 83%   |
| air       | 13.4%                  | 8.1                         | 47.3%   | 1                      | 54%   |
| naval     | 12.5%                  | 37.7                        | 65.2%   | 5                      | 94%   |
| scout     | 7.4%                   | 14.1                        | 59.2%   | 4                      | 96%   |
| support   | 2.4%                   | 13.4                        | 47.5%   | 8                      | 87%   |
| anti-air  | 1.5%                   | 7.6                         | 46.0%   | 7                      | 87%   |

Shares add up to more than 100% because a gesture counts for every class it
holds. A ground unit or ship is in an order every 2 to 3 seconds of its life
on average, an aircraft or anti-air unit every 7 to 8 seconds. Artillery gets
the most attacks on a unit (8% set-target, 3% attack). Commanders get 4.97
moves a minute besides their build orders and jobs, 96% clicked, and 0.10
manual-fire orders (the D-gun) a minute.

How many units one gesture moves:

| origin    | p25 | median | p75 | p90 | p99 | one unit |
| --------- | --- | ------ | --- | --- | --- | -------- |
| clicked   | 1   | 4      | 8   | 14  | 35  | 30.9%    |
| formation | 5   | 8      | 13  | 20  | 55  | 0.4%     |
| widget    | 1   | 1      | 2   | 7   | 19  | 69.2%    |

By class, clicked gestures move a median of 5 assault or naval units, 4
raiders, 3 scouts, 2 artillery and 1 aircraft (63% single aircraft).

Army gestures per player-minute, median over player-games:

| skill band | player-games | all  | clicked | clicked steps | share of clicked gestures |
| ---------- | ------------ | ---- | ------- | ------------- | ------------------------- |
| below 10   | 300          | 7.2  | 3.7     | 2.9           | 30%                       |
| 10-20      | 8,797        | 13.0 | 6.8     | 4.0           | 40%                       |
| 20-30      | 19,035       | 20.7 | 10.2    | 5.2           | 46%                       |
| 30-40      | 12,324       | 34.2 | 16.8    | 7.6           | 53%                       |
| 40 and up  | 6,908        | 43.9 | 21.3    | 9.6           | 55%                       |
| all        | 47,682       | 25.1 | 12.7    | 6.2           | 49%                       |

Skill shows most in the army: the best players give six times as many army
gestures as the weakest. More than half of their clicks go to the army,
against 30% for the weakest. The mean over all players rises from 5.6 a minute
in the first two minutes to 39 at minutes 6 to 8 and stays above 33 to minute
20 (clicked: 22 at its peak, 15 at minute 19).

### What the orders point at

89.1% of army gestures point at a place, 4.2% at a unit, 0.7% at an area; the
rest set a state (3.3%) or have no parameter (2.7%). Orders on one unit,
resolved at the frame before the order as the policy table resolves builders'
jobs:

| command         | gestures | resolved | target                | enemy in sight | on radar only | seen before, not now |
| --------------- | -------- | -------- | --------------------- | -------------- | ------------- | -------------------- |
| UNIT_SET_TARGET | 659,875  | 96.90%   | enemy 96.8%           | 76.3%          | 22.8%         | 0.9%                 |
| ATTACK          | 241,293  | 98.63%   | enemy 98.6%           | 94.7%          | 4.6%          | 0.7%                 |
| LOAD_UNITS      | 136,330  | 99.92%   | own 82.7%, ally 16.6% |                |               |                      |
| GUARD           | 131,146  | 99.44%   | own 62.7%, ally 36.7% |                |               |                      |

The unresolved ones are units destroyed before the order (1.4 to 3.1%). No
attacked enemy was never seen by the team, and under 1% are out of sight at
the time (a building remembered from earlier, which the loader does not give).
Attacks go to assault units (24%), artillery (18%), defences (13%), commanders
(12%), builders (8%) and other structures (8%).

Where the places of moves, attack-moves and patrols lie, by the first of these
that holds within 400 map units:

| the place is                               | all   | MOVE  | FIGHT | PATROL |
| ------------------------------------------ | ----- | ----- | ----- | ------ |
| at an enemy in sight or radar              | 42.5% | 42.0% | 60.7% | 8.4%   |
| where own units were hurt in the last 30 s | 24.6% | 24.9% | 12.0% | 12.4%  |
| open ground                                | 14.4% | 14.4% | 12.5% | 45.5%  |
| at an ally's structures                    | 6.6%  | 6.6%  | 7.4%  | 21.0%  |
| at own structures                          | 6.3%  | 6.4%  | 2.8%  | 6.8%   |
| where an enemy was seen in the last minute | 3.7%  | 3.7%  | 4.1%  | 3.0%   |
| next to the units                          | 1.9%  | 1.9%  | 0.5%  | 2.9%   |

| distance of the place, map units                | p10   | p25   | median | p75   | p90   |
| ----------------------------------------------- | ----- | ----- | ------ | ----- | ----- |
| from the units' middle                          | 184   | 329   | 614    | 1,133 | 1,929 |
| from the nearest enemy in sight or radar        | 127   | 252   | 460    | 756   | 1,377 |
| from the nearest enemy seen in the last minute  | 78    | 163   | 338    | 595   | 1,034 |
| from the nearest own unit hurt in the last 30 s | 57    | 124   | 273    | 610   | 1,579 |
| from the nearest own structure                  | 176   | 367   | 880    | 2,161 | 3,880 |
| from the player's start                         | 1,637 | 2,482 | 3,345  | 4,657 | 6,322 |

So an army order is placed relative to the enemy and to the fight, not to the
base. A place is about 40% of the way from the player's start to the enemy
side's for most classes (0.48 for scouts and ships, 0.26 for anti-air). About
45% of moves bring the units nearer to the nearest enemy and 28 to 50% take
them farther; aircraft are most often sent away (50%) and assault units least
(28%). An army moves a median of 614 map units per order.

## Threats

A threat to a player is the first of a run of events of one kind, after a
minute with none of that kind (`reason8.analysis.army.EPISODE_KINDS`):

`sighted`
: An enemy army unit or commander (not a scout) enters the sight or radar of
  the player's ally team within 1,200 of one of the player's finished
  structures.

`massing`
: The enemy army in sight (not scouts, not on radar only) within 2,500 of the
  player's structures is worth 1,500 metal or more, checked every 5 s.

`economy`
: A builder, factory or other structure of the player that is not a defence is
  hurt (a raid on the economy).

`front`
: An army unit or defence of the player is hurt within 1,500 of one of the
  player's structures (an attack on the front, or at home).

`away`
: An army unit of the player is hurt farther than that (the army fighting out
  in the field).

`commander`
: The player's commander is hurt.

| kind      | per player-game | median minute | events median | with a loss | metal lost median |
| --------- | --------------- | ------------- | ------------- | ----------- | ----------------- |
| sighted   | 1.86            | 6.7           | 59            |             |                   |
| massing   | 2.02            | 10.0          | 11            |             |                   |
| economy   | 3.87            | 9.5           | 4             | 93.0%       | 160               |
| front     | 2.70            | 9.3           | 13            | 90.0%       | 580               |
| away      | 2.08            | 9.6           | 13            | 85.4%       | 292               |
| commander | 1.60            | 7.7           | 3             | 29.4%       | 0                 |

Per player-game, by minute:

| kind      | 0-4  | 4-8  | 8-12 | 12-16 | 16-20 |
| --------- | ---- | ---- | ---- | ----- | ----- |
| sighted   | 0.57 | 0.44 | 0.29 | 0.33  | 0.23  |
| massing   | 0.02 | 0.69 | 0.58 | 0.47  | 0.26  |
| economy   | 0.40 | 1.08 | 1.09 | 0.81  | 0.48  |
| front     | 0.46 | 0.70 | 0.57 | 0.58  | 0.37  |
| away      | 0.44 | 0.42 | 0.46 | 0.45  | 0.30  |
| commander | 0.15 | 0.68 | 0.41 | 0.24  | 0.12  |

Per player-game by the role of the start position (median minute in brackets):

| kind      | front      | front/tech  | tech        | air         | sea         |
| --------- | ---------- | ----------- | ----------- | ----------- | ----------- |
| sighted   | 1.90 (4.7) | 1.94 (10.7) | 0.79 (9.9)  | 1.16 (9.3)  | 3.42 (8.1)  |
| massing   | 2.45 (8.9) | 1.75 (12.4) | 0.75 (14.5) | 0.94 (14.0) | 2.55 (10.2) |
| economy   | 4.02 (9.6) | 3.74 (9.4)  | 3.76 (9.0)  | 3.01 (9.1)  | 4.18 (10.2) |
| front     | 2.72 (7.8) | 2.50 (11.9) | 1.09 (12.9) | 3.40 (9.9)  | 3.56 (9.6)  |
| away      | 1.77 (8.5) | 2.21 (11.9) | 0.87 (13.8) | 3.60 (10.0) | 3.06 (8.2)  |
| commander | 2.22 (8.1) | 0.90 (5.7)  | 0.94 (4.4)  | 0.32 (9.7)  | 1.02 (9.7)  |

Every role has raids on its economy, about 3 to 4 a game. Front and sea
positions meet the enemy army early and often. Tech positions are attacked a
third as often and late; their commanders are hurt about once a game, early
(minute 4.4). Air positions have the most army hurt away from home (3.6 a
game), presumably their aircraft.

The first known attacker of a raid on the economy is an assault unit (28%), a
defence (16%), artillery (14%), a raider (14%) or a ship (10%). The enemies
sighted near a base are raiders (28%), aircraft (26%), assault units (22%) and
ships (13%).

## Answers

For each threat with 60 s of game after it, the player's gestures in the 5,
15, 30 and 60 s after it are counted, from the frame after the threat. They
are compared with the same counts for the same player at a **control moment**:
the nearest time, on a 5 s grid up to 3 minutes away, with no threat of any
kind for the player within 60 s, measured against the same place. 461,371 of
675,758 threats (68%) have one. The rest, mostly in busy stretches, are left
out of the comparison. Places count as "near" within 800 map units, and units
as "around" the threat within 1,000.

Share of threats with at least one such gesture within 15 s, after the threat
/ at the control moment:

| order                      | sighted   | massing   | economy   | front     | away      | commander |
| -------------------------- | --------- | --------- | --------- | --------- | --------- | --------- |
| clicked army order         | 52% / 29% | 55% / 42% | 49% / 37% | 60% / 33% | 75% / 36% | 51% / 42% |
| army sent to the place     | 35% / 13% | 36% / 21% | 34% / 22% | 52% / 22% | 63% / 15% | 62% / 45% |
| army near it sent away     | 13% / 5%  | 12% / 6%  | 18% / 13% | 37% / 11% | 47% / 5%  | 22% / 17% |
| attack on a unit           | 5% / 2%   | 7% / 4%   | 5% / 3%   | 6% / 3%   | 9% / 3%   | 7% / 4%   |
| defence ordered            | 18% / 8%  | 13% / 11% | 11% / 8%  | 12% / 8%  | 7% / 6%   | 16% / 12% |
| defence ordered near it    | 8% / 2%   | 3% / 2%   | 6% / 4%   | 8% / 4%   | 2% / 1%   | 15% / 9%  |
| factory order for army     | 11% / 14% | 12% / 11% | 13% / 12% | 33% / 14% | 11% / 17% | 8% / 11%  |
| factory order for anti-air | 1% / 1%   | 1% / 1%   | 2% / 1%   | 8% / 2%   | 2% / 3%   | 0% / 1%   |
| builders near it moved     | 19% / 5%  | 18% / 9%  | 36% / 20% | 29% / 16% | 6% / 2%   | 81% / 32% |
| builders near it sent away | 4% / 1%   | 5% / 2%   | 13% / 5%  | 7% / 4%   | 2% / 1%   | 36% / 6%  |
| repair near it             | 7% / 3%   | 11% / 6%  | 27% / 18% | 23% / 15% | 3% / 1%   | 46% / 27% |

The same within 60 s:

| order                      | sighted   | massing   | economy   | front     | away      | commander |
| -------------------------- | --------- | --------- | --------- | --------- | --------- | --------- |
| army sent to the place     | 50% / 33% | 49% / 37% | 46% / 38% | 63% / 47% | 70% / 52% | 78% / 66% |
| army near it sent away     | 30% / 18% | 25% / 17% | 38% / 31% | 57% / 33% | 60% / 15% | 48% / 40% |
| defence ordered near it    | 19% / 8%  | 9% / 7%   | 17% / 13% | 23% / 16% | 7% / 3%   | 37% / 28% |
| factory order for army     | 35% / 36% | 36% / 34% | 36% / 33% | 51% / 39% | 40% / 42% | 31% / 32% |
| builders near it sent away | 14% / 6%  | 12% / 6%  | 28% / 18% | 22% / 13% | 6% / 2%   | 57% / 18% |
| repair near it             | 20% / 6%  | 18% / 11% | 48% / 39% | 47% / 32% | 7% / 2%   | 71% / 48% |

What the comparison says:

- **Answers are a change of where the army goes, within seconds.** The army is
  sent to the place 13 to 48 points more often than at a quiet moment within
  15 s, and the gap closes by 60 s. Units hurt away from home are pulled back
  (47% against 5% within 15 s).
- **The commander is moved out of danger**: builders near it, the commander
  among them, move in 81% of cases within 15 s (32% at a quiet moment), and
  move away in 36% (6%). Repairs follow.
- **Defences answer sightings and attacks near home**, mostly where the threat
  is: 8% near it within 15 s against 2% after a sighting, and 23% against 16%
  within 60 s after a front attack. That is a small lift on a small base.
  Defences in general go up 1.5 times as often within 15 s.
- **Factories barely change**: more army after a front attack (33% against 14%
  within 15 s; 51% against 39% within 60 s), fewer factory orders after other
  threats (attention goes elsewhere). Against aircraft, anti-air comes as
  defences more than from factories:

| threat started by   | threats | anti-air from factories | anti-air defence | any defence   |
| ------------------- | ------- | ----------------------- | ---------------- | ------------- |
| aircraft            | 37,293  | 14.1% / 11.4%           | 14.6% / 5.3%     | 30.3% / 19.4% |
| ground or sea units | 209,747 | 3.2% / 3.1%             | 3.4% / 3.7%      | 41.7% / 31.9% |

### How fast

The first clicked answer is the first clicked gesture that sends army to the
place or away from it, attacks a unit near it, orders a defence or a repair
near it, or sends builders away from it:

| kind      | answered in 60 s | control | p25 (s) | median (s) | p75 (s) | control median (s) |
| --------- | ---------------- | ------- | ------- | ---------- | ------- | ------------------ |
| sighted   | 57.5%            | 37.8%   | 2.4     | 8.5        | 22.2    | 25.7               |
| massing   | 48.4%            | 34.9%   | 1.4     | 6.2        | 19.5    | 13.8               |
| economy   | 68.0%            | 59.4%   | 2.2     | 7.5        | 20.4    | 14.9               |
| front     | 80.1%            | 63.0%   | 1.0     | 4.5        | 14.9    | 18.6               |
| away      | 70.6%            | 43.3%   | 0.4     | 2.0        | 6.8     | 33.1               |
| commander | 92.7%            | 76.2%   | 1.5     | 4.4        | 10.5    | 9.7                |

By skill (answered within 60 s, points above the control in brackets, median
time):

| skill band | economy          | front            | commander        | sighted           |
| ---------- | ---------------- | ---------------- | ---------------- | ----------------- |
| below 10   | 58% (+8), 9.3 s  | 73% (+15), 8.6 s | 91% (+31), 6.4 s | 49% (+20), 11.6 s |
| 10-20      | 63% (+10), 9.4 s | 77% (+19), 5.8 s | 92% (+20), 4.9 s | 53% (+20), 10.2 s |
| 20-30      | 66% (+8), 8.2 s  | 79% (+18), 4.8 s | 92% (+17), 4.8 s | 55% (+19), 9.1 s  |
| 30-40      | 71% (+9), 6.5 s  | 82% (+17), 3.8 s | 93% (+16), 4.1 s | 60% (+20), 7.7 s  |
| 40 and up  | 75% (+8), 5.5 s  | 85% (+15), 3.1 s | 95% (+14), 3.6 s | 64% (+20), 6.9 s  |

Better players answer faster and a little more often. The lift over their own
quiet moments stays about the same: skill adds speed, not more answering.
Answers to the army's own fights away from home (2.0 s) are the fight going
on; answers to the front and the commander (4.5 s) are as fast as answers to
an idle builder ([`reactions.md`](reactions.md): 6 s), raids and sightings a
little slower.

Allied army near the threat 60 s later is more than at its start for 32 to 42%
of threats. There is no control for it, so whether allies come because of the
threat is not measured.

## Fights

A fight is a cluster of hurt events of both sides: an event joins a running
fight whose middle is within 1,000 map units, if the fight's last event was at
most 10 s before and the fight began at most 120 s before. The middle follows
the fight (each event moves it a fifth of the way). Of 323,144 such clusters,
149,923 (50 a game) have units of both sides hurt and 200 metal or more lost;
those are the fights below.

| fights                            | per game | duration median (s) | p90   | units hurt median | p90 | metal lost median | p90   |
| --------------------------------- | -------- | ------------------- | ----- | ----------------- | --- | ----------------- | ----- |
| all clusters                      | 108.0    | 11.1                | 98.6  | 6                 | 72  | 390               | 6,342 |
| both sides hurt                   | 63.5     | 26.8                | 118.7 | 18                | 94  | 1,053             | 8,265 |
| both hurt, 200 metal lost or more | 50.1     | 37.5                | 119.3 | 28                | 105 | 1,858             | 9,455 |

The 120 s cap splits long battles over a front into fights of up to two
minutes, which is why the p90 is near it.

**Who wins.** The winner is the side that lost less metal. 45% of fights end
3:1 or more, 24% under 1.5:1, and in 13% the winner lost nothing.

| the stronger side loses less metal        | by army at the start | by army at the peak |
| ----------------------------------------- | -------------------- | ------------------- |
| all fights                                | 51.7%                | 58.7%               |
| no defence or commander within reach      | 52.9%                | 60.1%               |
| ... and both sides with 300 metal or more | 59.9%                | 64.8%               |

"At the start" is the army within 1,200 map units of the fight's middle just
before its first event; "at the peak" the most each side had there, every 5 s
while the fight lasted. The side whose known attackers (units with a first hit
or a kill) were worth more loses less in 63.4% of fights. Where the fight is
matters more than the army:

| the side has army | the fight is           | fights | the side loses less |
| ----------------- | ---------------------- | ------ | ------------------- |
| more              | nearer its start       | 41,949 | 43.1%               |
| more              | farther from its start | 32,490 | 62.8%               |
| less              | nearer its start       | 33,378 | 37.1%               |
| less              | farther from its start | 41,365 | 57.1%               |

The side fighting on its own half loses more, with more army or less. The
likely reason is that its buildings are lost there; whether the losses are
buildings was not split out. More army is worth about 6 points either way.

Predicting the winner with a logistic regression, trained on 119,891 fights of
the training games and scored on 14,788 of the validation games (each line
adds to the one before):

| inputs                                                  | accuracy | AUC   |
| ------------------------------------------------------- | -------- | ----- |
| more army near it at the start wins (no model)          | 51.4%    |       |
| army within reach at the start                          | 48.5%    | 0.493 |
| + army within 2,500 at the start                        | 52.5%    | 0.542 |
| + defences and commanders within reach                  | 53.7%    | 0.558 |
| + which side's start is nearer                          | 58.4%    | 0.615 |
| + composition (share of each army class)                | 59.4%    | 0.629 |
| + the players' skill                                    | 59.8%    | 0.639 |
| + orders during the fight                               | 62.4%    | 0.670 |
| only the most army each side had there (known after it) | 58.7%    | 0.608 |

So what is known before a fight tells its winner hardly better than a coin.
What arrives decides more, and the orders given in it add 3 points of AUC.

**Orders in fights.** From 5 s before a fight to its end, each side gives its
army near the fight 3.0 orders per unit (winners 3.33, losers 2.71). Its
players give a median of 11.8 clicked army gestures per minute there, about
their rate over the whole game (12.7). 26% of sides attack a single unit
(focus fire), 73% move some units away from the fight, 77% send units into it
from outside, and 2.9% of orders are attack-moves. Kiting, alternating moves
away and attacks, was not measured.

## Baselines

On the validation split (299 games), leaving out repeats.

**Attacks on a unit.** Of the enemy units in sight or radar (a median of 77 to
87), rank of the target by distance from the ordered units' middle:

| command         | gestures | nearest | 3 nearest | 10 nearest | median rank |
| --------------- | -------- | ------- | --------- | ---------- | ----------- |
| ATTACK          | 20,009   | 26.9%   | 49.8%     | 78.5%      | 3           |
| UNIT_SET_TARGET | 36,765   | 15.8%   | 34.7%     | 68.1%      | 5           |

**Places of moves and attack-moves.** Share of orders whose place is within
400 / 800 map units of what a rule picks; an order for which a rule has
nothing to point at counts as a miss:

| rule                                   | all 400 | 800   | clicked 400 | 800   | with a structure hurt 400 | 800   |
| -------------------------------------- | ------- | ----- | ----------- | ----- | ------------------------- | ----- |
| stay where the units are               | 33.0%   | 61.1% | 31.9%       | 60.6% | 37.9%                     | 68.0% |
| the nearest enemy in sight or radar    | 40.0%   | 74.4% | 41.5%       | 72.8% | 43.0%                     | 80.2% |
| the nearest own unit hurt in 30 s      | 52.3%   | 66.7% | 48.6%       | 63.4% | 65.7%                     | 81.7% |
| the nearest own structure hurt in 30 s | 12.1%   | 19.3% | 10.6%       | 17.5% | 32.1%                     | 51.2% |
| the place of the units' previous order | 75.4%   | 86.8% | 73.8%       | 84.4% | 78.0%                     | 88.8% |
| the nearest own structure              | 29.8%   | 49.6% | 26.3%       | 44.9% | 43.9%                     | 66.8% |
| any of enemy, unit hurt, previous, own | 89.0%   |       | 87.5%       |       | 93.5%                     |       |

The previous order's place is the strongest rule, because a player moves a
group in steps of a few hundred map units. A rule this good at 400 map units
says little at the scale of a fight: a Pawn (speed 87) moves about 430 map
units in the 5 s between snapshots, scouts twice that. The "with a structure
hurt" columns are the orders given while one of the player's structures was
hurt in the last 30 s. In those, moving to the hurt structure is right within
400 for 32%.

**Defences.** Where the orders to build a defence are placed, median map
units:

| defence orders                   | count   | from the builder | from own structures | from the last enemy seen | within 800 of it | from an own unit hurt | within 800 of it | along the way |
| -------------------------------- | ------- | ---------------- | ------------------- | ------------------------ | ---------------- | --------------------- | ---------------- | ------------- |
| all                              | 54,399  | 304              | 224                 | 620                      | 60.5%            | 379                   | 50.3%            | 0.32          |
| with an own unit hurt in 30 s    | 39,367  | 273              | 200                 | 547                      | 69.6%            | 379                   | 69.5%            | 0.33          |
| other structures, for comparison | 204,587 | 357              | 170                 | 2,560                    | 16.0%            | 1,081                 | 19.6%            | 0.06          |

"The last enemy seen" is the nearest enemy unit the team had in sight or radar
in the last minute, at the last place it was seen there. Defences go where the
enemy was seen and units were hurt: 60.5% within 800 of the last enemy seen,
against 16% for other buildings. They go a third of the way to the enemy side,
against 6% for other buildings, and still next to the builder (304).

## What the state lacks

None of these stops a first model; each limits what it can learn.

The health of structures
: Snapshots list only mobile units and units being built
  ([`policy-table.md`](policy-table.md#what-state-format-7-lacks)). A building
  under attack is seen once per enemy team (its first hit) and when it dies.
  16% of hurt events are on structures, and none of them says how hurt the
  structure is. Repairs and the choice between defending and abandoning need
  it.

Every hit, and who shoots at what
: `hits` has only a unit's first hit by each enemy team; later damage shows as
  health drops of mobile units between snapshots (31% of hurt events) or per
  team and second without a place (`damage`). The attacker is known for first
  hits and kills only. Which unit fires at which, weapon ranges in use and
  focus fire on the enemy's side cannot be read; the unit files give ranges,
  but not the target.

Places between snapshots
: Units are placed every 5 s. A Pawn moves about 430 map units in that time,
  as far as the radius the baselines use. An army model that decides every few
  seconds needs places every second, at least for the army and in fights.

What the team remembers of the enemy
: The loader gives the enemy units in sight or radar now. Players also act on
  what they saw earlier: 0.7 to 0.9% of attacks go to a unit out of sight, and
  3.7% of army places lie where an enemy was seen in the last minute but is
  not now. Remembered buildings and last-seen places can be rebuilt from the
  `sight` timeline (as this pass does for a minute) without a new export.

Terrain
: Nothing about height, slopes or chokepoints is in the state or the tables.
  The map file has the height map (the metal spots are read from the same
  archive). Whether terrain predicts fights was not measured.

After minute 20
: The re-simulations stop at 20 minutes. Army gestures are still 33 a
  player-minute then, so late-game army play is not in the data.

The units of an order
: The replay gives which units each order went to (the selection). The state
  gives their places and classes. Their queues and current orders (move goal,
  attack target) are not written. That matters more for the army than for
  builders, since half of the army's orders are a held button repeating a
  move.

### An army-order table

The parts of this pass hold almost everything a table of army orders needs,
but not in the form a model reads. Building one is cheap, minutes on top of
the parts with the policy table's timelines. It is not built here. The
proposed design, for the model that
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
decides on:

Rows
: One per army step of a player: a gesture to at least one army unit, its
  held-button repeats folded into it (`repeat`), keyed like the policy table
  by `match_id`, `player_slot` and a `step_index` in the order of the replay's
  stream, with the splits of
  [ADR 0016](../decisions/0016-evaluate-on-held-out-games.md). That is 16.4
  million steps for the 2,991 games (of 27.8 million army gestures), 15.5
  million without the gestures that set a state.

The order
: `frame`, `state_frame` (the frame before), `command` (move, attack-move,
  attack a unit, set target, patrol, guard, stop, load, unload, self-destruct;
  states apart), `origin`, `shift`, and the units it went to as a list of unit
  ids with their classes. The selection is the decision a model has to make
  first.

The target
: For a unit: its id, side, class and whether it was in sight, on radar only
  or remembered (`target_status`, `target_seen` as here). For a place: `x`,
  `z`, and for a formation move the spread of its places.

The anchors
: For the place, a pointer at an entity plus an offset, as ADR 0006 does for
  structures. The candidates are the units' middle, the nearest enemy in sight
  or radar, the nearest enemy seen in the last minute, the nearest own unit or
  structure hurt in the last 30 s, and the previous order's place. The rules
  above show that one of them is within 400 map units for 89% of orders.

The context
: The open threats of the player (kind, age, place: the `episodes` here), and
  the entities from the policy table's loader, which already gives the enemy
  in sight and radar. Two things would be added to it: the units' last orders,
  and a memory of the enemy seen in the last minute.

## Recommendation

In order of the evidence for it.

1. **The builders' and factories' policy should see threats and answer them
   with its existing answers.** It should take as inputs the player's hurt
   events of the last 30 to 60 s (place, class of the unit hurt, class of the
   attacker) and the enemy seen in the last minute. Then it can put defences
   where units were hurt and the enemy was seen: 50 to 70% of defences are
   ordered within 800 map units of them, against 16 to 20% of other buildings.
   It can order anti-air defences after air attacks (14.6% against 5.3%),
   repairs near the threat, and more army from factories after front attacks
   (33% against 14% within 15 s). The policy's place pointer needs these as
   anchors: a hurt own unit or structure and the last enemy seen.
2. **Move the commander and builders out of danger.** When the commander is
   hurt, 36% of players move builders away within 15 s, against 6% at a quiet
   moment, and 46% repair near it. This is one rule-sized decision (a move
   away from the threat, then back to work) that the builders' models do not
   make today: they decide only for idle builders.
3. **A first army model should decide per group, where to send it.** 87% of
   army gestures are moves, 89% point at a place, and a clicked gesture moves
   a median of 4 units. The decision is a group (a selection) and a place,
   pointed at as an anchor plus an offset. Attacks on single units are 1.3%
   and set-target orders mostly a widget's. The first answers to learn are the
   clearest ones: send army to a threat (52% against 22% within 15 s for the
   front) and pull units hurt away from home back (47% against 5%).
4. **The model should not decide per unit, nor per fight, yet.** Per-unit
   orders (focus fire, kiting) are rare in the data and their effect cannot be
   read from the state. Who wins a fight is not predictable from what is known
   before it (AUC 0.64), so a fight-level model has no target to learn from
   these replays. More army at the peak wins 59% of fights, so reinforcing,
   which players do in 77% of fights, is the fight-level behaviour with the
   clearest payoff.
5. **The human-like limits leave room.** Players give a median of 6.2 clicked
   army steps a minute (9.6 in the best band), and about half of their clicks
   go to the army. With the 30-40 band's budget of 90 actions a minute
   ([ADR 0004](../decisions/0004-play-under-human-like-limits.md)), the bot
   can command the army as people do if most of its army actions are group
   moves. Holding a button, the 45% of moves that repeat, should not be
   imitated as separate decisions. A reaction delay for threats can be drawn
   from the times above (a median of 4.5 s for the front and the commander,
   7.5 to 8.5 s for raids and sightings, faster with skill), as for idle
   units.
