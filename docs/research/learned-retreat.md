# A learned retreat: what players do after a hit, and what to learn

## Summary

**Copying what players do after a unit is hit would learn "stay", and in the
bot's own fights that is what it does: the copying model would start no
retreats at all.** Players almost never pull a unit out by its health. After a
ground unit crosses BARb's retreat threshold, its player moves it back within
10 s 4-13% of the time and orders it back 2-3% of the time; whether the
threshold is crossed tells nothing about whether the player pulls the unit
back. A model trained to copy that, read on the 60 games of the retreat arm,
starts 0 retreats per game at a 50% cut and 0.2-2.6 at 30%. The rule starts
664\.

**Leaving is what helps, in the bot's own games.** At the moment a unit
crosses its threshold, a unit that stays (arm 0, where nothing pulls a unit
back) dies within 30 s 71-97% of the time; a unit the rule pulls back (the
retreat arm) 8-52%, by how the local fight looked. The units the rule pulls
back and still loses were outweighed when it fired (73% against 42% of those
that lived), not further from home.

**The label to learn is the risk that the unit dies in the next 20 s if it
stays, learned from what happened to players' units, not from what players
chose.** Fitted with the trees the library already evaluates, it ranks
held-out moments well (AUC 0.82 against 0.58 for the rule's trigger) and keeps
that on the bot's own fights (0.83-0.85). In arm 0 its predicted death rate is
within 0.05 of the measured one above 40%. Cut at 0.85, it would start 161-220
retreats per game in the bot's fights. That is about as many as the rule
starts for units that are still alive 2 s later. It fires 1-2 s before the
rule, at 69-70% health instead of about 40%.

**Comparing the outcome of leaving with the outcome of staying, unit by unit,
says "leave" at 80-90% of all moments.** That would pull nearly every unit out
at its first hit. Over 30 s a unit that leaves almost always comes out ahead
of one that stays, because the score does not count what fighting does for the
rest of the army. It is not used as the decision.

What can be used:

- The SQL in `tools/sql/learned_retreat/` reads the state exports directly.
  For every second an army unit took enemy damage it gives what the team could
  see, and what the unit did and suffered after
  ([`tools/learned_retreat_data.py`](../../tools/learned_retreat_data.py)).
  The same SQL reads the bot's own games.
- The base rates and the outcome tables below
  ([`tools/learned_retreat_report.py`](../../tools/learned_retreat_report.py)).
- The screen
  ([`tools/learned_retreat_screen.py`](../../tools/learned_retreat_screen.py)):
  a label is scored on players' held-out games *and* on the bot's own fights.
  That second reading is the check that the earlier army models lacked.

[Machine-learning terms](../reference/architecture.md#the-terms). Terms used
here:

Label
: The answer a model is trained to give for each example: here, either "the
  player pulled the unit back" or "the unit died soon after".

Imitation (behaviour cloning)
: Training a model to give the answer the player gave, in the state the player
  was in.

Gradient-boosted trees
: Many small decision trees, each correcting the errors of the ones before;
  the library already evaluates them for the army (`ArmyTrees.h`).

AUC
: The chance that the model scores a random "yes" moment above a random "no"
  moment: 0.5 is guessing, 1 is perfect. It says how well the model ranks, not
  whether its numbers are right.

Calibration
: Whether the model's numbers are right: of moments given 80%, do 80% die?

Confounding
: A third thing that drives both the choice and the outcome. Here: a unit
  whose player is watching it is both more likely to be pulled back and more
  likely to be handled well in other ways.

## The data

2,174 clean games have a state export of format 8 (`clean_games`, clean and
checked). The study used 600 of them, drawn at random (seed 1): 299 on All
That Glitters, 267 on Supreme Isthmus and 34 on Rosetta. 478 are training
games and 122 are validation or test games of the clean split. It also used
the 60 games of arm 0 (the per-class general) and the 60 of the retreat arm.
In those, only Reason8's units are counted.

What the export holds, at the grain needed:

Damage per unit
: `unit_damage`: damage per damaged unit, attacker and second, with both types
  and teams. Every row of the sample has its attacker.

Health and place over time
: `positions` every second and `units` every 5 s: every finished mobile unit
  with its health. A unit's first seconds before its first 5 s snapshot are
  left out (its type and owner come from the snapshot).

Orders per unit
: `army_queues`: a unit's queue each time it changes. A whole new queue
  (`set`) or orders added at its end count as a new order. The engine's own
  progress (`head`, plain `drop`) does not. A widget's orders look the same as
  the player's.

What each team could see
: `visibility`: an enemy entering and leaving an ally team's sight and radar.
  Enemy army in sight is counted by its type's metal. Radar blips are counted
  only as a number, without type. Enemy defences count whether the team had
  seen them or not.

What is missing
: Where a unit's factory haven is (the rule's destination); distance to the
  player's start stands in for it. Whether a step back is kiting or leaving.
  The rule's own decisions, which the event file logs only as totals per
  player.

Definitions:

- **Army unit:** raider, assault, artillery, anti-air, support, air or naval,
  by the army table's classes. "Ground and naval" leaves out air.
- **Hit second:** a second in which an army unit took enemy damage.
- **Fight entry:** a hit second with no enemy damage to the unit in the 20 s
  before.
- **Threshold crossing:** the first hit second of a fight at which the unit's
  health is at or under BARb's retreat health for its type. That is when the
  rule would send it back. The thresholds are read from the Reason8 hard
  profile's `behaviour.json` (0.5 for fighters without their own).
- **Left by position within T:** alive at T, at least 40% of its top speed
  times T further from where its attacker stood, and at least 20% of it closer
  to its own start.
- **Ordered back within T:** a new move, fight or patrol order, given within
  T, to a place at least 300 elmos closer to its start and 300 further from
  its attacker.
- **Local balance seen:** the unit's metal plus its side's army metal within
  600 elmos, against the enemy army metal in the team's sight plus enemy
  defences within 600. Ahead: at least 1.5 times. Behind: under 0.67 times.
- Moments where the unit dies within 2 s are left out: nothing done after the
  hit could save it, and it would count as staying.

## How often players pull a unit back

At fight entries, in percent:

| class     | entries | ordered back 3 / 5 / 10 / 20 s | moved back 3 / 5 / 10 / 20 s | rule fires |
| --------- | ------: | ------------------------------ | ---------------------------- | ---------: |
| raider    | 409,862 | 0.7 / 1.0 / 1.7 / 3.0          | 5.8 / 5.1 / 3.4 / 1.6        |       13.0 |
| assault   | 386,369 | 0.6 / 0.9 / 1.8 / 4.0          | 13.8 / 12.9 / 9.6 / 4.9      |       11.8 |
| artillery | 125,608 | 0.7 / 1.1 / 1.7 / 3.3          | 13.0 / 12.7 / 11.0 / 7.0     |       20.4 |
| naval     |  79,421 | 1.5 / 2.1 / 3.5 / 6.6          | 15.1 / 15.5 / 13.6 / 9.3     |       11.5 |
| antiair   |  25,649 | 1.1 / 1.4 / 2.3 / 3.7          | 7.3 / 7.4 / 6.8 / 4.9        |        9.6 |
| support   |   4,931 | 1.0 / 1.5 / 2.4 / 4.6          | 16.8 / 15.5 / 12.4 / 7.1     |       24.5 |
| air       | 702,982 | 2.3 / 3.0 / 4.1 / 5.3          | 8.8 / 5.2 / 2.5 / 1.3        |       69.3 |

"Moved back" falls with longer windows: it asks the unit to be alive and still
away at the end, and units that step back come forward again or die.

Ground and naval, ordered back / moved back within 10 s, in percent:

| split                                         | ordered back | moved back | rule fires |
| --------------------------------------------- | -----------: | ---------: | ---------: |
| hit seconds, health over 75%                  |          1.9 |        8.7 |        0.6 |
| hit seconds, health 50-75%                    |          2.2 |        9.9 |        6.2 |
| hit seconds, health 25-50%                    |          2.2 |        9.5 |       94.9 |
| hit seconds, health 25% or less               |          2.3 |        8.7 |       98.1 |
| hit seconds at most 50% health, no enemy seen |          2.8 |       12.1 |       97.2 |
| hit seconds at most 50% health, ahead         |          2.2 |        9.7 |       95.4 |
| hit seconds at most 50% health, even          |          2.0 |        8.1 |       96.1 |
| hit seconds at most 50% health, behind        |          1.8 |        4.6 |       96.6 |
| fight entries, minutes 0-10                   |          2.6 |       11.6 |       11.5 |
| fight entries, minutes 10-20                  |          2.4 |       10.3 |       14.4 |
| fight entries, minutes 20-30                  |          1.9 |        6.5 |       14.1 |
| fight entries, minutes 30 on                  |          1.2 |        3.6 |       12.7 |
| fight entries, skill under 15                 |          1.7 |        7.0 |       12.9 |
| fight entries, skill 15-25                    |          1.7 |        7.3 |       13.0 |
| fight entries, skill 25-35                    |          2.0 |        7.6 |       13.3 |
| fight entries, skill 35 on                    |          2.5 |        8.8 |       14.4 |
| fight entries, All That Glitters              |          1.7 |        7.6 |       13.9 |
| fight entries, Rosetta                        |          2.6 |        9.1 |       14.4 |
| fight entries, Supreme Isthmus                |          2.1 |        7.3 |       12.3 |

- **Health does not move players.** A unit at 25% health is pulled back as
  often as one at 90%.
- **Behind, players pull back less, not more** (4.6% against 9.7% ahead). The
  units that would need it most are the ones players leave in, or that die
  before they can leave.
- **Better players pull back a little more often** (8.8% against 7.0%), and
  everyone less as the game grows (11.6% before 10:00, 3.6% after 30:00).
- **When players do give a hit unit a new order, it is rarely "back".** Of
  fight entries with a new order within 5 s, 8-14% send the unit back, 2-16%
  at the enemy, and 64-73% are moves; 17-31% are attack orders on a unit.

Per player and game, ground and naval: on All That Glitters 101 threshold
crossings, 53 of them with the unit alive 2 s later, of which players move 4.6
back within 10 s and order 1.0 back. Supreme Isthmus: 83, 44, 3.6 and 1.0.
Rosetta: 126, 60, 6.3 and 1.7. **The rule would pull back about ten times as
many units as players do.** In the retreat arm the rule fired 58 times per
player and game by this reconstruction (33 with the unit alive 2 s later). Its
log counts 83 (664 per game of 8 players). The reconstruction counts one
retreat per fight. The log also counts units sent back again after a partial
repair, and BARb may set thresholds at run time that differ from the profile
file.

## What happens to units that leave and units that stay

Ground and naval fight entries, by the local balance the team saw, in percent:

| balance seen  | choice                    | entries | died in 30 s | fought again, alive at 60 s |
| ------------- | ------------------------- | ------: | -----------: | --------------------------: |
| no enemy seen | moved back                |  23,935 |          9.2 |                        72.4 |
| no enemy seen | ordered back, not clear   |   4,388 |         25.0 |                        59.0 |
| no enemy seen | stayed, given other order |  93,353 |         30.1 |                        50.8 |
| no enemy seen | stayed, no order          | 221,978 |         41.7 |                        42.1 |
| ahead         | moved back                |  36,126 |         15.0 |                        64.6 |
| ahead         | ordered back, not clear   |   5,092 |         40.5 |                        42.1 |
| ahead         | stayed, given other order | 116,409 |         41.3 |                        41.5 |
| ahead         | stayed, no order          | 276,737 |         65.5 |                        22.6 |
| even          | moved back                |  11,877 |         21.6 |                        58.2 |
| even          | ordered back, not clear   |   1,514 |         55.4 |                        31.3 |
| even          | stayed, given other order |  29,102 |         52.6 |                        33.3 |
| even          | stayed, no order          |  90,671 |         81.2 |                        12.1 |
| behind        | moved back                |   6,078 |         32.7 |                        44.7 |
| behind        | ordered back, not clear   |   1,316 |         76.4 |                        15.3 |
| behind        | stayed, given other order |  17,907 |         74.8 |                        15.7 |
| behind        | stayed, no order          |  95,357 |         93.3 |                         3.5 |

This table cannot say what leaving does, for three reasons:

- **"Moved back" requires being alive 10 s later**, so it keeps the units that
  survived the first 10 s.
- **Units given any order had their player's attention.** Units that stayed
  with another order die about half as often as units left alone. A unit
  ordered back that did not get clear dies like one given another order. Among
  players, an order back does not visibly beat any other order.
- **Units leave fights that are already lost, or easy to leave.** Within a
  balance band, the enemy in full against own metal is about the same for
  units that left and units that stayed. Behind, it is 3.7 against 7.0: the
  units left in were in worse spots.

### The bot's own fights give a cleaner answer

Arm 0 and the retreat arm play the same 60 starts with the same model. In arm
0 nothing pulls a unit back; in the retreat arm the rule does at every
crossing. No player chooses which units leave. At threshold crossings of
Reason8's ground and naval units, alive 2 s later:

| balance seen  | arm 0 crossings | died in 30 s | net metal | retreat arm crossings | died in 30 s | net metal |
| ------------- | --------------: | -----------: | --------: | --------------------: | -----------: | --------: |
| no enemy seen |             716 |         70.9 |    -0.516 |                   628 |          8.1 |    -0.021 |
| ahead         |           3,494 |         76.3 |    -0.459 |                 5,265 |         27.6 |    -0.129 |
| even          |           2,382 |         90.6 |    -0.575 |                 3,653 |         41.2 |    -0.201 |
| behind        |           2,807 |         96.6 |    -0.606 |                 3,900 |         52.2 |    -0.289 |

Net metal is what the unit destroyed in the next 30 s less its own metal if it
died, per metal it cost, clipped to -1..3. **Leaving gains 0.3-0.5 of the
unit's cost in every band.** It also lowers what the unit destroys (0.31-0.36
of its cost in arm 0, 0.15-0.23 in the retreat arm), which is what a per-unit
score cannot weigh against the team's fight. The two arms meet different
crossings: units saved by the rule cross again later. Of the retreat arm's
crossings, 46-63% moved back by this study's definition. The rule sends units
to a haven that is not always away from the attacker.

## Where the rule's retreats die

The retreat arm, Reason8's ground and naval units at threshold crossings,
units dying within 2 s included (25,022, 417 per game):

| split                    | crossings | died in 60 s | outweighed | health | travel home |
| ------------------------ | --------: | -----------: | ---------: | -----: | ----------: |
| lived 60 s               |     8,272 |            0 |       42.0 |     44 |        58 s |
| died within 60 s         |    16,750 |          100 |       73.3 |     36 |        55 s |
| balance seen: none       |       690 |         16.8 |       10.9 |     42 |        62 s |
| balance seen: ahead      |     7,250 |         48.2 |        8.6 |     43 |        58 s |
| balance seen: even       |     6,435 |         67.2 |       68.6 |     40 |        57 s |
| balance seen: behind     |    10,647 |         82.8 |      100.0 |     36 |        54 s |
| health at crossing 25-50 |    18,012 |         63.2 |       62.7 |     42 |        56 s |
| health 25 or less        |     5,662 |         85.2 |       70.9 |     16 |        52 s |

Outweighed: enemy metal within 600 elmos, in full, above the unit's and its
side's. Health and travel home are medians: distance to the start over top
speed. **The units the rule loses were outweighed and lower when it fired, not
further from home.** Travel time is the same for both. A retreat that starts
earlier, where the unit is outweighed, is what would save more of them.

## Options for the label

What similar projects did, in short:

- **Imitation from replays alone falls short of play.** AlphaStar's agent
  trained only on human replays was clearly weaker than the one improved by
  playing. In its offline follow-up (AlphaStar Unplugged), methods that weigh
  replay actions by their estimated outcome improved on plain imitation by a
  modest margin. Reason8's own earlier army models copied players well offline
  and failed in play for the reason measured here.
- **Classic StarCraft bots decide attack-or-retreat per squad.** They simulate
  the local fight (UAlbertaBot and Steamhammer use a combat simulator) and
  retreat when it is predicted lost. That is a hand-written model of the
  fight's outcome, not learned, and it decides for a group.
- **Weighing imitation by the outcome** (advantage-weighted imitation) needs
  an estimate of how much better each action was than the average. In this
  project's team-level outcome study it rewarded the states players were in,
  not their answers ([`army-outcomes.md`](army-outcomes.md#summary)).

What was not tried: learning per group or per squad, and learning in the bot's
own games.

The options, with what the screen measured:

1. **Copy players' pulls back (imitation).** Cheapest: the labels exist. On
   held-out games it ranks moments somewhat (AUC 0.69; the rule's trigger
   0.505, health 0.51). On the bot's fights it starts 0 retreats per game at a
   50% cut. **Rejected: the trap measured.**
2. **Death risk if the unit stays, with a cut-off.** The same data and one
   model. It learns from what the game did to players' units, which does not
   depend on where players looked. It learns *when* to leave; where to go and
   when to return stay BARb's for now. The cut-off is a chosen number, to be
   tuned in games. **Recommended.**
3. **Outcome of leaving against outcome of staying (two models; the
   advantage-weighted family).** Moderate cost. It says leave at 81-85% of the
   bot's moments, and at margin 0 it would start 300-437 retreats a game at
   86% health (132-177 at 67% health with a margin of 0.25 of the unit's
   cost). The leave model does not carry over to the bot's fights (R² of -0.16
   on the retreat arm's units that moved back). It predicts staying 0.18 of a
   unit's cost better than arm 0 measured. **Not now:** the per-unit score
   does not count what fighting does for the rest of the army.
4. **Learn from the bot's own games**: vary the retreat cut-off at random per
   fight and fit the outcome on the bot's own fights. There, nobody's
   attention picks the units. Hundreds of games, about 2 h per 60 on Fractal.
   **The next step if option 2 only ties the rule.**

## The screen

The 600 games split by the clean split: 478 training games (2.65 million hit
seconds of ground and naval units alive 2 s later), 122 held-out games (0.65
million). XGBoost, binary logistic, learning rate 0.1, 600 rounds, depth 3 and
6\. It took about 3 minutes of the RTX 4090 in all; the screen peaks at 8.7 GB
of memory, the extraction of the 600 games at about 3 GB in 10 minutes.

### The recommended label: dies 2-20 s later, among units that stayed

Fitted on hit seconds where the unit neither moved back nor was ordered back
within 10 s.

| model                      | log-loss | AUC   | notes                                 |
| -------------------------- | -------: | ----- | ------------------------------------- |
| base rate (0.559)          |    0.686 | 0.5   |                                       |
| the rule's trigger         |    0.669 | 0.584 | 0.70 die when it fires, 0.50 when not |
| health alone               |        - | 0.645 |                                       |
| trees, depth 3             |    0.512 | 0.822 |                                       |
| trees, depth 6             |    0.508 | 0.826 |                                       |
| depth 3 on arm 0's fights  |        - | 0.828 | measured 0.689, predicted 0.662       |
| depth 3 on the retreat arm |        - | 0.845 | measured 0.577, predicted 0.657       |

Calibration on arm 0, where the bot's units always stay (depth 3; predicted
and measured death rate in tenths of the prediction):

| predicted | 0.08 | 0.16  | 0.25  | 0.35  | 0.45  | 0.55  | 0.65  | 0.75   | 0.85   | 0.93  |
| --------- | ---- | ----- | ----- | ----- | ----- | ----- | ----- | ------ | ------ | ----- |
| measured  | 0.01 | 0.07  | 0.16  | 0.34  | 0.46  | 0.58  | 0.70  | 0.81   | 0.91   | 0.97  |
| moments   | 254  | 2,315 | 4,274 | 5,446 | 6,615 | 7,888 | 9,782 | 13,516 | 17,464 | 9,517 |

Retreats it would start per game, the first moment of a fight at or over the
cut (depth 3; median health then; share of those moments where the rule fires
too):

| cut  | arm 0's fights | retreat arm's fights |
| ---- | -------------- | -------------------- |
| 0.5  | 297, 83%, 0.14 | 425, 84%, 0.11       |
| 0.7  | 256, 75%, 0.21 | 354, 76%, 0.16       |
| 0.8  | 205, 71%, 0.26 | 281, 72%, 0.20       |
| 0.85 | 161, 69%, 0.29 | 220, 69%, 0.24       |
| 0.9  | 95, 65%, 0.33  | 133, 66%, 0.28       |

The rule, on the same moments (alive 2 s later): 157 per game in arm 0's
fights, 224 in the retreat arm's; 664 logged in the retreat arm, units about
to die included.

At the rule's crossings in arm 0, the risk tells the units that will die
within 30 s from those that will not (AUC 0.78). At a 0.8 cut it has already
fired at 70% of those crossings, a median 1 s earlier at 55% health. 93% of
those units die if they stay, against 69% of the rest. In the retreat arm the
rule's retreats that started where the risk had reached 0.8 died 44% of the
time, against 22%: the rule pulled them too late.

**Health of the model:**

- **Depth 3 is still improving when training ends:** held-out loss 0.524,
  0.516 and 0.512 after 100, 300 and 600 rounds, 0.0009 in the last 100. Depth
  6 is flat from round 453.
- **Training against held-out:** 0.494 against 0.512 at depth 3 (a gap of
  0.018), 0.466 against 0.508 at depth 6 (0.042).
- **Size was varied:** depth 3 and 6 here, and depth 8 on a first 160-game run
  (held-out AUC 0.822, 0.826 and 0.822). Size barely matters.
- **Examples per node:** 268 at depth 3 (8,878 nodes), 42 at depth 6. Seconds
  of one fight are alike, so the examples that really differ are fewer: about
  0.8 million fight entries in the training games.
- **What it can hide:** the score is on seconds after a hit, not on fights. A
  good AUC says the model ranks who dies, not that leaving saves them. The
  arms show leaving saves units at the rule's crossings; that it saves them at
  70% health too is not measured. Calibration falls off in the retreat arm
  (0.66 predicted, 0.58 measured), whose units are fresher after repairs.

### The two other labels

Imitation, moved back within 10 s (all hit seconds; base rate 0.096): held-out
log-loss 0.296 at depth 3 and 6 against 0.317 for the base rate; AUC 0.692 and
0.696. It is still improving at depth 3 (0.0002 in the last 100 rounds), best
at round 265 at depth 6. Training against held-out: 0.278 against 0.296. On
the bot's fights its mean is 0.10. It cannot pick out the rule's retreats in
the retreat arm (AUC 0.50). Retreats per game at cuts of 0.1 / 0.2 / 0.3 /
0.5: 123-174 / 13-24 / 0.2-2.6 / 0.

Outcome, two regressions of net metal over 30 s (stayed: 575,745 held-out
moments; moved back within 3 s: 62,104):

- **Held-out fit:** R² 0.21 and 0.22 for staying, 0.15 for leaving, at depth 3
  and 6; depth 6 overfits the leave model (best round 305, 6 examples per
  node).
- **On the bot's fights:** arm 0's staying units measured -0.395 against
  -0.211 predicted (R² 0.06). The retreat arm's moved-back units measured
  0.003 against -0.138 predicted (R² -0.16).
- **Leave better:** in 81% of held-out players' moments and 84-85% of the
  bot's; 91% at the rule's crossings.

## Design for stage 2

**What a decision is:** per unit, checked every 0.5 s (as the retreat arm
does) for each ground or naval army unit that took enemy damage in the last
second. The unit leaves when the risk reaches the cut, at most once per fight.
Air keeps the rule's trigger: the model is not fitted on air, and planes
retreat to pads.

**Outputs:** leave or stay. Where to (the factories' closest haven) and when
to return (over 98% health) stay as in the retreat arm. They are labelled
stopgaps, so that the game compares the learned *when* with the rule's *when*
and nothing else.

**Inputs, all known to the unit's team:**

- the unit's health, its health 5 s before, damage taken in the last 1 s and 5
  s (share of full health) and metal it destroyed in the last 5 s;
- its type's metal, health, speed and range, its class;
- the game minute and the seconds since the fight started;
- own side's and own army metal and units within 600 elmos;
- enemy army metal and units in sight within 600 elmos, radar blips, enemy
  defence metal;
- distance to its start and how far forward it stands between the two starts.

**Model:** gradient-boosted trees, binary logistic, depth 3, about 600 trees.
The library evaluates them already. Depth 6 gains nothing here, and a tree
walk of a few thousand comparisons is a few microseconds per unit.

**Judged offline by:**

- held-out AUC and log-loss against the base rate, the rule's trigger and
  health alone;
- calibration on arm 0's fights;
- retreats per game on the bot's fights against the rule's, with the health
  they start at;
- how well it tells, at the rule's crossings, the units that will die from
  those that will not.

Only the games test whether leaving earlier pays.

**Budget for stage 2:**

- *Hypothesis:* a trigger learned from players' units' deaths pulls units out
  1-2 s earlier and only where they are about to be overrun. It trades at
  least 0.955 metal destroyed per metal lost with no more retreats than the
  rule.
- *Change:* the risk model trained on all clean games with state exports
  (2,174 now). The library computes the same inputs for its units, checked by
  `bot check --state` on 1 game. In the retreat arm's `Retreat()`, the health
  threshold is replaced by risk at or over the cut for ground and naval units.
  Two arms: cut 0.85 (about the rule's count) and 0.8.
- *Baseline:* the retreat arm on the same 60 starts, 0.955 (0.885-1.024),
  built metal at 20:00 x1.49. Arm 0: 0.669.
- *Stop rule:* pass if either arm's trade is at least 0.955 and its built
  metal at 20:00 at least x1.40 (the retreat arm's lower bound). Fail if both
  arms' upper bounds are under 0.955; then go to option 4. In between, report
  and ask. 60 games tell apart only differences of about 0.07 or more.
- *Runtime:* extraction of 2,174 games about 40 minutes on 4 threads with 3 GB
  for DuckDB, training a few minutes on the RTX 4090 with about 12 GB of
  memory, the library work, then 2 x 60 games of 20.5 minutes through the job
  queue (about 2 hours with 9 at once on Fractal, 6.5 GB per game, no GPU).

The label departs from "learned from what players do" and is the maintainer's
decision; stage 2 waits for it.
