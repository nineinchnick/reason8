# The army's general, offline

## Summary

**The first general fails its offline stop rule.** It is a small network that
says how much of a player's army each area of the map should hold, every 30 s
and when something happens. On held-out moments where the army moved, it
predicts where the army stands 60 s later 15% better than "the army stays
where it is". The rule asked for 20%. Neither a network five times bigger nor
twice the training changed that (15% and 15%). It does put army on the enemy's
half almost as often as players: 8.7% of its metal 60 s later, against
players' 9.9%.

**It also falls into the trap that keeps the live army at home.** Shown the
state a team of bots that never leaves its base shows, with every army at its
start, it sends 1.3% of the army to the enemy's half, against players' 9.9%.
Shown the army as the live controller really left it, it sends 1.5-5%, against
players' 4-13%. Training with that state in 30% of the examples fixes the
first check (8.2%) and reaches about half of players' rate in the second
(2.5-11%), at a cost of 1 point on the main score.

**Per class, the general keeps each class where players keep it.** A version
with one map per class of unit (raiders, assault, artillery, anti-air,
support, air, naval), trained on all 3,610 training games, is 19% better than
"stay" on the whole army and 23-29% for raiders, assault, artillery and
support. It puts artillery and anti-air behind the assault units by the same
margins players do. Anti-air, air and naval are learned weakly (5-10%). From
the live controller's layouts it still sends too little forward (2.5-3.6%
against players' 4-10%). Trained on the 1,738 clean games only, the version
the game plays, it scores about half a point lower on the same clean moments,
about the noise between two runs.

**In the game the per-class general fails its stop rule.** In 60 games against
BARbLimited, played by the matching, the clean version destroys 0.67 metal per
metal lost (BARb's army 1.10, the all-army general with its dispatcher 0.62),
and 12.6% of its units are never ordered (5% allowed). Built metal at 20:00
passes: x1.33 the opponent's, against BARb's x1.70 and the old general's
x1.13. Placing each class, with most units used, does not close the trading
gap.

What can be used from it:

- **The data.** The SQL builds a player's view per area of the map at about 1
  s a game; 600 training games give 768,157 moments. Events (pings, threats,
  losses, sightings, arrivals) come from tables that already exist.
- **The target.** Where the army stood later, from the re-simulated state, is
  learnable without clicks. The network beats "stay" by 27% on the moments the
  army moved more than one cell's width on average, and by 29% at 120 s; the
  rule's own moments (10% of the metal changed cell) are mostly small moves
  across cell borders.
- **Events add little.** Without them the score drops from 14.7% to 14.0%.
  They add more when the army's own position is hidden (4.9% against -2.6%).
- **Train against the at-home state.** Any general that reads the team's
  armies must be trained or checked on the states a team of bots makes.

## Context

The click-level army models learned to resend units to where they were last
sent. Fed their own short history in the game, they kept the army at home: its
metal was never on the enemy's half, against 2-13% for players. A retrain that
hid the earlier points passed its offline check, and the live army still put
98% of its points on its own half. The general decides at the level players
plan: which areas the army holds over half a minute or more, from where the
army really went, not from clicks
([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)).
[Machine-learning terms](../reference/architecture.md#the-terms).

## Method

Games
: The army models' 24 held-out games (8 per map) are the held-out set. The
  network trains on 600 games of the policy table's training split, the army
  models' 24 training games among them: all are re-simulated in state format
  8, and building one game's examples takes about a second. The other 275
  held-out games of the policy table are a second check.

Areas
: Cells of 1,024 map units: this divides all three maps exactly, gives at most
  12 x 12 cells (Glitters 6 x 10, Rosetta 10 x 8, Isthmus 12 x 12), and a cell
  is about one fight's area (threats within 800 units are one threat).
  Clusters of metal sites were not used because armies also stand where there
  are none, in the middle. The map is flipped so the player starts in the low
  corner, and cells off the map are masked.

Moments
: Every 30 s from 0:30 to 18:00 while the player has army, and at events: a
  teammate's ping (one asking for help apart), a threat to the player opening,
  a threat to any ally with 2,000 or more metal of enemy army seen (a big
  fight), the player losing an extractor or a builder, the team first seeing
  enemy army in a cell, and the player's army arriving in a cell (a cell
  gaining 15% of the army's metal and at least 300 within 15 s, by units
  finished before). Events within 5 s are one moment. The held-out games have
  11,435 ticks and 22,702 event moments.

What it reads, per cell
: The player's army metal and share, scouts, the allies' army, structures and
  extractors, the player's extractors, builders, commander and structures, the
  enemy army and structures in sight, radar blips (off by radar's error), the
  number of enemy players in sight, damage in the last 30 s and metal lost in
  the last 60 s, and each kind of event of the last 90 s weighed by its age
  (half after 30 s). Then the map: the starts (own, allies', the opponent
  across the front, the other enemies), metal spots, and how far each cell is
  towards the enemy. And the game minute, the army's size, and the kind of
  moment. Only what the team could know, from the views the army table uses.

Target
: The share of the army's metal per cell 30, 60 and 120 s later: each unit of
  the moment's army (no scouts) at its last position by then, so a unit that
  died counts where it died.

Network
: A convolutional network: 4 blocks of two 3 x 3 convolutions, 32 channels,
  each block adding the mean over the map so that a cell sees the whole map;
  91,587 parameters. One output map per horizon. The army's own position is
  hidden in half the training examples, so the network cannot only copy it.

Score
: The earth mover's distance between the predicted and the actual shares: how
  far, on average, the predicted metal has to travel to stand where the army
  stood, in map units. Per-cell cross-entropy was not used because "stay"
  gives zero to every cell the army moves into, which makes it infinite for
  the baseline it has to be compared to. Sinkhorn's iterations (entropy 50 map
  units, 400 steps) give the distance within 0.2% of an exact linear program
  on test shares.

Training
: The loss is 0.9 of the earth mover's distance and 0.1 of cross-entropy. With
  cross-entropy alone the network spreads its shares, which the distance
  punishes, and it only tied "stay" on a 100-game trial. AdamW, one-cycle rate
  up to 0.002, batches of 1,024, 8 passes, about 2 minutes on the RTX 5080.

A moment where the army moved
: 10% or more of its metal stands in another cell after the horizon. 86% of
  held-out moments are such moments at 60 s.

The enemy's half
: A cell whose distance to the nearest own-side start is more than 60% of its
  distances to the nearest starts of both sides, as the measures of the live
  army controller count it.

## Results

### Against "stay", held-out moments where the army moved

| Horizon | Moments | Stay (map units) | Network | Better by | Without the own army | Better by |
| ------- | ------: | ---------------: | ------: | --------: | -------------------: | --------: |
| 30 s    |  28,119 |              906 |     835 |      7.9% |                1,015 |    -11.9% |
| 60 s    |  29,492 |            1,151 |     982 |     14.7% |                1,094 |      4.9% |
| 120 s   |  30,594 |            1,368 |   1,120 |     18.1% |                1,192 |     12.8% |

The stop rule asked for 20% at 60 s. 120 s is the most predictable horizon
beyond "stay", 30 s the least: in 30 s little moves, and what moves is hard to
tell from the moment.

What the 10% rule hides: most of its moments are small moves across cell
borders. On moments where the army moved more than a cell on average ("stay"
over 1,024 map units), the network is better by 21% at 30 s (8,354 moments),
27% at 60 s (12,840) and 29% at 120 s (15,954). These cuts were made after the
results and do not change the verdict.

By map at 60 s: Glitters 25%, Rosetta 12%, Isthmus 9%. Isthmus is the map with
the most army on the enemy's half (16% for players).

### Ticks and events, and what events add

| Moments at 60 s                 | Moments |  Stay | Network | Better by | Without events | Better by |
| ------------------------------- | ------: | ----: | ------: | --------: | -------------: | --------: |
| 30 s ticks                      |   9,616 | 1,140 |     961 |     15.8% |            969 |     15.0% |
| all event moments               |  19,876 | 1,156 |     992 |     14.2% |          1,000 |     13.5% |
| teammate's ping                 |   1,928 | 1,153 |   1,051 |      8.8% |          1,062 |      7.9% |
| ping asking for help            |      34 | 1,014 |   1,014 |      0.0% |          1,015 |     -0.1% |
| own threat opens                |   3,170 | 1,025 |     863 |     15.8% |            868 |     15.3% |
| big fight                       |   3,611 | 1,039 |     963 |      7.3% |            979 |      5.8% |
| extractor or builder lost       |   1,342 |   898 |     800 |     10.9% |            805 |     10.4% |
| first enemy army seen in a cell |   7,677 | 1,297 |   1,078 |     16.9% |          1,084 |     16.4% |
| own army arrives                |   7,579 | 1,145 |     989 |     13.7% |            996 |     13.1% |

A moment can have several kinds. "Without events" is the same network trained
and scored without the event inputs and the kind of moment (an ablation).
Events help most where the network cannot see its own army: with it hidden,
the network is 4.9% better than "stay" with events and 2.6% worse without.

Events the tables do not hold, left out: a request for help in the team chat,
any kind of ping other than its words (the replay keeps a point and a label),
and when an ordered group arrives (the arrival above is a cell gaining army,
whoever ordered it). A big fight is a threat with much enemy army seen at its
first event, because a fight's size is known only after it.

### The enemy's half

At 60 s on moved moments, players had 9.9% of the army's metal on the enemy's
half, the network 8.7%, "stay" 4.8%. By minute the network follows players
within 1-2 points, a little low after minute 14 (8-11% against 9-13%). Scouts,
kept apart, had 3.9% of their metal on the enemy's half at the moment and 12%
60 s later.

### When every army is at home

The live controller's teams are all the same bot, so their state is rare in
replays. Two altered versions of every held-out moment check it:

- **At home:** the player's army stands at the player's start, and the allies'
  army is shared over their starts. Everything else is unchanged.
- **Live:** the player's and the allies' army stand as the live controller
  (`army_control_v2`) left them at that minute, from 18 games of 10 minutes on
  the same maps, for a live team that started where the player started. That
  covers 15,653 held-out moments of minutes 1-10.

Share of the army's metal on the enemy's half 60 s later:

| Minute | Players | Network, true state | At home | Live state | Trained at home: at home | Trained at home: live |
| -----: | ------: | ------------------: | ------: | ---------: | -----------------------: | --------------------: |
|      1 |   12.8% |               10.8% |    4.4% |       5.4% |                    14.0% |                 11.0% |
|      2 |    7.9% |                8.1% |    1.9% |       3.2% |                     7.1% |                  4.7% |
|      3 |    4.8% |                5.8% |    1.1% |       2.5% |                     5.1% |                  3.4% |
|      4 |    4.8% |                4.1% |    0.7% |       1.6% |                     3.9% |                  2.5% |
|      6 |    6.6% |                6.1% |    0.8% |       1.5% |                     5.6% |                  3.0% |
|      8 |    9.4% |                7.9% |    1.1% |       1.5% |                     7.5% |                  3.7% |
|     10 |    9.2% |                8.5% |    1.4% |       1.6% |                     8.4% |                  4.0% |
|     14 |    9.5% |                8.6% |    1.0% |          - |                     8.3% |                     - |
|     17 |   13.3% |               10.8% |    1.4% |          - |                    10.0% |                     - |

The live state's own army is 0-0.6% on the enemy's half. The plain network
sends army forward from it at a sixth to a third of players' rate: it reads
the team's armies at home as "stay home", as the click-level models do. The
network trained with the at-home state in 30% of its examples (and the own
army hidden in half, as before) sends army forward from home at players' rate,
and from the live state at about half of it. Its score from the true state
drops from 14.7% to 13.5%. The live state differs from the at-home one: the
live armies stand spread over their own half, not at the starts.

### Four held-out moments

Places are cell centres in map coordinates, with how far towards the enemy
they are (0 own side, 1 enemy side).

- **Glitters, 5:40, a big fight and an arrival.** Player 12 has 1,760 metal of
  army, half of it at (5632, 3584), 0.25 of the way, near two extractors at
  0.42. 1,230 metal of enemy army is seen at 0.59 and 560 at 0.41. In 60 s the
  player moved everything up to the 0.41 and 0.58 cells. The network put 56%
  at (4608, 4608) and 18% at (5632, 4608), both at 0.41-0.42: the right line,
  one cell to the side, and not the furthest cell. Distance 1,058 against
  stay's 1,957.
- **Glitters, 5:45, a threat to the player.** An extractor or builder was just
  lost; 742 metal of enemy army is seen at (2560, 5632). The player moved 70%
  of the army there. The network put 44% there and kept 27% where it stood.
  651 against 916.
- **Isthmus, 12:36, a big fight nearby.** 441 metal of army; 3,460 of enemy
  army seen elsewhere. The player kept 81% where it was; the network kept 58%
  there and moved 31% one cell forward. 448 against 482.
- **Isthmus, 9:30, a tick, where it loses.** 70% of 1,716 metal stands at home
  at (4608, 9728); a big enemy army is seen at 0.77. The player kept it there.
  The network spread the army over the own half, 16% at the real place. 1,655
  against stay's 363.

### Model health

- **Still improving at the end?** Barely. The 60 s distance on a fixed sample
  of 4,096 held-out moments went 1,061, 1,058, 1,027, 1,012, 976, 972, 971,
  968 over 8 passes. Twice the passes ended at 968 too.
- **Training against held-out loss:** the cross-entropy is 6.45 on training
  moments and 6.33 on held-out ones: no gap. The held-out games seem a little
  easier.
- **Size:** 91,587 parameters for 768,157 training moments from 600 games;
  moments of one player 30 s apart are alike, so the data is smaller than it
  counts. A network with 494,851 parameters (64 channels, 6 blocks) scored the
  same (14.8%) and opened a gap (6.05 training, 6.44 held-out).
- **Varied once each:** size (above) and length (16 passes: 14.5%). The
  training data was not varied; more games are cheap to add (2,402 in the
  split).

## Per class

The general above has one map for the whole army, so it cannot say that
artillery stands behind the assault units or anti-air near what it guards.
This version has one map per class of `reason8/analysis/unit_classes.py`.

Which classes
: On 100 training games, at the moment itself: assault holds 31.9% of the
  army's metal and is present in 49% of moments, naval 21.8% (only on Isthmus,
  12.5% of moments), artillery 19.1% (22.5%), air 13.0% (36.5%), raiders 11.0%
  (40.3%), anti-air 1.7% (6.4%), support 0.5% (6.3%). Each class gets its own
  map: every one is present in at least 6% of moments (about 300,000 over the
  training games), a map costs one output channel per horizon, and merging the
  small ones would blur anti-air, the class whose place differs most. Scouts
  stay out, as before.

Target and inputs
: For each class, its share of the class's metal per cell at 0, 60 and 120 s,
  built in the same SQL. Weighted by each class's metal, the class targets add
  up to the old all-army target exactly (1,884,168 rows on the 100 games, none
  different). The inputs add own, allies' and seen enemies' metal per class
  (21 channels, 67 in all). A class with no metal at a moment has no target
  and is left out of the loss.

Training
: The wide network (64 channels, 6 blocks, 508,117 parameters), all 3,610
  training games (4,636,036 moments), 12,016 steps, the at-home state in 30%
  of examples, the loss as above, averaged over the classes present.

### Results per class

Better than "stay" at 60 s, and where each class stands 60 s later: its
metal's way from the own start (0) to the enemy's (1), and its distance to the
nearest seen enemy army, for players and for the network. Held-out moments
where the class is present.

| Class     | Moments | vs stay | Players: way | Network: way | Players: distance | Network: distance |
| --------- | ------: | ------: | -----------: | -----------: | ----------------: | ----------------: |
| raider    |  14,523 |   23.0% |        0.412 |        0.414 |             1,584 |             1,527 |
| assault   |  18,308 |   28.9% |        0.425 |        0.425 |             1,303 |             1,267 |
| artillery |   8,334 |   27.4% |        0.384 |        0.384 |             1,357 |             1,336 |
| antiair   |   2,431 |    9.5% |        0.363 |        0.363 |             2,190 |             2,202 |
| support   |   3,427 |   24.9% |        0.392 |        0.397 |             1,246 |             1,216 |
| air       |  12,422 |    4.5% |        0.210 |        0.200 |             3,516 |             3,518 |
| naval     |   2,805 |    9.6% |        0.467 |        0.468 |             2,366 |             2,318 |

- **The whole army:** 19.0% better than "stay" at 60 s on moved moments (the
  all-army general trained the same way: 17.8%), 21.7% at 120 s.
- **Artillery and anti-air behind assault:** 0.04 and 0.06 of the way back, as
  players. The averages match closely; a single moment can still be far off,
  and the averages say nothing about how the classes stand relative to each
  other within one army.
- **All at home:** 7.4% of the army's metal on the enemy's half 60 s later,
  against players' 8.8%.
- **Live layouts:** 2.5-3.6% on the enemy's half at minutes 2-10, against
  players' 4.3-9.6%. Every class stands further back there (assault 0.40,
  artillery 0.35, anti-air 0.28 of the way). The trap is only partly closed.

### Clean games only

The training data is now limited to clean games: a game is dropped whole when
it is in a mode that changes play, ends before 10:00, or has a player who
stopped or left before 20:00 while the game went on, took over a stopped
teammate's army, idled 3 or more minutes, used a widget that decides builds,
or was 20 or more points below the lobby. That keeps 1,738 of the 3,610
training games (Glitters 884 of 1,623, Rosetta 86 of 362, Isthmus 768 of
1,625), 13 of the 24 held-out games (7, 2, 4) and 124 of the other 275
held-out games (57, 3, 64). The same network trained the same 12,016 steps on
the clean games, and both versions are scored on the same clean moments.

| Measure, 60 s, moved moments           | All games | Clean only |
| -------------------------------------- | --------: | ---------: |
| Held-out, 13 games: vs stay            |     23.3% |      22.9% |
| Held-out, 13 games: vs stay at 120 s   |     25.6% |      25.1% |
| Other held-out, 124 games: vs stay     |     22.2% |      21.7% |
| Other held-out: assault                |     35.5% |      35.2% |
| Other held-out: artillery              |     34.3% |      34.2% |
| Other held-out: anti-air               |     17.3% |      16.7% |
| Other held-out: naval                  |     14.3% |      12.9% |
| All at home, enemy half (players 8.2%) |      6.7% |       6.6% |

- **The filter costs about half a point,** about the noise between two runs.
  The classes stand where players keep them in both versions; on the live
  layouts the clean version sends slightly more forward (2.4-4.6% against
  2.2-4.3% at minutes 2-10, players 3.3-9.9%).
- **Health:** on half the games the same steps are 5.5 passes. The held-out
  distance stopped improving after about 9,000 steps (853, 848, 849), and
  training loss fell below held-out (5.34 against 5.50): the start of
  overfitting, which the all-games version did not show.
- **What it can hide:** the clean held-out set has 13 games, only 2 on
  Rosetta, and the other held-out set only 3 on Rosetta.

### Model health, per class

- **Still improving at the end?** Barely: the 60 s distance on held-out
  moments went 925, 924, 923 over the last three checks.
- **Training against held-out loss:** 5.63 against 5.57: no gap.
- **Size and length:** not varied for this version. For the all-army general,
  more games helped only with the wide network and twice the steps (14.5% on
  600 games with the small one, 17.8-18.4% on 3,610 with the wide one).
- **Data per parameter:** about 9 moments per parameter, 2.65 passes over the
  data.

## Reproduce

On Fractal, CPU only:

```sh
uv run python -m tools.army_general_data GAMES --split validation --games 299 \
    --first data/reviews/2026-12-12/army-select
uv run python -m tools.army_general_data GAMES --split train --games 600 \
    --first data/reviews/2026-12-12/army-select
uv run python -m tools.army_general_train pack GAMES PACKED \
    --first data/reviews/2026-12-12/army-select
uv run python -m tools.army_general_live PACKED/heldout GAMES/validation \
    ARMY STARTS PACKED/heldout/live_v2.npz
```

`ARMY` and `STARTS` are the live controller's army per minute and its starts.
On a GPU:

```sh
uv run python -m tools.army_general_train fit PACKED RUN --epochs 8 --emd 0.9
uv run python -m tools.army_general_train fit PACKED RUN --epochs 8 --emd 0.9 --home 0.3
uv run python -m tools.army_general_train score PACKED RUN
uv run python -m tools.army_general_show RUN --horizon 60s
uv run python -m tools.army_general_examples PACKED RUN
```

The per-class version, on all training games (`--matches` with the policy
table's training split; `--policy` and `--army` for games built after the
table), then on a GPU:

```sh
uv run python -m tools.army_general_train fit PACKED RUN --width 64 --blocks 6 \
    --steps 12016 --checks 8 --emd 0.9 --home 0.3
uv run python -m tools.army_general_train score PACKED RUN --splits heldout
uv run python -m tools.export_army_general OUT --run RUN --packed PACKED
```

Code: `tools/sql/army_general/`, `tools/army_general_*.py`,
`reason8/army/general.py`.
