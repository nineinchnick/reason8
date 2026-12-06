# Rosetta 1.4.4

## Summary

Rosetta's meta, like All That Glitters', is the role: builds name the role in
98% of cases, the exact position in 27%. Weak wind makes solar collectors the
opener at most positions. The four tech positions build a geothermal plant
before two minutes and then an advanced bot lab, and play as one meta. The
ends of the front line open with a bot lab almost always, the inner front
positions sometimes with vehicles, and the middle pair, sent to a rich metal
spot, has the least settled opening of the map. Legion is played here (18% of
the openings, against 2 to 3% elsewhere). It is the smallest sample of the
three: 81 games, 73 to 82 openings per position.

It is the slice's small test of whether what holds on the other two maps
carries over to a third map and to stronger lobbies.

## Context

The small third map of the slice, played by much stronger lobbies than the
other two: a dry asteroid, two teams of 8 on the long edges, a front line of
five. Like All That Glitters it has three roles. Method, sample and the terms
used in the tables are in [`README.md`](README.md).

## The map

From the map file (`mapinfo.lua`, the resource spot layout and the placed
features) and the
[official map page](https://www.beyondallreason.info/map/rosetta):

size
: 20 × 16, that is 10,240 × 8,192 map units; by Moose; 16 players

layout
: a half turn about a point some 40 units north of the middle: all 138 metal
  spots have their image within 100 units

water
: none at the default water level. Two of 83 games were played with the
  `map_waterlevel` lobby option changed; they are left out of the
  measurements.

wind
: 0 to 10

metal
: 138 spots: 136 worth 1.0, 2.0 or 3.0 and two worth 10.1, one in front of
  `P4` and `P12`, 1,560 units towards the middle

geothermal vents
: 10, five per side; the nearest is 660 to 1,530 units from where a position
  starts

reclaim
: the map file places 132 moon rocks

## Positions

`P1` to `P8` are the west side, `P9` to `P16` the east side; each pair is a
position and its image on the other side, described together and measured
apart ([README](README.md#positions)). Percentages are for the first and the
second of a pair. What each position orders is in
[What sets each position apart](#what-sets-each-position-apart).

`P1` and `P9`, front
: *Where:* the end of the front line at the map edge
: *Opens with:* a bot lab (98% and 96%)

`P2` and `P10`, front/tech
: *Where:* back row, behind `P1` and `P9`
: *Community name:* tech spot
: *Opens with:* a bot lab (99% and 95%), a geothermal plant before two minutes
  (96% and 96%) and an advanced bot lab soon after four minutes (92% and 91%)

`P3` and `P11`, front
: *Where:* front line, between the end and the middle
: *Opens with:* a bot lab (76% and 78%) or a vehicle plant

`P4` and `P12`, front
: *Where:* the middle of the front line. The metadata adds a "base center"
  1,560 units further forward, at the 10.1 metal spot: "Move your Commander
  here shortly after spawning. Build your first factory in this area."
: *Opens with:* a bot lab (87% and 85%); the least settled build order of the
  map

`P5` and `P13`, air
: *Where:* back row, behind the middle
: *Community name:* air
: *Opens with:* an aircraft plant (79% and 86% as first factory, 100% within 8
  minutes)

`P6` and `P14`, front
: *Where:* front line, between the middle and the other end
: *Opens with:* a bot lab (68% and 82%) or a vehicle plant

`P7` and `P15`, front/tech
: *Where:* back row, behind `P8` and `P16`
: *Community name:* tech spot
: *Opens with:* a bot lab (94% and 98%), a geothermal plant before two minutes
  (100% and 99%) and an advanced bot lab soon after four minutes (90% and 88%)

`P8` and `P16`, front
: *Where:* the other end of the front line
: *Opens with:* a bot lab (96% and 100%) and a geothermal plant around three
  and a half minutes (91% and 99%)

**Community names are labels here, not keys.** For the ten front positions we
found none we could place: "hill" and "speedbump" (or "speed bump") come from
video titles and descriptions, and no source we read says which start
positions they are.

## Sources

[maps-metadata `map_list.yaml`](https://github.com/beyond-all-reason/maps-metadata/blob/main/map_list.yaml)
: *What:* BAR's own map list, the source of the positions: 16 recommended
  start positions for this map with a role each (per side: 5 front, 2
  front/tech, 1 air), a base centre for the middle front position, and the
  default start boxes.
: *Read:* the file itself at the pinned commit; the same positions are in the
  `mapmetadata_startpos` lobby option of all our replays

[Official map page](https://www.beyondallreason.info/map/rosetta)
: *What:* size, wind 0 to 10, tidal 20, terrain "asteroid, flat, hills"
: *Read:* the page; size, wind and tidal checked against the map file

[BetterStrategy, "T3 Rush and Juggernaut Follow-Up | 8v8 Rosetta | Tech Spot | Beyond All Reason"](https://www.youtube.com/watch?v=GgApS_8pdc0)
: *What:* a game from a tech spot
: *Read:* title only; nobody watched it

[simplygraceful\_, "This Position Is Hell on BAR | Beyond All Reason | Rosetta | Hill"](https://www.youtube.com/watch?v=ntb2R2TBIJI)
: *What:* a game from the position called "hill"; other videos of the channel
  name a position "speedbump"
: *Read:* title only

We found no written guide for Rosetta.

## Start setup

- **Positions shown.** All games showed the recommended positions.
- **Start boxes.** All games used the map's default boxes, the left and the
  right fifth of the map: 34 of the 83 parsed games by their own lobby option,
  49 older ones by the pinned map list. Which team gets which edge changes
  from game to game.
- Starts lie a median of 24 to 111 map units from the recommended point
  (`reason8 maps check`).

## The two sides

First side against second side (81 teams against 81), method in
[the README](README.md#what-is-measured):

| feature                 | distance | shuffled mean | shuffled 95% | p     |
| ----------------------- | -------- | ------------- | ------------ | ----- |
| first factory per place | 0.046    | 0.042         | 0.061        | 0.347 |
| opening shape per place | 0.289    | 0.286         | 0.313        | 0.419 |
| faction per place       | 0.093    | 0.104         | 0.133        | 0.717 |

No distance stands clear of its shuffled values: the two sides open alike. The
largest gap in first factory share is 14 points, at `P6` and `P14` (68% and
82% bot lab first).

## Measurements

81 games, 1296 openings, 1259 of 1296 (97.1%) on a spot, 940 of those by
players with mu >= 30.

124 of 162 (76.5%) teams fill all 8 spots; 8 teams have two players on one
spot.

### Consistency per position

The most common first factory and its share, and the chance that two players
of the position agree on the first factory, the opening shape and the first
six orders:

| position       | openings | first factory  | share | agree: factory | agree: shape | agree: first 6 |
| -------------- | -------- | -------------- | ----- | -------------- | ------------ | -------------- |
| P1 front       | 80       | bot lab        | 98%   | 95%            | 17%          | 17%            |
| P2 front/tech  | 79       | bot lab        | 99%   | 97%            | 17%          | 14%            |
| P3 front       | 78       | bot lab        | 76%   | 63%            | 17%          | 31%            |
| P4 front       | 77       | bot lab        | 87%   | 77%            | 8%           | 2%             |
| P5 air         | 81       | aircraft plant | 79%   | 66%            | 9%           | 10%            |
| P6 front       | 73       | bot lab        | 68%   | 56%            | 15%          | 18%            |
| P7 front/tech  | 79       | bot lab        | 94%   | 88%            | 32%          | 20%            |
| P8 front       | 78       | bot lab        | 96%   | 93%            | 27%          | 35%            |
| P9 front       | 82       | bot lab        | 96%   | 93%            | 14%          | 16%            |
| P10 front/tech | 79       | bot lab        | 95%   | 90%            | 22%          | 17%            |
| P11 front      | 78       | bot lab        | 78%   | 65%            | 21%          | 24%            |
| P12 front      | 82       | bot lab        | 85%   | 74%            | 8%           | 1%             |
| P13 air        | 78       | aircraft plant | 86%   | 75%            | 8%           | 11%            |
| P14 front      | 78       | bot lab        | 82%   | 70%            | 14%          | 18%            |
| P15 front/tech | 80       | bot lab        | 98%   | 95%            | 28%          | 16%            |
| P16 front      | 77       | bot lab        | 100%  | 100%           | 28%          | 46%            |

Most common opening shape:

- P1 front: `mex solar lab solar` 38%; `mex solar lab ck` 14%;
  `mex solar mex lab` 6%
- P2 front/tech: `mex solar lab solar` 28%; `mex solar mex solar` 25%;
  `mex solar lab ck` 15%
- P3 front: `mex solar lab solar` 32%; `mex solar lab ck` 23%;
  `mex solar vp cv` 9%
- P4 front: `mex solar lab solar` 22%; `mex solar lab ck` 14%;
  `mex lab solar ck` 5%
- P5 air: `mex solar ap solar` 26%; `mex solar estor solar` 9%;
  `mex solar mex solar` 9%
- P6 front: `mex solar lab solar` 33%; `mex solar vp solar` 15%;
  `mex solar lab ck` 11%
- P7 front/tech: `mex solar lab solar` 48%; `mex solar mex solar` 29%;
  `mex solar lab ck` 8%
- P8 front: `mex solar lab solar` 44%; `mex solar lab ck` 28%;
  `mex solar mex solar` 5%
- P9 front: `mex solar lab solar` 34%; `mex solar lab ck` 10%;
  `mex solar mex lab` 7%
- P10 front/tech: `mex solar mex solar` 37%; `mex solar lab solar` 25%;
  `mex solar lab ck` 13%
- P11 front: `mex solar lab solar` 41%; `mex solar lab ck` 17%;
  `mex solar vp solar` 12%
- P12 front: `mex solar lab solar` 22%; `mex llt mex solar` 13%;
  `mex solar lab ck` 12%
- P13 air: `mex solar ap solar` 23%; `mex solar mex solar` 12%;
  `mex solar ap fink` 8%
- P14 front: `mex solar lab solar` 31%; `mex solar lab ck` 19%;
  `mex solar vp cv` 6%
- P15 front/tech: `mex solar mex solar` 41%; `mex solar lab solar` 32%;
  `mex solar lab ck` 12%
- P16 front: `mex solar lab solar` 47%; `mex solar lab ck` 22%;
  `mex solar mex solar` 10%

### What sets each position apart

Kinds of unit ordered in the first 8 minutes by a larger share of the
position's players than of everyone else's: share here (share elsewhere),
median time of the first such order.

- P1 front: `rad` 96% (57%) at 2:50; `llt` 88% (55%) at 2:45; `rock` 36% (16%)
  at 2:12; `geo` 75% (56%) at 4:12; `ak` 48% (29%) at 1:04
- P2 front/tech: `ack` 91% (19%) at 5:18; `alab` 92% (22%) at 4:27; `ageo` 75%
  (25%) at 6:05; `moho` 94% (44%) at 6:11; `geo` 96% (54%) at 1:47
- P3 front: `rad` 85% (58%) at 3:00; `llt` 79% (56%) at 2:05; `vp` 36% (14%)
  at 0:35; `advsol` 56% (42%) at 5:07; `flea` 32% (25%) at 0:48
- P4 front: `rad` 91% (58%) at 2:28; `advsol` 73% (41%) at 4:23; `rock` 34%
  (16%) at 3:03; `flea` 34% (25%) at 1:23; `ck` 88% (81%) at 1:25
- P5 air: `ap` 100% (10%) at 0:42; `ca` 77% (6%) at 1:20; `veng` 65% (5%) at
  1:51; `valk` 64% (5%) at 4:26; `bw` 58% (4%) at 2:26
- P6 front: `vp` 52% (13%) at 0:38; `llt` 90% (55%) at 2:57; `advsol` 70%
  (41%) at 4:56; `rad` 85% (58%) at 3:23; `cv` 34% (9%) at 0:58
- P7 front/tech: `ack` 89% (19%) at 5:02; `alab` 90% (22%) at 4:13; `ageo` 89%
  (24%) at 5:44; `moho` 97% (44%) at 5:47; `geo` 100% (54%) at 1:35
- P8 front: `rad` 99% (57%) at 2:37; `geo` 91% (55%) at 3:34; `llt` 81% (56%)
  at 1:44; `drag` 38% (17%) at 4:34; `storm` 36% (16%) at 2:01
- P9 front: `rad` 90% (57%) at 3:02; `drag` 48% (17%) at 3:53; `llt` 85% (55%)
  at 2:39; `thud` 34% (14%) at 2:30; `pw` 40% (20%) at 1:40
- P10 front/tech: `ack` 89% (19%) at 5:23; `alab` 91% (22%) at 4:15; `moho`
  94% (44%) at 6:09; `ageo` 68% (25%) at 6:25; `geo` 96% (54%) at 1:46
- P11 front: `rad` 85% (58%) at 2:52; `llt` 77% (56%) at 2:19; `vp` 31% (15%)
  at 0:25; `rock` 32% (16%) at 1:26; `pw` 32% (21%) at 1:04
- P12 front: `rad` 89% (58%) at 2:42; `advsol` 66% (41%) at 4:07; `thud` 34%
  (14%) at 2:32; `llt` 70% (56%) at 2:23; `necro` 35% (29%) at 1:38
- P13 air: `ap` 100% (10%) at 0:32; `ca` 86% (6%) at 1:26; `veng` 69% (5%) at
  1:25; `valk` 68% (5%) at 4:27; `bw` 60% (4%) at 2:19
- P14 front: `rad` 92% (57%) at 3:44; `llt` 77% (56%) at 2:57; `advsol` 60%
  (42%) at 5:44; `pw` 36% (20%) at 1:41; `flea` 33% (25%) at 0:57
- P15 front/tech: `ack` 86% (19%) at 5:13; `alab` 88% (22%) at 4:13; `ageo`
  88% (24%) at 5:49; `moho` 99% (44%) at 5:54; `geo` 99% (54%) at 1:43
- P16 front: `geo` 99% (54%) at 3:19; `rad` 96% (57%) at 2:49; `storm` 43%
  (15%) at 3:08; `llt` 81% (56%) at 2:08; `ak` 52% (28%) at 0:55

### Factions per position

| position       | openings | Armada | Cortex | Legion | other |
| -------------- | -------- | ------ | ------ | ------ | ----- |
| P1 front       | 80       | 39%    | 48%    | 10%    | 4%    |
| P2 front/tech  | 79       | 41%    | 37%    | 19%    | 4%    |
| P3 front       | 78       | 45%    | 29%    | 18%    | 8%    |
| P4 front       | 77       | 47%    | 22%    | 31%    | 0%    |
| P5 air         | 81       | 11%    | 63%    | 22%    | 4%    |
| P6 front       | 73       | 44%    | 41%    | 7%     | 8%    |
| P7 front/tech  | 79       | 48%    | 35%    | 15%    | 1%    |
| P8 front       | 78       | 27%    | 46%    | 17%    | 10%   |
| P9 front       | 82       | 43%    | 40%    | 11%    | 6%    |
| P10 front/tech | 79       | 44%    | 38%    | 15%    | 3%    |
| P11 front      | 78       | 42%    | 32%    | 21%    | 5%    |
| P12 front      | 82       | 30%    | 39%    | 26%    | 5%    |
| P13 air        | 78       | 5%     | 68%    | 24%    | 3%    |
| P14 front      | 78       | 41%    | 28%    | 19%    | 12%   |
| P15 front/tech | 80       | 39%    | 39%    | 19%    | 4%    |
| P16 front      | 77       | 27%    | 44%    | 14%    | 14%   |
| all            | 1259     | 36%    | 41%    | 18%    | 6%    |

### Next-unit accuracy, first 30 orders, held-out games

The frequency baseline predicts 54.3% of the first 30 orders of 37,770 from
the faction alone, 54.4% told the role and 52.5% told the position, which
splits the games sixteen ways.

### Recognising the position from the orders

| minutes | kinds of unit (median) | position right | role right |
| ------- | ---------------------- | -------------- | ---------- |
| 1       | 4                      | 0.198          | 0.770      |
| 2       | 7                      | 0.207          | 0.895      |
| 4       | 10                     | 0.252          | 0.959      |
| 8       | 15                     | 0.272          | 0.979      |

Guessing: 0.062 for the position, 0.622 for the role (always the commonest).

### Openings that do not fit their position, after 8 minutes

An opening is flagged when the classifier gives the player's own position (or
role: all positions with that role together) less than 0.05.

| own      | flagged             | mu < 30           | mu >= 30           | planted, flagged     |
| -------- | ------------------- | ----------------- | ------------------ | -------------------- |
| position | 313 of 1259 (24.9%) | 94 of 319 (29.5%) | 219 of 940 (23.3%) | 1069 of 1259 (84.9%) |
| role     | 18 of 1259 (1.4%)   | 7 of 319 (2.2%)   | 11 of 940 (1.2%)   | 1225 of 1259 (97.3%) |

## What drives the meta

- **Weak wind makes solar the opener.** With wind from 0 to 10 the most common
  start at 12 of the 16 positions is `mex mex mex solar solar` and then the
  factory (23 to 68% of openings).
- **The ends of the line play bots, the inner positions sometimes vehicles.**
  `P1`, `P8`, `P9` and `P16` order a bot lab first in 96 to 100% of openings,
  `P3`, `P6`, `P11` and `P14` in 68 to 82%.
- **The rich metal spot unsettles the middle.** `P4` and `P12` are told to
  walk their commander to the 10.1 spot. Two of their players agree on the
  first six orders in 1 to 2% of pairs, against 16 to 46% at the other front
  positions.
- **Vents make the tech positions.** Geothermal plants are ordered by 96 to
  100% of the players of `P2`, `P7`, `P10` and `P15` before two minutes, then
  an advanced bot lab. Half of everyone else orders one too, later.
- **Four tech positions, one meta.** For an opening of one of them the
  classifier names one of the four in 82 to 87% of cases, and the right one in
  20 to 37%.
- **Legion is played here.** 18% of the openings are Legion, against 2 to 3%
  on the other maps, and 22 to 24% at the air positions. Armada hardly ever
  plays air (11% and 5%).
