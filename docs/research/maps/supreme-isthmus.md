# Supreme Isthmus v2.1

## Summary

Supreme Isthmus has the most varied meta of the three maps: builds tell seven
of its eight places apart, and a position is mistaken mostly for its image on
the other side. Water, geothermal vents and the distance from the middle make
the difference: two players per team go to sea, the pond player builds tidal
generators first, the players near a vent build a geothermal plant within
about three minutes, and the front players at the land bridge order combat
units in the first minute. Before the first factory most players start the
same way (37 to 76% of a position order exactly three extractors and three
wind turbines). The role alone does not describe a position here: six
positions are front, and the two at the pond play nothing like the other four.
148 games, 140 to 151 openings per position.

This is why the [findings of the three maps](README.md#findings) give a model
the position, not only the role.

## Context

The most played map of the slice: two teams of 8 in opposite corners, a land
bridge between them and a sea on either side. It has the most varied meta of
the three maps: seven of its eight positions open in a way of their own.
Method, sample and the terms used in the tables are in
[`README.md`](README.md).

## The map

From the map file (`mapinfo.lua`, height and metal maps) and the
[official map page](https://www.beyondallreason.info/map/supreme-isthmus):

size
: 24 × 24, that is 12,288 × 12,288 map units; by Nikuksis; 16 players

layout
: a half turn: the north-east side is the south-west side rotated 180° about
  the middle. All 90 metal spots have their image.

water
: 46% of the map is below sea level: a sea north-west and a sea south-east of
  the land bridge, and a pond inside each base. Tidal strength 21.

wind
: 1 to 19

metal
: 90 spots; 3 or 4 within 1,000 units of where each position starts

geothermal vents
: 4, two per side: one beside `P7` and `P15`, one on the hill above the cove
  of the north-west sea (south-east for the other team)

height
: the tech and air positions lie on a plateau in the corner, about 200 units
  above the rest of the base and 6,900 units from the middle

reclaim
: the map file places trees and plants (energy), and nothing that yields
  metal. We could not confirm a metal reclaim field in the middle.

## Positions

`P1` to `P8` are the south-west side, `P9` to `P16` the north-east side; each
pair is a position and its image on the other side, described together and
measured apart ([README](README.md#positions)). Percentages are for the first
and the second of a pair. What each position orders is in
[What sets each position apart](#what-sets-each-position-apart).

`P1` and `P9`, sea
: *Where:* on the map edge, beside the hill that carries the second vent
: *Community name:* geo sea (our reading, see below)
: *Opens with:* a bot lab (89% and 89%), a shipyard in the cove about two and
  a half minutes in (93% and 94%) and a geothermal plant on the hill around
  the third minute (85% and 83%)

`P2` and `P10`, tech
: *Where:* on the plateau in the corner
: *Community name:* tech; eco in some video descriptions
: *Opens with:* a bot lab (99% and 97%) and an advanced bot lab soon after
  three minutes (100% and 97%)

`P3` and `P11`, air
: *Where:* on the plateau in the corner
: *Community name:* air
: *Opens with:* an aircraft plant (98% and 97%), ordered in the first seconds

`P4` and `P12`, front
: *Where:* the recommended point is beside the pond inside the base; players
  start about 800 units from it (median 802 and 777), on the pond's shore
: *Community name:* pond
: *Opens with:* tidal generators in the pond (95% and 99%, the first order),
  then a bot lab (71% and 82%)

`P5` and `P13`, front
: *Where:* at the neck of the land bridge, the positions nearest the middle
: *Community name:* front, frontline
: *Opens with:* a bot lab (87% and 91%), combat bots within the first minute
  and a light laser tower soon after the first minute

`P6` and `P14`, front
: *Where:* 1,200 units behind `P5` and `P13`
: *Community name:* none found; the guides speak of "front" for both
: *Opens with:* a bot lab (74% and 75%) or a vehicle plant, then the same
  units as `P5` and `P13` about a minute later

`P7` and `P15`, front/tech
: *Where:* beside a geothermal vent
: *Community name:* geo, geo spot
: *Opens with:* a bot lab (92% and 94%), a geothermal plant soon after two
  minutes (97% and 99%), then a second-tier economy

`P8` and `P16`, sea
: *Where:* on the shore of the other sea, away from the land bridge
: *Community name:* beach sea, long beach (our reading, see below)
: *Opens with:* a shipyard (77% and 72% as first factory, 99% and 92% within 8
  minutes, in the first minute), or a hovercraft platform

Each sea has one beach-sea and one geo-sea player, from opposite teams: the
south-west team's `P8` faces the north-east team's `P9` across the south-east
sea.

**Community names are labels here, not keys.** No source we read says which
sea position is "geo sea" and which is "beach sea" or "long beach". We matched
them from the orders: one sea player orders a shipyard first, on an open
shore; the other orders bots, then a shipyard in a cove, and a geothermal
plant. The BAR Build Atlas, seen only in search snippets, describes a
"standard beach sea" as a shipyard at 1:47 and a "standard geo sea" as a bot
lab, then a "shipyard in the cove" at 3:17. Treat the two names as likely, not
certain. Names we could not place: "suicide front" or "suicide spawn"
(probably `P5` and `P13`), "backline".

## Sources

[maps-metadata `map_list.yaml`](https://github.com/beyond-all-reason/maps-metadata/blob/main/map_list.yaml)
: *What:* BAR's own map list, the source of the positions: 16 recommended
  start positions for this map with a role each (per side: 3 front, 1
  front/tech, 2 sea, 1 tech, 1 air), and the default start boxes.
: *Read:* the file itself at the pinned commit; the same positions are in the
  `mapmetadata_startpos` lobby option of 145 of our 148 replays

[Official map page](https://www.beyondallreason.info/map/supreme-isthmus)
: *What:* size, wind 1 to 19, tidal 21, "Battle on the land, sea and air"
: *Read:* the page; size, wind and tidal checked against the map file

[RogueL1ke Gaming, "Top 10 High Level Tips for Supreme Isthmus"](https://roguel1kegaming.com/bar-supreme-isthmus-tips/)
: *What:* names the roles frontline, navy, air and tech, and mentions geo and
  the backline. Front should push early with light bots and build a turret
  before 4 minutes; sea should build destroyers quickly; tech or air can
  fortify the hill behind the land bridge with a second-tier constructor.
  Gives no build orders.
: *Read:* the page, through a summarising tool, so we paraphrase

[Drongo, "Beyond All Reason Guide For Beginners - Supreme Isthmus - Build orders for every position"](https://www.youtube.com/watch?v=WQtIkB1X_dw)
: *What:* a video guide with a build order per position
: *Read:* title only; nobody watched it

[BetterStrategy, "Guide | Standard Pond Opener | Supreme Isthmus | Beyond All Reason"](https://www.youtube.com/watch?v=4WKFej0JERc)
: *What:* a video guide for the pond position; the source of the name
: *Read:* title only

[BetterStrategy, "Guide | How to Play Long Beach: The Opener | Supreme Isthmus | Beyond All Reason"](https://www.youtube.com/watch?v=I9wSVeS0Vks)
: *What:* a video guide for "long beach"; the same channel titles games "Geo
  Sea", "Geo Spot", "Pond" and "Long Beach"
: *Read:* title only

[BARCastTV, "Supreme Isthmus Navy Build Order 2024 - Beyond all Reason"](https://www.youtube.com/watch?v=hg4tPwJ-K5E)
: *What:* a navy build order; a second video covers the frontline
: *Read:* title only

[BAR Build Atlas](https://barbuildatlas.com/)
: *What:* a fan site of builds observed in games, by role: front, geo, geo
  sea, beach sea, pond, air, tech
: *Read:* search snippets only; the site answered with an error

## Start setup

- **Positions shown.** 145 of the 148 games showed the recommended positions.
  In the 3 that did not, players still started on them (45 of 48 starts).
- **Start boxes.** 65 games used the default boxes their own lobby option
  records, and 1 used boxes of its own. The other 82 were played before 25
  August 2026, when games did not record the default yet, so they can only be
  compared with the pinned map list, whose default for this map changed since:
  81 of them used the corner rectangles that 50 later games record as the
  default of their time, and 1 used a box half a percent narrower.
- The default changed between 5 and 8 November 2026, from a rectangle of 40%
  of the map per corner to a curved area whose bounding box is 56.5% by 63.5%.
  The 15 games since then use the new one.
- Starts lie a median of 56 to 166 map units from the recommended point
  (`reason8 maps check`), except at the pond: players of `P4` and `P12` start
  on its shore, about 800 units away.

## The two sides

First side against second side (148 teams against 148), method in
[the README](README.md#what-is-measured):

| feature                 | distance | shuffled mean | shuffled 95% | p     |
| ----------------------- | -------- | ------------- | ------------ | ----- |
| first factory per place | 0.038    | 0.040         | 0.053        | 0.602 |
| opening shape per place | 0.380    | 0.377         | 0.396        | 0.399 |
| faction per place       | 0.039    | 0.054         | 0.074        | 0.950 |

No distance stands clear of its shuffled values: the two sides open alike. The
largest gap in first factory is at the pond (`P4` 71% against `P12` 82% bot
lab first), where the rest order a vehicle plant.

## Measurements

148 games, 2368 openings, 2309 of 2368 (97.5%) on a spot, 619 of those by
players with mu >= 30.

223 of 296 (75.3%) teams fill all 8 spots; 24 teams have two players on one
spot.

### Consistency per position

The most common first factory and its share, and the chance that two players
of the position agree on the first factory, the opening shape and the first
six orders:

| position       | openings | first factory  | share | agree: factory | agree: shape | agree: first 6 |
| -------------- | -------- | -------------- | ----- | -------------- | ------------ | -------------- |
| P1 sea         | 141      | bot lab        | 89%   | 80%            | 8%           | 33%            |
| P2 tech        | 140      | bot lab        | 99%   | 99%            | 15%          | 57%            |
| P3 air         | 146      | aircraft plant | 98%   | 96%            | 10%          | 48%            |
| P4 front       | 151      | bot lab        | 71%   | 55%            | 2%           | 83%            |
| P5 front       | 144      | bot lab        | 87%   | 77%            | 1%           | 0%             |
| P6 front       | 142      | bot lab        | 74%   | 61%            | 1%           | 1%             |
| P7 front/tech  | 151      | bot lab        | 92%   | 85%            | 10%          | 19%            |
| P8 sea         | 141      | shipyard       | 77%   | 61%            | 3%           | 22%            |
| P9 sea         | 142      | bot lab        | 89%   | 79%            | 8%           | 42%            |
| P10 tech       | 147      | bot lab        | 97%   | 93%            | 13%          | 50%            |
| P11 air        | 144      | aircraft plant | 97%   | 93%            | 8%           | 39%            |
| P12 front      | 143      | bot lab        | 82%   | 69%            | 2%           | 92%            |
| P13 front      | 141      | bot lab        | 91%   | 83%            | 2%           | 0%             |
| P14 front      | 148      | bot lab        | 75%   | 62%            | 2%           | 1%             |
| P15 front/tech | 147      | bot lab        | 94%   | 88%            | 9%           | 19%            |
| P16 sea        | 141      | shipyard       | 72%   | 56%            | 4%           | 27%            |

Most common opening shape:

- P1 sea: `mex win lab win` 21%; `mex win mex win` 12%; `mex win lab necro` 8%
- P2 tech: `mex win lab win` 26%; `mex win lab rectr` 19%; `mex win estor lab`
  16%
- P3 air: `mex win estor ap` 21%; `mex win ap win` 20%; `mex win ap fink` 8%
- P4 front: `tide mex win estor` 9%; `tide mex win lab` 8%;
  `tide mex lab rectr` 5%
- P5 front: `mex lab win mex` 4%; `mex lab ak necro` 3%; `mex lab mex llt` 3%
- P6 front: `mex win lab ak` 4%; `mex win vp fav` 4%; `mex win lab mex` 4%
- P7 front/tech: `mex win lab win` 20%; `mex win lab rectr` 19%;
  `mex win lab ck` 13%
- P8 sea: `mex win mex win` 11%; `mex win estor sy` 11%; `mex win sy tide` 6%
- P9 sea: `mex win lab win` 24%; `mex win mex win` 9%; `mex win lab necro` 6%
- P10 tech: `mex win lab win` 25%; `mex win estor lab` 18%; `mex win lab ck`
  14%
- P11 air: `mex win estor ap` 19%; `mex win ap win` 13%; `mex win ap fink` 10%
- P12 front: `tide mex win lab` 8%; `tide mex win estor` 8%; `tide mex lab ck`
  5%
- P13 front: `lab mex win mex` 6%; `mex lab flea rectr` 4%; `mex win lab flea`
  4%
- P14 front: `mex win vp fav` 7%; `mex win lab win` 6%; `mex win lab flea` 4%
- P15 front/tech: `mex win lab win` 20%; `mex win lab rectr` 18%;
  `mex win lab necro` 10%
- P16 sea: `mex win mex win` 13%; `mex win estor sy` 11%; `mex win estor win`
  7%

### What sets each position apart

Kinds of unit ordered in the first 8 minutes by a larger share of the
position's players than of everyone else's: share here (share elsewhere),
median time of the first such order.

- P1 sea: `sy` 93% (19%) at 2:28; `geo` 85% (19%) at 2:53; `cs` 81% (17%) at
  3:35; `roy` 74% (15%) at 4:29; `pt` 69% (15%) at 3:43
- P2 tech: `ack` 100% (10%) at 4:04; `alab` 100% (12%) at 3:02; `fark` 66%
  (5%) at 6:36; `moho` 99% (40%) at 4:41; `rectr` 94% (37%) at 1:07
- P3 air: `ap` 99% (8%) at 0:03; `ca` 88% (7%) at 1:32; `valk` 79% (6%) at
  1:21; `veng` 79% (6%) at 1:29; `fink` 75% (5%) at 1:15
- P4 front: `tide` 95% (18%) at 0:00; `flea` 30% (13%) at 5:28; `makr` 81%
  (65%) at 3:51; `lab` 73% (69%) at 2:17; `rectr` 44% (41%) at 3:08
- P5 front: `llt` 89% (43%) at 1:02; `rad` 81% (39%) at 1:55; `rock` 42% (10%)
  at 0:34; `thud` 36% (7%) at 0:39; `war` 32% (8%) at 0:27
- P6 front: `llt` 92% (43%) at 2:38; `rock` 35% (10%) at 1:11; `rad` 65% (40%)
  at 3:25; `drag` 32% (11%) at 4:07; `pw` 32% (13%) at 0:34
- P7 front/tech: `geo` 97% (18%) at 2:15; `ageo` 58% (6%) at 6:23; `moho` 89%
  (40%) at 5:38; `vp` 52% (13%) at 5:23; `cv` 46% (11%) at 5:24
- P8 sea: `sy` 99% (19%) at 0:55; `cs` 91% (17%) at 1:49; `frad` 84% (14%) at
  3:08; `pt` 77% (14%) at 2:03; `pship` 74% (14%) at 2:20
- P9 sea: `sy` 94% (19%) at 2:25; `cs` 82% (17%) at 3:31; `geo` 83% (19%) at
  3:03; `roy` 72% (15%) at 4:33; `pt` 65% (15%) at 3:53
- P10 tech: `ack` 97% (10%) at 4:15; `alab` 97% (12%) at 3:14; `moho` 97%
  (40%) at 4:51; `fark` 60% (5%) at 6:33; `rectr` 87% (38%) at 1:08
- P11 air: `ap` 98% (9%) at 0:17; `ca` 88% (7%) at 1:42; `valk` 78% (6%) at
  1:34; `veng` 78% (6%) at 1:43; `fink` 76% (5%) at 1:16
- P12 front: `tide` 99% (18%) at 0:00; `makr` 87% (64%) at 4:04; `flea` 34%
  (13%) at 5:44; `lab` 83% (68%) at 2:24; `estor` 75% (63%) at 2:49
- P13 front: `llt` 92% (43%) at 1:21; `rad` 82% (39%) at 2:05; `rock` 45%
  (10%) at 0:30; `war` 38% (8%) at 0:28; `thud` 34% (7%) at 0:38
- P14 front: `llt` 90% (43%) at 2:29; `rock` 41% (10%) at 0:54; `drag` 39%
  (10%) at 4:54; `rad` 67% (40%) at 3:00; `pw` 30% (13%) at 0:49
- P15 front/tech: `geo` 99% (18%) at 2:08; `ageo` 60% (6%) at 6:14; `vp` 54%
  (13%) at 5:03; `moho` 82% (41%) at 5:39; `avp` 44% (3%) at 6:56
- P16 sea: `sy` 92% (19%) at 0:50; `frad` 87% (14%) at 2:55; `cs` 82% (17%) at
  1:49; `pship` 76% (14%) at 2:18; `pt` 75% (14%) at 1:57

### Factions per position

| position       | openings | Armada | Cortex | Legion | other |
| -------------- | -------- | ------ | ------ | ------ | ----- |
| P1 sea         | 141      | 41%    | 55%    | 4%     | 1%    |
| P2 tech        | 140      | 96%    | 4%     | 1%     | 0%    |
| P3 air         | 146      | 16%    | 80%    | 4%     | 0%    |
| P4 front       | 151      | 70%    | 26%    | 3%     | 1%    |
| P5 front       | 144      | 51%    | 42%    | 5%     | 1%    |
| P6 front       | 142      | 61%    | 37%    | 1%     | 1%    |
| P7 front/tech  | 151      | 63%    | 32%    | 5%     | 0%    |
| P8 sea         | 141      | 35%    | 62%    | 2%     | 0%    |
| P9 sea         | 142      | 43%    | 54%    | 3%     | 0%    |
| P10 tech       | 147      | 90%    | 9%     | 1%     | 0%    |
| P11 air        | 144      | 15%    | 81%    | 3%     | 2%    |
| P12 front      | 143      | 74%    | 22%    | 3%     | 1%    |
| P13 front      | 141      | 57%    | 41%    | 2%     | 0%    |
| P14 front      | 148      | 65%    | 32%    | 1%     | 1%    |
| P15 front/tech | 147      | 65%    | 32%    | 3%     | 0%    |
| P16 sea        | 141      | 41%    | 56%    | 3%     | 0%    |
| all            | 2309     | 55%    | 41%    | 3%     | 1%    |

### Next-unit accuracy, first 30 orders, held-out games

The frequency baseline predicts 59.2% of the first 30 orders of 69,182 from
the faction alone, 59.5% told the role and 59.0% told the position. Only at
the pond does the position help (`P4` 71.0 to 73.6%, `P12` 71.3 to 73.5%).

### Recognising the position from the orders

| minutes | kinds of unit (median) | position right | role right |
| ------- | ---------------------- | -------------- | ---------- |
| 1       | 4                      | 0.299          | 0.729      |
| 2       | 7                      | 0.380          | 0.857      |
| 4       | 10                     | 0.399          | 0.958      |
| 8       | 14                     | 0.418          | 0.963      |

Guessing: 0.062 for the position, 0.376 for the role (always the commonest).

### Openings that do not fit their position, after 8 minutes

An opening is flagged when the classifier gives the player's own position (or
role: all positions with that role together) less than 0.05.

| own      | flagged            | mu < 30            | mu >= 30         | planted, flagged     |
| -------- | ------------------ | ------------------ | ---------------- | -------------------- |
| position | 179 of 2309 (7.8%) | 140 of 1690 (8.3%) | 39 of 619 (6.3%) | 2211 of 2309 (95.8%) |
| role     | 57 of 2309 (2.5%)  | 45 of 1690 (2.7%)  | 12 of 619 (1.9%) | 2276 of 2309 (98.6%) |

## What drives the meta

- **Water decides two pairs of positions and a third.** Two of eight players
  go to sea, and the pond player turns the strong tide into energy before
  anything else.
- **Geothermal vents decide two more.** `P7` and `P15` sit on one; `P1` and
  `P9` walk to the other. 83 to 99% of them order a geothermal plant within
  about three minutes, against 18 to 19% of everyone else.
- **Distance from the middle orders the rest.** `P5` and `P13` order combat
  units in the first minute, `P6` and `P14` a minute later. The tech and air
  positions, 6,900 units from the middle on their plateau, spend the first
  minutes on economy, an advanced bot lab and aircraft.
- **Wind is good, so everyone starts the same way.** Outside the pond and the
  front, 37 to 76% of a position's players order exactly
  `mex mex mex win win win` first. The opening only becomes the position's own
  at the first factory.
- **A position is mistaken for its image on the other side.** The classifier
  names the right one of the sixteen positions in 42% of cases, and in most of
  the rest it names the position at the same place of the other side's list
  (`P9` for `P1` in 54%, `P3` for `P11` in 64%). Counting the pair, seven of
  the eight places are told apart.
- **The two front lines are one meta.** 71% of `P6` and of `P14` openings are
  taken for `P5` or `P13`. They differ in timing and in a few more vehicle
  plants.
- **The role does not say it all.** Six positions share the role front, and
  the two at the pond play nothing like the other four; the four sea positions
  open with two different factories.
