# All That Glitters v2.2.3

## Summary

All That Glitters has the simplest meta of the three maps: three roles, front,
tech and air, and the front positions can hardly be told apart from their
builds. The builds name a player's role in 98% of cases, the exact one of the
sixteen positions in 24%. Six players per side do the same job, choosing
freely between a bot lab and a vehicle plant (52 to 82% bots), and with
unreliable wind the front opens on solar collectors, not wind turbines. Only
the pair of front positions nearest the geothermal vents stands out: two
thirds of their players build a geothermal plant. So an opening can be flagged
as off-meta against its role (1.6% of real openings flagged), not against its
position (29.6%). 84 games, about 80 openings per position.

On this map the role carries what the position does, so a model given only the
role should do as well as one given the position.

## Context

The second most played map of the slice: a dry desert, two teams of 8 on the
short edges, six front players each. Its meta is the simplest of the three
maps: front, tech and air. Method, sample and the terms used in the tables are
in [`README.md`](README.md).

## The map

From the map file (`mapinfo.lua`, height and metal maps) and the
[official map page](https://www.beyondallreason.info/map/all-that-glitters):

size
: 12 × 20, that is 6,144 × 10,240 map units; by Nikuksis; 16 players

layout
: a half turn for the start positions, less so for the metal: only 84 of the
  152 metal spots have their image within 100 units

water
: none; tidal strength 0

wind
: 0 to 16

metal
: 152 spots; 4 to 9 within 1,000 units of where each position starts

geothermal vents
: 2, one per side, 1,300 units in front of `P5` and `P13`

height
: hills between the bases narrow the ways across; the official page lists
  "chokepoints" among the terrain

reclaim
: the map file places 158 rocks

## Positions

`P1` to `P8` are the north side, `P9` to `P16` the south side; each pair is a
position and its image on the other side, described together and measured
apart ([README](README.md#positions)). Percentages are for the first and the
second of a pair. What each position orders is in
[What sets each position apart](#what-sets-each-position-apart).

`P1` and `P9`, front
: *Where:* back row, in the corner behind `P5` and `P13`
: *Opens with:* a bot lab (70% and 61%) or a vehicle plant

`P2` and `P10`, air
: *Where:* back row
: *Community name:* air spot
: *Opens with:* an aircraft plant (94% and 93%)

`P3` and `P11`, tech
: *Where:* back row
: *Community name:* tech spot, eco spot
: *Opens with:* a bot lab (93% and 89%) and an advanced bot lab around four
  minutes (87% and 86%)

`P4` and `P12`, front
: *Where:* back row, in the corner behind `P8` and `P16`
: *Opens with:* a bot lab (52% and 53%) or a vehicle plant: the most vehicles
  of the map

`P5` and `P13`, front
: *Where:* front row, nearest to the side's geothermal vent
: *Opens with:* a bot lab (82% and 72%) or a vehicle plant; 67% and 66% order
  a geothermal plant soon after three minutes, against 5% of everyone else

`P6` and `P14`, front
: *Where:* front row, next to `P5` and `P13`
: *Opens with:* a bot lab (72% and 61%) or a vehicle plant

`P7` and `P15`, front
: *Where:* front row, between the two above and the far end
: *Opens with:* a bot lab (79% and 73%) or a vehicle plant

`P8` and `P16`, front
: *Where:* front row, at the far end from the vent
: *Opens with:* a bot lab (74% and 73%) or a vehicle plant

**Community names are labels here, not keys.** For the twelve positions with
the role front we found none we could place: "canyon", "anti-canyon" and
"rainbow lane" (the front line beside the canyon) come from MasterBel2's
guide, "mid-front" and "front right" from video titles. They are lanes of the
front; no source we read ties them to start positions.

## Sources

[maps-metadata `map_list.yaml`](https://github.com/beyond-all-reason/maps-metadata/blob/main/map_list.yaml)
: *What:* BAR's own map list, the source of the positions: 16 recommended
  start positions for this map with a role each (per side: 6 front, 1 tech, 1
  air), and the default start boxes.
: *Read:* the file itself at the pinned commit; the same positions are in the
  `mapmetadata_startpos` lobby option of 82 of our 84 replays

[Official map page](https://www.beyondallreason.info/map/all-that-glitters)
: *What:* size, wind 0 to 16, tidal 0, terrain "desert, chokepoints, flat,
  hills"
: *Read:* the page; size, wind and tidal checked against the map file

[MasterBel2, "The Best Units to Pick for All That Glitters 8v8 Front Line, and How To Use Them"](https://masterbel2.wordpress.com/the-best-units-to-pick-for-all-that-glitters-8v8-front-line-and-how-to-use-them/)
: *What:* the only written guide we found. Six commanders close the front
  line; whatever the factory, start with about five light scouts; the
  commander leaves the base around 2:00 and reaches the front around 4:00;
  tech can send second-tier units from 5:00, more often from 7:00. Names the
  lanes canyon, anti-canyon and rainbow lane. Does not say bots or vehicles
  per lane.
: *Read:* the page, through a summarising tool, so we paraphrase

[Drongo, "How To Actually Tech on All That Glitters (Guide)"](https://www.youtube.com/watch?v=81QISY1OxMk)
: *What:* a video guide for the tech position
: *Read:* title only; nobody watched it

[BetterStrategy, "The High Ground is Strong | 8v8 All That Glitters | Canyon | Beyond All Reason"](https://www.youtube.com/watch?v=MtTGtUsjqro)
: *What:* a game from the canyon position; the same channel titles games
  "Mid-Front", "Front Right (Rainbow Lane)", "Air Spot", "Tech Spot" and "Eco
  Spot"
: *Read:* title only

## Start setup

- **Positions shown.** 82 of the 84 games showed the recommended positions. In
  the 2 that did not, 30 of 32 players still started on them.
- **Start boxes.** All 84 games used the map's default boxes, the top and the
  bottom fifth of the map: 32 by their own lobby option, 52 older ones by the
  pinned map list. Which team gets which edge changes from game to game.
- Starts lie a median of 12 to 184 map units from the recommended point
  (`reason8 maps check`), and 358 at the air position `P2`.

## The two sides

First side against second side (84 teams against 84), method in
[the README](README.md#what-is-measured):

| feature                 | distance | shuffled mean | shuffled 95% | p     |
| ----------------------- | -------- | ------------- | ------------ | ----- |
| first factory per place | 0.057    | 0.058         | 0.081        | 0.502 |
| opening shape per place | 0.363    | 0.360         | 0.386        | 0.410 |
| faction per place       | 0.076    | 0.080         | 0.106        | 0.586 |

No distance stands clear of its shuffled values: the two sides open alike. The
gaps of about ten points in first factory share (`P1`, `P5`, `P6` and their
counterparts, see [Positions](#positions)) are what 80 openings per position
leave open.

## Measurements

84 games, 1344 openings, 1325 of 1344 (98.6%) on a spot, 335 of those by
players with mu >= 30.

141 of 168 (83.9%) teams fill all 8 spots; 11 teams have two players on one
spot.

### Consistency per position

The most common first factory and its share, and the chance that two players
of the position agree on the first factory, the opening shape and the first
six orders:

| position  | openings | first factory  | share | agree: factory | agree: shape | agree: first 6 |
| --------- | -------- | -------------- | ----- | -------------- | ------------ | -------------- |
| P1 front  | 82       | bot lab        | 70%   | 57%            | 5%           | 9%             |
| P2 air    | 86       | aircraft plant | 94%   | 89%            | 5%           | 6%             |
| P3 tech   | 82       | bot lab        | 93%   | 86%            | 6%           | 6%             |
| P4 front  | 85       | bot lab        | 52%   | 48%            | 5%           | 9%             |
| P5 front  | 83       | bot lab        | 82%   | 70%            | 5%           | 16%            |
| P6 front  | 78       | bot lab        | 72%   | 59%            | 9%           | 17%            |
| P7 front  | 81       | bot lab        | 79%   | 66%            | 11%          | 20%            |
| P8 front  | 84       | bot lab        | 74%   | 61%            | 9%           | 12%            |
| P9 front  | 83       | bot lab        | 61%   | 52%            | 4%           | 9%             |
| P10 air   | 81       | aircraft plant | 93%   | 86%            | 4%           | 8%             |
| P11 tech  | 83       | bot lab        | 89%   | 80%            | 8%           | 7%             |
| P12 front | 83       | bot lab        | 53%   | 48%            | 5%           | 8%             |
| P13 front | 83       | bot lab        | 72%   | 58%            | 4%           | 12%            |
| P14 front | 83       | bot lab        | 61%   | 52%            | 5%           | 11%            |
| P15 front | 86       | bot lab        | 73%   | 60%            | 8%           | 17%            |
| P16 front | 82       | bot lab        | 73%   | 60%            | 7%           | 13%            |

Most common opening shape:

- P1 front: `mex solar lab win` 13%; `mex win mex win` 12%; `mex solar win vp`
  7%
- P2 air: `mex solar win ap` 13%; `mex solar mex solar` 9%; `mex solar ap win`
  8%
- P3 tech: `mex solar win lab` 13%; `mex solar lab win` 12%;
  `mex solar mex solar` 10%
- P4 front: `mex solar lab win` 12%; `mex solar win vp` 9%; `mex solar vp win`
  9%
- P5 front: `mex solar lab solar` 16%; `mex solar lab win` 11%;
  `mex solar win lab` 10%
- P6 front: `mex solar lab win` 19%; `mex solar win lab` 18%;
  `mex solar lab solar` 13%
- P7 front: `mex solar win lab` 28%; `mex solar lab solar` 12%;
  `mex solar lab win` 10%
- P8 front: `mex solar lab solar` 20%; `mex solar lab win` 13%;
  `mex win mex win` 12%
- P9 front: `mex solar win lab` 12%; `mex solar lab win` 8%;
  `mex solar lab solar` 8%
- P10 air: `mex solar win ap` 15%; `mex solar win estor` 9%;
  `mex solar ap solar` 9%
- P11 tech: `mex solar win lab` 20%; `mex win mex win` 11%;
  `mex solar lab win` 8%
- P12 front: `mex solar lab solar` 11%; `mex solar vp win` 10%;
  `mex solar win vp` 8%
- P13 front: `mex solar lab solar` 13%; `mex solar win lab` 10%;
  `mex solar lab win` 7%
- P14 front: `mex solar lab win` 14%; `mex solar win lab` 13%;
  `mex solar win vp` 6%
- P15 front: `mex solar lab win` 17%; `mex solar lab solar` 14%;
  `mex solar win lab` 13%
- P16 front: `mex solar win lab` 16%; `mex solar lab win` 13%;
  `mex solar lab solar` 10%

### What sets each position apart

Kinds of unit ordered in the first 8 minutes by a larger share of the
position's players than of everyone else's: share here (share elsewhere),
median time of the first such order.

- P1 front: `llt` 87% (68%) at 3:59; `drag` 44% (26%) at 4:58; `makr` 70%
  (58%) at 3:32; `lab` 74% (65%) at 0:12; `hlt` 34% (26%) at 5:39
- P2 air: `ap` 94% (7%) at 0:34; `ca` 81% (5%) at 1:36; `veng` 72% (6%) at
  1:32; `bw` 64% (4%) at 1:45; `valk` 57% (4%) at 5:24
- P3 tech: `ack` 84% (7%) at 5:03; `alab` 87% (12%) at 4:02; `moho` 88% (20%)
  at 5:48; `rectr` 72% (23%) at 1:07; `ck` 91% (61%) at 1:05
- P4 front: `vp` 55% (31%) at 0:00; `cv` 49% (26%) at 0:57; `llt` 79% (68%) at
  4:10; `makr` 68% (58%) at 3:42; `hlt` 35% (26%) at 6:14
- P5 front: `geo` 67% (5%) at 3:11; `rad` 78% (54%) at 3:29; `llt` 92% (68%)
  at 2:10; `thud` 42% (21%) at 1:07; `hlt` 46% (25%) at 5:27
- P6 front: `rad` 79% (54%) at 3:31; `llt` 90% (68%) at 2:58; `beamer` 37%
  (22%) at 4:48; `ak` 37% (24%) at 0:52; `drag` 38% (27%) at 3:25
- P7 front: `rad` 83% (54%) at 3:28; `llt` 95% (67%) at 2:43; `jamt` 40% (18%)
  at 6:15; `ck` 80% (62%) at 0:51; `flea` 35% (17%) at 0:53
- P8 front: `rad` 81% (54%) at 3:40; `llt` 92% (68%) at 3:08; `thud` 39% (21%)
  at 0:58; `ak` 37% (24%) at 0:51; `lab` 76% (64%) at 0:00
- P9 front: `llt` 90% (68%) at 3:43; `makr` 75% (58%) at 3:06; `cv` 40% (26%)
  at 1:00; `drag` 40% (27%) at 4:54; `pw` 31% (20%) at 1:08
- P10 air: `ap` 99% (7%) at 0:35; `veng` 83% (5%) at 1:27; `ca` 75% (6%) at
  1:49; `valk` 63% (4%) at 5:13; `bw` 60% (5%) at 1:58
- P11 tech: `ack` 86% (7%) at 5:17; `alab` 86% (12%) at 3:49; `moho` 90% (20%)
  at 5:59; `rectr` 70% (23%) at 1:10; `ck` 90% (61%) at 1:07
- P12 front: `vp` 58% (31%) at 0:28; `cv` 51% (26%) at 0:57; `flash` 30% (13%)
  at 1:20; `makr` 73% (58%) at 3:18; `jamt` 30% (19%) at 6:35
- P13 front: `geo` 66% (5%) at 3:26; `rad` 81% (54%) at 3:52; `llt` 92% (68%)
  at 2:44; `drag` 45% (26%) at 4:21; `ak` 37% (24%) at 0:50
- P14 front: `llt` 95% (67%) at 2:50; `rad` 78% (54%) at 3:19; `cv` 42% (26%)
  at 1:00; `beamer` 37% (22%) at 5:00; `drag` 41% (26%) at 3:59
- P15 front: `rad` 85% (53%) at 3:15; `llt` 93% (67%) at 3:11; `beamer` 44%
  (21%) at 4:41; `flea` 38% (16%) at 0:52; `rock` 36% (19%) at 0:59
- P16 front: `rad` 90% (53%) at 3:53; `llt` 91% (68%) at 3:15; `ak` 40% (23%)
  at 0:59; `thud` 35% (22%) at 1:59; `necro` 32% (18%) at 1:55

### Factions per position

| position  | openings | Armada | Cortex | Legion | other |
| --------- | -------- | ------ | ------ | ------ | ----- |
| P1 front  | 82       | 52%    | 40%    | 5%     | 2%    |
| P2 air    | 86       | 23%    | 72%    | 3%     | 1%    |
| P3 tech   | 82       | 76%    | 22%    | 0%     | 2%    |
| P4 front  | 85       | 62%    | 35%    | 1%     | 1%    |
| P5 front  | 83       | 46%    | 52%    | 0%     | 2%    |
| P6 front  | 78       | 54%    | 44%    | 1%     | 1%    |
| P7 front  | 81       | 48%    | 47%    | 1%     | 4%    |
| P8 front  | 84       | 46%    | 50%    | 4%     | 0%    |
| P9 front  | 83       | 52%    | 43%    | 1%     | 4%    |
| P10 air   | 81       | 14%    | 83%    | 2%     | 1%    |
| P11 tech  | 83       | 80%    | 17%    | 0%     | 4%    |
| P12 front | 83       | 52%    | 46%    | 1%     | 1%    |
| P13 front | 83       | 40%    | 53%    | 5%     | 2%    |
| P14 front | 83       | 57%    | 36%    | 2%     | 5%    |
| P15 front | 86       | 56%    | 44%    | 0%     | 0%    |
| P16 front | 82       | 45%    | 48%    | 2%     | 5%    |
| all       | 1325     | 50%    | 46%    | 2%     | 2%    |

### Next-unit accuracy, first 30 orders, held-out games

The frequency baseline predicts 60.4% of the first 30 orders of 39,727 from
the faction alone, 60.0% told the role and 57.9% told the position, which
splits the games sixteen ways.

### Recognising the position from the orders

| minutes | kinds of unit (median) | position right | role right |
| ------- | ---------------------- | -------------- | ---------- |
| 1       | 5                      | 0.168          | 0.868      |
| 2       | 8                      | 0.187          | 0.927      |
| 4       | 11                     | 0.206          | 0.958      |
| 8       | 14                     | 0.239          | 0.976      |

Guessing: 0.062 for the position, 0.749 for the role (always the commonest).

### Openings that do not fit their position, after 8 minutes

An opening is flagged when the classifier gives the player's own position (or
role: all positions with that role together) less than 0.05.

| own      | flagged             | mu < 30            | mu >= 30           | planted, flagged     |
| -------- | ------------------- | ------------------ | ------------------ | -------------------- |
| position | 392 of 1325 (29.6%) | 284 of 990 (28.7%) | 108 of 335 (32.2%) | 1028 of 1325 (77.6%) |
| role     | 21 of 1325 (1.6%)   | 13 of 990 (1.3%)   | 8 of 335 (2.4%)    | 1305 of 1325 (98.5%) |

## What drives the meta

- **No water and one vent per side leave three roles.** Six players a side do
  the same job, one techs, one flies. The role is recognised from the builds
  in 98% of cases, the exact one of the sixteen positions in 24%.
- **Unreliable wind makes solar the opener.** With wind from 0 to 16 the front
  row starts `mex mex mex solar solar lab` (the most common start at seven of
  its eight positions, 25 to 37% of openings), not with wind turbines as on
  Supreme Isthmus.
- **Bots or vehicles is a free choice.** Every front position splits between a
  bot lab and a vehicle plant (52 to 82% bots), which is why two players of a
  front position agree on the first factory in only 48 to 70% of pairs. Armada
  orders vehicles more often than Cortex at most of them (41% against 14% at
  `P8`, 53% against 20% at `P14`).
- **The geothermal vent marks one pair of front positions.** `P5` and `P13`
  are the front positions the classifier recognises as a pair (70% and 60% of
  their openings are taken for one of the two), because two thirds of their
  players order a geothermal plant.
- **Tech is on time.** Advanced construction bots are ordered soon after five
  minutes (median 5:03 and 5:17), in line with the guide's "second-tier units
  from 5:00".
- **Strong players choose their position.** 36 to 40 of the 81 to 86 openings
  at `P7`, `P8` and `P15` are by players with mu ≥ 30, and fewer than 20 at
  `P1`, `P5`, `P9` and `P13`.
