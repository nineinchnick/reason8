# The army table and the rules an army model has to beat

## Summary

**The army table gives a model that answers threats what it needs to learn
when to send army, which and where. The rules it has to beat are weak at
"whether" and "when to pull back" and fair at "which units" and "where".**
[Machine-learning terms](../reference/architecture.md#the-terms).

Measured on the table's first version (`army_v1`, no longer kept: the commands
below build and read the current table,
[reference](../reference/army-dataset.md)), which counted a sighting when
enemy army entered radar rather than sight; it holds the 2,991 games of the
policy table: 16.4 million army steps (27.8 million gestures with held-button
repeats), 720,000 threats, and 11.3 million decision points of a model
consulted every 5 s while a threat is open, plus one quiet moment per threat.
It is built in 22 minutes with 6 processes and takes 2.6 GB.

At a decision point during a threat, players send army there from farther away
in the next 5 s at 12.8% of points, pull army near it away at 9.3%, move army
already there at 10.7%, give another army order at 20.1%, and nothing at
47.1%. At the matched quiet moment they send at 6.2% and do nothing at 66%. So
"do nothing" is the most common answer, and sending is twice as common during
a threat as at a quiet moment, but rare at any single point.

The rules to beat, on the 299 validation games:

- **Whether to send.** Rates by threat kind, the enemy seen near it and the
  time since it began reach an AUC of 0.67 and a log-loss of 0.351, against
  0.372 for the base rate. No rule ever passes a probability of a half, so as
  decisions they all say "never" (87.7% accuracy). Better players send more
  (17.6% of points in the top band, 8.4% at 10-20).
- **Which units.** Players send a median of 7 of their 11 army units. Sending
  every unit scores a Jaccard of 60.1%, better than the nearest 7 (46.0%), all
  within 2,000 map units (54.4%) or the group of recently co-selected units
  nearest the threat (49.4%). Even the nearest N with the true N is 59.0%:
  which units go is not a matter of distance alone.
- **Where.** The threat's latest event is within 400 map units of the sending
  order's place for 53.9% of sends (median 372), the centroid of its events
  for 44.3%, the nearest enemy for 34.1%.
- **When to pull back.** 72.6% of sends are pulled back within 3 minutes,
  after a median of 12.2 s. The training median by kind is within 10 s of it
  for 35.7%; waiting for the threat to go quiet does worse.

What can be used:

- `reason8 context army` builds the table; `reason8 context army-baselines`
  prints every table below ([commands](../reference/commands.md)).
- A model should first beat the log-loss of 0.351 on "whether", a Jaccard of
  60.1% on "which units", 53.9% within 400 on "where" and 35.7% within 10 s on
  "when to pull back", on the same rows.
- The loader gives each decision point's own army with current orders, the
  allies', the enemy in sight and radar, recently hurt units and the
  remembered enemy, at about 2 ms a point.

## The data

The policy table's 2,991 re-simulated games (2,407 train, 299 validation, 285
test; [ADR 0016](../decisions/0016-evaluate-on-held-out-games.md)), the
threats and hurt events of
[`answering-the-enemy.md`](answering-the-enemy.md#threats), and every command
of their replays. Code: `reason8/context/army.py`, `army_loader.py`,
`army_baselines.py`.

```sh
uv run reason8 context army              # -> data/datasets/army_v5/
uv run reason8 context army-baselines    # every table below (1.5 min)
```

## What the table holds

| steps      | without states | gestures   | clicked | formation | widget | held  | median units | in a batch of more | queued |
| ---------- | -------------- | ---------- | ------- | --------- | ------ | ----- | ------------ | ------------------ | ------ |
| 16,380,321 | 15,474,310     | 27,817,981 | 41.2%   | 48.5%     | 10.3%  | 24.6% | 5            | 3.1%               | 2.4%   |

A quarter of steps fold in a held button. Formation moves are half of the
steps: the right-drag is how players move groups. Steps rarely come in batches
or queues.

Where the point of a step given by hand lies, the first that holds within 400
map units (as in the research, with formation moves now counted):

| the point is at                            | share |
| ------------------------------------------ | ----- |
| an enemy in sight or radar                 | 41.8% |
| an own unit or structure hurt in last 30 s | 24.4% |
| open ground                                | 13.3% |
| own structures                             | 7.5%  |
| an ally's structures                       | 7.4%  |
| an enemy seen in the last minute           | 3.8%  |
| the units' own middle                      | 1.9%  |

**Kept groups.** 94.9% of steps by hand join a group used in the last minute
by sharing at least half its units, 80.6% with exactly the same units, and the
group was last used a median of 0.7 s before. A player has a median of 17
groups over a game. So players mostly give the same selection order after
order, and a bot can keep the groups itself. Which group goes to a threat is
the harder part (below).

### Threats and answers

Within 15 s, after the threat / at the quiet moment; orders by hand (clicks
and formation moves). "Army sent" is a move, attack-move, patrol or attack
whose place is within 800 of the threat and at least 300 nearer it than the
units were.

| kind      | per player-game | enemy seen (metal) | with radar blips | own army near | army sent | units sent | sent from | army pulled away | pulled back in 180 s | after (s) | first answer, by hand / clicked (s) |
| --------- | --------------- | ------------------ | ---------------- | ------------- | --------- | ---------- | --------- | ---------------- | -------------------- | --------- | ----------------------------------- |
| away      | 2.27            | 420                | 52%              | 4             | 34% / 11% | 8          | 1,049     | 46% / 5%         | 79%                  | 7.9       | 2.9 / 4.4                           |
| commander | 1.71            | 522                | 70%              | 5             | 29% / 22% | 8          | 844       | 22% / 16%        | 61%                  | 28.3      | 4.6 / 5.5                           |
| economy   | 4.12            | 0                  | 32%              | 1             | 17% / 11% | 7          | 945       | 18% / 12%        | 69%                  | 17.7      | 7.5 / 9.7                           |
| front     | 2.88            | 62                 | 41%              | 4             | 23% / 12% | 6          | 899       | 35% / 11%        | 70%                  | 17.2      | 5.5 / 7.8                           |
| massing   | 2.15            | 1,905              | 81%              | 0             | 25% / 14% | 9          | 1,036     | 12% / 6%         | 79%                  | 7.5       | 6.1 / 8.9                           |
| sighted   | 1.98            | 0                  | 57%              | 0             | 27% / 9%  | 6          | 1,141     | 12% / 5%         | 79%                  | 9.1       | 7.8 / 10.8                          |

"Enemy seen" is the median metal of enemy army in sight within 1,200 at the
first event; raids and sightings mostly start with nothing in sight yet, or
only on radar. A send moves 6 to 9 units from about 1,000 map units away.
Counting formation moves makes the first answer 1 to 3 s faster than counting
clicks only, as the research did.

### Decision points

| moment | points     | send  | pull back | in place | other | none  |
| ------ | ---------- | ----- | --------- | -------- | ----- | ----- |
| threat | 10,809,912 | 12.8% | 9.3%      | 10.7%    | 20.1% | 47.1% |
| quiet  | 461,371    | 6.2%  | 4.3%      | 5.3%     | 18.2% | 66.0% |

The points are threat-driven: the bot will consult the model while a threat is
open and leave the army to BARb otherwise. A fixed grid every 5 s for every
player would give about 11.5 million points, mostly quiet. Points per idle
group are not possible: the state does not say which army units are idle.

## Baselines

On the validation split, rates fitted on the training split.

### Whether to send

1,112,787 decision points, 12.3% sends.

| rule                         | log-loss | AUC   | accuracy |
| ---------------------------- | -------- | ----- | -------- |
| training rate                | 0.3722   | 0.500 | 87.7%    |
| by kind                      | 0.3660   | 0.589 | 87.7%    |
| by kind and enemy seen       | 0.3517   | 0.666 | 87.7%    |
| by kind, enemy seen and time | 0.3508   | 0.670 | 87.7%    |
| never                        |          |       | 87.7%    |
| always                       |          |       | 12.3%    |

At the threat's first event players send at 14.2% of points, later while it is
open at 12.4%. Sends by role: front 14.6%, sea 10.2%, front/tech 9.9%, tech
5.2%, air 5.1%. By minute they peak at 4-8 (17.0%) and fall to 9.5% at 16-20.
By skill band: below 10 5.1%, 10-20 8.4%, 20-30 10.9%, 30-40 14.6%, 40 and up
17.6%. Skill matters more than the kind of threat; a model should be told the
band it plays.

### Which units

136,454 sends; a median of 7 units sent of 11 in the army.

| rule                                | Jaccard | precision | recall | exact |
| ----------------------------------- | ------- | --------- | ------ | ----- |
| every unit                          | 60.1%   | 64.4%     | 90.9%  | 7.9%  |
| nearest N (true N, a reference)     | 59.0%   | 68.2%     | 65.8%  | 18.9% |
| all within 2,000                    | 54.4%   | 67.1%     | 74.6%  | 7.1%  |
| nearest kept group                  | 49.4%   | 56.9%     | 51.6%  | 20.3% |
| nearest N (training median, 6 to 8) | 46.0%   | 66.4%     | 60.3%  | 5.1%  |
| all within 1,000                    | 38.6%   | 60.9%     | 47.9%  | 4.0%  |

The units of the army are taken at the decision point and the send comes up to
5 s later, so a recall below 100% for "every unit" is units made in between.
Every unit scores lowest for air positions (39.2%) and late in the game (50.0%
at 16-20), when armies are bigger and split; the kept group is exactly right
more often than any other rule (20.3%).

### Where

| rule                       | within 200 | within 400 | median distance |
| -------------------------- | ---------- | ---------- | --------------- |
| the threat's latest event  | 23.2%      | 53.9%      | 372             |
| the centroid of its events | 17.6%      | 44.3%      | 446             |
| the nearest enemy to it    | 10.5%      | 34.1%      | 508             |

A send is defined by its place lying within 800 of the threat's latest event,
so only the finer distances say something. The latest event is within 400 for
70 to 73% of sends to the front and the commander, and 35 to 36% to massing
armies and sightings, where players go to meet the enemy rather than to where
it was seen.

### When to pull back

27,106 threats with a send in their first minute; 72.6% pulled back (at least
half of the first send's units sent farther than 800 from it) within 180 s,
after a median of 12.2 s.

| rule                    | within 10 s | within 30 s | median error (s) | pulled back or not |
| ----------------------- | ----------- | ----------- | ---------------- | ------------------ |
| training median by kind | 35.7%       | 57.7%       | 17.4             | 72.6%              |
| no event for 10 s       | 28.2%       | 49.1%       | 31.7             | 72.2%              |
| no event for 20 s       | 18.1%       | 42.6%       | 41.3             | 70.3%              |
| no event for 30 s       | 14.5%       | 35.4%       | 52.6             | 68.0%              |
| never                   | 27.8%       | 28.7%       | 152.6            | 27.4%              |

The median is right within 10 s for 54 to 56% of sends to armies hurt away,
massing armies and sightings, which are pulled back fast, and for 12 to 21% of
sends to the commander, the economy and the front, where units stay longer.
Players do not wait for a threat to go quiet before moving units on.

## What the data lacks

None of these stops a first model.

The units' orders
: A unit's current order is the last step that went to it: 81 to 88% of own
  army units at a decision point have one. The engine's queues and whether a
  unit is idle are not in the state.

Places between snapshots
: Units are placed every 5 s, so a send's units and the threat move between
  decision points.

The labels' thresholds
: Send, pull back and in place depend on 800, 1,000 and 300 map units. A model
  that points at a place directly needs no label for it.

Allies
: An ally's army answering the same threat is in the allies' group of the
  loader but not linked to the threat.

What decides fights, after minute 20
: As in
  [`answering-the-enemy.md`](answering-the-enemy.md#what-the-state-lacks):
  structure health, every hit, and games after 20 minutes.
