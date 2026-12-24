# How long players take to answer an idle unit

## Summary

Players are slow to answer an idle unit, whatever their skill: attention, not
speed, sets the pace. They watch their commander most: counting their own
clicks, they give an idle commander new orders after a median of 4 s, another
idle builder after 8 s and an idle factory after 13 s. The tail is long (p90
25 s, 38 s and 43 s), and often no order comes within a minute: 5% of idle
commanders, 27% of other idle builders and 37% of idle factories get none in
that time. They answer fastest in the first 3 minutes. From the lowest skill
band to the highest, the factory median falls only from 13.7 s to 11.0 s.
Widgets answer at once; their orders are automation, not attention, and are
left out. Measured on one map, in the first 10 minutes of 300 games.

Used in [ADR 0004](../decisions/0004-play-under-human-like-limits.md): the bot
waits a delay drawn from these, by kind of unit, game phase and skill band
([below](#what-the-bot-does-with-it)).

## Context

A factory that finishes its queue, or a builder that finishes its last task,
goes idle. BAR's interface lists idle factories and builders, and players use
the list to give them new orders. How long that takes is how long the bot
waits before giving an idle unit orders
([ADR 0004](../decisions/0004-play-under-human-like-limits.md)): attention,
not reflexes, sets the pace of a real player. Code:
`reason8/analysis/reactions.py`.

## Method

Games
: 300 games of the dataset's test split on Supreme Isthmus v2.1, drawn at
  random, re-simulated for their first 10 minutes with the state export
  (`reason8 headless batch`), which writes an `idle` line when a factory or
  builder runs out of orders. All 300 played back without a desync.

Reaction
: The first command the unit's player gives that unit at or after the idle
  frame, within 60 s, from the replay's commands: a `COMMAND` packet goes to
  the player's current selection, an `AICOMMAND` packet from the player's
  widgets to the units it lists, as in [`apm.md`](apm.md). `clicked` counts
  the player's own commands, `any` adds the widgets'.

Kinds
: `factory`; `commander`; `builder` for any other mobile builder; `turret` for
  a construction turret, a static builder that assists what is near it.

Skill
: The player's OpenSkill mu as the replay records it, in the bands of
  [`apm.md`](apm.md).

```sh
uv run reason8 headless batch --data-dir data/bar --out-dir data/state \
    --jobs 7 --max-frame 18000 --list <replays>
uv run reason8 analysis reactions            # -> data/reactions/idle.parquet, from data/state
uv run reason8 analysis reactions --report   # the tables below
```

## Results

300 games, 167979 idle events of human players' factories, commanders and
builders; answered: an order within 60 s.

### Clicked orders

#### Factory, by skill

| skill band | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| below 10   | 378    | 71%      | 6.6     | 13.7    | 29.3    | 46.3    |
| 10-20      | 3253   | 67%      | 6.5     | 13.8    | 26.1    | 43.0    |
| 20-30      | 4556   | 63%      | 6.0     | 13.6    | 27.4    | 42.8    |
| 30-40      | 2286   | 60%      | 5.2     | 12.4    | 25.4    | 42.0    |
| 40 and up  | 704    | 55%      | 4.8     | 11.0    | 24.7    | 39.3    |
| all        | 11177  | 63%      | 6.0     | 13.4    | 26.5    | 42.6    |

#### Factory, by phase

| phase      | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| 0:00-3:00  | 2489   | 59%      | 3.9     | 8.8     | 17.7    | 33.5    |
| 3:00-6:00  | 4101   | 59%      | 6.6     | 15.2    | 30.4    | 45.8    |
| 6:00-10:00 | 4587   | 69%      | 7.0     | 14.5    | 26.9    | 42.8    |
| all        | 11177  | 63%      | 6.0     | 13.4    | 26.5    | 42.6    |

#### Commander, by skill

| skill band | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| below 10   | 1825   | 95%      | 1.5     | 5.5     | 15.3    | 28.8    |
| 10-20      | 13963  | 95%      | 1.4     | 4.7     | 12.9    | 26.4    |
| 20-30      | 16416  | 94%      | 1.2     | 4.1     | 11.5    | 24.9    |
| 30-40      | 9206   | 95%      | 1.1     | 3.7     | 10.2    | 22.5    |
| 40 and up  | 4563   | 96%      | 0.9     | 3.4     | 9.8     | 22.1    |
| all        | 45973  | 95%      | 1.2     | 4.1     | 11.6    | 24.9    |

#### Commander, by phase

| phase      | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| 0:00-3:00  | 8804   | 96%      | 0.8     | 2.4     | 7.9     | 21.0    |
| 3:00-6:00  | 19164  | 95%      | 1.2     | 3.8     | 10.2    | 21.4    |
| 6:00-10:00 | 18005  | 94%      | 1.6     | 5.7     | 14.9    | 29.4    |
| all        | 45973  | 95%      | 1.2     | 4.1     | 11.6    | 24.9    |

#### Builder, by skill

| skill band | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| below 10   | 1973   | 74%      | 3.6     | 10.5    | 25.2    | 42.0    |
| 10-20      | 17040  | 71%      | 2.6     | 8.5     | 21.1    | 37.7    |
| 20-30      | 28683  | 72%      | 2.5     | 8.2     | 21.7    | 38.8    |
| 30-40      | 15686  | 72%      | 2.5     | 8.4     | 21.6    | 38.3    |
| 40 and up  | 8558   | 77%      | 2.4     | 7.4     | 18.5    | 34.1    |
| all        | 71940  | 73%      | 2.5     | 8.2     | 21.2    | 38.0    |

#### Builder, by phase

| phase      | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| 0:00-3:00  | 4005   | 85%      | 1.7     | 5.2     | 13.4    | 28.3    |
| 3:00-6:00  | 23047  | 79%      | 2.3     | 7.3     | 18.9    | 34.8    |
| 6:00-10:00 | 44888  | 68%      | 2.9     | 9.3     | 23.5    | 40.2    |
| all        | 71940  | 73%      | 2.5     | 8.2     | 21.2    | 38.0    |

#### Turret, by skill

| skill band | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| below 10   | 712    | 16%      | 1.8     | 13.5    | 37.1    | 49.8    |
| 10-20      | 7918   | 26%      | 1.6     | 11.1    | 31.5    | 47.7    |
| 20-30      | 16948  | 28%      | 2.2     | 12.7    | 32.0    | 47.1    |
| 30-40      | 9409   | 31%      | 2.8     | 13.8    | 32.5    | 48.8    |
| 40 and up  | 3902   | 35%      | 4.5     | 16.0    | 36.2    | 49.4    |
| all        | 38889  | 29%      | 2.4     | 13.1    | 32.5    | 48.1    |

#### Turret, by phase

| phase      | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| ---------- | ------ | -------- | ------- | ------- | ------- | ------- |
| 0:00-3:00  | 353    | 36%      | 3.4     | 13.1    | 30.2    | 47.1    |
| 3:00-6:00  | 11736  | 33%      | 2.9     | 12.7    | 32.5    | 48.7    |
| 6:00-10:00 | 26800  | 27%      | 2.1     | 13.3    | 32.7    | 47.9    |
| all        | 38889  | 29%      | 2.4     | 13.1    | 32.5    | 48.1    |

### Any order, widgets included

Every skill band and phase alike, as the widgets answer at once (the tables by
band and phase are in `--report`):

| kind      | events | answered | p25 (s) | p50 (s) | p75 (s) | p90 (s) |
| --------- | ------ | -------- | ------- | ------- | ------- | ------- |
| factory   | 11177  | 69%      | 4.7     | 11.9    | 24.6    | 40.5    |
| commander | 45973  | 98%      | 0.0     | 0.2     | 1.3     | 6.4     |
| builder   | 71940  | 89%      | 0.0     | 0.5     | 4.9     | 18.4    |
| turret    | 38889  | 100%     | 0.2     | 0.2     | 0.3     | 0.4     |

## Findings

- **Players answer an idle commander in about 4 s, another builder in about 8
  s and a factory in about 13 s,** counting their own clicks: medians of 4.1
  s, 8.2 s and 13.4 s, with a long tail (p90 25 s, 38 s and 43 s). Counted
  together, commanders and other builders have a median of 6.0 s, which is too
  slow for the one and too fast for the other.
- **Often they do not answer within a minute.** 95% of idle commanders get a
  clicked order within 60 s, 73% of other idle builders, 63% of idle
  factories, and 29% of idle turrets, which mostly keep assisting on their
  own.
- **The opening is the busiest time.** In the first 3 minutes the median is
  2.4 s for a commander, 5.2 s for another builder and 8.8 s for a factory;
  from 6 to 10 minutes, 5.7 s, 9.3 s and 14.5 s, as there is more to look at.
- **Skill changes little.** From the lowest band to the highest, the median
  falls from 5.5 s to 3.4 s for a commander, from 10.5 s to 7.4 s for another
  builder and from 13.7 s to 11.0 s for a factory. Attention, not speed,
  limits everyone.
- **Widgets answer at once.** With the widgets' commands included, 98% of idle
  commanders and 89% of other idle builders get an order within 60 s, at
  medians of 0.2 s and 0.5 s: BAR's idle-constructor helpers and similar
  widgets. That is automation, not the player's attention.

## What the bot does with it

The measurements inform the delays and batch sizes in
[ADR 0004](../decisions/0004-play-under-human-like-limits.md).
`reason8 bot export-reactions` writes them into `ai/Reason8/reactions.json`.

The batch of a kind is how much work it did between two idle events, on
average, for players of the 30-40 band: 5.8 units for a factory, 2.57 orders
for a commander and 1.9 for another builder. The state export counts only the
units a builder starts, so 60% of a commander's idle events and 68% of another
builder's have nothing started before them. They count as one order each, a
repair or a reclaim, because the bot takes one from the batch for such a job.
Counted as no work they would pull the means down to 1.97 and 1.22. Without
them the means are 4.95 and 3.78, the structures of a look that placed any,
and the bot would do up to nine jobs in a row where a player's builder goes
idle after one.

One lobby test also drew waits longer than a minute at the rate seen in
replays. In that game a bot's first factory spent 182 of its first 223 seconds
idle, with its commander assisting it.

## Limits

- One map, the first 10 minutes, 300 games.
- A command to an idle unit is taken as the reaction to its going idle; a
  player who planned the order before the unit went idle reacts "fast" here.
- A unit that is selected with others and ordered as part of a group counts as
  answered by that order.
