# How players ping the map

## Summary

**Most players ping several times in the first 20 minutes, and pings cluster
around bigger fights above a high team baseline.** A player pings 4.3 times in
20 minutes; four players in five ping at least once. A threat starting in the
first 20 minutes has a ping of the team near it 48% of the time, against 34%
at the same place five minutes later, so many pings near a threat are still
general team chatter. The biggest threats draw much more, 71% against 45%.
Labels are short: almost half carry one, of a median of 2 words and 10
characters, and the commonest fight-request words are "need" and "help"
(alongside "air").

What can be used from it:

- **Rate.** An 8-player team pings 1.72 times a minute. In 33% of minutes it
  sends no ping. In minutes with pings, the median is 2 and the 90th
  percentile is 5.
- **Which fights.** A player's threats in the first 20 minutes join into 3.4
  fights a game. With the value involved (own metal lost plus the most enemy
  army seen), 1.1 fights a player-game reach 5,000 metal, about one fight in
  three.
- **When.** 5% of the fights that reach 5,000 begin before 2:00 (14% before
  3:00); players ping least in the first two minutes (0.15 a minute against
  0.24 to 0.25 from minute 3 to 11).
- **Gaps.** A player's pings are a median of 52 s apart; half come within a
  minute of the one before.
- **Labels.** "Need" and "help" are the commonest fight-request words (3.3%
  and 2.0%), with "air" even more common (4.8%). "Held" and "lost" are rare
  words in labels (0.3% and 0.2%).

The study measured the player's losses and the enemy seen at the start of the
threat. Whether a ping helped or how much the enemy lost remains open.
[ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md) records how
the bot decides its pings (now learned by the army general rather than fixed
fight thresholds).

## Context

A player tells the team about a fight by pinging the map: a marker at a place,
often with a short label. A bot that plays with people can do the same
([ADR 0017](../decisions/0017-ping-the-team-about-big-fights.md)); how often,
how early and about which fights should look like what players do, or the
bot's pings become noise. Code: `reason8/analysis/pings.py`.

## Method

Games
: The first 20 minutes of 2,986 ranked 8v8 games in `army_v5` (47,776
  player-games).

Pings
: Replays keep every map drawing (the `drawings` table of
  [`replay-format.md`](../reference/replay-format.md)): points with their
  label, lines and erases, and whether Lua drew it. Because BAR routes player
  map clicks through Lua too (61% of the 328,272 player points in the first 20
  minutes have `from_lua` set), only widget echoes - a Lua-labelled point at
  the exact same position within 3 s of a blank click by the same player
  (1,321 points, 0.4%) - are left out, along with spectator points. A ping is
  a kept player point, with points the same player drew within 3 s and 300 map
  units of the one before folded in (a double click or a point and its label).
  That gives 204,805 pings.

Labels
: Players' words: only their lengths, and how many contain a few words about
  fights, leave the analysis.

Threats
: The army table's threats starting in the first 20 minutes (a run of events
  of one kind to one player with no gap over a minute,
  [`answering-the-enemy.md`](answering-the-enemy.md#threats)). A threat has a
  ping when a player of the threatened player's ally team pinged within 1,500
  map units of one of its events, from 10 s before its first event to 30 s
  after its last, using pings from the first 20 minutes. Chance is the same
  place and span 5 minutes later, where that entire window lies within the 20
  minutes.

Fights
: A player's threats starting in the first 20 minutes joined when one begins
  within 30 s of another's last event and within 1,000 map units of one of its
  events (3.9 threats a fight). Its value involved is the metal the player
  lost at its threats' events plus the most enemy army seen within 1,200 of a
  threat's first event.

## How often players ping

| measure                                      | value |
| -------------------------------------------- | ----- |
| pings per player and minute                  | 0.214 |
| pings per player in 20 minutes               | 4.29  |
| players who pinged                           | 80.2% |
| pings with a label                           | 47.5% |
| seconds since the player's last ping, median | 52    |
| pings per 8-player team and minute           | 1.72  |
| team minutes without a ping                  | 33.3% |
| pings in a team minute with any, median      | 2     |
| pings in a team minute with any, 90th pct.   | 5     |

By game minute, per player: 0.15 in the first two minutes, 0.22 to 0.25 from
minute 2 to 13, falling to 0.15 at minute 19.

## Labels

A labelled ping has a median of 10 characters and 2 words; 72% have at most 3
words. Among labelled pings, the share that contains a word:

| word           | share |
| -------------- | ----: |
| need           |  3.3% |
| help           |  2.0% |
| push           |  1.0% |
| def, defend    |  0.3% |
| held, hold     |  0.3% |
| lost           |  0.2% |
| inc, incoming  |  0.2% |
| air            |  4.8% |
| com, commander |  1.7% |

## Pings and threats

The share of threats starting in the first 20 minutes with a ping of the team
near them, by value involved (own metal lost at the threat plus the enemy army
seen at its first event):

| value involved | share of threats | pinged | 5 min later |
| -------------- | ---------------: | -----: | ----------: |
| below 1        |            11.3% |  43.1% |       30.1% |
| 1 to 200       |            11.1% |  35.5% |       24.9% |
| 200 to 500     |            11.2% |  38.6% |       29.8% |
| 500 to 1,000   |            11.9% |  41.6% |       32.7% |
| 1,000 to 2,000 |            20.3% |  51.1% |       37.9% |
| 2,000 to 4,000 |            18.5% |  54.3% |       37.5% |
| 4,000 to 8,000 |            10.2% |  58.6% |       42.7% |
| 8,000 and more |             5.5% |  70.5% |       44.9% |
| all            |             100% |  48.4% |       33.6% |

Pings near a threat exceed chance by 9 to 26 points and grow with its size.
Threats with nothing involved (an enemy seen near the base and nothing lost)
draw pings at about the rate of a middling threat: players mark enemies they
see coming.

## Fights

A player meets 3.4 fights starting in the first 20 minutes. How many reach a
value involved, and how early those begin:

| value involved at least | fights per player | begun before 2:00 | before 3:00 |
| ----------------------- | ----------------: | ----------------: | ----------: |
| 2,000                   |              1.68 |              3.4% |       10.2% |
| 3,000                   |              1.41 |              4.0% |       11.9% |
| 5,000                   |              1.10 |              4.8% |       14.4% |
| 8,000                   |              0.83 |              5.7% |       16.7% |

## Measuring new games

`reason8 analysis pings` reads the current army and replay tables. Use
`--splits validation test` to report on held-out games.
