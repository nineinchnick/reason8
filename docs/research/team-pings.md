# How players ping the map

A player tells the team about a fight by pinging the map: a marker at a place,
often with a short label. A bot that plays with people can do the same
([ADR 0018](../decisions/0018-ping-the-team-about-big-fights.md)); how often,
how early and about which fights should look like what players do, or the
bot's pings become noise. Code: `reason8/analysis/pings.py`.

## Summary

**Players ping rarely, and their pings follow fights only loosely.** A player
pings by hand 1.7 times in 20 minutes; two players in three never do. A threat
to a player has a ping of the team near it 18% of the time, against 12% at the
same place five minutes later, so most pings near a threat are not about it.
The biggest threats draw more, 29% against 14%. Labels are short: half carry
one, of a median of 2 words and 9 characters, and the commonest words about
fights are "need" and "help".

What can be used from it:

- **Rate.** About one ping a game for each bot about fights stays within what
  a player does (1.7 pings, about anything). An 8-player team pings 0.68 times
  a minute; 73% of its minutes have no ping, and a minute with any has a
  median of 2 (90th percentile 5): two a minute is a team's cap that a busy
  team of players reaches often.
- **Which fights.** A player's threats join into 5.1 fights a game. With the
  value involved (own metal lost plus the most enemy army seen), 1.1 fights a
  player-game reach 5,000 metal: about one fight in five, and the threshold
  that gives a bot about one ping a game.
- **When.** 5% of the fights that reach 5,000 begin before 2:00 (15% before
  3:00); players ping least in the first two minutes (0.06 a minute against
  0.10 from minute 3 to 11).
- **Gaps.** A player's pings are a median of 53 s apart; half come within a
  minute of the one before.
- **Labels.** Two words, in plain English: "Need help" is what players write
  most often about a fight; "held" and "lost" are rare words in labels (0.3%
  and 0.2%), so the bot's outcome labels say where ("Held here", "Lost here").
  A bot's labels start with "Bot:", since its marker shows under its host's
  name.

What it cannot say: whether a ping helped, and how the enemy's losses relate
to pings, since the army table has the value a player lost at a threat and the
enemy seen at its first event, not the enemy destroyed. The thresholds for a
fight held or lost rest on ratios a player would accept (twice the other
side's losses), not on players' pings.

## Method

Games
: The 2,991 games of the army table `army_v2`
  ([`army-dataset.md`](../reference/army-dataset.md)), 8 against 8, 47,856
  player-games, their first 20 minutes.

Pings
: Replays keep every map drawing (the `drawings` table of
  [`replay-format.md`](../reference/replay-format.md)): points with their
  label, lines and erases, and whether a widget drew it. Of 508,079 points,
  61% came from widgets (marks some widgets draw on their own); those are left
  out. A ping is a point a player drew by hand, with the points the same
  player drew within 3 s and 300 map units of the one before folded in (a
  double click). That gives 80,985 pings.

Labels
: Players' words: only their lengths, and how many contain a few words about
  fights, leave the analysis.

Threats
: The army table's threats (a run of events of one kind to one player with no
  gap over a minute,
  [`answering-the-enemy.md`](answering-the-enemy.md#threats)). A threat has a
  ping when a player of the threatened player's ally team pinged within 1,500
  map units of one of its events, from 10 s before its first event to 30 s
  after its last. Chance is the same place and span 5 minutes later, where
  that lies within the 20 minutes.

Fights
: A player's threats joined when one begins within 30 s of another's last
  event and within 1,000 map units of one of its events (3.0 threats a fight).
  Its value involved is the metal the player lost at its threats' events plus
  the most enemy army seen within 1,200 of a threat's first event.

## How often players ping

| measure                                      | value |
| -------------------------------------------- | ----- |
| pings per player and minute                  | 0.085 |
| pings per player in 20 minutes               | 1.69  |
| players who pinged                           | 32%   |
| pings with a label                           | 47%   |
| seconds since the player's last ping, median | 53    |
| pings per 8-player team and minute           | 0.68  |
| team minutes without a ping                  | 73%   |
| pings in a team minute with any, median      | 2     |
| pings in a team minute with any, 90th pct.   | 5     |

By game minute, per player: 0.06 in the first two minutes, 0.09 to 0.10 from
minute 2 to 13, falling to 0.06 at minute 19.

## Labels

A labelled ping has a median of 9 characters and 2 words; 72% have at most 3
words. Among labelled pings, the share that contains a word:

| word           | share |
| -------------- | ----: |
| need           |  3.3% |
| help           |  2.1% |
| push           |  1.0% |
| def, defend    |  0.3% |
| held, hold     |  0.3% |
| lost           |  0.2% |
| inc, incoming  |  0.2% |
| air            |  4.6% |
| com, commander |  1.7% |

## Pings and threats

The share of threats with a ping of the team near them, by value involved (own
metal lost at the threat plus the enemy army seen at its first event):

| value involved | share of threats | pinged | 5 min later |
| -------------- | ---------------: | -----: | ----------: |
| below 1        |             9.6% |  18.1% |       12.4% |
| 1 to 200       |            19.2% |   8.5% |        6.1% |
| 200 to 500     |            12.5% |  14.4% |       11.1% |
| 500 to 1,000   |            11.3% |  16.4% |       13.0% |
| 1,000 to 2,000 |            17.3% |  21.1% |       15.6% |
| 2,000 to 4,000 |            16.9% |  20.9% |       13.9% |
| 4,000 to 8,000 |             8.7% |  24.9% |       18.0% |
| 8,000 and more |             4.5% |  28.8% |       13.8% |
| all            |             100% |  17.7% |       12.0% |

Pings near a threat exceed chance by 5 to 15 points and grow with its size.
Threats with nothing involved (an enemy seen near the base and nothing lost)
draw pings at about the rate of a middling threat: players mark enemies they
see coming.

## Fights

A player meets 5.1 fights in 20 minutes. How many reach a value involved, and
how early those begin:

| value involved at least | fights per player | begun before 2:00 | before 3:00 |
| ----------------------- | ----------------: | ----------------: | ----------: |
| 2,000                   |              1.92 |              3.2% |        9.5% |
| 3,000                   |              1.47 |              4.1% |       12.0% |
| 5,000                   |              1.12 |              5.2% |       14.9% |
| 8,000                   |              0.85 |              6.2% |       17.8% |

## Reproduce

```sh
# the army table's games and threats with the replays' tables: every table above
uv run reason8 analysis pings
# a part of the games
uv run reason8 analysis pings --splits validation test
```

It takes about 6 minutes for all splits.
