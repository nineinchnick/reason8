# Clean games: which games are poor examples of play

## Summary

**At equal training game counts, the builders trained on whole clean games
built less by 20:00.** Relative to each model's opponent, production reached
**86.4%** of the all-games model's result overall and **80.2%** on Rosetta.
Use the player verdicts to recover eligible examples from mixed games
([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md)). The
comparison did not test a model trained with the per-player filter.

## Builder training at equal game counts

Both models learned from 2,402 games. The whole-game filter left 10,434,831
examples for 668,349 learned weights (15.6 per weight), against 9,684,046 for
668,829 (14.5) on all games. The comparison used one random starting point for
training, network size and schedule. In the first stage the clean model's
next-order error stopped improving (0.5774 in training and 0.6408 on held-out
examples in the last full window). Held-out error still fell slightly in the
second stage, to 0.6471. Different action weights make its training error
incomparable. Similar replay accuracy did not predict similar play.

Across 60 matched starts per model, we divided the metal each model built by
the metal BARbLimited built in that game. We took the geometric mean of those
ratios for each model, then compared the means. The whole-game model reached
99.3% of the all-games model's result at 10:00 (95% interval 96.5-102.5%) and
**86.4% at 20:00 (78.2-95.4%)**. On Rosetta it reached **80.2% (68.3-93.8%)**
at 20:00. Against shipped v4 in batch 3 it reached 96.9% (94.3-99.5%) at 10:00
and 89.9% (81.0-99.4%) at 20:00.

BARbLimited's production also varied between runs. Comparing only the metal
the two models built, the geometric mean of the whole-game model's share of
the all-games model's production was 98.5% at 10:00 and 89.3% at 20:00. On
Rosetta it was 99.3% and 85.8% respectively. The game mix and unit vocabulary
differed between training sets. These comparisons measure production and tell
us nothing about win rates.

Of 5,704 header-valid games checked in state, **5,384 of 91,264 player-games
(5.9%)** triggered a player rule. Dropping all **2,608 affected games
(45.7%)** lost 36,344 eligible player-games. On Rosetta that left 2,688
training player-games instead of 7,063. A resignation after a lane broke could
remove the winning players' decisions too. This may skew the sample away from
decisive games.

## Earlier scan of 4,498 games

About half the games of the slice have something that makes them a poor
example of how BAR is played, and almost all of it can be told from the replay
before re-simulation. In the 4,498 re-simulated games of state format 8, a
player who resigned or left before 20:00 while the game went on is in 38% of
the games, a player idle for 3 minutes or more in 11%, a takeover of a stopped
teammate's army in 20%, a player more than 20 skill points below the lobby in
7%, and a widget that decides builds in 3%. 26 games were played in a mode
that changes play and 18 ended before 10:00. Dropping every game with one of
these keeps **2,174 of 4,498 (48%)**, and only **109 of 450 on Rosetta
(24%)**. Over the whole opening dataset the rules that need only the replay
keep **22,203 of 42,095 games (53%)**. Rosetta keeps 301 of its 1,116.

Counting per player instead would keep 94% of player-minutes before 20:00 (91%
on Rosetta).

## What was measured

- **Pool:** the 4,498 games of `data/state-v8` (Glitters 2,025, Isthmus 2,023,
  Rosetta 450), joined to their parsed-replay tables: 71,968 player-games.
  Then the 42,904 games of `openings_v2`, without the takeover check.
- **Window:** the models read the first 20 minutes, so the player rules look
  at what happens before 20:00 of game time.
- **Method:** DuckDB SQL over the parsed-replay tables
  (`reason8/openings/sql/clean_games/`), 4 threads, `nice -n 15`. The whole
  pass over the 42,904 games took 4 minutes on the tables as they are, without
  parsing a replay again.

## The rules

How sure each detection is: *certain* is read from the header or the events,
*high* is a threshold on a clear signal, *proxy* stands in for what is meant,
*lower bound* misses some cases by design. The counts are games of the 4,498
and of the 42,095 with the reason; the player rules count only games that pass
the header rules, and a game can have several reasons.

A mode that changes play (certain)
: `evocom`, `zombies`, `deathmode` other than `com`, `map_waterislava`,
  `experimentalextraunits`, `proposed_unit_reworks`, `factionlimiter` off
  their default: 26 of the 4,498 games, 194 of the 42,095. Other balance
  options (naval tweaks, the community balance patch, Legion) are common and
  kept.

Ended before 10:00 (certain)
: the replay's end frame, the frame of the first `gameover`: 18 and 225 games.
  The dumps' duration counts lobby time too.

A player resigned or left before 20:00 while the game went on (certain)
: the first resign, or the last leave after which the player gives no more
  commands (a reconnect followed by commands is not a stop), more than 2
  minutes before the game ended: a resign in the last minutes of a lost game
  is how games end. 1,727 and 15,748 games. The slice's rule "nobody left
  before 600 s" comes from the dumps; it misses resigns and counts lobby time.

A player idle 3 minutes in a row before 20:00 (high)
: minutes without a single command while the player has neither resigned nor
  left. An active player sends a command every minute: in minutes 1-19 the
  median player sends 157 command rows a minute and the 1st percentile 27. 1-2
  idle minutes can be a slow moment; 3 in a row are a player away or a frozen
  client. 504 and 4,170 games. 5 minutes would halve the player-games found.

A widget that decides builds (lower bound)
: a reported automation widget other than "Constructors copy queue of
  Constructors", which only spreads the player's own orders
  ([`automation-widgets.md`](automation-widgets.md)). 123 and 1,075 games.
  Players who sent no widget report are not seen.

A player more than 20 skill points below the lobby's average (certain)
: real play, but not the play to imitate; the lowest in the scan had 3.5 in a
  33.4 lobby. 297 and 1,858 games.

Periodic widget orders (proxy)
: among the gaps of 3 or more frames between widget orders before 20:00, after
  the first second, the most common gap is 10 frames or more and holds 30% or
  more of 200 or more gaps: a widget on a timer. These were targeting and
  repair helpers, not build automation. 48 and 530 games.

A player took over a stopped teammate's army (high)
: 1,000 metal or more of army units given by a teammate from 10 seconds before
  that teammate's stop on, before 20:00, from the re-simulated `given` events.
  920 of the 4,498 games; 108 of them have no other reason, so 2.4% of the
  games can only be told after re-simulation. The replay's share packets do
  not name the units.

Not rules: units given between teammates (in 66% of the games a player got 25%
or more of their army from teammates by 20:00) are normal team play; one side
far ahead at 10:00 (2.5% of the games past a built-metal ratio of 1.25) is
real play, and results are reported with and without those games.

## Counts

Games and player-minutes before 20:00 kept, on the 4,498 re-simulated games:

| map      | split      | games | clean | player-minutes | clean minutes |
| -------- | ---------- | ----: | ----: | -------------: | ------------: |
| Glitters | train      | 1,623 |   885 |        481,398 |       264,558 |
| Glitters | validation |   200 |   109 |         60,608 |        33,170 |
| Glitters | test       |   202 |   114 |         61,707 |        35,040 |
| Isthmus  | train      | 1,627 |   768 |        481,748 |       227,697 |
| Isthmus  | validation |   208 |    96 |         61,463 |        28,394 |
| Isthmus  | test       |   188 |    93 |         55,600 |        27,214 |
| Rosetta  | train      |   362 |    86 |        108,504 |        25,163 |
| Rosetta  | validation |    42 |     8 |         12,580 |         2,392 |
| Rosetta  | test       |    46 |    15 |         13,306 |         4,174 |
| all      |            | 4,498 | 2,174 |      1,336,913 |       647,802 |

On the whole opening dataset, before re-simulation (the takeover not checked):

| map      | split      |  games |  clean | player-minutes | clean minutes |
| -------- | ---------- | -----: | -----: | -------------: | ------------: |
| Glitters | train      | 15,542 |  8,819 |      4,608,962 |     2,619,844 |
| Glitters | validation |  1,873 |  1,081 |        558,423 |       321,371 |
| Glitters | test       |  1,961 |  1,116 |        580,224 |       329,469 |
| Isthmus  | train      | 17,230 |  8,639 |      5,120,856 |     2,558,216 |
| Isthmus  | validation |  2,192 |  1,104 |        648,154 |       324,949 |
| Isthmus  | test       |  2,181 |  1,143 |        646,675 |       336,093 |
| Rosetta  | train      |    885 |    231 |        262,874 |        67,361 |
| Rosetta  | validation |    103 |     25 |         31,171 |         7,530 |
| Rosetta  | test       |    128 |     45 |         37,715 |        13,123 |
| all      |            | 42,095 | 22,203 |     12,495,054 |     6,577,955 |

A player-minute here is a player alive in a game minute before 20:00, 16 per
game minute up to the game's end.

**Rosetta** is hit hardest: more stops (7.9% of player-games against 5.4%),
more idles, more takeovers and more weak players in strong lobbies. One user
played a third of its 450 re-simulated games.

**Against the first scan.** The first scan, a one-off over the same 4,498
games, kept 2,172. The two games it dropped and the table keeps (matches
10767198 and 11252124) each have a player who reported the copy-queue widget
twice and nothing else; the scan counted the second copy as another widget.

## What the data cannot tell

- Widgets of the 79% of players who send no report, renamed automation
  widgets, and which built-in widget sent which order: the replay marks all of
  them alike.
- Lag or a frozen client against a player away: both look like an idle run.
- Whether a player who received units commands them; coordination by voice or
  chat, and shared accounts.
