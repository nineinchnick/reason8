# Holding commands under the action budget

## Summary

The governor works: in every game measured it kept every window of the 30-40
band's budget and lost no command. What it cannot do is make one action hold
as little as a player's. A player's action is one kind of order (99.4% of
clicked actions, 89.6% with their widgets), while a counted action of the bot,
when a frame counted as one action, held 4.8 kinds and 9.9 different orders in
games played in real time. So ADR 0004 counts each kind of order in a frame as
one action, and the governor counts that way. The price is waiting: a third of
the bot's commands are replaced by a newer order to the same unit while held,
and a team's longest wait is 7 to 9 s at the median (under 2 s when a frame
was one action). In paired games of the bot of the time, this cost nothing at
4:00 and about 4 to 6% of built metal by 9:00, in 6 seeds: not settled.

Most measurements here were made under an earlier budget, which counted upkeep
and allowed only 250 actions in any 5 minutes. That cap caused nearly all the
waiting. Revision 2 left out upkeep and allowed 318. In simulation, 12.1% of
the orders then wait for more than 3 s, against 21.6% before
([Revision 2 simulation](#revision-2-simulation)). Revision 3 charges movement
by destination cell. The simulation predates this change.

What to use from here: the bursts the pacing lets through, which are well
under the short caps ([The bursts](#the-bursts-the-pacing-lets-through)); the
governor's log, not the replay, as the measure of the budget
([The replay as a check](#the-replay-as-a-check)); the evidence that one
action is one kind of order ([What one action holds](#what-one-action-holds));
pacing as the way to spend a window
([Holding without pacing](#holding-without-pacing)); and the live state as the
game's own values ([The live state](#the-live-state)).

## Context

The bot has to stay within a strong player's action budget
([ADR 0004](../decisions/0004-play-under-human-like-limits.md)), and BARb's
library sends far more: 400 to 3,000 commands a minute. In two early runs with
stock BARb's unit handling, the busiest minute held 3,239 commands and the
busiest second 125. In the earlier drop-on-limit trial, 45% of commands were
dropped. The library treated them as sent, leaving some idle units waiting for
a task timeout. The governor in our build of the library
([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md))
holds them and sends them later. This document measures that governor, what
one action holds, and the live state the same library gives the scripts. How
it works is in [`in-game.md`](../reference/in-game.md#our-barb-library); code:
`ai/native` (`Budget.h`, `Governor.cpp`), `reason8/bot/budget.py`,
`reason8/bot/live_state.py`, `reason8/analysis/orders.py`.

## Method

Library
: CircuitAI at the engine's BARb commit with `ai/native`, built by
  `reason8 bot build` for engine `recoil_2026.09.03`. Game
  `Beyond All Reason test-32018-ad135b9`, Supreme Isthmus v2.1.

Budget
: Unless a section says otherwise, the 30-40 band as it was before upkeep
  became free: at most 14 actions in any second, 60 in any 10 s, 40 in any
  minute of the first two and 90 in any later minute, and 250 in any 5
  minutes, each kind of order in a frame one action. The earliest sections
  counted at most one action a frame, with caps of 11 in a second and 50 in 10
  s, and say so. ADR 0004 has the caps of today.

What is counted
: The governor logs, per team and minute, the commands the AI gave (`seen`),
  sent at once, held and sent later, replaced while held by a newer order to
  the same unit (`collapsed`), dropped, and refused by the engine after being
  held (`failed`), the worst delay, and the frame of each action it sent.
  `reason8 bot check` reads the log, checks that every command is accounted
  for, and counts the logged actions in every window of the budget again. It
  also counts each team's commands in the replay as actions, the way a
  player's are (`reason8.analysis.apm.ActionCounter`).

## Holding without pacing

A governor can send a held command as soon as one more action fits every
window (greedy), or pace its spending. `test_budget.cpp` feeds it a command to
one of 40 units every other frame for 10 minutes, about 900 a minute; measured
at one action a frame and the caps of that count.

| version | actions | most held | longest wait | dropped |
| ------- | ------: | --------: | -----------: | ------: |
| greedy  |     500 |     1,024 |         68 s |   1,170 |
| paced   |     431 |        29 |        1.9 s |       0 |

Of 9,000 commands in each run.

- **Greedy spending stalls.** It took a window's whole cap in a few seconds
  (11 a second until the minute's 40 were gone, about 20 s into each of the
  first two minutes) and then had to wait out the rest of the window; once the
  5-minute budget was spent it waited over a minute at a time, the queue
  filled and the oldest commands were dropped.
- **Pacing fixes it.** Each window also got a bucket of a quarter of its cap
  that refills at the rate that spends the rest evenly over the window, and an
  action needs a token from every bucket. The buckets are smaller now
  ([The bursts](#the-bursts-the-pacing-lets-through)). Under the same load the
  governor then acts every second or two, holds at most 29 commands and none
  for more than 2 s. It takes fewer actions (43 a minute against the 50 the
  5-minute window allows on average) and is never stopped by a full window.

## The bursts the pacing lets through

**The bot cannot use the caps of the short windows.** A bucket holds a quarter
of its window's cap, but never more than 5 actions, and an action needs one
from every bucket. The longer windows' buckets so limit the short bursts too.
The most the governor sends after a rest, later than the first two minutes:

| window         | cap | most sent |
| -------------- | --: | --------: |
| the same frame |   - |         2 |
| any 1 s        |   9 |         6 |
| any 10 s       |  33 |        15 |
| any 60 s       |  69 |        68 |
| any 5 min      | 321 |       320 |

After such a burst the bot acts about once a second, 63 a minute. In the first
two minutes it is once in 2.7 s, 22 a minute, after an opening burst of 5.

- **Why at most 5.** The rest of the cap is spent evenly, so the smaller the
  bucket, the faster the steady rate: 98% of the 5-minute cap at 5 actions,
  75% at a quarter of the cap.
- **What it costs.** Nine in ten people stay within 33 actions in their
  busiest 10 seconds. The bot never passes 15, also when it is attacked.
  Without the buckets it could, but in simulation its longest waits double,
  and as many orders wait for more than 3 s
  ([Revision 2 simulation](#revision-2-simulation)).

## In team games

Twenty 8v8 games of the bot using a fixed opening table, at one action a
frame: 10 seeds, each played twice with the sides swapped, eight Reason8 teams
on our library against eight on the engine's library (`Reason8Stock`, the same
scripts), 8.5 game minutes, 160 team-games per AI. Commands and actions per
team-game, counted in the replays the same way for both:

| per team-game, median (most) | engine's library |      ours |
| ---------------------------- | ---------------: | --------: |
| commands a minute            |        168 (711) | 157 (456) |
| actions a minute             |         94 (269) |   36 (46) |
| most actions in 1 s          |          11 (21) |    6 (10) |
| most actions in 10 s         |         60 (133) |   24 (34) |
| most in 60 s, first 2 min    |         19 (151) |   20 (41) |
| most in any later 60 s       |        243 (689) |   87 (95) |
| most in 5 min                |      708 (1,977) | 249 (264) |

- **The engine's library is far over the budget.** Without the governor a team
  took 94 actions a minute at the median, up to 689 in a minute and 1,977 in 5
  minutes; 29 of its 160 team-games kept every window.
- **The budget holds and nothing is lost.** `reason8 bot check` passed the
  governor of all 160 team-games: of 248,827 commands, 65,528 were sent at
  once, 162,583 held and sent later, 19,866 replaced while held by a newer
  order to the same unit, 850 still held at the end and 925 refused by the
  engine after being held (their unit was gone); none was dropped. The most
  actions in any window were 10 in a second, 33 in 10 s, 39 in a minute of the
  first two, 89 in a later minute and 249 in 5 minutes, against caps of 11,
  50, 40, 90 and 250. Counted from the replay instead, 81 of 160 kept every
  window ([The replay as a check](#the-replay-as-a-check)).
- **Holding was short.** The longest wait in a team-game was 47 frames at the
  median and 59 (2 s) at most. The governor sends what it holds in batches, so
  BARb gives about as many commands as without it, in a third of the actions.
- The governed bot built 99.0% of the metal of the same scripts on the
  unmodified library at 4:00 (97.4–100.5%). In the Windows check, all 48
  governed teams kept every budget window and dropped no commands.

## The replay as a check

Counted from the replay, our library's teams kept every window in 81 of 160
team-games; the worst had 95 actions in a minute (cap 90) and 264 in 5 minutes
(cap 250). The governor's log for the same teams has at most 89 and 249.

The difference is in the replay's frames. A headless game runs several times
faster than real time, and the replay records an AI's commands when the server
handles them: 12 to 30 frames after the governor sent them, and unevenly.
Commands the governor sent in one frame, one action, land in different frames
of the replay and count as two; a command just outside a unit's 7 frames moves
inside or out. In the first of these games, the replay had 332, 319 and 85
actions for three teams whose governors sent 330, 315 and 83.

So `reason8 bot check` judges the budget by the governor's logged action
frames. It reports the replay's action count alongside them and compares
[command counts](../reference/in-game.md#what-bot-check-reads) to detect
orders that bypassed the governor. In the two games played in real time the
replay records the commands of an action in the frame the governor sent them
(one game) or 4 to 5 frames later (the other), and the counts agree within
1.2% ([What one action holds](#how-it-is-counted)).

## The live state

The bot's script logged the live state 5,308 times in the same 20 games, at
every step of its commander and every 30 s. Each line is compared with the
state export of the same game (the host's widget, `Spring.GetWind` and
`Spring.GetTeamResources`), the last resource line within a second before it.
Medians over the teams of the per-team median difference:

| value          | median difference | most (a team's median) |
| -------------- | ----------------: | ---------------------: |
| wind           |             0.019 |                  0.102 |
| metal stored   |               2.1 |                    7.5 |
| metal storage  |                 0 |                      0 |
| metal income   |             0.002 |                  0.013 |
| metal expense  |             0.018 |                  0.036 |
| energy stored  |               6.9 |                     35 |
| energy storage |                 0 |                    0.5 |
| energy income  |              0.15 |                   0.36 |
| energy expense |              0.15 |                   0.35 |

- **The values are the game's.** The differences are what changes in the up to
  29 frames between the export's line and the script's, and the export's
  rounding (wind to 0.01, energy to whole numbers): stored energy moves by
  tens a second, the wind by a little every frame.
- **The units standing** matched the last snapshot exactly in 3,315 of the
  5,308 lines (62%); the snapshot is written every 5 s, and a unit finished
  since it is the usual difference.

## What one action holds

Counting the commands of one frame as at most one action fits a player: one
click on 20 selected units is 20 commands in one frame. A governor that counts
this way sends, when one action fits, every command it holds, to any number of
units, with any mix of orders. This section measures what one action counted
so holds for players and for the bot; it is the evidence for counting each
kind of order in a frame instead, as ADR 0004 does now. Code:
`reason8/analysis/orders.py`.

```sh
uv run reason8 analysis orders --every 16 --jobs 1 --out data/orders
uv run reason8 analysis orders --out data/orders --report
```

### How it is counted

Order
: A command with its unit to build, parameters and options (and, for an
  INSERT, its position and options), without the units it goes to. One click
  to a selection is one order; a dragged line of ten buildings is ten; a
  formation move, which gives each unit its own spot, is one order per unit.

Kind
: In this study, the command, unit to build and options, without parameters.
  The study predates the destination cells of revision 3. A line of one
  building is one kind, and so is a formation move; a `MOVE` and a
  shift-queued `MOVE` are two, as they are two clicks.

Action
: A frame that counts as an action at one action a frame
  (`reason8.analysis.apm.ActionCounter` without kinds), counting either only
  the player's clicked commands (`COMMAND` packets, to the current selection)
  or all of their commands, widgets' included (`all` in [`apm.md`](apm.md),
  the figure the budget is drawn from). Every number below is per action and
  counts the commands of the action's frame, clicked ones only or all.

Action span
: An action and the commands of the frames after it until the next action:
  what the 7-frame rule lets through for free. It adds little on either side
  (below), so the tables use the action's frame.

Players
: Every 16th day of the tables (13 days from 2025-12-10 to 2026-11-17), the
  games without bots: 2,879 games, 46,060 player-games, 20.9 million clicked
  actions and 54.3 million actions with widgets. Intervals are 95% bootstrap
  intervals over games.

Bot
: The governed Reason8 teams of two lobby games played in real time on Supreme
  Isthmus (a 3v3 with five Reason8 teams, 24.7 minutes, and a game with three
  Reason8 teams and four of stock BARb, which has no governor), 8 team-games
  in all, and 20 headless 8v8 games against `BARbLimited` for 8.5 minutes, 160
  team-games of each AI. The bot's commands come from the replays, and its
  intervals are bootstrap intervals over team-games.

The governor's log records the frames of its actions, not the commands of
each, so the bot's actions are counted in the replay. In the lobby games that
is exact: in the second game every action of the replay is at a frame the
governor logged (3,825 replay actions for 3,822 logged), and in the first 95%
are 4 or 5 frames after one (3,894 for 3,847). In the headless games the
replay scatters the commands of one action over up to 30 frames
([The replay as a check](#the-replay-as-a-check)), which splits a flush into
several smaller ones: their numbers are a lower bound. The governor's own
totals give commands per action without frames: 5.1 in the headless games
(pooled; team-games 1.6 to 13.0), 20.4 in the lobby games (3.1 to 42.6).

### Players

| per counted action               |          n |         commands |      unit orders |  distinct orders | more than one order | more than one kind | p90 | p99 |
| -------------------------------- | ---------: | ---------------: | ---------------: | ---------------: | ------------------: | -----------------: | --: | --: |
| clicked commands                 | 20,899,661 | 1.51 (1.50–1.52) | 6.16 (6.04–6.27) | 1.50 (1.49–1.51) |      4.8% (4.7–4.9) |     0.6% (0.6–0.6) |   1 |  14 |
| all commands                     | 54,301,788 | 5.32 (5.23–5.41) | 7.09 (6.98–7.21) | 4.65 (4.59–4.72) |   40.2% (40.0–40.5) |  10.4% (10.2–10.5) |  10 |  50 |
| all commands, with the free ones | 54,301,788 | 6.37 (6.27–6.49) | 9.59 (9.45–9.73) | 5.51 (5.44–5.58) |   48.9% (48.7–49.0) |  13.1% (12.9–13.2) |  12 |  60 |

Unit orders are commands times the units each goes to. p90 and p99 are of
distinct orders.

Distinct orders per action:

| per counted action | 1     | 2    | 3-5   | 6-10 | 11-20 | more |
| ------------------ | ----- | ---- | ----- | ---- | ----- | ---- |
| clicked commands   | 95.2% | 1.2% | 1.3%  | 1.0% | 0.7%  | 0.6% |
| all commands       | 59.8% | 9.6% | 13.1% | 7.9% | 5.9%  | 3.6% |

Distinct kinds per action:

| per counted action | mean | one kind | at most 2 | at most 3 | p99 | p99.9 |
| ------------------ | ---: | -------: | --------: | --------: | --: | ----: |
| clicked commands   | 1.01 |    99.4% |    99.95% |    99.97% |   1 |     2 |
| all commands       | 1.18 |    89.6% |     95.9% |     96.7% |   4 |     5 |

- **A click is one kind of order.** 95.2% of clicked actions hold one order
  and 99.4% one kind. Those with more orders are dragged lines of one building
  (1.5% of actions, 13 buildings on average); clicked actions with more than
  one kind are 0.6%, and with more than two 0.03%.
- **Widgets add orders, not kinds.** With widget commands 40% of actions hold
  more than one order, but most of those are one kind sent to several spots:
  28% of all actions, 11.6 orders on average, nearly all from widgets alone
  (`MOVE` 64%, `FIGHT` 21%, `REMOVE` 13% of them). These are formation moves
  and area commands that follow a drag of the player, and queue clean-up.
- **Several kinds come from widget housekeeping.** The 10% of actions with
  more than one kind are 9.1% widgets alone, 0.8% a click with widget
  commands, and 0.2% clicks. The most common are the orders a widget gives a
  unit its factory just finished (`FIGHT MOVE_STATE PRIORITY REPAIR`, 29% of
  them; BAR's own APM gadget leaves out the first command of a finished unit,
  which our count can't), build priorities and queue clean-up
  (`PRIORITY REMOVE`, 29%), and `MOVE REPAIR` (5%).
- **Skill and phase change little.** Clicked actions hold 1.34 (40 and up) to
  1.56 (20-30) orders, and more than one kind in 0.3% to 1.0% of actions in
  every band. With widgets, orders per action grow with skill (3.2 below 10,
  5.0 to 5.1 from 30 up) and over the game (2.2 in the first two minutes, 3.6
  at 5 to 10, 6.9 after 30), and so does the share with more than one kind
  (7.6% in the first two minutes, 4.3% to 4.9% from 2 to 10, 18.7% after 30)
  as armies grow and widgets manage more units.
- **Automation widgets don't change it.** Actions of the players with a widget
  that automates build orders enabled
  ([`automation-widgets.md`](automation-widgets.md)): 4.5 (4.1–4.9) orders,
  more than one kind in 9.4% (8.6–10.3), against 4.7 and 10.4% for the rest.

### The bot

| per counted action             |      n |           commands |   distinct orders | more than one order | more than one kind | p90 | p99 | most |
| ------------------------------ | -----: | -----------------: | ----------------: | ------------------: | -----------------: | --: | --: | ---: |
| Reason8, lobby                 |  7,719 | 18.39 (9.59–26.33) | 9.94 (5.91–13.36) |   85.3% (74.4–91.8) |  84.7% (73.7–91.2) |  22 |  39 |   77 |
| Reason8, headless, lower bound | 45,098 |   4.76 (4.37–5.12) |  3.77 (3.51–4.01) |   64.9% (62.6–67.1) |  63.9% (61.6–66.1) |   9 |  18 |   34 |
| BARbLimited, headless, l. b.   | 52,137 |   4.55 (4.32–4.77) |  3.51 (3.36–3.68) |   66.5% (64.9–68.1) |  65.2% (63.6–66.8) |   8 |  15 |   30 |
| stock BARb, lobby, no governor | 38,345 |   1.94 (1.64–2.30) |  1.69 (1.53–1.88) |   45.5% (37.2–53.9) |  44.8% (36.5–53.1) |   3 |   6 |   29 |

Each of the bot's commands goes to one unit, so its commands are its unit
orders.

| per counted action, kinds      | mean | one kind | at most 2 | at most 3 | p99 |
| ------------------------------ | ---: | -------: | --------: | --------: | --: |
| Reason8, lobby                 | 4.81 |    15.3% |     30.7% |     41.3% |  13 |
| Reason8, headless, lower bound | 2.86 |    36.1% |     57.0% |     72.9% |  10 |
| stock BARb, lobby, no governor | 1.58 |    55.2% |     89.9% |     97.5% |   4 |

Reason8 in the lobby games, by phase:

| phase     | actions | commands | distinct orders | more than one kind | p90 orders |
| --------- | ------: | -------: | --------------: | -----------------: | ---------: |
| 0-2 min   |     322 |      2.5 |             2.4 |              59.6% |          4 |
| 2-5 min   |     849 |      4.8 |             3.8 |              74.2% |          8 |
| 5-10 min  |   1,190 |     10.8 |             6.5 |              81.3% |         16 |
| 10-15 min |   1,395 |     13.5 |             8.3 |              80.8% |         18 |
| 15-20 min |   1,605 |     18.1 |            10.0 |              84.8% |         21 |
| 20-30 min |   1,847 |     31.8 |            15.4 |              94.7% |         31 |
| 30+ min   |     511 |     34.5 |            17.4 |              99.6% |         29 |

Per team-game of Reason8 in the lobby games, the mean distinct orders per
action is 2.1 to 18.4 (2.1, 2.5, 6.3, 6.6 and 8.7 in the first game; 10.8,
13.4 and 18.4 in the second, which was busier: 21 to 39 commands per action).

- **An action of the bot is many different orders.** In real time, 85% of
  Reason8's actions hold more than one kind of order, against 0.6% of a
  player's clicks and 10% of a player's actions with widgets; it averages 4.8
  kinds and 9.9 distinct orders an action, and 13 kinds at p99, where a
  player's p99 is 1 (clicked) or 4 (with widgets).
- **It grows with the game.** In the first two minutes an action holds 2.4
  orders, about a player's with widgets (2.2), but 60% of them mix kinds
  (players: 7.6%); from 5 to 10 minutes 6.5 orders, and 15 to 17 after 20
  minutes, when nearly every action mixes kinds.
- **The mixes are many units' business at once.** Kinds mix because the
  governor sends what it held for different units together: paths (a `MOVE`
  and shift-queued `MOVE`s: 98% of the mixed actions whose only command is
  `MOVE`, in the second lobby game), a new unit's settings
  (`FIRE_STATE MOVE_STATE REPAIR`, `AUTOREPAIRLEVEL ONOFF`), queue edits
  (`REMOVE`) and attack orders (`ATTACK FIGHT MOVE`), in any combination: the
  most common set is 12.5% of the mixed actions and the tenth 1.1%.
- **The headless games show the same at the opening's scale.** Even split by
  the replay's frames, an action holds 3.8 orders, fewer than a player's with
  widgets (4.7), but 2.9 kinds against 1.2, and 64% of the actions mix kinds
  against 10%. `BARbLimited` on the same library is the same (3.5 orders, 65%
  mixed).
- **Without the governor BARb's frames are small.** Stock BARb in the lobby
  game gives 1.7 orders a frame: it spreads its commands over many frames
  (6,300 to 12,800 actions a team-game). The governor's flushes, not BARb, put
  many orders in one action.
- **Free commands add little.** The span of an action, with the commands the
  7-frame rule lets through after it, holds 10.5 orders instead of 9.9 for
  Reason8 and 5.5 instead of 4.7 for players.

### What it says about the counting rule

- **A flush of different orders in one frame is not something players do.** A
  player's action is one kind of order: 99.4% of clicked actions, and 89.6%
  with widgets, whose extra kinds are housekeeping of units the player did not
  click (new units' settings, priorities, queue clean-up). Even with widgets,
  more than three kinds in one action are rare (3.3%) and the p99.9 is 5. The
  bot's actions hold a median of four kinds or more and up to 18: one counted
  action of the bot is what several actions of a player would be.
- **Distinct orders alone are the wrong bound.** One kind can hold many orders
  in a human action: a dragged line (13 buildings on average, p99 of clicked
  actions 14) and formation moves (11.6 orders); ADR 0004 counts these as one
  action, and they are what players do.
- **The original bound was one kind per action,** with any number of targets:
  clicked actions hold more in 0.6%, actions with widgets in 10.4%, nearly all
  of it widgets' housekeeping. Counted that way, a player's actions would rise
  by 1% (clicked) and 18% (with widgets), while the bot's would rise by about
  4.8 times in real time.

## Under the count by kind of order

ADR 0004 counts each kind of order in a frame as an action. These games also
left out the commands a unit gets in the frame it is finished, but still
counted upkeep and orders to unfinished units, and held the bot to 250 actions
in any 5 minutes. The governor counts by kind: when one action fits, it sends
the held commands of that kind, and every other kind waits for an action of
its own. Every command the library gives, the bot's own orders to builders and
factories and BARb's to the army, goes through it.

One game, to see that it works: 8v8 on Supreme Isthmus, seed 1, 10 game
minutes, headless at 5.3 times real time, eight Reason8 teams against eight
`BARbLimited`, both on this library.

| per team-game, median (range)  | Reason8            | `BARbLimited`      |
| ------------------------------ | ------------------ | ------------------ |
| actions a minute               | 39.5 (26.2–41.8)   | 40.7 (37.8–41.9)   |
| commands sent per action       | 3.4                | 3.8                |
| commands held at least a frame | 82% (34–88%)       | 85% (75–90%)       |
| replaced while held            | 33%                | 36%                |
| longest wait                   | 212 frames (7.1 s) | 265 frames (8.8 s) |

- **The budget holds and nothing is lost.** `reason8 bot check` passed the
  governor of all 16 teams: every command accounted for, none dropped, every
  window kept. The most actions in any window were 9 in a second, 34 in a
  minute of the first two, 89 in a later minute and 249 in 5 minutes, against
  caps of 14, 40, 90 and 250.
- **The bot waits longer.** At one action a frame three quarters of the
  commands were held, 8% were replaced while held and none waited over 59
  frames (2 s) ([In team games](#in-team-games)). By kind, 82% are held, a
  third are replaced by a newer order to the same unit before they go, and the
  longest wait is 7 s at the median and 11.5 s at most. From minute 6 on, the
  teams act about 37 times a minute, the pace the 5-minute budget allows,
  while BARb gives each of them hundreds of commands a minute (team 1: 290 to
  800).
- **The replay overcounts more.** Counted from the replay, Reason8's teams
  took 12 to 25% more actions than their governors logged (team 1: 469 against
  418), and the replay goes over the 5-minute cap for seven of them. Most of
  the difference is the settings BARb gives a new unit (`AUTOREPAIRLEVEL`,
  `ONOFF`): the governor leaves them out in the frame the unit is finished,
  while the headless replay records them frames after the unit's first
  command, which is all the replay can take for the frame it was finished.

## Effect on play

Paired games as in [`evaluation.md`](../reference/evaluation.md), against
stock BARb on Supreme Isthmus, seeds 1 to 6, each played twice with the sides
swapped (96 pairs of teams per version), 10 game minutes. The bot then played
the retired opening table. *Before* counted one action a frame, *after* each
kind; nothing else differed. *After / before* divides the two versions' shares
of BARb seed by seed, with a 95% interval from resampling the seeds.

| after / before     | built metal           | units                |
| ------------------ | --------------------- | -------------------- |
| 4:00               | 100.2% (97.6%–102.6%) | 96.7% (88.2%–105.5%) |
| 5:00               | 98.6% (95.0%–102.3%)  | 95.2% (86.0%–106.4%) |
| 7:00               | 96.1% (92.9%–99.1%)   | 90.4% (82.2%–99.8%)  |
| 9:00               | 93.9% (88.4%–99.7%)   | 87.7% (77.9%–99.8%)  |
| each first contact | 95.5% (90.9%–100.7%)  | 87.9% (79.6%–96.7%)  |

| governors' logs, 96 team-games | before            | after               |
| ------------------------------ | ----------------- | ------------------- |
| commands held at least a frame | 80%               | 84%                 |
| replaced while held            | 10%               | 37%                 |
| longest wait, median team      | 47 frames (1.6 s) | 257 frames (8.6 s)  |
| longest wait, most             | 59 frames (2.0 s) | 356 frames (11.9 s) |
| actions a minute, median team  | 36.5              | 37.9                |

Both versions kept every window and dropped nothing.

- **Nothing changes at 4:00:** a loss of more than 2.4% of built metal there
  is ruled out.
- **The bot falls behind after the opening,** and the gap grows over the game.
  The likely cause is the holding: BARb gives a growing army hundreds of
  commands a minute, each kind now needs an action of its own, and 37% of the
  commands are replaced by a newer order before they go.
- **Not settled.** 6 seeds find a difference of about 5% or more in built
  metal (the A/A test,
  [`evaluation.md`](../reference/evaluation.md#the-aa-test)), and only far
  larger ones in units. The intervals at 7:00 and 9:00 only just exclude 100%,
  and several measures were looked at; the steady fall makes chance less
  likely, and 30 seeds would settle it.

## Revision 2 simulation

**In simulation revision 2 held orders for less time than revision 1.** The
bot acted a little more often. Even its busiest team stayed just within the
p90 of the 30-40 band.

The simulation plays the orders of 96 recorded team-games, 41 minutes long on
average, through the governor's own code (`Budget.h`). The orders are those
the bot asked for, less the commands the governor no longer spends actions on
([`in-game.md`](../reference/in-game.md#our-barb-library)). The first column
has the budget before: upkeep counted, 14 / 60 / 90 / 40 / 250.

| 96 team-games                           |  revision 1 | revision 2 | revision 2, no pacing |
| --------------------------------------- | ----------: | ---------: | --------------------: |
| orders held at all                      |       47.2% |      38.5% |                 30.4% |
| held for more than 1 s                  |       34.3% |      23.4% |                 21.6% |
| held for more than 3 s                  |       21.6% |      12.1% |                 12.0% |
| held for more than 10 s                 |        2.7% |       0.5% |                  1.0% |
| mean wait                               |       1.7 s |      0.9 s |                 0.9 s |
| a team's longest wait, median (p90)     | 11 s (19 s) | 7 s (14 s) |           15 s (22 s) |
| builders' orders held for more than 3 s |       19.4% |       7.4% |                 10.0% |
| actions a minute, median team           |        35.5 |       37.9 |                  40.2 |
| actions a minute, p90 of the teams      |        42.1 |       50.1 |                  51.6 |
| actions a minute, busiest team          |        45.9 |       56.4 |                  58.3 |

Under revision 2, people of the 30-40 band averaged 35.6 actions a minute over
a game at the median and 56.6 at the p90. The current caps use destination
cells and actual finish frames ([`apm.md`](apm.md#the-caps-of-the-budget)).

- **The margin is thin.** The busiest team is 0.2 actions a minute below the
  people's p90. Revision 2 allowed 318 actions in 5 minutes, about 64 a
  minute.
- **The gain comes from the 5-minute cap.** With 250 in 5 minutes and revision
  2 counting, 19.6% of the orders would still wait for more than 3 s. Upkeep
  is only 1.9% of the bot's commands, so leaving it out frees little by
  itself.
- **The first two minutes cost nothing here.** No order waited for more than a
  second in them, though the cap is 27 instead of 40.
- **What the simulation leaves out.** The recorded bot does not react to its
  orders going out sooner, and the simulation overstates holding: with the old
  budget it holds 47% of the orders, real games 20 to 38%. Use it to compare
  budgets, not to forecast games.

## Not measured

- Whether the fall after the opening holds over 30 seeds with the bot of
  today, which gives its builders its own orders, and what drives it: the
  longer waits or the orders replaced while held.
- Whether holding changes what BARb does later with the army, whose tasks time
  out; [the team games](#in-team-games) measure the economy at 4:00 only.
