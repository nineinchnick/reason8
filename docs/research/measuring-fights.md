# Measuring fights: what tells two runs of the bot apart

## Summary

**Built metal at 20:00 cannot tell army changes apart in 10 games, and no
seeding can make it: games of the same seed are no more alike than any two.
The fights at threats and the economy at 10:00 can, for differences of 10% to
25% in 10 to 20 games.** The three army models measured so far change how much
army comes to a threat, and nothing else that these measures find.
[Machine-learning terms](../reference/architecture.md#the-terms).

- **Where the spread comes from.** Between repeats of the same seed and side:
  at every minute it is all of the spread between games; seeds and sides add
  next to nothing. It grows with game time, from 4% of built metal at 4:00 to
  30–45% at 20:00 (a standard deviation of the log share per game). Two games
  of one seed and build part within 5 to 25 s of game time, and stock BARb
  against itself with its random seed fixed parts within 8 s: BARb finishes
  work on threads and uses whatever has finished at the frame, so games depend
  on the machine's timing. Paired seeds buy nothing.
- **Fights at threats** (`reason8 eval fights`): every threat of the army
  table to the bot's teams, about 120 a game, with what the team lost and
  killed there, structures and extractors lost, the enemy that died or left,
  and the army that came. A game's threats are nearly independent (an
  intraclass correlation of 0.005 to 0.017), so a game's mean is tight: 10
  games per run find a difference of 20% in the share of the value destroyed
  that was the enemy's, 24% in value lost per threat, 26% in extractors lost
  per threat. The first figure rests on 30 games and one repeat, the others on
  60 games.
- **Earlier economy.** Built metal at 10:00 finds a ratio of 1.14 with 10
  games and 1.10 with 20, extractors standing at 10:00 15% and 11%; at 20:00
  built metal needs a ratio of 1.57 with 10 games and 1.25 with 40.
- **The null test holds.** Runs of the same setup against each other, 6 pairs
  and 18 measures, differ in 7 of 108 tests, about the 1 in 20 the intervals
  allow, once intervals use Student's t: resampling 5 games a side gave
  intervals too narrow (22 of 108). These counts have the exchange as first
  defined. As it is now, only one pair of repeats could be tested, and it did
  not differ.
- **The army runs.** With the army model, 115 to 130 more value of the bot's
  own fighters comes within 30 s to a threat (all three models, beyond the
  intervals). Value lost and killed per threat and extractors lost do not
  change beyond the intervals in any of the three, so an effect on fights, if
  there is one, is below about 20%. The exchange as it is now was measured for
  `army_v2` only, 10 games a run, and does not change beyond its interval
  there either. Against one run without the model (the joint model's), the
  model lost more at home by 10:00 and built less at 10:00; against the next
  model's run without it, the same measures did not move.

What to use: `reason8 eval fights` on two runs, with the measures and number
of games
[ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md) decides
on.

## The runs

Supreme Isthmus, the bot (neural policy `neural_policy_v1_no_strategy`,
`batch_cap` 1, the human-like limits off) against stock BARb, seeds 1 to 5
from both sides, 20.5 minutes, 10 games a run:

repeats
: Three runs of one build without an army model, played on different nights
  (`opening-draws-after`, `-after1`, `-after2`).

without the army model
: Three builds of the army work with the army model off (`army-off`,
  `army-joint-off`, `army-events-off`); the builds differ only in the army
  library, which is off.

with the army model
: Each of the last three with the army model on: `army_v1_converged`, the
  model of all open threats decided on the clock only (and with BARb's
  defenders left to BARb), and `army_v2`, which also decides at events.

Two extra runs of 3 minutes, stock BARb against itself with the AI option
`random_seed=7`, test whether a fixed seed makes a game repeat.

## Where the spread comes from

The log of the bot's built metal as a share of BARb's in the same game, split
into the parts of a two-way design with repeats: between repeats of the same
seed and side, between seeds, between sides. Standard deviations:

| repeats of one build | 4:00  | 10:00 | 15:00 | 20:00 |
| -------------------- | ----- | ----- | ----- | ----- |
| between games        | 0.036 | 0.089 | 0.209 | 0.302 |
| same seed and side   | 0.040 | 0.101 | 0.237 | 0.337 |
| seeds                | 0.000 | 0.012 | 0.043 | 0.082 |
| sides                | 0.006 | 0.013 | 0.000 | 0.000 |
| run's share (3 runs) | 99%   | 94%   | 75%   | 50%   |
|                      | 101%  | 100%  | 76%   | 50%   |
|                      | 100%  | 101%  | 86%   | 64%   |

| three builds, army model off | 4:00  | 10:00 | 15:00 | 20:00 |
| ---------------------------- | ----- | ----- | ----- | ----- |
| between games                | 0.032 | 0.123 | 0.248 | 0.461 |
| same seed and side           | 0.033 | 0.118 | 0.256 | 0.473 |
| seeds                        | 0.008 | 0.027 | 0.049 | 0.069 |
| sides                        | 0.007 | 0.041 | 0.000 | 0.147 |
| run's share (3 runs)         | 101%  | 90%   | 63%   | 32%   |
|                              | 101%  | 99%   | 80%   | 50%   |
|                              | 101%  | 91%   | 71%   | 44%   |

(The parts are estimated from 5 seeds and 2 or 3 repeats; a part below its
noise shows as 0.) One standard deviation of a game's share at 20:00 is a
factor of 1.35 to 1.6, and the 95% interval of a run of 10 games a factor of
1.2 to 1.35 on either side: the 50% and 32% of the two runs without the army
model are two such draws.

### Why a seed does not repeat

The engine runs the same simulation for the same seed (`FixedRNGSeed`), so two
games part only where an AI decides differently. Over the 30 pairs of games of
the three repeats, the teams' metal or energy first differed after a median of
14 s of game time (5 to 25 s); a team of the bot was among the first to differ
in 63% of the pairs, a team of BARb in 43%.

- **BARb** seeds `rand()` from the clock unless the AI option `random_seed` is
  given, shuffles with `std::random_device` when it picks metal clusters and
  fits enclosing circles, and runs its threat map, enemy tracking and path
  finding on worker threads whose results it takes at the frame they finish:
  on a busy machine later than on an idle one.
- **The bot's library** draws its builders' and army's answers with generators
  seeded from `std::random_device`.

With `random_seed=7` for the first ally team's BARb (which sets `rand()` for
the process, all AIs sharing it), the two games of seed 1 still parted at 8 s
(game `a`) and 6 s (game `b`). Seeding the library's draws from the game seed
would leave BARb's threads, and the opponent is stock BARb. Whether the option
reached BARb is not checked: its `AIOptions.lua` does not list it. Either way
a seed's two games are not a pair: they share only the start, which every game
on the map shares.

### Differences between runs

If games were all that varies, the variance of three run means would be that
of the games divided by 10. For the three repeats it was 2.7 times that for
built metal at 20:00, 2.1 at 10:00, 4.1 for fighters' value at 10:00 and 3.5
for extractors standing over the minutes (three runs give a ratio above 3.5 by
chance about 3% of the time). The three runs were played on different nights
beside different numbers of other engines.

The effect of machine load is not measured. Games played beside more others
ran slower, and over the 110 games of all runs their speed and the share at
20:00 correlate at −0.21, but the runs that ran slower are also those of other
builds and arms, so load and the change it would hide cannot be told apart in
these runs. Since BARb takes the results of its threads at the frame they
finish, load can change how it plays; runs compared with each other are
therefore played in the same batch.

## Fights at threats

`reason8 eval fights` takes the army table's threats from each game's state
tables (`reason8.analysis.army.threat_events`), so a run with the army model
and one without it are measured the same way. A threat is a run of events of
one kind (army sighted near the base, massing, an attack on the economy, on
the front, on army away from home, on the commander) to one team with no gap
over a minute. Its fight is what happened from its first event to 30 s after
its last, within 1,000 map units of any of its events. Threats of one team
overlap, so a unit lost may count for several; the measures compare runs, not
add up to a game's losses.

How independent the threats of a game are, over the 6 runs without the model
(121 threats of the bot's teams a game):

| per threat      | intraclass correlation | design effect | effective threats a game |
| --------------- | ---------------------: | ------------: | -----------------------: |
| value lost      |                  0.005 |           1.6 |                       76 |
| value killed    |                  0.017 |           3.0 |                       40 |
| extractors lost |                  0.004 |           1.4 |                       85 |
| structures lost |                  0.006 |           1.7 |                       72 |

Most of a game's spread in these measures is which threats it happened to
have, not how the game went: more threats (more games, or longer ones) narrow
them as fast as more games do.

With the army model on, the library's log says which threats it sent to (the
library's threat of the same team and kind beginning within 5 s of the
table's): 58% to 66% of the bot's threats, first after a median of 10 to 15 s,
and it took 12,000 to 13,700 units from BARb's manager in 80 teams. The
threats it sent to lost three times the value of those it did not, and killed
three times as much: it sends to the large ones, so answered and unanswered
threats cannot be compared with each other to judge the answers.

## Every measure under the null test

Per game, of the bot's teams; shares are against BARb's teams of the same
game. The spread is the standard deviation between games of one run, pooled
over the 6 runs without the army model; the null tests compare the 3 repeats
pairwise and the 3 runs without the model pairwise, 6 comparisons, with
Welch's interval; the smallest difference found is that 10, 20 or 40 games a
run find 95% of the time with 80% power, as a share of the mean (for shares,
as a ratio).

| measure                               | mean  | spread | null tests differing | found with 10 / 20 / 40 games |
| ------------------------------------- | ----- | -----: | -------------------: | ----------------------------- |
| threats per team                      | 15.1  |   1.42 |                    0 | 12% / 8% / 6%                 |
| value lost per threat                 | 2,320 |    440 |                    1 | 24% / 17% / 12%               |
| enemy value killed per threat         | 4,390 |  1,180 |                    0 | 34% / 24% / 17%               |
| share destroyed that was the enemy's  | 0.298 |  0.048 |               0 of 1 | 20% / 14% / 10%               |
| extractors lost per threat            | 1.24  |   0.26 |                    0 | 26% / 19% / 13%               |
| structures lost per threat            | 8.56  |   1.98 |                    0 | 29% / 21% / 15%               |
| enemy army gone 30 s later, share     | 0.556 |  0.067 |                    0 | 15% / 11% / 8%                |
| enemy army destroyed 30 s later       | 0.163 |  0.061 |                    0 | 46% / 33% / 23%               |
| own fighters' value come within 30 s  | −53   |     77 |                    1 | 96 / 68 / 48 (value)          |
| built metal at 4:00, share            | 100%  |  0.034 |                    0 | ×1.04 / ×1.03 / ×1.02         |
| built metal at 10:00, share           | 96%   |  0.104 |                    0 | ×1.14 / ×1.10 / ×1.07         |
| built metal at 15:00, share           | 74%   |  0.218 |                    1 | ×1.31 / ×1.21 / ×1.15         |
| built metal at 20:00, share           | 46%   |  0.360 |                    1 | ×1.57 / ×1.38 / ×1.25         |
| fighters' value at 10:00, share       | 52%   |  0.239 |                    2 | ×1.35 / ×1.24 / ×1.16         |
| value lost at home by 10:00, per team | 718   |    538 |                    0 | 94% / 66% / 47%               |
| extractors standing at 10:00          | 4.69  |   0.58 |                    0 | 15% / 11% / 8%                |
| extractors standing, mean of minutes  | 3.66  |   0.40 |                    2 | 14% / 10% / 7%                |
| land army's time on the enemy's side  | 0.061 |  0.052 |                    0 | 106% / 75% / 53%              |

- **The exchange was measured again on fewer games.** It is what the bot's
  side destroyed at the threats, as a share of what both sides lost there. The
  first measurement set the losses of the threatened team alone against the
  kills of all eight teams, and gave 0.645 for the bot and about 0.9 for BARb
  in the same games. The row above counts the losses of the whole side. It
  comes from the 30 games still kept, two repeats of one build and one run of
  another, so only one pair is a null test.
- The share destroyed that was the enemy's (the exchange at threats), the
  enemy army gone, extractors and value lost per threat, built metal at 10:00
  and extractors standing at 10:00 hold the null test and find 10% to 25% in
  10 to 20 games. For the exchange that is one pair of runs, for the others
  six.
- Fighters' value at 10:00 and extractors standing over the minutes differ in
  2 of 6 null tests each: they are the measures with the most variance between
  runs, and should not decide on their own.
- The enemy destroyed, value lost at home by 10:00 and time on the enemy's
  side are too noisy to decide anything in 40 games.
- Resampling the 5 games of each side for the interval, instead of Student's
  t, flagged 22 of these 108 null tests: with 10 games a run the bootstrap's
  intervals are too narrow.

## The army model under the new measures

Each run with the model against the run without it from the same build; the
differences beyond their 95% intervals:

`army_v1_converged`
: The enemy army gone 30 s after a threat: 0.53 against 0.58 (−0.09 to −0.01).
  Nothing else.

All open threats together, clock only
: Own fighters come within 30 s +127 (+41 to +213); structures lost per threat
  −1.8 (−3.3 to −0.3); built metal at 10:00 ×0.88 (×0.80 to ×0.98); value lost
  at home by 10:00 +587 a team (+219 to +955).

Clock only, BARb's defenders left
: Own fighters come +130 (+41 to +220); built metal at 10:00 ×0.89 (×0.80 to
  ×0.99); value lost at home by 10:00 +495 (+49 to +942).

`army_v2`, moments that follow events
: Own fighters come +115 (+61 to +168). Nothing else.

The model brings army to threats in every run. What it does to the fights is
not found: value lost and killed per threat and the exchange move in different
directions from run to run, each within its interval. Those exchanges counted
the losses of one team only. With the losses of the whole side, `army_v2` has
0.283 against 0.268 without it (−0.03 to +0.06), and the other comparisons are
not measured again. The losses at home and the lower economy at 10:00 of the
two clock-only runs are measured against the same run without the model, whose
built metal at 10:00 was the highest of the runs without it (99% against 90%
and 91%); the `army_v2` runs, with their own run without the model, show
neither.

## Reproduce

```sh
uv run reason8 eval fights RUN_A
uv run reason8 eval fights RUN_A RUN_B --out DIR
```

A run takes about a minute (10 games, 2 to 6 s each with other engines
running). The variance parts and the first frame at which two games of a seed
part were computed from the runs' `state.events` and `state.resources` tables.
