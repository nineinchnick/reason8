# Evaluating the bot in the game

How the Reason8 AI is judged where it matters, in games: the harness that
plays them, the measures of
[ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md), the
A/A test that sets how many games a comparison needs, the comparisons with
stock BARb, and what the games cost. Code: `reason8/evaluation/`. The bot's
builders are ordered by the neural policy for the whole game, which decides
places and targets too; the library gives their commands itself
([The bot's own commands](#the-bots-own-commands)) and carries them out as a
player would
([Orders carried out as a player's](#orders-carried-out-as-a-players)). The
policy plays as well as the trees the bot played before it or better with one
order a decision and worse with batches
([The neural policy](#the-neural-policy)), and the trees are no longer played;
answering threats with the army model, one at a time or all open threats
together, does not make it keep more of what it builds
([The army model](#the-army-model)), and built metal at 20:00 cannot tell army
changes apart in 10 games where the fights at threats can
([Telling runs apart](#telling-runs-apart)); short games from fixed situations
(a raid, a push, an attack on the commander) show the same in 10 games a
build, as checks next to those games
([Scripted scenarios](#scripted-scenarios));
[The model's bot](#the-models-bot-with-and-without-the-limits) measured its
orders given as BARb's tasks, and the sections before that one the retired
opening table.

## Running it

```sh
# once: the AI with the neural policy neural_policy_v2_no_strategy (from
# `reason8 policy export`; --policy for another), in a copy of the engine, on
# our BARb library (built the first time, 5 to 7 minutes)
uv run reason8 bot build --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-copy data/bar/engine-variants/reason8

# Reason8 against stock BARb: 10 seeds (the default), two games each, 7 games
# at a time
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --seeds 10 --jobs 7 --out data/eval/reason8-vs-barb
uv run reason8 eval report data/eval/reason8-vs-barb

# the A/A test: stock BARb against itself, the same way
uv run reason8 eval games ... --ai BARb --out data/eval/barb-vs-barb

# without the human-like limits, 10 seeds; the bot built into its own engine
# copy (bot build --engine-copy ...)
uv run reason8 eval games ... --seeds 1-10 --jobs 4 --minutes 10.5 \
    --ai-option reaction_delays=off --ai-option command_budget=off \
    --out data/eval/whole-game-no-limits
uv run reason8 eval report data/eval/whole-game-no-limits --at-seconds 600
# the same for 20 minutes, reported at 15:00 and 20:00
uv run reason8 eval games ... --minutes 20.5 --timeout 1800 ... \
    --out data/eval/whole-game-no-limits-20
uv run reason8 eval report data/eval/whole-game-no-limits-20 --at-seconds 1200

# fights at every threat and the economy at 10:00 of one run, or two compared
# (a run against its repeat is the null test)
uv run reason8 eval fights data/eval/army-off data/eval/army-on

# the scripted scenarios, 10 games each, one at a time, for two settings of a
# build, and what differs between them
uv run reason8 eval scenario all --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --ai-option reaction_delays=off --ai-option command_budget=off \
    --ai-option batch_cap=1 --ai-option army_model=off \
    --out data/eval/scenarios/army-off
uv run reason8 eval scenario all ... --ai-option army_model=on \
    --out data/eval/scenarios/army-on
uv run reason8 eval scenario-compare data/eval/scenarios/army-off \
    data/eval/scenarios/army-on
```

`--ai-option KEY=VALUE` gives the evaluated AI an option of its
`AIOptions.lua` in both games of a seed. The games turn on `log_inputs`, so
that `reason8 bot check --state` can compare the logged inputs with the state
export; `--ai-option log_inputs=off` plays as a lobby game logs.

A game that has a `result.json` is not played again, so an interrupted run can
be repeated with the same command. Each game keeps its start script, engine
log, replay (`run/demos/`) and state file.

## How a comparison works

Game
: Two teams of eight AIs on Supreme Isthmus, every team on its recommended
  start position (`reason8 bot game`), 8.5 minutes of game time. The first
  ally team plays Armada, the second Cortex.

Pairs
: Every seed is played twice. In game `a` the evaluated AI (`--ai`) is the
  first ally team and the opponent (`--opponent`, stock BARb) the second; in
  game `b` they swap. So each AI plays every position once per seed, with the
  same faction, and the two games of a seed give 16 pairs: the evaluated AI's
  team and the opponent's team on the same spot. Neither BARb nor the bot
  plays a seed the same way twice, so the games of a seed are no more alike
  than any two ([Telling runs apart](#telling-runs-apart)); two runs are
  compared by their games' means.

Measures
: The host spectates with the state export widget, which records every team's
  resources and units every 5 game seconds and every hit between the sides
  (`reason8 headless run --snapshots`). A team's opening ends at its first
  contact, the first time a unit of it other than a scout is hit by the enemy
  ([ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)),
  or after the 8-minute opening window. At the last snapshot before that the
  harness takes its metal and energy income, the metal and energy cost of its
  finished units (`built_metal`, `built_energy`: the value of what it has
  built) and the number of finished units.

Report
: For each measure, the evaluated AI's total over the pairs as a share of the
  opponent's (100% is equal), with a 95% interval from resampling seeds (the
  16 pairs of a seed share two games). ADR 0003 asks for the economy at 4:00
  to be at least BARb's, so the report measures every team at 4:00 by default
  (`--at-seconds` for another time) and gives the economy at each team's own
  first contact after it, for information.

## The A/A test

Stock BARb against itself, 30 seeds, 60 games, all of them played to the end.

| measure       | first BARb | second BARb | share                 | seeds for 10% |
| ------------- | ---------- | ----------- | --------------------- | ------------- |
| metal income  | 10.8       | 10.9        | 98.8% (96.6%–101.4%)  | 5             |
| energy income | 160.5      | 163.7       | 98.0% (94.4%–101.8%)  | 11            |
| built metal   | 4844.4     | 4838.7      | 100.1% (98.1%–102.0%) | 3             |
| built energy  | 43932.8    | 43839.3     | 100.2% (97.8%–102.6%) | 4             |
| units         | 22.9       | 23.0        | 99.5% (95.8%–103.5%)  | 11            |

- **No measure moves on its own.** Every interval covers 100%.
- **A few seeds find a 10% difference.** `seeds for 10%` is how many seeds
  find a true 10% difference 95% of the time with 80% power, from the spread
  of the per-seed shares: 3 for built metal, up to 11 for energy income and
  units. Sixteen pairs per seed average out most of the noise of a single
  team, which is why it takes fewer seeds than the 28 pairs Apex needed for
  the metal produced by minute 16
  ([`related-work.md`](../research/related-work.md)).
- **30 seeds** (60 games) narrow the built-metal interval at 4:00 to about
  ±2%. A comparison of two versions of the bot is 10 seeds (20 games) a run,
  the default, decided on built metal at 10:00 and 20:00 and, for the army,
  the fights at threats
  ([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md),
  [Telling runs apart](#telling-runs-apart)).
- 99.5% of the teams met the enemy before the end, at a median of 3:31 and
  3:34.

## Telling runs apart

**Summary.** Two runs of 10 games of the same setup differ at 20:00 by as much
as any army change measured (50% and 32% of BARb's built metal), because games
of one seed do not repeat: BARb and the bot part within seconds whatever the
seed, so seeds are no pairs and every game is an independent draw. The fights
at the bot's threats and the economy at 10:00 tell runs apart with 10 to 20
games where built metal at 20:00 needs 40 or more
([`measuring-fights.md`](../research/measuring-fights.md)).

`reason8 eval fights RUN [OTHER]` measures every threat of the army table
(`reason8.analysis.army.threat_events`) to the evaluated AI's teams from the
state tables of each game, whether the army model is on or off: the value lost
and killed within 1,000 map units from its first event to 30 s after its last,
structures and extractors lost, the enemy army in sight that died or left in
those 30 s, and the value of own fighters that came within 30 s; with the army
model, from the bot's event file, whether it sent units to the threat, how
soon, and the units it took from BARb. Per game, of the evaluated AI's teams,
it takes the means over the threats and economy measures: built metal at 4:00,
10:00, 15:00 and 20:00 and fighters' value at 10:00 as shares of the
opponent's in the same game, value lost at home by 10:00, extractors standing,
and the land army's time on the enemy's side. With one run it prints each
measure with a 95% interval; with two, each difference with Welch's 95%
interval, which runs differ, and the smallest difference 10, 20 and 40 games a
run would find (95% of the time, 80% power) from the spread between games in
both. `--out` writes each run's `threats.parquet`, `teams.parquet` and
`games.parquet`.

The null test is a run against its repeat:

```sh
uv run reason8 eval fights data/eval/opening-draws-after-policy-cap1-no-limits-20 \
    data/eval/opening-draws-after1-policy-cap1-no-limits-20
```

Over 6 such pairs and 18 measures, 7 of 108 differences left out zero (1 in 20
expected). What each measure finds, from the spread between games of the 6
runs without the army model:

| measure, per game                    | found with 10 games | 20 games | 40 games |
| ------------------------------------ | ------------------- | -------- | -------- |
| share destroyed that was the enemy's | 14%                 | 10%      | 7%       |
| value lost per threat                | 24%                 | 17%      | 12%      |
| extractors lost per threat           | 26%                 | 19%      | 13%      |
| enemy army gone 30 s after           | 15%                 | 11%      | 8%       |
| built metal at 10:00, share          | ×1.14               | ×1.10    | ×1.07    |
| extractors standing at 10:00         | 15%                 | 11%      | 8%       |
| built metal at 20:00, share          | ×1.57               | ×1.38    | ×1.25    |

A run takes about a minute. As
[ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)
decides, a comparison is 20 games a run, on built metal at 10:00 and at 20:00
and, for an army change, the share destroyed that was the enemy's and the
value and extractors lost per threat. The run compared with is played in the
same batch: fighters' value at 10:00 and extractors standing over the minutes
varied between repeats of one build more than their games explain (2 of 6 null
tests each).

## The retired opening table

This section and the ones after it, up to
[The model's bot with and without the limits](#the-models-bot-with-and-without-the-limits),
and [Our BARb library](#our-barb-library), measured the retired opening table:
the commander and the first factory played a human opening exported from the
next-build model, until first contact, and stock BARb played the rest. The bot
no longer plays openings. They are kept as the evidence the decisions cite:
that a team measured at its own first contact is measured later, and that a
classifier tells the bot's builds from human ones
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)), and
what the human-like limits cost BARb, so that `BARbLimited` is the fair
opponent with them on
([ADR 0004](../decisions/0004-play-under-human-like-limits.md)).

## Extractors on the human's spots

Reason8 against stock BARb, with extractors given their own metal spot, the
one nearest to where the human built them, and structures first placed where
the human placed them: 30 seeds, 60 games, all played to the end. A version
before it, whose extractors took BARb's own next task, built 95.9%
(93.9%–97.9%) of BARb's metal value and met the enemy later, a median of 4:01
against 3:31.

| measure       | Reason8 | BARb    | share                  |
| ------------- | ------- | ------- | ---------------------- |
| metal income  | 11.0    | 10.7    | 102.8% (99.6%–106.2%)  |
| energy income | 254.7   | 156.8   | 162.5% (155.3%–170.0%) |
| built metal   | 5020.7  | 4857.7  | 103.4% (101.0%–105.8%) |
| built energy  | 43669.8 | 43576.7 | 100.2% (97.9%–102.6%)  |
| units         | 27.8    | 22.6    | 122.9% (118.1%–127.5%) |

- **At first contact Reason8's economy is now at least BARb's.** Built metal
  is 103% of BARb's with the interval above 100%, built energy is equal, and
  metal income went from 81% to 103%: the second measure of ADR 0003 is met.
- **Steps are no longer given up.** 157 steps were skipped in the 60 games, 63
  of them extractors, against 865 and 773 before; 2,438 extractors were built
  on the spot chosen for them.
- **Two positions still lag:** Cortex `P11` at 70% (69.5%, 65.3%–73.9%) and
  Armada `P5` at 88% (82.1%–94.8%). The others are at or above BARb.
- **Contact still comes later.** 78% of Reason8's teams met the enemy before
  the end of the game, against 99.8% of BARb's, at a median of 4:13 against
  3:21. The measures come from each team's own contact, so Reason8's are taken
  later, which favours it; a comparison at a fixed minute would tell how much.

## At fixed minutes

Each team measured at its own first contact is what ADR 0003 asks for, but a
team that meets the enemy later is measured later.
`reason8 eval report --at-seconds` measures every team at the same game time
from the kept state files. The same 60 games with extractors on the human's
spots:

| at   | metal income         | energy income          | built metal         | built energy        | units               |
| ---- | -------------------- | ---------------------- | ------------------- | ------------------- | ------------------- |
| 3:00 | 94.0% (92.0%–96.1%)  | 122.2% (119.7%–124.7%) | 92.6% (91.9%–93.2%) | 93.0% (92.5%–93.6%) | 94.8% (93.9%–95.7%) |
| 4:00 | 83.1% (81.4%–84.6%)  | 116.5% (114.3%–118.9%) | 92.9% (92.1%–93.7%) | 90.8% (90.1%–91.5%) | 91.4% (90.4%–92.4%) |
| 5:00 | 83.2% (82.1%–84.3%)  | 119.9% (117.4%–122.7%) | 92.3% (91.4%–93.1%) | 89.0% (88.2%–89.9%) | 92.2% (90.8%–93.6%) |
| 7:00 | 98.0% (94.8%–101.2%) | 105.9% (103.0%–109.3%) | 92.3% (91.2%–93.4%) | 87.7% (86.7%–88.6%) | 95.1% (93.1%–96.9%) |

The A/A games at 4:00 give 100.2% (99.8%–100.7%) for built metal, so the
measure itself is fair.

Built metal at 4:00 by position:

| faction | position | Reason8 | BARb | share                  |
| ------- | -------- | ------- | ---- | ---------------------- |
| Armada  | P1       | 5448    | 4921 | 110.7% (108.2%–113.3%) |
| Armada  | P2       | 4124    | 4967 | 83.0% (80.6%–85.4%)    |
| Armada  | P3       | 3115    | 4710 | 66.1% (65.5%–66.8%)    |
| Armada  | P4       | 4242    | 5039 | 84.2% (81.3%–86.4%)    |
| Armada  | P5       | 4562    | 4942 | 92.3% (90.3%–94.4%)    |
| Armada  | P6       | 5235    | 4459 | 117.4% (114.9%–120.1%) |
| Armada  | P7       | 4429    | 5057 | 87.6% (86.2%–89.1%)    |
| Armada  | P8       | 5336    | 4821 | 110.7% (108.1%–113.4%) |
| Cortex  | P9       | 3913    | 4898 | 79.9% (77.3%–82.6%)    |
| Cortex  | P10      | 3668    | 4886 | 75.1% (73.5%–76.6%)    |
| Cortex  | P11      | 4102    | 4792 | 85.6% (83.6%–87.4%)    |
| Cortex  | P12      | 4122    | 5051 | 81.6% (78.8%–84.0%)    |
| Cortex  | P13      | 5114    | 4638 | 110.3% (108.1%–112.6%) |
| Cortex  | P14      | 5712    | 4271 | 133.7% (127.9%–140.7%) |
| Cortex  | P15      | 5022    | 4958 | 101.3% (99.3%–103.5%)  |
| Cortex  | P16      | 3686    | 4910 | 75.1% (73.4%–76.7%)    |

- **At the same minute Reason8 is behind.** From 3 to 7 minutes it has built
  about 92% of BARb's metal value and 88–93% of its energy value, with tight
  intervals. Its 103% at first contact comes from meeting the enemy almost a
  minute later.
- **More energy, less metal, still.** Energy income is 106–122% of BARb's and
  metal income 83–98%: the human openings put more into energy early.
- **The positions differ a lot.** Five are ahead (Armada `P1`, `P6`, `P8`,
  Cortex `P13`, `P14` by 10–34%); the tech positions (Armada `P3`, 66%) and
  Cortex `P9`, `P10`, `P16` (75–80%) are furthest behind.
- **First contact alone can be gamed.** An AI that is slower to meet the enemy
  gets measured later. A comparison should report both: at first contact, as
  ADR 0003 says, and at a fixed minute.

## Do the openings look human?

ADR 0003's first measure: a classifier is trained on the bot's openings and on
human openings at the same positions, and tested on games it has not seen
(`reason8 eval openings`). The bot's openings are each Reason8 team's build
orders up to its first contact, read from the replays of the 60 games with
extractors on the human's spots; the human ones are the dataset's test-split
openings on Supreme Isthmus at the same positions and factions, as many as the
bot's per position. A run of the same unit counts once (a human drags a line
of buildings in one order, an AI orders them one at a time), the features are
the units and pairs of consecutive units of the first 20 steps and the
position, and the classifier is a logistic regression in 5 folds that keep
each game together.

| openings compared                                 | classified right    |
| ------------------------------------------------- | ------------------- |
| bot and human, in order                           | 98.3% (97.4%–99.1%) |
| bot and human, structures and factory units apart | 95.0% (93.5%–96.4%) |
| two random halves of the human openings (a check) | 47.2% (44.1%–50.2%) |

By position, in order:

| faction | position | openings | classified right       |
| ------- | -------- | -------- | ---------------------- |
| Armada  | P1       | 60       | 100.0% (100.0%–100.0%) |
| Armada  | P2       | 60       | 100.0% (100.0%–100.0%) |
| Armada  | P3       | 60       | 100.0% (100.0%–100.0%) |
| Armada  | P4       | 60       | 98.3% (95.0%–100.0%)   |
| Armada  | P5       | 60       | 100.0% (100.0%–100.0%) |
| Armada  | P6       | 60       | 96.7% (91.7%–100.0%)   |
| Armada  | P7       | 60       | 100.0% (100.0%–100.0%) |
| Armada  | P8       | 60       | 98.3% (95.0%–100.0%)   |
| Cortex  | P9       | 60       | 95.0% (88.3%–100.0%)   |
| Cortex  | P10      | 60       | 100.0% (100.0%–100.0%) |
| Cortex  | P11      | 60       | 100.0% (100.0%–100.0%) |
| Cortex  | P12      | 60       | 95.0% (88.3%–100.0%)   |
| Cortex  | P13      | 60       | 98.3% (94.9%–100.0%)   |
| Cortex  | P14      | 60       | 95.0% (88.3%–100.0%)   |
| Cortex  | P15      | 60       | 98.3% (95.0%–100.0%)   |
| Cortex  | P16      | 60       | 98.3% (95.0%–100.0%)   |

- **The bot's openings are easy to tell from human ones.** Chance is 50%, and
  the check on human openings alone lands there; the bot's are told apart 98%
  of the time. The first measure of ADR 0003 is far from met.
- **Part of it is how orders are given.** The script queues one factory unit
  at a time, so structures and units alternate in its orders where a human
  queues several units at once. Taking structures and units apart still leaves
  95%.
- **Most of it is what is ordered.** Before contact the bot gives a median of
  31 orders to a human's 65 (13 and 19.5 steps once runs are counted once),
  and humans go on to tech 2 (advanced labs, moho extractors) in that time.
  The units of BARb's own constructors and factories are in the bot's orders
  too. The pairs that give the bot away most are a factory unit followed by an
  extractor (`armrectr` then `armmex`, `cormex` then `corck`).
- **The same opening every game.** The export gives each position one opening,
  so across 30 seeds a position shows 2 to 20 different openings in its first
  10 steps, only as far as BARb's timing varies them. Thirty human openings at
  a position are 29 or 30 different ones.

## Five openings per position

The bot played the same opening at a position in every game. With five per
position, the most likely one and four drawn from the more likely half, and
one picked at random per game (the export of the time, retired with the
opening table), the same 30 seeds again:

| measure       | at first contact       | at 4:00                |
| ------------- | ---------------------- | ---------------------- |
| metal income  | 110.3% (106.6%–114.1%) | 94.7% (91.8%–98.0%)    |
| energy income | 130.9% (125.8%–135.6%) | 108.7% (104.9%–112.2%) |
| built metal   | 104.1% (101.1%–107.0%) | 96.6% (96.0%–97.3%)    |
| built energy  | 102.8% (99.8%–106.2%)  | 95.6% (94.4%–96.6%)    |
| units         | 117.2% (111.2%–123.3%) | 94.7% (93.0%–96.3%)    |

| openings compared                                 | classified right    |
| ------------------------------------------------- | ------------------- |
| bot and human, in order                           | 96.7% (95.4%–97.8%) |
| bot and human, structures and factory units apart | 90.8% (88.9%–92.7%) |

- **The economy is closer to BARb's.** At 4:00 Reason8 has built 96.6% of
  BARb's metal value, against 92.9% with one opening per position, and its
  metal income is 95% instead of 83%: the most typical openings were not the
  best ones.
- **The openings are still easy to tell apart.** The classifier is right 97%
  of the time instead of 98%. Each position now shows 9 to 22 different
  openings over 30 seeds, but the rest of what gives the bot away is
  unchanged: half as many orders before contact, BARb's own orders mixed in,
  and one factory unit queued at a time.

## What gets built

ADR 0003 compares what gets built, not the orders given: people queue ahead
because attention is scarce, so orders show how a player spends attention as
much as what the opening is. `reason8 eval openings` reads the units each team
finished, in order, until its first contact (measured in each state file the
same way) or 8 minutes, commanders left out: the bot's from the 60 games with
five openings per position, the humans' from 300 re-simulated test-split games
on Supreme Isthmus ([`reactions.md`](../research/reactions.md#method)), as
many of each per position (469). Everything else is as above.

| openings compared                                | classified right    |
| ------------------------------------------------ | ------------------- |
| bot and human builds, in order                   | 91.5% (89.4%–93.4%) |
| bot and human builds, structures and units apart | 91.7% (89.7%–93.5%) |

By position:

| faction | position | openings | classified right     |
| ------- | -------- | -------- | -------------------- |
| Armada  | P1       | 60       | 86.7% (76.7%–95.0%)  |
| Armada  | P2       | 60       | 96.7% (91.7%–100.0%) |
| Armada  | P3       | 60       | 90.0% (81.7%–96.7%)  |
| Armada  | P4       | 60       | 93.3% (86.7%–98.3%)  |
| Armada  | P5       | 60       | 95.0% (88.3%–100.0%) |
| Armada  | P6       | 60       | 93.3% (86.7%–98.3%)  |
| Armada  | P7       | 60       | 90.0% (81.7%–96.7%)  |
| Armada  | P8       | 60       | 88.3% (80.0%–96.7%)  |
| Cortex  | P9       | 60       | 91.7% (85.0%–98.3%)  |
| Cortex  | P10      | 38       | 97.4% (92.1%–100.0%) |
| Cortex  | P11      | 60       | 95.0% (88.3%–100.0%) |
| Cortex  | P12      | 60       | 85.0% (75.0%–93.3%)  |
| Cortex  | P13      | 60       | 91.7% (85.0%–98.3%)  |
| Cortex  | P14      | 60       | 91.7% (85.0%–98.3%)  |
| Cortex  | P15      | 60       | 95.0% (88.3%–100.0%) |
| Cortex  | P16      | 60       | 85.0% (75.0%–93.3%)  |

- **What the bot builds is still easy to tell from what people build.** 91.5%
  against 96.7% for orders: part of what gave the bot away was how orders were
  given, but most of it is in the builds.
- **Not the interleaving.** Taking structures and units apart changes nothing
  (91.7%): the difference is in what is built and in what order, not in how
  factory units and structures alternate.

## Under human-like limits

With reaction delays (ADR 0004, [`reactions.md`](../research/reactions.md))
every idle factory and builder waits as long as a player takes to notice it.
Against stock BARb, which reacts in the same frame, that measures the limits
more than the decisions: so ADR 0003 compares the bot with `BARbLimited`, BARb
under the same limits (`reason8 bot build --limits-only`,
`reason8 eval games --opponent BARbLimited`). 30 seeds each, at 4:00:

| Reason8 against             | built metal         | metal income        | units                | classifier on builds |
| --------------------------- | ------------------- | ------------------- | -------------------- | -------------------- |
| stock BARb, no delays       | 96.6% (96.0%–97.3%) | 94.7% (91.8%–98.0%) | 94.7% (93.0%–96.3%)  | 91.5% (89.4%–93.4%)  |
| stock BARb, one task a look | 72.4% (71.6%–73.2%) | 64.8% (63.1%–66.4%) | 41.5% (40.5%–42.5%)  | 91.9% (89.9%–93.7%)  |
| stock BARb, batches         | 84.1% (83.1%–85.1%) | 75.8% (73.4%–78.1%) | 64.9% (62.9%–66.9%)  | 89.3% (87.0%–91.3%)  |
| BARbLimited, batches        | 97.2% (96.2%–98.2%) | 96.5% (93.4%–99.7%) | 97.4% (94.1%–100.7%) | 90.1% (88.0%–92.1%)  |

- **One task per look cripples a BARb AI.** BARb gives a factory one unit at a
  time, so with a delay after every task its factories stood idle: 41% of
  BARb's finished units. Players queue: between two idle events a human
  factory starts about six units and a builder one or two. Letting one look
  give a unit a batch of that size recovers most of it.
- **Against BARb under the same limits, the economy is close but short.**
  Reason8 has built 97.2% of BARbLimited's metal value at 4:00, the interval
  below 100%: the measure is narrowly missed. The limits cost BARb itself
  about 12% (4,280 against 4,876 at 4:00).
- **Waiting does not change what gets built, much.** The classifier tells the
  bot's builds from human ones 89–92% of the time with delays, against 92%
  without, the intervals overlapping: what is built, and in what order, gives
  the bot away, not when.

## The model's bot with and without the limits

**Summary.** Playing the whole-game model for 20 minutes leaves the bot
further behind stock BARb than playing the openings' model until first contact
and handing over to BARb, and the gap grows with the game. With the limits off
the bot has built 83% of BARb's metal value at 10:00 (91% before), 61% at
15:00 (80%) and 39% at 20:00 (70%); with the limits on, 68% at 10:00 (79%). At
4:00 it is 2 to 6 points lower, within or near the intervals. The bot loses
most at the positions that meet the enemy first, where past 15:00 its teams
lose more than they build, far more than when BARb took over. The model
decides without seeing the enemy; by 15:00 the bot has half of BARb's
extractors, few advanced energy buildings, almost no second factory and a
smaller army, and more rezbots and construction turrets.

The bot whose builders the model orders
([ADR 0007](../decisions/0007-how-the-bot-decides-each-idle-builders-next-order.md))
against stock BARb, 10 seeds each, 160 pairs of teams, Supreme Isthmus; the
bot's totals as a share of BARb's, with 95% intervals:

- **before**: `builder_v1`, the openings' model, until the team's first
  contact or 8:00, then BARb;
- **now**: `builder_v2`, the model of the first 20 minutes, until 20:00, first
  contact or not, a choice that cannot be given drawn again
  ([`in-game.md`](in-game.md#the-whole-game-models-orders)).

"Limits off" is `reaction_delays=off` and `command_budget=off`; "limits on" is
the default. 10.5-minute games:

| limits off    | 4:00, before | 4:00, now   | 10:00, before | 10:00, now  |
| ------------- | ------------ | ----------- | ------------- | ----------- |
| metal income  | 82% (79–86)  | 78% (71–85) | 81% (76–85)   | 78% (74–83) |
| energy income | 87% (83–92)  | 82% (79–87) | 81% (77–85)   | 74% (68–82) |
| built metal   | 95% (94–97)  | 93% (91–94) | 91% (89–93)   | 83% (80–87) |
| built energy  | 96% (95–98)  | 94% (92–96) | 87% (86–89)   | 85% (81–90) |
| units         | 82% (79–87)  | 79% (75–83) | 88% (85–91)   | 86% (82–91) |

| limits on     | 4:00, before | 4:00, now   | 10:00, before | 10:00, now  |
| ------------- | ------------ | ----------- | ------------- | ----------- |
| metal income  | 74% (71–77)  | 70% (66–74) | 74% (72–77)   | 60% (56–64) |
| energy income | 72% (70–75)  | 67% (64–71) | 72% (69–75)   | 58% (55–61) |
| built metal   | 90% (88–92)  | 86% (85–88) | 79% (78–80)   | 68% (66–70) |
| built energy  | 90% (89–92)  | 87% (85–88) | 72% (71–74)   | 65% (63–67) |
| units         | 68% (65–70)  | 62% (60–64) | 67% (66–68)   | 58% (56–61) |

20.5-minute games, limits off:

| limits off    | 15:00, before | 15:00, now  | 20:00, before | 20:00, now  |
| ------------- | ------------- | ----------- | ------------- | ----------- |
| metal income  | 69% (66–72)   | 47% (43–52) | 51% (47–56)   | 26% (22–31) |
| energy income | 77% (72–81)   | 50% (46–55) | 68% (62–74)   | 30% (25–35) |
| built metal   | 80% (76–84)   | 61% (57–65) | 70% (65–75)   | 39% (34–43) |
| built energy  | 75% (72–78)   | 61% (57–65) | 64% (60–69)   | 35% (31–39) |
| units         | 83% (79–87)   | 65% (60–70) | 82% (75–88)   | 43% (38–49) |

Built metal at 20:00 by position, limits off:

| faction | position | before         | now          |
| ------- | -------- | -------------- | ------------ |
| Armada  | P1       | 97% (83–112)   | 84% (77–92)  |
| Armada  | P2       | 92% (80–106)   | 60% (44–75)  |
| Armada  | P3       | 74% (58–94)    | 44% (29–58)  |
| Armada  | P4       | 73% (62–84)    | 29% (16–45)  |
| Armada  | P5       | 41% (24–57)    | 6% (3–11)    |
| Armada  | P6       | 43% (33–53)    | 8% (3–13)    |
| Armada  | P7       | 109% (89–133)  | 33% (14–54)  |
| Armada  | P8       | 78% (66–94)    | 70% (58–83)  |
| Cortex  | P9       | 95% (82–108)   | 69% (57–84)  |
| Cortex  | P10      | 115% (103–128) | 76% (58–103) |
| Cortex  | P11      | 65% (57–72)    | 37% (28–47)  |
| Cortex  | P12      | 71% (57–89)    | 21% (10–33)  |
| Cortex  | P13      | 8% (5–13)      | 10% (5–16)   |
| Cortex  | P14      | 30% (14–52)    | 15% (6–30)   |
| Cortex  | P15      | 80% (64–97)    | 17% (6–36)   |
| Cortex  | P16      | 76% (67–88)    | 67% (53–82)  |

- **The bot did not get closer to BARb; it fell further behind.** Every
  measure is lower than before at every time; built metal clearly so from
  10:00 on, and every measure from 15:00 on. With the limits on the gap at
  10:00 is 11 points of built metal.
- **The model's teams lose what they built.** Their built metal is 8,729 at
  15:00 and 8,014 at 20:00, while BARb's grows from 14,361 to 20,789: built
  metal counts the finished units a team still has. With BARb taking over at
  contact the bot's teams still grow, from 11,225 to 13,720.
- **The positions that meet the enemy first fall.** At 10:00 Armada P5 and
  Cortex P13 are at 52% and 49% (73% and 71% before); by 20:00 P4 to P7 and
  P12 to P15 are at 6 to 33%. P13 is lost either way, at 8 to 10%. P1, P8, P9
  and P16 stay at 67 to 84%.
- **What it has at 15:00**, the mean of the teams, against BARb's: 3.1
  extractors (6.0), 0.2 advanced solar collectors (2.4), 0.3 radars (2.0),
  0.03 vehicle plants (0.38) and almost no vehicles, 6.6 construction units
  (5.4), 3.9 rezbots (1.7), 4.5 construction turrets (2.7) and 0.86 commanders
  (1.04). Of the model's choices in 20 minutes, 396 were a factory. What the
  model orders past the opening is builders and jobs, without the extractors,
  army and second factory BARb builds against an enemy it sees and the model
  does not.
- **Load and memory are not the cause.** Each engine's peak memory is 6.07 GB
  against 6.02 GB, and the model's 1.7 ms per decision is about 12 s per
  20-minute game ([`in-game.md`](in-game.md#loading-and-deciding)).

The comparison for changes to the bot is `reason8 eval games` with these
options, reported at 10:00, and at 15:00 and 20:00 from 20.5-minute games.

## The bot's own commands

**Summary.** Giving the builders' and factories' commands itself, instead of
handing the model's orders to BARb's managers, makes the orders turn into
work, but not the bot stronger: it builds as much as before, within the
intervals from 10:00 on. With the limits off it has built 97% of BARb's metal
value at 4:00 (93% before), 85% at 10:00 (83%), 65% at 15:00 (61%) and 37% at
20:00 (39%). At 15:00 it still has about half of BARb's extractors, 3.2
against 6.2, as before: the model orders few extractors after the opening, and
those it orders find a spot. The gap is in what the model orders, not in where
or on what; the positions that meet the enemy first still lose almost all they
built.

The bot whose library gives the commands
([ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md),
[`in-game.md`](in-game.md#carrying-it-out)) against stock BARb, 20.5-minute
games, seeds 1 to 10, 160 pairs of teams, Supreme Isthmus, the limits off;
"before" is the same model with its orders given as BARb's tasks
([above](#the-models-bot-with-and-without-the-limits); its 4:00 and 10:00 are
from the 10.5-minute games, the new ones from the 20.5-minute games):

| limits off    | 4:00, before | 4:00, now    | 10:00, before | 10:00, now    |
| ------------- | ------------ | ------------ | ------------- | ------------- |
| metal income  | 78% (71–85)  | 91% (87–96)  | 78% (74–83)   | 80% (76–85)   |
| energy income | 82% (79–87)  | 98% (93–103) | 74% (68–82)   | 105% (99–113) |
| built metal   | 93% (91–94)  | 97% (95–98)  | 83% (80–87)   | 85% (82–88)   |
| built energy  | 94% (92–96)  | 97% (95–99)  | 85% (81–90)   | 91% (87–94)   |
| units         | 79% (75–83)  | 87% (83–91)  | 86% (82–91)   | 95% (90–101)  |

| limits off    | 15:00, before | 15:00, now  | 20:00, before | 20:00, now  |
| ------------- | ------------- | ----------- | ------------- | ----------- |
| metal income  | 47% (43–52)   | 57% (54–61) | 26% (22–31)   | 28% (23–32) |
| energy income | 50% (46–55)   | 82% (75–90) | 30% (25–35)   | 38% (31–44) |
| built metal   | 61% (57–65)   | 65% (60–70) | 39% (34–43)   | 37% (31–42) |
| built energy  | 61% (57–65)   | 72% (66–79) | 35% (31–39)   | 38% (32–46) |
| units         | 65% (60–70)   | 89% (81–98) | 43% (38–49)   | 56% (46–68) |

Finished units per team, the bot's against BARb's in the same games, counted
from the state export; "before" counted the same way from the games above:

| at    | extractors, before | extractors, now | factories, now | turrets, now | rezbots, now |
| ----- | ------------------ | --------------- | -------------- | ------------ | ------------ |
| 4:00  | 3.3 (4.1)          | 3.9 (4.1)       | 1.0 (1.0)      | 0.4 (0.0)    | 1.5 (0.1)    |
| 10:00 | 4.2 (5.2)          | 4.3 (5.2)       | 1.0 (1.1)      | 3.9 (2.0)    | 3.2 (1.1)    |
| 15:00 | 3.2 (6.2)          | 3.2 (6.2)       | 0.8 (1.4)      | 5.4 (2.6)    | 2.9 (2.0)    |
| 20:00 | 2.1 (7.3)          | 1.9 (7.3)       | 0.5 (1.7)      | 4.3 (3.7)    | 1.5 (4.2)    |

Built metal at 20:00 by position: Armada P1 102%, P2 58%, P3 44%, P4 9%, P5
5%, P6 6%, P7 15%, P8 57%; Cortex P9 69%, P10 63%, P11 37%, P12 13%, P13 2%,
P14 10%, P15 24%, P16 77%.

- **Better only in the opening.** Built metal at 4:00 is 97% (95–98%) against
  93% (91–94%), and energy income and units are higher up to 15:00; built
  metal from 10:00 on is within the intervals of before.
- **The extractors are what the model orders.** Over the 160 teams the model
  ordered 897 extractors in the first 4 minutes, 438 from 4:00 to 10:00, 324
  from 10:00 to 15:00 and 244 after: about 6 per team after 4:00, while its
  teams have fewer at 20:00 than at 10:00 and BARb's two more. 124 extractor
  orders found no free metal spot the builder could reach safely, almost all
  after 10:00; the usual spots and the nearest free ones are not what is
  missing.
- **The front positions still collapse.** P4 to P7 and P12 to P15 end at 2 to
  24% of BARb's built metal, P1 and P16 at 102% and 77%. The model decides
  without seeing the enemy, and the bot builds more construction turrets and
  rezbots and fewer factories than BARb.
- `reason8 bot check` passed for all 20 games: no script error, no command
  dropped, every team's orders decided by the model to 20:00. An earlier build
  crashed the engine when a job's target was an aircraft outside the map; the
  games above are with the fix.

## The neural policy

**Summary.** The neural policy plays worse than the trees past the opening.
With the limits off it has built 98% of BARb's metal value at 4:00 (the trees:
97%), 77% at 10:00 (85%), 48% at 15:00 (65%) and 16% at 20:00 (37%). At 15:00
it has 2.2 extractors against BARb's 7.0 (the trees: 3.2 against 6.2), and its
teams lose almost everything by 20:00. Its inputs are those of training (the
entities match the state export of the same game for 98% of the units and
nearly all features and metal spots), so the gap is in what it decides in the
game: long drags of wind turbines, metal makers and dragon's teeth, few
extractors after the opening, and fewer defences than BARb. Its jobs find a
target more often than the trees' did: construction turrets wait after 48% of
their decisions instead of 57%, rezbots after 61% instead of 67%. The drags
are not what holds it back: deciding one order at a time it builds about what
the trees build and is as weak (22% at 20:00), and the batches follow the
players' when decided from its own orders ([Its batches](#its-batches)).

The numbers of this section are those of the first policy,
`neural_policy_v1_no_strategy`. The policy to build with now,
`neural_policy_v2_no_strategy`, is trained on whole games of state format 8;
with one order a decision and the limits off it built ×1.05 of the first
policy's metal at 10:00 (×1.01 to ×1.09) over Supreme Isthmus, All That
Glitters and Rosetta, and ×1.09, ×1.20 and ×1.36 at 10:00, 15:00 and 20:00 on
Supreme Isthmus
([`policy-on-whole-games.md`](../research/policy-on-whole-games.md)).

The bot with the neural policy of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
(`neural_policy_v1_no_strategy`, `bot build --policy`,
[`in-game.md`](in-game.md#when-the-model-decides)) against stock BARb,
20.5-minute games, seeds 1 to 5, 80 pairs of teams, Supreme Isthmus, the
limits off; "trees" is [The bot's own commands](#the-bots-own-commands) (10
seeds):

| limits off    | 4:00, trees  | 4:00, policy   | 10:00, trees  | 10:00, policy  |
| ------------- | ------------ | -------------- | ------------- | -------------- |
| metal income  | 91% (87–96)  | 88% (85–92)    | 80% (76–85)   | 77% (72–81)    |
| energy income | 98% (93–103) | 118% (110–126) | 105% (99–113) | 120% (105–135) |
| built metal   | 97% (95–98)  | 98% (95–101)   | 85% (82–88)   | 77% (74–80)    |
| built energy  | 97% (95–99)  | 101% (99–103)  | 91% (87–94)   | 90% (86–93)    |
| units         | 87% (83–91)  | 99% (97–103)   | 95% (90–101)  | 109% (100–116) |

| limits off    | 15:00, trees | 15:00, policy | 20:00, trees | 20:00, policy |
| ------------- | ------------ | ------------- | ------------ | ------------- |
| metal income  | 57% (54–61)  | 47% (40–55)   | 28% (23–32)  | 14% (7–24)    |
| energy income | 82% (75–90)  | 69% (64–74)   | 38% (31–44)  | 17% (8–29)    |
| built metal   | 65% (60–70)  | 48% (44–51)   | 37% (31–42)  | 16% (8–27)    |
| built energy  | 72% (66–79)  | 54% (51–57)   | 38% (32–46)  | 15% (7–25)    |
| units         | 89% (81–98)  | 77% (67–86)   | 56% (46–68)  | 25% (10–42)   |

Finished units per team, the bot's against BARb's in the same games, counted
from the state export (the trees' counted again the same way):

| at    | extractors, trees | extractors, policy | factories, policy | turrets, policy | rezbots, policy |
| ----- | ----------------- | ------------------ | ----------------- | --------------- | --------------- |
| 4:00  | 3.8 (4.1)         | 3.4 (4.2)          | 0.9 (1.0)         | 0.5 (0.1)       | 1.9 (0.1)       |
| 10:00 | 4.3 (5.2)         | 3.5 (5.5)          | 0.8 (1.1)         | 4.0 (2.2)       | 4.9 (1.3)       |
| 15:00 | 3.2 (6.2)         | 2.2 (7.0)          | 0.6 (1.5)         | 4.6 (2.8)       | 4.4 (2.0)       |
| 20:00 | 1.9 (7.1)         | 0.8 (8.4)          | 0.3 (1.8)         | 1.8 (4.1)       | 1.0 (4.3)       |

With the limits on (the default), 10.5-minute games, seeds 1 to 5; "trees" is
the limits-on row of
[The model's bot](#the-models-bot-with-and-without-the-limits), whose orders
BARb's tasks carried out (the trees with their own commands were not played
with the limits on):

| limits on     | 4:00, trees | 4:00, policy | 10:00, trees | 10:00, policy |
| ------------- | ----------- | ------------ | ------------ | ------------- |
| metal income  | 70% (66–74) | 82% (71–95)  | 60% (56–64)  | 70% (62–76)   |
| energy income | 67% (64–71) | 97% (88–111) | 58% (55–61)  | 100% (89–115) |
| built metal   | 86% (85–88) | 92% (89–95)  | 68% (66–70)  | 72% (66–78)   |
| built energy  | 87% (85–88) | 95% (92–99)  | 65% (63–67)  | 78% (70–86)   |
| units         | 62% (60–64) | 84% (78–92)  | 58% (56–61)  | 87% (77–96)   |

With the limits on it has 3.4 extractors at 10:00 against BARb's 5.4, as with
them off; the governors of all 80 teams kept the budget and lost no command.

Built metal at 20:00 by position: Armada P1 30%, P2 46%, P3 23%, P4 15%, P5
7%, P6 3%, P7 18%, P8 18%; Cortex P9 25%, P10 15%, P11 6%, P12 14%, P13 1%,
P14 7%, P15 24%, P16 11%.

- **As strong as the trees in the opening, weaker after.** Built metal and
  energy at 4:00 are within the trees' intervals and the policy builds more
  energy and units; from 10:00 on every measure is lower, and at 20:00 no
  position keeps half of BARb's built metal, where the trees kept P1 and P16.
- **What it orders.** Over the 80 teams it decided 16,665 orders as later
  orders of 3,206 batches; 57% of the batches ran to the cap of 8. Those
  orders were 8,736 wind turbines, 4,642 metal makers, 1,156 Armada dragon's
  teeth, 847 reclaims and 182 extractors; one team had 101 metal makers at the
  end. Four in five answers it chose, draws again included, were jobs (repair
  23,484, assist 16,337, reclaim 12,501, resurrect 5,314); turrets and rezbots
  made 58% of the decisions that got an order. It ordered about as many
  extractors as the trees (883 extractor orders against about 1,900 for twice
  as many teams), and kept fewer of them.
- **Places and targets are its own.** 53% of the targets taken were the
  policy's first choice among every unit or feature it saw, 7% the nearest
  because it saw none of the candidates; 56% of the metal spots its first;
  structures went to a cell it scored 96% of the time (to its most likely cell
  33%), to BARb's site finder near its place 4%.
- **Under the limits** it is ahead of the trees as BARb's tasks carried them
  out (72% of BARb's built metal at 10:00 against 68%), but that run predates
  the bot's own commands, which gained 2 to 4 points with the limits off.
- `reason8 bot check` passed for all 10 games of each run: no script error, no
  command dropped, every team's orders decided by the policy to the end. The
  inputs it logged matched the state export: the vector for 405 of 414
  decisions of one game, the entities as in
  [`in-game.md`](in-game.md#the-neural-policys-orders).

### Its batches

**Summary.** The long drags are not a mismatch between training and play. Fed
its own earlier orders, as the library feeds them, the policy ends batches as
players do on held-out steps, and the library computes the same stop answers
as PyTorch on the batches of a game. What it drags follows the players' drags
in the opening and drifts later, with the game it gets into. Played with one
order a decision, it builds about what the trees build, a third fewer wind
turbines and metal makers than with batches, and is as weak: 22% of BARb's
built metal at 20:00 against 16% with batches and 37% for the trees.

What was checked:

- **Teacher forcing.** In training a batch's later orders see the player's
  earlier ones; in the game the policy's own. Decided from its own orders on
  60,000 validation steps (`reason8 policy rollout`), 16.0% of its steps have
  a second order against 16.3% of the players', 2.22 orders a step against
  2.29, and the stop probability at every order of the batch is within 0.02 of
  teacher forcing and of the players' rate
  ([`neural-policy.md`](../research/neural-policy.md#batches-from-its-own-orders)).
- **The library's continuation.** For the decisions whose inputs it logs, the
  library logs what each later order is decided from and the stop it computed;
  `reason8 bot check --policy` computes them again in PyTorch. In a 12-minute
  game, all 141 stop answers up to the 7th order of a batch were within 5 ×
  10⁻⁵.
- **The previous order.** The samples give a later order the answer and the
  place or target of the one before, from the builder, and none for a unit a
  factory makes; the library gives the same (`PreviousOf`). Between the orders
  of a batch nothing else changes, in training (all are decided from the state
  at the step) or in the game, so a structure missing from a snapshot cannot
  repeat an answer within a batch. A structure the bot starts is among the
  units at once (its created line), as in the samples.
- **What the drags hold.** The later orders of the bot's batches against the
  players' at the same minute (validation): wind turbines 60% and 52% in the
  first 4 minutes, metal makers 6% and 6%; from 4 to 10 minutes metal makers
  38% against 17%; from 15 to 20 minutes dragon's teeth 23% against 2%. The
  policy answers the game it is in, which is not the players'.

One order a decision (`--ai-option batch_cap=1`), the same setup and seeds as
[The neural policy](#the-neural-policy):

| built metal, limits off | 4:00         | 10:00       | 15:00       | 20:00       |
| ----------------------- | ------------ | ----------- | ----------- | ----------- |
| trees (10 seeds)        | 97% (95–98)  | 85% (82–88) | 65% (60–70) | 37% (31–42) |
| policy, batches of 8    | 98% (95–101) | 77% (74–80) | 48% (44–51) | 16% (8–27)  |
| policy, one order       | 99% (97–101) | 80% (76–83) | 46% (42–51) | 22% (18–26) |

| at 15:00, one order | metal income | energy income | extractors (BARb) |
| ------------------- | ------------ | ------------- | ----------------- |
| policy, one order   | 39% (37–42)  | 55% (47–63)   | 2.5 (6.7)         |
| policy, batches     | 47% (40–55)  | 69% (64–74)   | 2.2 (7.0)         |

Structures finished per team by 20:00, seeds 1 to 5, the most built:

| type (both factions) | trees | policy, batches | policy, one order | BARb |
| -------------------- | ----: | --------------: | ----------------: | ---: |
| wind turbine         |  35.5 |            60.4 |              36.2 | 16.7 |
| metal maker          |  19.3 |            29.3 |              20.8 |  7.6 |
| construction turret  |  10.8 |             9.7 |              10.7 |  3.6 |
| extractor            |   7.4 |             6.8 |               7.5 |  8.8 |
| light laser tower    |   3.9 |             3.7 |               4.0 |  6.2 |
| dragon's teeth       |   0.0 |             2.7 |               0.2 |  0.0 |
| advanced solar       |   0.1 |             0.1 |               0.1 |  4.4 |

(BARb's column is from the one-order games; in the others it built 16.9 and
15.4 wind turbines and 7.0 and 6.6 metal makers.)

- **Batches cost little and explain little.** Without them the bot builds as
  many wind turbines and metal makers as the trees, twice BARb's, and as many
  extractors, which it loses: 7.5 finished by 20:00, 1.0 standing. It ends 20
  minutes with 22% of BARb's built metal, within the intervals of the run with
  batches from 10:00 on.
- **The gap is in the game it plays.** Like the trees, the policy builds an
  economy of wind and metal makers with few extractors, almost no advanced
  energy and two thirds of BARb's laser towers, and loses it to the enemy; it
  decides without any input that says the enemy is coming. Its construction
  turrets and rezbots still wait after 49% and 60% of their decisions.
- `reason8 bot check` passed for all 10 games; with one order a decision a
  decision took 0.77 ms to read the game and 0.85 ms in the network.

## Orders carried out as a player's

**Summary.** Carrying out the model's orders as a player does, with no change
to either model, more than doubled the policy's built metal at 20:00 and
raised the trees' at 10:00 and 15:00. With the limits off the policy with one
order a decision has built 100% of BARb's metal value at 10:00 (80% before),
86% at 15:00 (46%) and 56% at 20:00 (22%); the trees 96% (85%), 78% (65%) and
44% (37%), whose 20:00 interval (34–54%) includes where they were. The
policy's bases lose half as much to their own explosions, sea positions build
shipyards, and the factories make a third more to twice the fighters they
made. The factory count alone shows no gain in built metal (runs without it
ended no lower). The front positions still fall once BARb's army comes, and
the army still waits at home.

The changes ([`in-game.md`](in-game.md#carrying-it-out),
[ADR 0008](../decisions/0008-build-on-barbs-library-and-give-our-own-orders.md)):

- a factory order makes as many units as a row of players' factory orders of
  that unit type made (`reason8 bot export-factory-counts`), where it made
  one;
- a structure keeps BARb's gap around what blows up, goes to a place where it
  can stand when no site is near the model's place, and is never given where
  it can stand nowhere; site search is budgeted in places examined;
- rezbots reclaim trees, an order that could not be given is held back only
  until the next decision instead of 30 s, and when nothing drawn can be given
  the most likely answer that can be is;
- the fixes of reviews of the library: a guard ends a batch, the build
  priority is set by a batch's first structure, a malformed policy file is
  refused at load, the reaction batches count a builder's orders.

Against stock BARb, 20.5-minute games, seeds 1 to 5, 80 pairs of teams,
Supreme Isthmus, the limits off; "before" is
[The bot's own commands](#the-bots-own-commands) (trees, 10 seeds) and the
one-order run of [Its batches](#its-batches) (policy):

| built metal, limits off   | 4:00           | 10:00         | 15:00       | 20:00       |
| ------------------------- | -------------- | ------------- | ----------- | ----------- |
| trees, before             | 97% (95–98)    | 85% (82–88)   | 65% (60–70) | 37% (31–42) |
| trees, now                | 98% (97–100)   | 96% (94–99)   | 78% (70–85) | 44% (34–54) |
| policy, one order, before | 99% (97–101)   | 80% (76–83)   | 46% (42–51) | 22% (18–26) |
| policy, one order, now    | 102% (101–103) | 100% (97–103) | 86% (82–89) | 56% (49–65) |

Runs of the same setup differ by several points at 20:00: three earlier runs
of the trees with versions of these changes ended at 35% to 46%. The policy
ended at 43% (40–46%) in a run before the last fixes to the site search; one
with one unit per factory order ended at 50% (43–59%), and one of the trees
with a count that put a burst's units on one order at 38% (30–47%).

Per team, from `reason8 eval breakdown`, the bot's against BARb's in the same
games (value is metal plus a sixtieth of energy; "standing" is what the team
made, less what it lost to the enemy and to its own explosions):

| per team, at 20:00 unless named        | trees, before  | trees, now     | policy, before | policy, now     |
| -------------------------------------- | -------------- | -------------- | -------------- | --------------- |
| standing value (BARb)                  | 8,904 (24,964) | 9,743 (23,107) | 5,479 (26,086) | 12,197 (21,988) |
| fighters made by 10:00, value (BARb)   | 1,974 (3,748)  | 2,606 (3,702)  | 1,250 (3,782)  | 2,512 (3,718)   |
| fighters made, value (BARb)            | 5,189 (9,874)  | 6,376 (9,689)  | 3,053 (9,758)  | 6,660 (10,375)  |
| builders made by 10:00, value (BARb)   | 2,205 (1,070)  | 2,368 (900)    | 2,351 (1,059)  | 2,192 (875)     |
| scouts made by 10:00, count (BARb)     | 9.8 (4.6)      | 12.3 (4.8)     | 11.6 (4.4)     | 20.3 (5.5)      |
| lost to its own explosions (BARb)      | 1,806 (528)    | 2,317 (458)    | 4,204 (609)    | 2,060 (559)     |
| extractors standing (BARb)             | 1.9 (7.3)      | 2.3 (6.5)      | 1.0 (8.4)      | 2.4 (6.7)       |
| extractors lost (BARb)                 | 6.3 (1.6)      | 5.5 (1.9)      | 6.4 (0.9)      | 5.3 (1.3)       |
| metal storage full, 10–20 min (BARb)   | 12% (1%)       | 7% (1%)        | 31% (1%)       | 11% (0%)        |
| construction turrets idle, 10–20 min   | 44%            | 33%            | 55%            | 40%             |
| decisions that end waiting             | 38%            | 26%            | 40%            | 32%             |
| sea positions with a shipyard (BARb)   | 57% (23%)      | 75% (25%)      | 5% (45%)       | 90% (20%)       |
| land fighters ever on the enemy's side | 9%             | 21%            | 7%             | 21%             |
| land scouts ever on the enemy's side   | 5%             | 10%            | 8%             | 11%             |
| army on the enemy's side at 16:00      | 2%             | 6%             | 1%             | 4%              |

BARb's land fighters reach the enemy's side in 78 to 82% of their lives and
its land scouts in 73 to 89%; about half its army stands there at 16:00.

- **The factory count.** Counted per row of the decision table, by replaying
  each factory's queue (`in-game.md`, `factory_counts.json`), a factory order
  made 2.2 units with both models (10,354 units from 4,760 orders, 11,232 from
  5,009). By 10:00 the factories make 68 to 70% of BARb's fighters by value,
  where they made 33 to 53%, and still more than twice BARb's builders. By
  count the policy's factories made 25% construction units, 39% fighters and
  36% scouts by 10:00 (before 38%, 33% and 28%), the trees' 30%, 46% and 24%;
  players' factories on this map start 26%, 61% and 14%. Drawing the table's
  count for players' own factory rows of held-out games gives their units'
  shares within three points, so what is left is the models' choice: they
  order scouts and builders more often than players at the same minute.
- **Shipyards.** 90% of the policy's sea positions built a shipyard (5%
  before), 75% of the trees'. On Rosetta, a map without water, the shipyards,
  tidal generators, floating converters and naval defences of both factions
  are never given, and short games with both models ran to the end.
- **Fewer chains for the policy.** It loses 2,060 value per team to its own
  explosions, about half of what it lost, four times BARb's. The trees lose
  more than before (2,317 against 1,806, five times BARb's): they make more
  and keep more standing to blow up.
- **Spending.** Metal storage is full less often after 10:00 and the turrets
  idle less; fewer decisions wait, because rezbots reclaim trees (0.3 to 0.4%
  of the decisions now find nothing possible at first, 29 to 30% before). The
  fallback to the most likely answer that can be given never fired in these
  games: the waits that remain are rezbots and turrets whose jobs all find no
  target.
- **What did not change.** The front positions still lose their extractors and
  most of what they built once BARb's army arrives (5.3 to 5.5 extractors lost
  per team, BARb's 1.3 to 1.9); the factories make more than twice BARb's
  builders; and the army, about half of BARb's at 16:00, mostly waits at home:
  land fighters reach the enemy's side in 21% of their lives against BARb's 78
  to 82%. Units the bot's factories make reach BARb's military manager as
  BARb's own do (it takes them by unit type, roles included); BARb's manager
  keeps a group defending until its power matches the strongest enemy group's,
  and caps its own scouts by type, which the bot's factory orders do not.
- **Time.** A whole decision, from the idle builder to the orders given, takes
  a median 3.7 ms with the trees and 2.9 ms with the policy, 9.7 and 8.0 ms at
  the 99th percentile of a team (the worst team 12.4 and 11.3 ms), the most 26
  and 77 ms; all decisions of a frame together 11.3 and 8.8 ms at the 99th
  percentile, the most 44 and 77 ms. Site search took 2.7 s of the trees' 20
  minutes, over all their teams that logged it, and 3.3 s of the policy's; the
  budget refused no search in the trees' games and five in the policy's, all
  in its seventh minute, and no order placed again was refused. Other work
  shared the machine during these games, which slows every time measured.
  Games took 9 to 16 minutes.
- `reason8 bot check` passed for all 20 games and the four on Rosetta.

## The army model

**Summary.** Answering threats with the army model of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md)
does not help the bot keep what it builds, whether it answers one threat at a
time or, as now, all open threats together. With `army_v2`, the model the bot
plays, which decides when something happens and every 5 s otherwise, the bot
has built 100% of BARb's metal value at 4:00, 91% at 10:00, 70% at 15:00 and
37% at 20:00, against 101%, 90%, 63% and 32% without it from the same build,
all within the intervals. Deciding on the clock alone (when a threat opens and
every 5 s), it built 99%, 87%, 67% and 38% against 101%, 99%, 80% and 50%
without it from that build: lower at 10:00 beyond the intervals. Leaving the
units BARb's manager has defending near a threat to it changes nothing
measurable (89% at 10:00, 39% at 20:00). It no longer passes units from one
threat's answer to the next (7.5% of its unit orders, against 41.6% for the
model of single threats), but it still answers more threats than players do,
pulls back more often, and the bot loses more of its fighters and more at home
than without it. The two runs without the model ended 18 points apart at
20:00, so differences of that size between runs are noise.

Moments on the clock alone: the bot
(`bot build --policy neural_policy_v1_no_strategy` with the clock-only model)
against stock BARb, 20.5-minute games, seeds 1 to 5, 80 pairs of teams,
Supreme Isthmus, `batch_cap=1`, the limits off (so no reaction delay before
the first answer either); the AI option `army_model` off and on, and on with
BARb's defenders near a threat left to BARb (an AI option `army_defenders` of
that build, removed since), with the same library, scripts and policy:

| built metal, limits off            | 4:00           | 10:00        | 15:00       | 20:00       |
| ---------------------------------- | -------------- | ------------ | ----------- | ----------- |
| without the army model             | 101% (99–103)  | 99% (97–103) | 80% (74–87) | 50% (42–57) |
| with clock only                    | 99% (95–103)   | 87% (81–94)  | 67% (54–80) | 38% (26–51) |
| clock only, BARb's defenders left  | 100% (98–101)  | 89% (86–92)  | 69% (64–75) | 39% (34–46) |
| earlier build, without             | 101% (100–103) | 92% (85–97)  | 71% (60–77) | 44% (37–52) |
| earlier build, `army_v1_converged` | 101% (99–104)  | 90% (85–96)  | 68% (57–82) | 37% (28–47) |

The earlier build's model answered each threat on its own, from inputs that
held radar blips' true health, mobility and places; runs of one setup differ
by several points, so each model is compared with the run without it from its
own build.

Per team at 20:00, from `reason8 eval breakdown --summary`, the bot's against
BARb's in the same games (value is metal plus a sixtieth of energy; home is
the base and the team's side of the map):

| per team, at 20:00                  | without (BARb) | clock only (BARb) | defenders left (BARb) |
| ----------------------------------- | -------------- | ----------------- | --------------------- |
| extractors standing                 | 2.4 (6.8)      | 2.0 (7.4)         | 1.9 (7.5)             |
| extractors lost                     | 5.0 (1.4)      | 5.7 (1.2)         | 5.5 (1.0)             |
| value lost at home                  | 8,215 (827)    | 8,839 (626)       | 9,086 (516)           |
| value lost at the front             | 2,341 (4,332)  | 1,664 (4,476)     | 1,708 (4,661)         |
| fighters standing, value            | 3,024 (6,559)  | 1,825 (6,615)     | 2,239 (6,636)         |
| fighters lost, value                | 3,537 (3,535)  | 3,488 (3,728)     | 3,264 (3,990)         |
| enemy fighters killed, value        | 3,535 (3,537)  | 3,728 (3,488)     | 3,990 (3,264)         |
| land army on the enemy's side, time | 3.6% (34%)     | 4.0% (36%)        | 2.7% (38%)            |

What the model did over the 80 teams (`reason8 bot check`), against players'
answers to the same kinds of threats at the same moments, deciding from their
own orders
([`answering-threats-together.md`](../research/answering-threats-together.md#deciding-from-its-own-orders)):

| in the game                              | clock only | defenders left | players |
| ---------------------------------------- | ---------: | -------------: | ------: |
| threats                                  |      1,338 |          1,271 |         |
| of them sent to                          |        62% |            63% |     45% |
| first send after (median, s)             |         14 |             15 |      10 |
| of those sent to, pulled back            |        57% |            51% |     40% |
| unit orders from another threat's answer |       7.5% |           8.3% |         |

- **Moments and gestures.** At 11,936 moments it gave 4,519 gestures (1,725
  sends, 1,422 pull backs, 1,372 moves in place), 35,210 unit orders. It took
  12,075 units from BARb's manager: 7,936 went back when their threat closed
  (519 of them when the game ended), 4,139 died in an answer, 1,115 were
  handed over to a threat joined with theirs, none was left. The model of
  single threats gave 54,260 unit orders in its run, 41.6% of them to a unit
  another threat's answer held.
- **Why it does not help, as far as the logs show.** The answers no longer
  churn, but they still take groups out of BARb's defending groups near home
  and move them about the threat, and the bot keeps 40% fewer fighters at
  20:00 than without the model, for a few more enemy fighters killed. Nothing
  in it attacks or scouts, so the army spends as little of its time on the
  enemy's side as before.
- **Its inputs are those of training**
  ([`in-game.md`](in-game.md#the-army-models-answers)). A gesture took 0.62 ms
  on average, reading the game included for a moment's first, and 8.9 ms at
  most.
- **Leaving BARb's defenders.** Leaving them to BARb, the library left 4,028
  units to BARb where the model chose them, and 964 of its 5,109 gestures
  found no unit it could take; the bot did as well as when it took them,
  within a point or two, so the library takes them, and the option that left
  them is gone.
- `reason8 bot check` passed for all games of the three runs.

Moments that follow events (`army_v2`, the model the bot plays,
[`answering-threats-together.md`](../research/answering-threats-together.md#moments-that-follow-events)):
the same setup, the build with the library that decides when something
happens, `army_model` on and off; these games ran beside 5 to 7 others, one or
two at a time:

| built metal, limits off | 4:00          | 10:00       | 15:00       | 20:00       |
| ----------------------- | ------------- | ----------- | ----------- | ----------- |
| without the army model  | 101% (99–103) | 90% (81–98) | 63% (52–73) | 32% (22–45) |
| with `army_v2`          | 100% (98–102) | 91% (87–95) | 70% (59–79) | 37% (29–45) |

| per team, at 20:00                  | without (BARb) | `army_v2` (BARb) |
| ----------------------------------- | -------------- | ---------------- |
| extractors standing                 | 1.7 (6.9)      | 1.9 (7.4)        |
| extractors lost                     | 6.0 (1.5)      | 6.3 (0.9)        |
| value lost at home                  | 9,166 (734)    | 9,303 (535)      |
| value lost at the front             | 2,155 (4,083)  | 1,595 (4,499)    |
| fighters standing, value            | 2,174 (6,741)  | 1,890 (6,384)    |
| fighters lost, value                | 3,274 (3,344)  | 3,554 (3,796)    |
| enemy fighters killed, value        | 3,344 (3,274)  | 3,796 (3,554)    |
| land army on the enemy's side, time | 2.7% (40%)     | 2.0% (39%)       |

- **It decides more often, and answers about as often.** At 18,212 moments
  (11,156 of them sooner than 5 s after the last, for an event; 31,616 events
  of its answering groups) it gave 6,263 gestures (2,238 sends, 1,840 pull
  backs, 2,185 moves in place) and 63,217 unit orders: it sent to 61% of 1,278
  threats, first after a median of 13 s, and pulled back 62% of those; 6.9% of
  its unit orders took a unit from another threat's answer. It took 13,676
  units from BARb's manager: 9,484 went back, 4,192 died in an answer, 1,374
  were handed over, none was left.
- A gesture took 0.66 ms on average and 16 ms at most. A team decided at most
  once a second, by its definition, and gave about 4 gestures a minute.
- `reason8 bot check` passed for all 20 games.

## Scripted scenarios

**Summary.** Short games from fixed situations show in 10 games a build what
the army does there. With the army model on, the bot loses more fighters in
each of the three scenarios (2.8 more in the raid, 7.8 more in the push, 5.7
more in the attack on its base) and saves no more of what it defends; in the
raid it loses 3.6 of the 4 outlying extractors either way. Until the bot acts
a game repeats to a tenth of a second; what the bot then does differs from
game to game whatever the seed, so two builds are compared like two runs, and
10 games each find a difference of 0.8 extractors of the 4 of the raid, 2 to 6
fighters, and half of the commander's health: whether the commander lives is
too coarse for 10 games. A game takes 44 s and 5.4 GB, the three scenarios 23
minutes a build. Scenarios are checks to run next to the paired games, which
still judge a change
([ADR 0019](../decisions/0019-check-fixed-situations-with-scripted-scenarios.md)).

`reason8 eval scenario NAME` plays the scenario of
`reason8/evaluation/scenarios/NAME.toml`, 10 games by default, and measures
each from its state export and the bot's event file
([`event-file.md`](event-file.md)); `all` plays every scenario, each into its
own folder. `reason8 eval scenario-compare` compares two folders, and
`reason8 eval scenario-from-state` writes a scenario from a game the bot
played ([workflow](workflows.md#scripted-scenarios)).

- **The situation comes from the game's own scenario support.** The gadget
  "Scenario Loadout" places the units listed in the mod option
  `scenariooptions` of the start script (unit type, place, team) before the
  first frame, in place of the commanders, as it does for the game's
  single-player scenarios. The bot's team gets its base that way and plays it
  through the engine's interface for AIs as in any game: it is told of its
  units, finds its start position among the map's and sees the enemy by sight
  and radar only. It is one team of the bot against one scripted team.
- **The enemy group is ordered by a widget of ours**,
  `reason8_scenario_orders.lua`, on the spectating host: at the seconds the
  scenario says, every unit of the enemy's team gets a move, fight or patrol
  order along a path. No AI plays that team (the engine's NullAI holds it), so
  it does the same in every game.
- **Every scenario game runs with cheats and god mode on.** A spectator may
  give orders only in the engine's god mode, so the start script turns cheats
  and god mode on in its first two frames, with the game's `debugcommands` mod
  option. Only the host uses them, and only to order the enemy's units;
  neither changes what an AI sees or may do. A game's `result.json` records it
  (`god_mode`), and a game where god mode did not come on, or an order reached
  no unit, counts as failed.
- **Not used:** the game's Mission API can spawn units and give orders from a
  mission file, but loads that file through the game's file system, so a
  mission of ours would have to be packed into an archive the game loads;
  stock BARb given the enemy's units decides for itself where they go.
- **A scenario is a file**: the map, the game time, each team's faction, start
  point and units with their places, and the enemy's orders. The raid's file,
  shortened:

```toml
description = "A raid on the bot's outlying extractors from the north-east"
map = "Supreme Isthmus v2.1"
minutes = 5

[bot]
side = "Armada"
start = [4595, 7440]
units = [
    ["armcom", 4595, 7440],
    ["armlab", 4368, 7408],
    ["armmex", 5720, 6184],
    ["armpw", 4760, 7240],
]

[enemy]
side = "Cortex"
start = [7729, 4835]
units = [["corak", 6860, 4880], ["corak", 6900, 4880]]

[[enemy.orders]]
second = 45
order = "fight"
path = [[5720, 6184], [6256, 6872]]
```

- **A base of the middle of a game is taken from a game the bot played.**
  `reason8 eval scenario-from-state` reads the state file of a game between
  AIs and writes the scenario: every finished unit a team has at a minute,
  structures where they were built and the others where they stand, and as the
  enemy the fighters of the opposing teams, oldest first, until they are worth
  what the bot's own fighters are (metal plus a sixtieth of energy), set down
  in a block and sent along a path. It does not carry over the units' health,
  units under construction, the stock of metal and energy, wrecks or the
  allies. The state of a replay is refused: a scenario file is committed, and
  nothing of players' games goes into one.

The scenarios, all at the front position P5 of Supreme Isthmus, the bot as
Armada against Cortex units:

`raid_on_extractors`
: The bot has its commander, a bot lab, three extractors at home and four
  further out with a radar next to them, two builders, energy, and eight
  fighters at home (six `armpw`, two `armrock`). Eight `corak` wait out of
  sight, 1,700 map units from the first of the outlying extractors, and at 45
  s walk the four with fight orders. 5 minutes.

`push_on_front`
: The base the bot's team at P5 had at 11:00 of one of its evaluation games
  against stock BARb, a game near the median of 10 by the team's value and its
  fighters': 64 units, 31 of them structures (a bot lab, 3 extractors, 18 wind
  turbines, 7 construction turrets), 24 fighters worth 1,669 spread from the
  front to the back of the base. Nine fighters of the BARb teams opposite in
  that game, worth 1,677 (three `corraid`, three `corbw`, `corgarp`,
  `corgator`, `corwolv`), walk into the base with fight orders at 45 s. 5
  minutes.

`commander_in_danger`
: Three minutes into a game: the commander, a bot lab, three extractors,
  energy, a builder and three `armpw`. Six `corthud`, which outrange the
  commander's laser, and four `corak` wait 2,100 map units away and at 20 s
  walk to where the commander starts and round the base. 4 minutes.

The measures, per game:

`extractors_lost`, `structures_lost`, `fighters_lost`, `builders_lost`,
`commander_lost`, `lost_value` : The bot's finished units the game destroyed,
by kind, and their value (metal plus a sixtieth of energy).

`extractors_end`, `extractors_mean`
: The bot's extractors standing at the end, and averaged over the game's time:
  those it had, less the ones lost, plus the ones it built.

`commander_health`
: The commander's lowest health in percent, 0 when it was destroyed.

`enemy_killed`, `killed_value`, `damage_dealt`, `damage_taken`
: The enemy's units destroyed and their value; the damage each side's units
  did to the other's.

`metal_income`
: The bot's metal income at the end, per second.

`seen_s`, `first_hurt_s`, `first_loss_s`, `fighters_hit_s`
: The game second the bot first had an enemy unit in sight or on radar, the
  enemy first damaged a unit of the bot, the bot first lost a unit, and an
  army unit of the bot first damaged an enemy unit.

`threats`, `first_threat_s`, `answers`, `first_answer_s`, `sends`,
`first_send_s`, `units_sent` : From the event file: the threats the library
opened and when the first began; the orders the army model gave (send, pull
back, move in place) and when it gave the first; the sends among them, the
first send's second and how many units it ordered.

Measured with the bot of
`bot build --policy neural_policy_v1_no_strategy --army-model army_v2` and the
options of the paired games (`reaction_delays=off`, `command_budget=off`,
`batch_cap=1`), the AI option `army_model` off and on, and with stock BARb on
the bot's team; 10 games each, seeds 1 to 10; mean and standard deviation over
the games. "Found" is the smallest difference two builds of 10 games each show
95% of the time with 80% power, from the spread of the two runs of the bot.

| raid on the extractors         | army model off | army model on | stock BARb  | found |
| ------------------------------ | -------------- | ------------- | ----------- | ----- |
| extractors lost, of 4 outlying | 3.6 ± 0.7      | 3.6 ± 0.5     | 3.0 ± 0.8   | 0.8   |
| extractors at the end          | 15.0 ± 2.6     | 12.4 ± 2.3    | 7.8 ± 1.8   | 3.1   |
| extractors, mean               | 8.6 ± 1.1      | 8.0 ± 0.8     | 6.1 ± 0.8   | 1.2   |
| structures lost                | 4.1 ± 1.2      | 4.4 ± 0.8     | 3.2 ± 1.1   | 1.3   |
| fighters lost                  | 2.8 ± 1.1      | 5.6 ± 2.3     | 4.1 ± 2.9   | 2.3   |
| value lost                     | 493 ± 204      | 745 ± 203     | 554 ± 396   | 255   |
| enemy units killed, of 8       | 8.0 ± 0.0      | 8.0 ± 0.0     | 8.0 ± 0.0   |       |
| metal income, end              | 53.1 ± 14.6    | 40.2 ± 10.8   | 25.0 ± 8.7  | 16.1  |
| enemy first seen, s            | 39.0 ± 0.08    | 39.1 ± 0.26   | 39.3 ± 0.08 | 0.2   |
| first loss, s                  | 65.9 ± 4.1     | 67.5 ± 0.3    | 66.0 ± 4.5  | 3.6   |
| fighters first hit, s          | 87 ± 22        | 83 ± 22       | 76 ± 10     | 28    |
| first threat, s                |                | 54.5 ± 8.1    |             | 10    |
| first answer, s                |                | 59.9 ± 14.3   |             | 18    |
| first send, s                  |                | 70.0 ± 9.4    |             | 12    |
| units of first send            |                | 3.5 ± 1.7     |             | 1.5   |

| push on the front        | army model off | army model on | stock BARb | found |
| ------------------------ | -------------- | ------------- | ---------- | ----- |
| extractors lost          | 1.3 ± 0.7      | 1.2 ± 1.1     | 0.9 ± 0.9  | 1.2   |
| extractors at the end    | 17.3 ± 3.6     | 15.0 ± 4.6    | 14.3 ± 1.2 | 5.2   |
| structures lost          | 2.3 ± 2.5      | 1.6 ± 1.5     | 1.1 ± 1.1  | 2.6   |
| fighters lost            | 3.5 ± 1.9      | 11.3 ± 6.2    | 5.2 ± 3.1  | 5.8   |
| builders lost            | 2.8 ± 1.8      | 3.5 ± 2.0     | 1.6 ± 1.6  | 2.4   |
| value lost               | 1,081 ± 456    | 1,614 ± 475   | 840 ± 320  | 583   |
| enemy units killed, of 9 | 8.5 ± 0.7      | 8.6 ± 1.0     | 9.0 ± 0.0  | 1.1   |
| value killed             | 1,559 ± 189    | 1,640 ± 83    | 1,677 ± 0  | 183   |
| enemy first seen, s      | 29.7 ± 2.2     | 30.0 ± 2.3    | 34.1 ± 3.3 | 2.9   |
| first loss, s            | 77.5 ± 11.1    | 74.1 ± 7.5    | 88.0 ± 5.6 | 12    |
| fighters first hit, s    | 71 ± 15        | 70 ± 14       | 59 ± 2     | 18    |
| first threat, s          |                | 55.1 ± 1.5    |            | 1.9   |
| first answer, s          |                | 68.7 ± 12.5   |            | 16    |
| first send, s            |                | 76.7 ± 15.3   |            | 19    |
| units of first send      |                | 11.4 ± 8.2    |            | 7.2   |

| commander in danger          | army model off | army model on | stock BARb    | found |
| ---------------------------- | -------------- | ------------- | ------------- | ----- |
| commander lost, games of 10  | 1              | 2             | 4             | 5     |
| commander's lowest health, % | 82 ± 33        | 71 ± 46       | 55 ± 49       | 50    |
| extractors lost              | 3.4 ± 0.5      | 2.9 ± 1.1     | 2.7 ± 0.5     | 1.1   |
| structures lost              | 10.9 ± 1.6     | 8.2 ± 4.4     | 8.0 ± 3.4     | 4.1   |
| fighters lost                | 3.0 ± 2.4      | 8.7 ± 6.1     | 7.4 ± 3.6     | 5.8   |
| value lost                   | 2,248 ± 1,330  | 2,299 ± 1,460 | 2,913 ± 1,960 | 1,750 |
| enemy units killed, of 10    | 3.1 ± 2.1      | 4.7 ± 3.9     | 7.0 ± 2.7     | 3.9   |
| value killed                 | 206 ± 196      | 471 ± 506     | 704 ± 424     | 481   |
| extractors at the end        | 5.4 ± 1.7      | 5.2 ± 3.3     | 1.8 ± 2.0     | 3.3   |
| enemy first seen, s          | 19.0 ± 0.5     | 19.0 ± 0.4    | 19.5 ± 0.05   | 0.5   |
| first loss, s                | 35.1 ± 4.5     | 27.6 ± 3.5    | 41.0 ± 13.9   | 5.1   |
| fighters first hit, s        | 37 ± 14        | 26 ± 3        | 44 ± 16       | 13    |
| first threat, s              |                | 22.6 ± 3.1    |               | 3.8   |
| first answer, s              |                | 23.3 ± 4.6    |               | 5.7   |
| first send, s                |                | 32.0 ± 9.3    |               | 12    |
| units of first send          |                | 1.5 ± 1.0     |               | 0.9   |

- **With the army model the bot loses more fighters, in every scenario.** The
  differences `eval scenario-compare` finds between the model off and on, with
  their 95% intervals: in the raid 2.8 more fighters lost (1.1 to 4.6), 252
  more value (60 to 445) and 2.6 fewer extractors at the end (0.3 to 5.0); in
  the push 7.8 more fighters lost (3.2 to 12.4) and 533 more value (91 to
  974); in the attack on the base 5.7 more fighters lost (1.1 to 10.3), the
  first of them 7 s sooner. In none does it lose fewer extractors or
  structures, or kill more, beyond the intervals. That agrees with the paired
  games ([The army model](#the-army-model)), which needed 20 games of 20
  minutes a run to say it.
- **The raid takes the extractors whoever plays.** 3.6 of the 4 outlying
  extractors go with the model off and on, 3.0 with stock BARb; all eight
  raiders die in every game, after the extractors.
- **The bot beats the push.** It kills 8.5 of the 9 attackers and loses 1.3
  extractors and 2 structures; what differs between the builds is what the
  defence costs.
- **The attack on the base is too coarse for the commander alone.** The
  commander dies in 1, 2 and 4 games of 10; 10 games a build tell 10% from 60%
  and no less, and its lowest health varies as widely. The base is lost in
  most games (11 structures with the model off, more than the nine it starts
  with); the scenario says more through the structures and fighters lost.
- **The situation repeats, the outcome does not.** In 40 games of the raid
  setting out at 10 s, measured first, it showed on the bot's radar at 15.4 to
  15.6 s in every game, and the library's first threat began at 24.7 to 25.1
  s. Games of one seed differed as much as games of different seeds
  (extractors lost: a standard deviation of 0.5 within a seed, 0.6 over all
  games), as in the paired games ([Telling runs apart](#telling-runs-apart)):
  the bot draws its orders anew in every game. Every game is an independent
  draw, and more seeds or more repeats serve alike.
- **The bot finds the waiting enemy.** With the enemy setting out at 45 s, the
  bot's own units, which BARb's manager sends towards the enemy from the first
  second, come upon the waiting group before it moves (at 39 s in the raid,
  within 0.8 s over 30 games, and at about 30 s in the push), so the first
  shots fall where the enemy waits, not at the extractors.
- **Cost.** A game takes 44 s (38 to 56), of which 31 s load the game, and 5.4
  GB at most, on one core, measured on a machine busy with other engines; its
  folder is 3 MB. The games are played one at a time: 10 games of each of the
  three scenarios take 23 minutes.
- **Not covered:** one team against one, without allies; one map and one start
  position; the sea; scenarios with the human-like limits on.

## Our BARb library

`reason8 bot build` installs our build of BARb's library, whose governor holds
the commands over the action budget of ADR 0004 and sends them later
([`in-game.md`](in-game.md#our-barb-library)). To see whether that costs
anything, the same AI was built twice, on our library (`Reason8`) and on the
engine's (`--library stock --short-name Reason8Stock`), and the two played
each other: 10 seeds, 20 games, all played to the end, one game at a time,
with the retired opening table and its openings of the time.

| measure at 4:00 | Reason8 | Reason8Stock | share                 | seeds for 10% |
| --------------- | ------- | ------------ | --------------------- | ------------- |
| metal income    | 10.2    | 10.0         | 102.0% (97.2%–107.0%) | 6             |
| energy income   | 146.4   | 149.0        | 98.2% (92.6%–104.8%)  | 11            |
| built metal     | 4101.0  | 4142.2       | 99.0% (97.4%–100.5%)  | 1             |
| built energy    | 35649.3 | 35956.5      | 99.1% (97.7%–100.4%)  | 1             |
| units           | 16.2    | 16.6         | 97.4% (93.1%–101.3%)  | 6             |

| what was built, classified against human builds | classified right    |
| ----------------------------------------------- | ------------------- |
| Reason8, our library                            | 83.8% (79.1%–87.9%) |
| Reason8Stock, the engine's library              | 84.4% (80.0%–87.9%) |

- **No regression.** Under the budget the bot builds as much as without it:
  every interval covers 100%, and built metal, the measure the A/A test finds
  most sensitive, is within 3% either way. Its openings are in order a little
  less often (108 against 124 of 160 teams), and a classifier tells its builds
  from human ones as well as the other's. With the openings chosen before
  quick runs of clicks were merged, the same seeds gave 100.0% (97.2%–103.2%)
  for built metal, 110 and 109 teams in order, and a classifier score of 84.4%
  and 85.6% when scored the same way today.
- **It now keeps the budget.** Counted in the replays, Reason8Stock's teams
  took a median of 94 actions a minute and up to 689 in a minute; Reason8's
  took 36 and at most 89 by its governor's log, which also shows no command
  lost
  ([`command-governor.md`](../research/command-governor.md#in-team-games)).
- The classifier scores are lower than the 90% of the 30-seed runs above,
  probably because the classifier has 160 bot openings to learn from instead
  of about 470; the two rows come from the same games and compare like with
  like.
- Contact before the end: 75% of Reason8's teams and 70% of Reason8Stock's, at
  a median of 4:50 and 5:03.

ADR 0003's second measure, against `BARbLimited` with both on our library (so
both keep the budget), 10 seeds, 20 games, all played to the end, with the
retired opening table. It ended its opening at its team's first contact, after
the 8-minute window or when a commander step stalled for 111 s, the 99%
quantile of the gap between two structure orders in human openings; "before"
is the same AI without those ends, the same seeds played again:

| measure at 4:00 | Reason8 | BARbLimited | share                  | before                 |
| --------------- | ------- | ----------- | ---------------------- | ---------------------- |
| metal income    | 9.7     | 10.4        | 92.6% (88.5%–97.0%)    | 95.5% (92.1%–98.9%)    |
| energy income   | 149.1   | 128.0       | 116.5% (108.9%–125.6%) | 111.1% (104.3%–118.0%) |
| built metal     | 4167.3  | 4355.2      | 95.7% (93.5%–98.0%)    | 93.6% (92.3%–95.1%)    |
| built energy    | 36001.6 | 38283.4     | 94.0% (91.9%–96.5%)    | 90.5% (89.3%–91.8%)    |
| units           | 16.9    | 17.4        | 97.0% (92.1%–102.9%)   | 89.4% (85.7%–93.3%)    |

- **No worse, still narrowly short.** Built metal at 4:00 is 95.7% of
  BARbLimited's, against 93.6% for the same AI without the new ends; built
  energy and units are higher too, metal income a little lower, the intervals
  overlapping. The run before this change gave 95.8% (92.9%–98.6%) with the
  same AI as "before": two runs of the same seeds differ by about 2 points,
  because BARb seeds its random numbers from the clock.
- **How the openings ended:** 99 of the 160 Reason8 teams at their first
  contact (median 4:52, 40 of them before 4:00), 41 at the 8-minute window and
  18 at a stalled step (median 5:28, two before 4:00); 2 played their opening
  to the end.
- **The builds are no harder to tell from human ones.** The classifier on
  builds is right 85.9% (81.4%–89.5%) of the time, against 84.7% (80.3%–88.7%)
  before, the intervals overlapping.
- 111 of 160 Reason8 teams ordered what they played of their opening in order
  (`reason8 bot check`, which compares only the steps before the opening
  ended). No script errors, and the governors of all 320 teams, both AIs',
  kept the budget and lost no command.
- Contact before the end: 72.5% of Reason8's teams and 96.9% of BARbLimited's,
  at a median of 5:16 and 4:20 (83.1% and 95.0%, at 4:58 and 4:21, before).

### On Windows

The same AI with our `SkirmishAI.dll` instead, in a copy of the Windows engine
`spring-headless.exe` started from WSL
([`in-game.md`](in-game.md#on-windows-from-wsl)), against stock BARb: 3 seeds,
6 games, all played to the end, one at a time. These games, and the Linux
numbers they are compared with, are from the openings chosen before quick runs
of clicks were merged; they were not played again.

| measure at 4:00 | Reason8 | BARb    | share               |
| --------------- | ------- | ------- | ------------------- |
| metal income    | 9.6     | 12.0    | 80.0% (76.2%–82.5%) |
| energy income   | 141.0   | 169.5   | 83.2% (78.6%–87.7%) |
| built metal     | 4191.0  | 4926.6  | 85.1% (82.5%–87.7%) |
| built energy    | 36525.9 | 44226.1 | 82.6% (78.5%–85.6%) |
| units           | 16.9    | 24.6    | 68.8% (60.5%–78.5%) |

- **It plays as on Linux.** Built metal at 4:00 is 85.1% of stock BARb's,
  against 84.1% (83.1%–85.1%) in the 30 Linux seeds under the same reaction
  limits ([Under human-like limits](#under-human-like-limits)).
- **The governor works the same.** `reason8 bot check` found, for all 48
  Reason8 teams, the library built for the engine it ran in, every window of
  the budget kept and no command dropped: 91,160 commands seen, a median of 37
  actions a minute, the longest hold 59 frames.
- **The live state is the game's.** Compared with the state export, the units
  standing matched the last snapshot in 934 of 1,558 lines (60%, 62% on Linux)
  and the resources and wind differed as little as on Linux
  ([`command-governor.md`](../research/command-governor.md#the-live-state)).
- 29 of the 48 teams built their opening in order (69% on Linux); one finished
  it within the 8.5 minutes, so `reason8 bot check` reports the others'
  openings as followed but not finished, and its exit code is non-zero.
- An 8v8 game took 3.5 minutes, one minute of it loading; the engine used up
  to 5.5 GB.

## What the games cost

Measured on the A/A run: 32 hardware threads, 56 GB of RAM for WSL, 7 games at
a time.

| per game                         | median | range       |
| -------------------------------- | ------ | ----------- |
| wall time (s)                    | 126    | 100–253     |
| loading (s)                      | 32     | 28–127      |
| simulation (s), 8.5 game minutes | 89     | 68–120      |
| speed (game minutes per minute)  | 5.7    | 4.3–7.5     |
| CPU time (s)                     | 155    | 119–294     |
| peak memory (MB)                 | 5,883  | 5,864–5,898 |
| state file (MB)                  | 2.0    | 2.0–2.2     |

- **Memory sets the pace.** A 16-AI game uses 1.2 cores and 5.9 GB, so 56 GB
  hold 7 to 8 games at a time while most of the 32 threads idle. The 60 games
  of a comparison took 21 minutes: about 175 games an hour.
- **The first games of a run load slowly** (up to 127 s, against 32 s later):
  seven engines read the same archives at once.
- **A game folder is 3.7 MB**, most of it the run's logs and the replay.

### When to use the cloud

The workloads ahead, per this machine:

Comparing a model with BARb
: 60 games, about 20 minutes. Local.

Re-simulating replays for the context sample
: a few thousand replays, played back with the same widget; their cost is in
  [`state-extraction.md`](../research/state-extraction.md). Local, or the
  cloud if it has to be faster.

Choosing between many models
: tens of comparisons, so thousands of games. This is where a cluster pays:
  the games are independent and need nothing but the engine, the game and the
  AI folder.

On a cloud machine the same rule holds: memory decides how many games fit, at
about 6 GB each, so a general-purpose instance with 4 GB per core runs about
one game per 1.5 cores, and one with 8 GB per core about one per core. One
game is about 2.6 CPU-minutes, so 1,000 games are about 45 core-hours. Move a
workload to the cloud when it would take this machine more than a night.

## Not covered

- Only Supreme Isthmus, and only Reason8 as Armada on the first ally team and
  Cortex on the second; Legion and the other maps are not played.
- The classifier of ADR 0003 has not been run on the games of the model's bot:
  its numbers above are from the retired opening table.
- Win rate: the games end after 8.5 minutes.
- A run in the cloud: the numbers above are for this machine only.
