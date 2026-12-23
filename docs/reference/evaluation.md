# Evaluating the bot in the game

The game harness compares Reason8 with stock BARb. It reports the economy at
fixed game times and what happens around threats. Scripted scenarios provide
shorter checks of particular situations. Code: `reason8/evaluation/`.
[Evaluation decision](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)
and [machine-learning terms](architecture.md#the-terms).

## Phase 2 production

The question is whether the player can supply the army on three maps while
BARb still directs it. The [roadmap](../../README.md#roadmap) sets the
thresholds. Compare one build against stock BARb under the usual player
limits. Play both map halves with Armada and Cortex in both assignments on
Supreme Isthmus, All That Glitters and Rosetta.

- **Standing at 10:00** counts the metal cost of every finished unit and
  structure still owned at that moment. Include buildings even when they no
  longer appear in the mobile unit snapshots. Follow completions, transfers
  and destruction to reconstruct ownership.
- **Produced through 20:00** counts a combat unit's metal cost once, on
  completion, if a factory created it. A later loss leaves the credit intact.
  Exclude revivals. Use the same fighter category as `eval breakdown` across
  land, sea and air. It covers armed mobile units other than commanders and
  builders worth at least 45 in metal plus energy divided by 60. Energy helps
  classify scouts and contributes nothing to the production total.

Divide the sum for Reason8 by the sum for BARb over the same starts. Use
complete games through 20:00 and check the same build and settings throughout.
Do not average percentages or pool different builds. Report splits to show
what the totals hide. Each game has eight teammates per side, so eight matched
positions don't give eight independent games.

### Verification on the shipped v4 economy

**Phase 2 passed.** Standing metal cleared the 95% target and combat
production cleared 85%. Both seed sets also cleared both thresholds
separately. The 20-minute result hides an early shortage on every map.

One build played 24 games to 20:30, eight per map, with BARb directing the
army. This is the smallest balanced set with at least 20 games when each seed
covers three maps, two sides and two faction assignments. Seeds 3 and 4 each
covered both sides and both faction assignments. That gives 192 matched
positions. Compare each start with stock playing the same position and faction
in the opposite game. Commander victory was enabled. Input logging was on.
These were fixed-time checks, so they cannot establish a win rate.

| Minute | Standing vs stock | Combat production vs stock | Extractors standing, Reason8 / stock |
| ------ | ----------------: | -------------------------: | -----------------------------------: |
| 5:00   |            100.6% |                      82.9% |                        1,054 / 1,032 |
| 10:00  |             99.1% |                      73.8% |                        1,276 / 1,292 |
| 15:00  |             96.0% |                      83.7% |                        1,085 / 1,483 |
| 20:00  |             91.7% |                      98.8% |                          947 / 1,610 |

| Starts            | Standing at 10:00 | Combat production by 20:00 |
| ----------------- | ----------------: | -------------------------: |
| Supreme Isthmus   |             98.0% |                      89.8% |
| All That Glitters |            100.6% |                      96.5% |
| Rosetta           |             98.7% |                     109.0% |
| Armada            |             96.1% |                      90.2% |
| Cortex            |            102.2% |                     107.9% |
| Combined          |             99.1% |                      98.8% |

All 192 live action logs passed. The slowest individual decision took 16.33
ms. The separate
[replay check](../research/command-governor.md#the-replay-as-a-check) flagged
191 teams. It uses packet arrival times and lacks the same information about
actions at unit completion, so it cannot independently confirm the live count.

The [opening comparison](#human-likeness) covers the same games. These checks
measure readiness to supply the army. They do not measure an improvement over
the previous build. For example, standing metal at 20:00 ranged from 80.7% to
103.8% between the two balanced sets of 12 games.

### What happened to the early army?

Take only combat units that factories finished by 10:00. That gives every unit
at least ten minutes to act. By 20:00, units worth 93.5% of that metal had
damaged an enemy, against 87.4% for stock. Only 30.1% had damaged a building,
against 53.2% for stock. The share lost to the enemy was 67.3% against 49.1%.
These shares count a unit's full metal cost once per category even if it dealt
very little damage.

The gap in damaging buildings appeared on all three maps. Enemy fire destroyed
849 finished Reason8 extractors and 516 stock extractors by 20:00. Production
timing, unit mix and losses can all affect these figures. Both sides used
BARb's army controller, with different economies and action limits.

## Phase 3 army control

BARb directs the army in default games. With `army_control=threats`, Reason8's
experimental `army_v6` responds to threats and BARb retains other army
control. Neither setup demonstrates independent attacks. Full games use
commander victory. Report wins over all starts alongside wins among decisive
games. A cap without a winner counts in the first denominator only.

### Front push with the usual player limits

The experimental model committed more of the starting force and lost more
fighters. Keep it off. Ten five-minute `push_on_front` games per setting used
the same initial forces, v4 economy, default action and reaction limits and
native library as the production check. Only the scenario engine copy had the
experimental army file installed. Both settings passed all live windows. The
highest logged individual decision time was 9.46 ms.

| Mean per game                  | BARb control | Threat responder |
| ------------------------------ | -----------: | ---------------: |
| Fighters lost including scouts |          9.0 |             19.5 |
| Enemy units destroyed          |          8.3 |              8.4 |
| Extractors lost                |          2.4 |              1.6 |
| Extractors at end              |         16.3 |             15.6 |
| Commanders lost                |            0 |                0 |

The 95% confidence interval for additional fighter losses was 5.77 to 15.2 per
game. Neither the difference in extractors lost nor in enemy kills was
conclusive. Of the 180 starting combat units per setting, excluding Fleas and
later reinforcements, 125 dealt damage and 94 died with the responder on.
Under BARb, 57 dealt damage and 32 died. Check both participation and losses.
The same unit can appear in both counts.

An army answer in the bot log records a submitted order. Two different moves
for a unit can reach the engine in one frame, leaving only the second
destination in the queue. Check the replay, queue and group positions before
attributing a fight to a choice. A send alone proves neither arrival nor
contact. See the [earlier army tests](../research/army-targets.md) for what
changing order selection alone achieved.

### What to test next

Players sometimes advance before a nearby threat. In 24 human training
replays, eight per map, 576 of 2,350 forward group starts had no recorded
nearby damage exchange, sighting near the base or enemy massing event in the
previous 30 seconds. Of those, 44% saw local contact within 30 seconds and 79%
received another order toward the same area. The orders can include staging
moves and can miss teammate cues. A nearby battle can involve a different
group.

First trace a group through departure, arrival, contact and the next order.
Compare sending it toward a reachable expansion with waiting for a threat.
Keep the starting forces, limits and orders on contact the same. Judge
extractors retained, enemy losses and the cost in fighters. The
[study of fight outcomes](../research/army-outcomes.md) explains why giving
the last order credit for a good position can teach the wrong lesson.

## The shipped policy against BARb

In the 20-game confirmation against stock BARb (`Supreme Isthmus v2.1`,
`seeds 11–20`, 20.5 minutes, default options: human-like limits on and
16-order batch cap), the shipped policy
(`neural_policy_v4_attention_stage2_opt1_v4`) cleared all four Phase 1 exit
gates:

| measure (20 games vs stock BARb, default options) | value                             | Phase 1 gate |
| ------------------------------------------------- | --------------------------------- | ------------ |
| built metal at 5:00                               | 98.4% (96.3%–100.5%)              | —            |
| built metal at 10:00                              | **102.1%** (97.2%–107.2%)         | ≥ 95% (pass) |
| built metal at 15:00                              | 114.9% (104.7%–126.1%)            | —            |
| built metal at 20:00                              | **124.4%** (103.4%–149.6%)        | ≥ 85% (pass) |
| metal full-storage time (15–20 min)               | **7.53%** (Arm 10.22%, Cor 4.83%) | < 10% (pass) |
| fighter metal made at 20:00                       | **85.2%** (9,306 vs 10,924)       | ≥ 85% (pass) |
| standing fighters at 20:00                        | 97.2% (5,559 vs 5,717), K/D 1.39  | —            |
| metal income at 20:00                             | 149.2% (47.2 vs 30.1)             | —            |
| energy income / units / made extractor value      | 225.7% / 168.5% / 2.28× BARb      | —            |

Built metal counts finished units and structures still standing at the
measurement time. The policy is Stage 2 outcome- and action-weighted
fine-tuning with a 0.05 forward KL anchor on top of the imitation-only
attention policy `neural_policy_v4_attention_seed1` (666,203 weights, 3.23 MB
`.r8onnx` bundle, state format 8). Before the Phase 1 C++ fixes and Stage 2
fine-tuning, `neural_policy_v4_attention_seed1` had 98%, 95%, 82% and 50%
built metal at 5:00, 10:00, 15:00 and 20:00 under the default options (106%,
107%, 101% and 82% with limits off and one order per decision).

What these numbers hide: backline, eco and air positions strongly beat BARb at
20:00 (105%–247%), while front-line combat losses (`P5` 38.6%, `P13` 26.4%,
`P14` 46.3%) and late pure-sea openings (`P8`/`P16` first shipyard 119–134 s,
mid-game sea metal float) remain. This was the original single-map test.

A follow-up training on the expanded 4,498-game leak-free sample cache
(`neural_policy_v5_uniform_attention_stage2_seed1`, trained with Stage 1
`--loss-weighting uniform` and Stage 2 `--loss-weighting sqrt`) reached 103.0%
at 10:00, 111.7% at 20:00, 7.81% metal full-storage time, and 83.3% fighter
metal (9,642 absolute vs 11,569, K/D 1.39, 4× tighter 20:00 variance).
`neural_policy_v4_attention_stage2_opt1_v4` is shipped because it cleared all
four exit gates cleanly.

On held-out human replays (`policy_samples_v4`, 285 games, 1,107,569 steps),
the shipped policy scores 68.2% top-1 accuracy and 0.984 log-loss — 0.6 points
below its imitation-only anchor `neural_policy_v4_attention_seed1` (68.8%,
0.965) yet +74 points higher in 20:00 built metal in live games.
[ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md) records
the comparison rule;
[replay scores](../results.md#the-shipped-policy-policy_v2-whole-games) and
[comparison between trainings](../research/policy-on-whole-games.md) give the
offline details.

## Running it

```sh
# once: the AI with the neural policy neural_policy_v4_attention_stage2_opt1_v4
# (from `reason8 policy export`; --policy for another), in a copy of the
# engine, on our BARb library (built the first time, 5 to 7 minutes)
uv run reason8 bot build --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-copy data/bar/engine-variants/reason8

# Reason8 against stock BARb: 10 seeds, two games each, to 20:30
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --seeds 10 --jobs 7 --out data/eval/reason8-vs-barb
uv run reason8 eval report data/eval/reason8-vs-barb    # at 10:00 and 20:00

# Fast real 8v8 opening/sea screen (~4–6 min) or Tier 2 macro screen (~10 min)
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --seeds 6 --minutes 5 --jobs 6 --out data/eval/reason8-opening-screen

# Phase 3 full-game win-rate check across all three maps against BARbLimited
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --maps all --opponent BARbLimited --full-game --minutes 45 \
    --seeds 10 --jobs 7 --out data/eval/reason8-vs-barblimited-full
uv run reason8 eval report data/eval/reason8-vs-barblimited-full
```

For an A/A test, use `--ai BARb` and a separate output directory. To measure
decisions with the limits off, set `reaction_delays=off`, `command_budget=off`
and `batch_cap=1` with `--ai-option`. See the
[scenario workflow](workflows.md#scripted-scenarios) to build the optional
army model and run the fixed situations.

`--ai-option KEY=VALUE` gives the evaluated AI an option of its
`AIOptions.lua` in both games of a seed. The games turn on `log_inputs`, so
that `reason8 bot check --state` can compare the logged inputs with the state
export; `--ai-option log_inputs=off` plays as a lobby game logs.

### Matched benchmarks

Use `eval benchmark` to play both slots with both faction orders. One seed on
all three maps gives 12 starts. For 48, use `--seeds 111-114`. As in
`eval games`, a single number is a count starting at 1. To select just seed
111, use `111-111`.

```sh
uv run reason8 eval benchmark --dry-run --host orb --priority normal \
    --data-dir data/bar --host-data-dir '~/data/bar-resim' \
    --engine-dir data/bar/engine-variants/reason8 \
    --host-engine-dir '~/src/reason8/data/bar/engine-variants/reason8' \
    --game "Beyond All Reason test-32018-ad135b9" \
    --maps all --seeds 111-111 --opponent BARb --full-game --minutes 45 \
    --ai-option general_retreat_cut=0.80 --out data/eval/candidate
```

Install matching engines, bots, game and maps on both hosts first. On each
host that plays games, run `uv run reason8 maps fetch` once for the
recommended start positions. The dry run reads the local files and prints the
plan with the exact queue commands. Remove `--dry-run` to submit the current
commit. The queue runs one start per job with two threads and 8 GB, as in the
full-game benchmark. The worker checks its files against the plan before play.
The dispatcher collects each result under the same relative path in the data
directory. Choose a fresh `--out` under that directory. For local games, omit
`--host` and both `--host-*-dir` flags. The local runner plays one game at a
time.

The defaults give the general army control, learned retreats at 0.80, team
pings, deferred commands and reaction delays. Repeat `--ai-option KEY=VALUE`
to override them. For a fixed duration, omit `--full-game` and set
`--minutes`. Timing and victory rules follow `eval games`.

```sh
uv run reason8 eval scoreboard data/eval/candidate \
    --baseline data/eval/base --workers 2 --json scores.json
```

Scoring needs the replay parser (`tools/fetch-parser.sh`) and the matching
game package (`--data-dir`, by default the data directory's `bar/`). The
command prints Markdown. With `--json FILE` it also saves JSON. With `--json`
alone it prints only JSON. Omit `--baseline` for one run.

Point the scorer at the folder with `benchmark.json`. It refuses missing or
duplicate starts, failed games and mixed builds. For older archives without a
plan, select the folder containing one arm's results. Only a plan can detect a
missing start in the candidate. A larger baseline contributes only starts
matching the candidate's maps, seeds, AI slots and factions. The engine, game,
maps, opponent and game settings must match across arms.

The scorer checks the policy and general hashes in every Reason8 team's log
against the installed files recorded for its game. It runs `bot check` with a
50 ms limit and returns a failure status if any check fails. Two workers check
replays concurrently by default. The scorer caches check JSON by replay, logs,
checker code, parser version and time limit under `scoreboard-checks/` in the
data directory. Use `--cache DIR` to keep the archive read-only elsewhere.

Read the scoreboard as follows.

- Wins use every start, including draws at the cap. The 95% Wilson interval
  shows the uncertainty in the win rate. Each minute includes only games that
  reached it. End includes all games.
- Standing compares the sides' total surviving finished metal. Trade compares
  enemy metal lost with ours, excluding reclaims and unfinished units.
  Commander counts show our losses first, then theirs.
- For ground and naval fighters, `army_dmg` compares damage dealt with damage
  taken, valued in metal. `army_kill` compares their lost metal with ours.
  `own_bars` divides damage taken by our lost fighter metal. `own_healed`
  compares observed health regained with health lost, weighted by metal. Hits
  between samples can hide healing.
- `mex20` gives each game equal weight through the geometric mean of our
  extractor count divided by theirs at 20:00. The two counts alongside it are
  totals. The benchmark floors ratio denominators at one.
- Production counts completions. Gantries also show model choices, orders
  placed and construction starts. T2 economy metal includes fusions, advanced
  fusions, advanced geothermal plants and advanced converters. Metal per game
  after 20:00 includes zeros for early endings.
- Latency shows the maximum, highest team 99th percentile and mean weighted by
  decisions or retreat checks. The logs do not give a pooled percentile. A
  dash (JSON `null`) marks unavailable measurements, including the retreat
  percentile and the builder mean in older logs.

### Resuming a run

Repeat the command to reuse completed games. Before starting any game,
`eval games` and `eval compare` check every requested folder. The two
comparison outputs must be separate, with neither inside the other.

Each game's `result.json` records its map, game version, seed, sides, AI
options, time limits and victory rule. It also records SHA-256 hashes of the
launch script, headless engine, state widget, map archive, game package index
and each AI's installed files, including its library, scripts, configuration
and models. The runner reads those files directly because a build manifest can
be out of date. Each game keeps its start script, engine log, replay
(`run/demos/`) and state file.

If inputs differ or a nonempty game folder lacks a verifiable result, the
command stops and leaves the folder intact. Choose a fresh output directory
for a changed run. Move an unfinished game aside to replay just that game.

After a run, `games.json` lists the requested games. The team table and
reports cover this selection even if other seeds or maps remain on disk.
Reports can still read older archives without this list by looking for results
in both flat and map-specific folders. Games without a recorded identity are
for historical analysis only.

## How a comparison works

Game
: Two sides of eight AIs on Supreme Isthmus by default (or all three slice
  maps with `--maps all`, or specific maps with repeatable `--map`), each AI
  on its recommended start position (`reason8 bot game`). The first side plays
  Armada, the second Cortex. Economy runs use `deathmode=neverend` to 20:30
  (`--minutes`). `--full-game` uses `deathmode=com` (commander ends, matching
  real BAR ranked replays) with a default 50-minute hard cap and 5,400 s
  wall-clock timeout; `--opponent BARbLimited` runs against BARb under the
  same human-like limits.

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
  finished units still standing (`built_metal`, `built_energy`) and their
  count. At a fixed minute it takes the same measures at the last snapshot at
  or before that time.

Report
: For each measure, the evaluated AI's geometric-mean share of the opponent's
  (100% is equal), with a 95% Student's *t* interval on the per-game log
  shares (games are independent draws, not seed-paired). Compare the two runs'
  built-metal shares at 10:00 and 20:00. The change must be at least as good
  at both times. The command reports both (`--at-seconds`, repeatable, for
  other times). For multi-map runs (`--maps all`) it pairs by
  `(map, seed, faction, position)` and adds a `## By map` economy table; when
  games record match outcomes (`--full-game`), it also prints `## Win rate`
  (decisive and overall, with Wilson 95% confidence intervals) and median
  duration overall and per map. It also reports the economy at each player's
  own first contact for information. In the 60-game opening-table test this
  gave the bot 103.4% of BARb's built metal, versus 92–93% at fixed minutes
  from 3:00 to 7:00. Its median contact was 4:13 versus BARb's 3:21, so the
  two sides had different amounts of time to build.
  [ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md).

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

For a null test, play the same setup twice into separate run folders and pass
those folders to `reason8 eval fights`. Over 6 such pairs and 18 measures, 7
of 108 differences left out zero (1 in 20 expected). The table gives the
smallest differences those runs could detect with the army model off.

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

## Human-likeness

### Three-map opening check

How often can a program tell a bot opening from a human one? Each row uses 64
openings per bot from eight games and the same 64 human openings matched by
faction and position. The percentages are correct guesses on games kept out of
training. A lower score near 50% means more overlap with human openings. The
intervals for Reason8 come from resampling whole games.

| Map               | Reason8 vs human (95% interval) | Stock vs human |
| ----------------- | ------------------------------: | -------------: |
| Supreme Isthmus   |              59.4% (50.9–68.3%) |          92.2% |
| All That Glitters |              62.5% (53.9–71.0%) |          92.2% |
| Rosetta           |              58.6% (49.6–68.3%) |          91.4% |

Use these as small-sample checks. They say nothing about whether the player
commands the army like a human. The earlier single-map test below had more
training games for the program that distinguishes openings. Differences
between the two tests cannot establish a change in human-likeness.

### Method and original single-map comparison

`reason8 eval openings` compares the units finished by the bot and by human
players at the same start position and faction, using build sequences up to
first contact or eight minutes (with consecutive runs of the same unit
collapsed to one step). A simple linear classifier (logistic regression) is
trained to tell bot and human openings apart while keeping all players from
one game in the same train or test fold (5-fold game-grouped
cross-validation). An accuracy near 50% means the sequences are
indistinguishable; 95% ranges come from resampling held-out games. By default
the command reads the human side from `data/state` (the 10-minute re-simulated
games of the `openings_v2` test split, which cover twice as many test games as
`data/state-v8`); pass `--state-dir data/state-v8` to use the whole-game state
files instead, or `--compare orders` to compare raw build orders rather than
finished units.
[ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md) sets
the criterion.

On the 20-game Supreme Isthmus confirmation run
(`neural_policy_v4_attention_stage2_opt1_v4`, 160 bot openings versus 160
matched human openings from `data/state`), the shipped policy is 15.4
percentage points closer to human openings than stock BARb and 10.3 points
closer than the retired opening-table bot:

| comparison (Supreme Isthmus, finished builds unless noted) | combined                | separate                |
| ---------------------------------------------------------- | ----------------------- | ----------------------- |
| human vs human (null check)                                | 49.3% (47.4%–51.1%)     | 49.8% (47.9%–51.6%)     |
| Reason8 (`opt1_v4`) vs human                               | **81.2%** (76.4%–85.8%) | **86.6%** (82.4%–90.4%) |
| retired opening-table bot vs human                         | 91.5% (89.4%–93.4%)     | —                       |
| stock BARb vs human                                        | 96.6% (94.3%–98.4%)     | 96.9% (94.7%–98.6%)     |
| Reason8 (`opt1_v4`) vs stock BARb                          | 98.4% (96.9%–99.7%)     | 96.2% (94.1%–98.1%)     |
| Reason8 (`opt1_v4`) vs human (`--compare orders`)          | 92.5% (88.9%–95.4%)     | 82.8% (78.3%–86.8%)     |

The `separate` column scores structure sequences and factory-unit sequences
independently so interleaving timing does not count. Passing
`--state-dir data/state-v8` gives a consistent result: 80.6% (76.0%–84.8%)
combined and 84.1% (79.9%–88.3%) separate.

- **Length and variety.** Before first contact, Reason8 finishes a median of
  26.0 units per opening versus 30.0 for humans and 22.0 for stock BARb.
  Across 10 games per position it plays 8–10 distinct 10-step openings per
  position, matching human opening variety. Reason8 versus stock BARb scores
  98.4%, confirming a distinct, non-BARb opening style.
- **What still gives the bot away.** Compared with humans at the same
  positions, Reason8 under-builds energy storage, metal converters, solar
  collectors and radar, and over-builds wind-to-shipyard and distinctive
  sea-opening transitions.
- This original comparison covers only Supreme Isthmus. Its 81.2% accuracy is
  above the Phase 4 target of at most 60%.

## Comparing under the same limits

Build `BARbLimited` with `reason8 bot build --limits-only` and pass
`--opponent BARbLimited` to `reason8 eval games` to apply the human-like
limits to both sides. An early comparison with the opening-table bot found
that applying the human-like limits to BARb itself cost about 12% of its built
metal at 4:00 (4,280 versus 4,876). That is the reason for the matched
comparison in [ADR 0004](../decisions/0004-play-under-human-like-limits.md).

### Phase 3 against BARbLimited

**The general `army_general_v4` passed the first milestone at the second
attempt.** It won 33 of 48 starts, 68.8% (95% Wilson interval 54.7%-80.1%).
The [roadmap](../../README.md#roadmap) requires at least 50% with the lower
end above 40%. In the same batch, main's eight-class general
(`army_general_v3_scouts`) won 24 of 48, 50.0% (36.4%-63.6%), as it had in the
first attempt, which failed. `army_general_v4` was the best of three generals
in a screen of 24 starts on seeds 101-102; the confirmation used fresh seeds
105-108. These results belong to the controller and weights that played those
games. The controller now discards stale enemy readings when sight breaks and
waits for the frame of a teammate's ping. The frozen weights still reflect the
[original training examples](../research/learned-retreat.md#train-with-the-same-games-and-settings).

| Map               | `v4` W-L-D | `v4` wins | `v3_scouts` wins |
| ----------------- | ---------- | --------: | ---------------: |
| All maps          | 33-0-15    |     68.8% |            50.0% |
| All That Glitters | 16-0-0     |     16/16 |            15/16 |
| Rosetta           | 13-0-3     |     13/16 |             9/16 |
| Supreme Isthmus   | 4-0-12     |      4/16 |             0/16 |

What the wins hide: of the 8 enemy commanders in each start, `v4` killed 315
of 384 against 293. The difference per start, +0.46, has a 95% interval from
-0.31 to +1.21 that resamples whole starts, so more commanders killed is not
shown. Supreme Isthmus still ends mostly in draws. In a screen of 8 starts
there, `v4` killed fewer commanders than main's general; on the fresh seeds it
killed 74 of 128 against 69.

Each seed covered both slots and both faction orders on all three maps. Both
sides played under default human limits with commander victory. Every draw at
45:00 counts as a non-win. Reason8 used `army_control=general`, learned
retreat at 0.80, zero tilt and the `neural_policy_v4_attention_stage2_opt1_v4`
builder policy. `army_general_v4` reads what else the team knew besides its
units (in [`army-general-file.md`](army-general-file.md#format-3)). It is not
told where the army's units are already going: the destinations of the
player's own last orders (`own_heading`). In a game those are the model's own
orders, so a model that leans on them can repeat itself. In the screen, the
version without that input won 14 of 24 starts and the one with it 11, too few
games to call a difference.

What the general knew of enemy unit types was not what the game shows a
player. The library kept a mobile enemy's type for up to two minutes after
losing it, so a unit found again on radar in that time and lost again was
remembered at its last radar place with the type seen before, where a player
knows only that an unknown blip was there. In these 48 games, 15.1% of the
remembered mobile enemy rows `army_general_v4` read carried such a type (8.6%
of all the mobile enemy rows it read; 10.4% on All That Glitters, 15.9% on
Rosetta and 17.6% on Supreme Isthmus). It also knew less than a player in
another case: the game keeps a unit's type on radar while contact is unbroken
since it was last in sight, and the general left those rows untyped, 41% of
the radar-only mobile rows it read. The players' games it learned from have
the same kind of gap (13.1% of remembered mobile rows in 24 of them), so it
played on the inputs it was trained on. The milestone stays passed with this
noted.

All 384 teams of each version kept within the governor's limits. On Fractal
and Ryzen, `v4` made 5 builder decisions and 1 placement over 50 ms, and one
retreat check of 2.8 s; main's general made 2 builder decisions over 50 ms and
one retreat check of 863 ms. What stalled those two checks is not known. Three
more games of the start with the 2.8 s check, played with the final build and
without the input logs, had no check over 50 ms. In the one that timed every
check, none took more than 1.6 ms, and the time grew with the units rated and
around them as the work does. A check over 50 ms now writes the time of each
part to the event file. On the MacBook VM, which runs x86 code under Rosetta,
81 of `v4`'s placements took more than 50 ms (at most 154 ms) against 3 of
main's: its network is larger (128 by 10 blocks against 64 by 6).

## Scripted scenarios

**Summary.** Short games from fixed situations show what the army does there.
With `army_v2` on, the tested bot lost more fighters in each of the three
scenarios (2.8 more in the raid, 7.8 more in the push, 5.7 more in the attack
on its base) and saved no more of what it defended. In the raid it lost 3.6 of
the 4 outlying extractors either way. Until the bot acts a game repeats to a
tenth of a second; what the bot then does differs from game to game whatever
the seed, so two builds are compared like two runs, and 10 games each find a
difference of 0.8 extractors of the 4 of the raid, 2 to 6 fighters, and half
of the commander's health: whether the commander lives is too coarse for 10
games. A game takes 44 s and 5.4 GB; with `--jobs 6`, all three scenarios (30
games) take about 4 minutes (~23 minutes serially at `--jobs 1`). Scenarios
are checks to run next to the paired games, which still judge a change
([ADR 0019](../decisions/0019-check-fixed-situations-with-scripted-scenarios.md)).

`reason8 eval scenario NAME` plays the scenario of
`reason8/evaluation/scenarios/NAME.toml`, 10 games by default (parallelized
with `--jobs N`), and measures each from its state export and the bot's event
file ([`event-file.md`](event-file.md)); `all` plays every scenario, each into
its own folder. `reason8 eval scenario-compare` compares two folders, and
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

The scenario calibration used `neural_policy_v1_no_strategy` with `army_v2`
switched off or on, the limits off and one order a decision. Each setup played
10 games. Numbers below are means. The last column gives the smallest
difference detectable at 95% confidence with 80% power, from the spread across
both runs.

| Scenario  | Measure                        | Army model off | Army model on | Detectable difference |
| --------- | ------------------------------ | -------------: | ------------: | --------------------: |
| Raid      | Outlying extractors lost, of 4 |            3.6 |           3.6 |                   0.8 |
| Raid      | Fighters lost                  |            2.8 |           5.6 |                   2.3 |
| Push      | Fighters lost                  |            3.5 |          11.3 |                   5.8 |
| Commander | Fighters lost                  |            3.0 |           8.7 |                   5.8 |
| Commander | Lowest health                  |            82% |           71% |             50 points |
| Commander | Commander lost, of 10 games    |              1 |             2 |                     5 |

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
  folder is 3 MB. `--jobs N` runs games in parallel while respecting
  `--free-memory` (default 8 GB): 10 games of each of the three scenarios (30
  games) take about 4 minutes at `--jobs 6` (or 23 minutes serially at
  `--jobs 1`).
- **Best for army, commander, and C++ checks — not builder macro screening.**
  Because "Scenario Loadout" spawns units at frame 0, synthetic mid-game
  scenarios reset `time_s = 0` and start with empty builder order history.
  That makes them well suited for army, commander retreat, and C++ execution
  checks, while short real 8v8 games (`eval games --minutes 5` for ~4–6 min
  opening/sea checks, `--minutes 10.5` for ~10 min Tier 2 macro checks) are
  preferred for screening builder policy changes.
- **Not covered:** one team against one, without allies; one map and one start
  position; the sea; scenarios with the human-like limits on.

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

- The original Phase 1 confirmation used Supreme Isthmus, with Armada on the
  first side and Cortex on the second. The three-map production check includes
  both faction assignments. Legion is outside these comparisons.
- The game timings above come from local runs.
