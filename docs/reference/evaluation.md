# Evaluating the bot in the game

How strong the bot is, and how that is measured. Every version plays complete
games without graphics against BARb, the AI that ships with the game
([decision](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).

| question                                   | answer                                                                                              |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| does it win against stock BARb?            | 17 of 48 full games won, 1 lost, 30 drawn, with [its own army control](#phase-3-against-stock-barb) |
| does it win when BARb has the same limits? | 33 of 48 full games won, none lost, with [an earlier general](#phase-3-against-barblimited)         |
| does it build as much as BARb?             | yes until 10:00, [92% at 20:00](#phase-2-production) over three maps                                |
| does it make enough army?                  | yes by 20:00 (99%), [late at 10:00](#phase-2-production) (74%)                                      |
| does it open like a person?                | a program tells it apart in [59% to 63%](#three-map-opening-check) of openings; 50% is guessing     |

The first half of this page has the results, the second half the method. The
commands are in [`workflows.md`](workflows.md#paired-evaluation-games) and the
code in `reason8/evaluation/`.
[Machine-learning terms](architecture.md#the-terms).

## Phase 3 army control

The AI option `army_control` says who commands the army:

- `general`, the default of a build that holds a general: Reason8 commands the
  whole army with a network that places it on the map. The shipped one also
  decides when to push. It passed the milestone against
  [stock BARb](#phase-3-against-stock-barb). An earlier general without pushes
  passed the one against [BARbLimited](#phase-3-against-barblimited).
- `barb`: BARb's military manager commands it. The results of Phases 1 and 2
  below were played this way.
- `threats`: the experimental `army_v6` answers threats, and BARb commands the
  rest. It [lost more fighters](#front-push-with-the-usual-player-limits), so
  keep it off.

Full games end when a commander dies. Report wins over all starts alongside
wins among decisive games. A game that reaches the time limit counts in the
first number only.

### Phase 3 against stock BARb

**The general `army_general_v5` passed the second milestone, exactly on its
line.** It won 17 of 48 starts, 35.4%, and lost 1. The
[roadmap](../../README.md#roadmap) requires at least 35%, which is 17 wins.
Builders and factories followed the policy
`neural_policy_v4_attention_stage2_outcomes533_v4_t2only`. Two things limit
what this shows:

- **The true win rate may be below 35%.** The 95% Wilson interval is 23.4% to
  49.6%.
- **One health check failed, in the baseline.** The rule set beforehand asked
  for 46 of 48 games per general without a fault or a decision over 50 ms.
  `army_general_v5` had 48. The general it was compared with had 45, because
  of 24 builder decisions of 57 to 100 ms after 38:00. The maintainer accepted
  the miss. Both ran the same builder code, so it can happen to either. The
  slowest builder decision of `army_general_v5` took 48.2 ms.

The lead over the baseline is firmer than the win rate. On the same starts the
same placement network without pushes won 5, lost 4 and drew 39. 14 starts
were won only with `army_general_v5` and 2 only without it (sign test, p =
0.004). Of the games that somebody won, it took 17 of 18 (94.4%) and the
baseline 5 of 9 (55.6%). The two also differed in the retreat cut, 0.50
against 0.80, so the games do not say how much each change adds.

The table counts the starting commanders, eight a side.

| Starts            | `v5` W-L-D | Without pushes W-L-D | `v5` commanders killed / lost | Without pushes killed / lost |
| ----------------- | ---------: | -------------------: | ----------------------------: | ---------------------------: |
| All               |    17-1-30 |               5-4-39 |                      194 / 78 |                     59 / 124 |
| All That Glitters |      9-0-7 |               3-1-12 |                       79 / 17 |                      31 / 37 |
| Rosetta           |     4-1-11 |               2-2-12 |                       51 / 50 |                      20 / 60 |
| Supreme Isthmus   |     4-0-12 |               0-1-15 |                       64 / 11 |                       8 / 27 |
| Armada            |    10-1-13 |               4-2-18 |                       90 / 45 |                      41 / 46 |
| Cortex            |     7-0-17 |               1-2-21 |                      104 / 33 |                      18 / 78 |

- **Draws are what is missing for the exit gate.** 30 of 48 starts reached
  45:00. In 16 of them no enemy commander died.
- **Every win included a push.** It pushed in 43 of 48 starts, first at 21:00
  in the median, and won 17 of those 43.
- **It leads on standing metal** with 99% of BARb's at 10:00, 121% at 20:00
  and 159% at 30:00. The baseline had 97%, 110% and 119%.
- **It still loses more army than it destroys**: 0.66 enemy army metal per
  metal lost over whole games, 0.70 without scouts. The baseline had 0.54 and
  0.57.
- **Rosetta is the weakest map.** It lost 50 commanders there, against 17 on
  All That Glitters and 11 on Supreme Isthmus.

Each of the seeds 601-604 covered both slots and both faction orders on all
three maps, under default human limits with commander victory and a cap of
45:00. Both games of a start ran on the same host. All 384 teams of each
version kept within the governor's limits. The network was chosen after 12
other starts, where it won 7, so quote the 17 of 48.

The shipped files differ from the ones that played in two ways that do not
change play on these maps. The policy file lacks the debug text of its export,
and gives the same outputs bit for bit on 64 decisions. The library now leaves
the army to BARb where the general cannot play.

`eval scoreboard` counts every commander that died, also one that joined a
side after the start. It gives 195 killed and 78 lost for `army_general_v5`,
and 59 and 125 for the baseline.

### Phase 3 against BARbLimited

**The general `army_general_v4` passed the first milestone at the second
attempt.** It won 33 of 48 starts, 68.8%. The 95% Wilson interval, the range
the true win rate likely lies in, is 54.7% to 80.1%. The
[roadmap](../../README.md#roadmap) requires at least 50% with the lower end
above 40%.

In the same batch, the general before it (`army_general_v3_scouts`) won 24 of
48, 50.0% (36.4%-63.6%), as it had in the first attempt, which failed.
`army_general_v4` was the best of three generals in a screen of 24 starts on
seeds 101-102. The confirmation used fresh seeds 105-108.

These results belong to the controller and weights that played those games.
The controller now discards stale enemy readings when sight breaks and waits
for the frame of a teammate's ping. The frozen weights still reflect the
[original training examples](../research/learned-retreat.md#train-with-the-same-games-and-settings).

| Map               | `v4` W-L-D | `v4` wins | `v3_scouts` wins |
| ----------------- | ---------- | --------: | ---------------: |
| All maps          | 33-0-15    |     68.8% |            50.0% |
| All That Glitters | 16-0-0     |     16/16 |            15/16 |
| Rosetta           | 13-0-3     |     13/16 |             9/16 |
| Supreme Isthmus   | 4-0-12     |      4/16 |             0/16 |

What the wins hide: of the 8 enemy commanders in each start, `v4` killed 315
of 384 against 293 for the earlier general. The difference per start, +0.46,
has a 95% interval from -0.31 to +1.21 that resamples whole starts, so more
commanders killed is not shown. Supreme Isthmus still ends mostly in draws. In
a screen of 8 starts there, `v4` killed fewer commanders than main's general;
on the fresh seeds it killed 74 of 128 against 69.

Each seed covered both slots and both faction orders on all three maps. Both
sides played under default human limits with commander victory. Every draw at
45:00 counts as a non-win. Reason8 used `army_control=general`, learned
retreat at 0.80, zero tilt and the `neural_policy_v4_attention_stage2_opt1_v4`
builder policy.

`army_general_v4` reads
[what else the team knew](army-general-file.md#format-3) besides its units. It
is not told where the army's units are already going, the destinations of the
player's own last orders (`own_heading`). In a game those are the model's own
orders, so a model that leans on them can repeat itself. In the screen, the
version without that input won 14 of 24 starts and the one with it 11, too few
games to call a difference.

**The general sometimes knew an enemy's type that a player would not.** The
library kept a mobile enemy's type for up to two minutes after losing it. A
unit found again on radar in that time and lost again was remembered with the
type seen before, where a player knows only that an unknown blip was there. In
these 48 games, 15.1% of the remembered mobile enemy rows it read carried such
a type (10.4% on All That Glitters, 15.9% on Rosetta and 17.6% on Supreme
Isthmus), and 8.6% of all the mobile enemy rows.

**In another case it knew less.** The game keeps a unit's type on radar while
contact is unbroken since it was last in sight. The general left those rows
untyped, 41% of the radar-only mobile rows it read. The players' games it
learned from have the same kind of gap (13.1% of remembered mobile rows in 24
of them), so it played on the inputs it was trained on. The milestone stays
passed with this noted.

All 384 teams of each version kept within the governor's limits. On Fractal
and Ryzen, `v4` made 5 builder decisions and 1 placement over 50 ms, and one
retreat check of 2.8 s. The earlier general made 2 builder decisions over 50
ms and one retreat check of 863 ms.

What stalled those two checks is not known. Three more games of the start with
the 2.8 s check, played with the final build and without the input logs, had
no check over 50 ms. In the one that timed every check, none took more than
1.6 ms, and the time grew with the units rated and around them as the work
does. A check over 50 ms now writes the time of each part to the event file.

On the MacBook VM, which runs x86 code under Rosetta, 81 of `v4`'s placements
took more than 50 ms (at most 154 ms) against 3 of the earlier general's. Its
network is larger (128 by 10 blocks against 64 by 6).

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

## Phase 2 production

The question was whether the player can supply the army on three maps while
BARb directs it. The [roadmap](../../README.md#roadmap) sets the thresholds.
Compare one build against stock BARb under the usual player limits. Play both
map halves with Armada and Cortex in both assignments on Supreme Isthmus, All
That Glitters and Rosetta.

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

### Verification on the v4 economy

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

## The Phase 1 policy against BARb

In the 20-game confirmation against stock BARb (`Supreme Isthmus v2.1`,
`seeds 11–20`, 20.5 minutes, default options: human-like limits on and
16-order batch cap), the policy that shipped then
(`neural_policy_v4_attention_stage2_opt1_v4`) cleared all four Phase 1 exit
gates. BARb commanded the army. The policy that ships now has not repeated
this test. It was judged in [full games](#phase-3-against-stock-barb):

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
`neural_policy_v4_attention_stage2_opt1_v4` shipped because it cleared all
four exit gates cleanly.

On held-out human replays (`policy_samples_v4`, 285 games, 1,107,569 steps),
this policy guesses 68.2% of players' orders, with a log-loss of 0.984. That
is 0.6 points below the policy it was fine-tuned from (68.8%, 0.965), yet it
builds 74 points more metal by 20:00 in live games.
[Replay scores](../results.md#the-shipped-policy-policy_v2-whole-games) and
the [comparison between trainings](../research/policy-on-whole-games.md) give
the details.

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

`reason8 eval openings` compares the units finished by the bot and by people
at the same start position and faction, up to first contact or eight minutes.
Consecutive units of the same type count as one step. A simple program (a
*linear classifier*) learns to tell the two apart. An accuracy near 50% means
that it cannot.
[ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md) sets
the criterion.

All players of one game stay on the same side of the split between learning
and testing (5-fold cross-validation grouped by game). The 95% ranges come
from resampling the held-out games.

By default the human side comes from `data/state`, the 10-minute re-simulated
games of the `openings_v2` test split. They cover twice as many test games as
`data/state-v8`, which `--state-dir data/state-v8` uses instead.
`--compare orders` compares the orders given rather than the units finished.

On the 20-game Supreme Isthmus confirmation run
(`neural_policy_v4_attention_stage2_opt1_v4`, 160 bot openings versus 160
matched human openings from `data/state`), the Phase 1 policy is 15.4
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

## Running it

[`workflows.md`](workflows.md#paired-evaluation-games) has the commands: quick
screens, 20-game comparisons and full games. The notes here say what the
options change.

- `--ai-option KEY=VALUE` gives the evaluated AI an option of its
  `AIOptions.lua` in both games of a seed. The command stops before any game
  when the installed AI's menu has no such option or does not offer the value,
  since the engine would accept it and the AI would play something else.
  `KEY=` gives a text option an empty value instead of its default.
- `--threads N` lets each engine simulate with N threads instead of 1. A
  folder resumes only with the number it was played with, and
  `eval scoreboard` refuses runs that differ in it. When it saves time:
  [threads per engine](machines.md#threads-per-engine).
- To measure decisions with the limits off, set `reaction_delays=off`,
  `command_budget=off` and `batch_cap=1`.
- The games turn on `log_inputs`, so that `bot check --state` can compare the
  logged inputs with the state. `--ai-option log_inputs=off` plays as a lobby
  game logs.
- For an A/A test, the same AI on both sides, use `--ai BARb` and a separate
  output folder.

### Governor and APM health

Run `uv run reason8 eval diagnose PATH` on saved games. The governor limits
how quickly the player can give orders. Check both the opening and the late
waits. A quiet opening can hide a congested finish in the overall average.
With `--baseline PATH`, the report shows both runs and flags the candidate.

- **Below 22 actions per minute (APM) at 0-10m** means the player used less
  than about 60% of the human opening rate. The check needs a full opening.
- **At least 25% of commands deferred from 20m onward** indicates frequent
  queueing. **At least 25% of late seat-minutes with a wait of three seconds
  or more** indicates recurring long stalls. A quarter separates the two
  periods in the saved-game audit. At 10-20m, 20% of commands waited and 22%
  of seat-minutes had a long stall. At 20-45m those shares reached 31% and
  40%. The report skips late checks on short screens.
- **Any seat failing governor accounting or a rolling cap** breaks the live
  limits. In `defer` mode the report checks the original action frames,
  including setup, with the same checks as `bot check`. The share at 60 APM
  shows sustained pressure near the five-minute refill rate of 62.6 per
  minute. The rolling minute cap is 68.

One seat-minute covers one Reason8 player for one game minute. APM and the 60
APM share use whole minutes, including idle ones, without frame -1 setup. The
phase table pools those minutes. The whole-game comparison gives each seat
equal weight. The human skill 30-40 means come from recounting the
[180 cap-study games](../research/apm.md#the-caps-of-the-budget) without
upkeep or setup. The means are 36.6 APM at 0-10m, 40.0 at 10-20m, 38.1 at
20-30m, 38.3 at 30-45m, 38.1 across 20-45m and 38.2 per player-game. The cap
study's 35.6 is a median.

Command and wait counts include partial minutes before game end. A one-second
wait spans 30 frames, about one action's refill at sustained load. Three
seconds spans several such opportunities. Each row counts once at each
threshold its longest wait reaches. The governor counts submissions and
deferrals when the player gives an order. It counts waits when it sends one.

**Seen** gives each recipient class's share of submissions. **Deferred** gives
the share within that class that entered the queue. An order can cross a
minute boundary or disappear before dispatch. The governor records delay by
class but counts delayed sends only across all classes. The report therefore
shows a range for each class's mean wait among delayed sends and an exact
combined mean. **Solo** counts nonempty army gestures that gave an order to
one unit. A gesture can share a charge with another gesture.

**Late retreats** compare starts with and without budget for one more paid
action before the first charge on that frame. The report uses the played risk
threshold and logged health below 98%, the return boundary. It requires the
counts of ratings and starts to match each seat's totals. A repeat can be free
and other orders can spend budget on the same frame. A shortage alone cannot
establish that the unit missed its move or died waiting.

If a game lacks Reason8 event files, the report keeps its state metrics and
marks its models and settings unverified. Missing governor minutes or invalid
recipient breakdowns leave gaps in the corresponding tables. Coverage notes
identify the gaps. The economy screen still requires event files.

### Fast authentic-clock economy screen

Use `eval screen-eco` before a full benchmark to catch builder, factory, and
macro regressions from frame 0 without a synthetic clock reset:

```sh
# Print the exact planned starts, clocks and calibrated gate thresholds
uv run reason8 eval screen-eco --dry-run

# Run all three fail-fast stages (5m -> 10m -> 20m) locally (default --seed 671)
uv run reason8 eval screen-eco --engine-dir data/bar/engine-variants/candidate \
    --game "Beyond All Reason test-32018-ad135b9" --out data/eval/screen-candidate

# Confirm a borderline Stage 2 or Stage 3 failure on a second seed
uv run reason8 eval screen-eco --seed 672 --engine-dir data/bar/engine-variants/candidate \
    --game "Beyond All Reason test-32018-ad135b9" --out data/eval/screen-candidate-s672

# Re-score saved stage directories against a baseline screen
uv run reason8 eval screen-eco --score-only --out data/eval/screen-candidate \
    --baseline data/eval/screen-baseline --json data/eval/screen-candidate/screen.json
```

The screen runs up to eight 8v8 games across three stages on `--seed` (default
`671`), saving each stage in its own folder (`5m/`, `10m/`, `20m/`) with a
`benchmark.json` plan so every stage is also readable by `eval diagnose` and
`eval scoreboard`. Estimated wall times below assume the 56 GB host at
`--jobs 3` (Stages 1-2) and `--jobs 2` (Stage 3, median 422 s per 20.5m game;
\~8-11 min total across all three stages):

- **Stage 1 (`5m`, 5.5 game min, 3 starts, ~1.5 min):** All That Glitters
  sides `a` (Armada) and `b` (Cortex) plus Rosetta side `a` (Armada). Checks
  early T1 factory idle time, seats without a factory by 5:00 (pooled average
  with per-start counts), 5:00 fighting army and pooled ratio vs opponent, and
  5:00 Build Power per Metal/s.
- **Stage 2 (`10m`, 10.5 game min, 3 starts, ~3 min):** All That Glitters
  (`06`), Rosetta (`01`), and Supreme Isthmus (`02`), all Armada. Checks 10:00
  fighting army and army share, first Tier 2 factory timing, 10:00 Build Power
  per Metal/s, and whole-game metal overflow.
- **Stage 3 (`20m`, 20.5 game min, 2 starts, ~7 min):** All That Glitters
  (`06`) and Rosetta (`01`), both Armada. Checks 10-20m empty Tier 2+ factory
  time overall and on the Glitters Tech seat (strictly within
  `[18000, 36000)`), 20:00 fighting army and share, first Tier 2 extractor
  timing, advisory first Fusion timing, 20:00 Build Power per Metal/s, and
  metal overflow.

Every stage enforces hard health gates (`0` broken, crashed, desynced,
wrong-clock, non-16-player, or missing starts; complete per-team `release` and
governor accounting with defer windows under `command_budget=defer` or
`count`; no failed army-controller notices; and `<= 50 ms` unrounded worst
decision latency) and validates cross-stage build identity. All three stages
verify full 8-seat sampling cadence and deduplication in
`state.resources.parquet`; `state.team_stats.parquet` is checked at `10m` and
`20m` only (for metal overflow). Missing or corrupt telemetry fails closed
rather than passing silently. Unknown event kinds from newer candidate
libraries are reported as warnings without hiding economy gates.

The screen shares measurement definitions with `eval diagnose` but applies
separate v4/BARb regression thresholds tuned for 2-3 game screening stages.
Stage 2 and Stage 3 army floors (`13.5k` / `17%` at 10:00 and `38.0k` / `20%`
at 20:00) are Shipped v4 regression floors that most human 8v8 sides miss
(human 10:00 mean `12.9k` and P75 share `16.6%`; human 20:00 P75 share
`18.8%`), and Fusion is advisory because 2-start variance can miss 20.5m. On
the four calibration seeds (`671-674`), all three stages have a `0/4`
in-sample false-alarm rate on Shipped v4 while catching v5.2 macro regressions
on 3/4 seeds in Stage 1, 4/4 in Stage 2 and 3/4 in Stage 3; across arbitrary
mixed-start combinations the whole-screen false-alarm rate is roughly 19-27%,
so confirm any borderline single-seed Stage 2 or Stage 3 failure with a second
seed (`--seed 672`) or Tier 3. Advisory diagnostic red flags from
`eval diagnose` are filtered to windows covered by the stage and do not
override the stage verdict.

Build Power per Metal/s counts every standing unit that can build or assist.
It leaves out factories and resurrection units, such as Graverobbers, which
cannot build. A side far above the human values has more builders than its
income can feed.

| time  | human mean (P25-P75) | Stock BARb | Shipped v4 | screen ceiling | `eval diagnose` ceiling |
| ----- | -------------------- | ---------- | ---------- | -------------- | ----------------------- |
| 5:00  | not measured         | 43.7       | 43.1       | 50             | none                    |
| 10:00 | 41.6 (35.2-47.1)     | 59.6       | 52.9       | 65             | none                    |
| 20:00 | 49.1 (44.4-54.4)     | 57.5       | 58.4       | 70             | 70                      |
| 30:00 | 53.6 (48.3-58.7)     | 53.6       | 81.4       | none           | 75                      |

The bots' values are means over the 24 full games v4 and BARb played against
each other on the three maps. The two `eval diagnose` ceilings sit just above
the highest human side (68.4 at 20:00 and 74.5 at 30:00).

By default `--fail-fast` stops before launching later stages after a stage
fails (`--no-fail-fast` runs all selected stages; `--stage {5m,10m,20m,all}`
selects one stage or all). Live runs preflight all selected stage directories
and any `--baseline` contents before launching Stage 1, require a fresh
`--out` directory unless `--resume` is passed (which verifies and reuses
matching saved starts without re-checking exports), reject `event_file=off`,
and enforce a 6.5 GB per-engine memory reservation (130 s settle window) on
top of `--free-memory`. During scoring, baseline faults never fail the
candidate verdict or trigger `--fail-fast`; instead they are reported as
comparison unavailable (`baseline_errors`). Played Reason8 AI options are
printed in every report. When all gates pass with ADR 0004 limits relaxed
(`command_budget` set to `off` or `count`, or `reaction_delays=off`), the
report emits `PASS (limits off)` and exits with code 1 so automated checks
only see exit code 0 on compliant runs.

### Matched benchmarks

Use `eval benchmark` to play both slots with both faction orders. One seed on
all three maps gives 12 starts. For 48, use `--seeds 111-114`. As in
`eval games`, a single number is a count starting at 1. To select just seed
111, use `111-111`.

```sh
uv run reason8 eval benchmark --dry-run --host orb --host ryzen --priority normal \
    --engine-dir data/bar/engine-variants/reason8 \
    --game "Beyond All Reason test-32018-ad135b9" \
    --maps all --seeds 111-111 --opponent BARb --full-game --minutes 45 \
    --out data/eval/candidate
```

Install the same game and maps on every host first, and set `REASON8_BAR_DIR`
in each host's `environment` in `hosts.toml` (otherwise workers default to
`$REASON8_DATA_DIR/bar`). On each host that plays games, run
`uv run reason8 maps fetch` once for the recommended start positions.

The dry run reads the local files and prints the plan with the exact queue
commands. Remove `--dry-run` to submit the current commit. Repeat `--host` to
let any of those hosts pull games from the shared queue. Unless
`--host-engine-dir` is given, each job uses `--stage-verified` to hash the
entire `--engine-dir` tree, sync it to a content-hashed folder under the
host's data folder (`data_directory` / `REASON8_DATA_DIR`), and publish it
atomically so concurrent games share it safely; keep the source engine tree
unchanged on Fractal until all games in the benchmark have finished —
including not launching local games from that same engine folder, which can
write files such as `springsettings.cfg` and change the digest (every attempt
hashes the source before checking the host's marker, so stage from a frozen
copy if you plan to reuse or rebuild the source folder). Pass
`--host-data-dir` or `--host-engine-dir` only to override a host's
`REASON8_BAR_DIR` or reuse a pre-installed engine folder (explicit relative
`--host-engine-dir` paths resolve from the worker's working directory as
before). The queue runs one game per job with 8 GB and one thread more than
`--threads`. Before play, the worker verifies the headless executable,
selected AI folders, game package, map, and state widget against the plan, and
the dispatcher collects each result under the same relative path in the data
directory. Choose a fresh `--out` there. A game that failed moves to `failed/`
beside `raw/`, and the job's next attempt plays it again.

For local games, omit `--host` and both `--host-*-dir` flags. They run one at
a time. After a stop or a failed game, repeat the command: it goes on with the
games that are missing.

A benchmark needs an installed army general, and so does its scoreboard. The
defaults are those of such a build: army control by the general, learned
retreats at 0.50, team pings, deferred commands and reaction delays. A
benchmark also logs the models' inputs (`log_inputs=on`). When the installed
general has no trees for the learned retreat, it is off. Repeat
`--ai-option KEY=VALUE` to override them. For a fixed duration, omit
`--full-game` and set `--minutes`. Timing and victory rules follow
`eval games`.

```sh
uv run reason8 eval scoreboard data/eval/candidate \
    --baseline data/eval/base --jobs 2 --json scores.json
```

Scoring needs the replay parser (`tools/fetch-parser.sh`) and the matching
game package (`--data-dir`, by default the data directory's `bar/`). The
command prints Markdown. With `--json FILE` it also saves JSON, with the
command and commit that made it for `bot promote --benchmark`. With `--json`
alone it prints only JSON. Omit `--baseline` for one run.

Point the scorer at the folder with `benchmark.json`. It refuses missing or
duplicate starts, failed games and mixed builds. For older archives without a
plan, select the folder containing one arm's results. Only a plan can detect a
missing start in the candidate. A larger baseline contributes only starts
matching the candidate's maps, seeds, AI slots and factions. The engine, game,
maps, opponent and game settings must match across arms.

A run with the army general in command needs a plan that records what the
general's manifest says. A run without a plan, or with a plan from a version
that did not record it, is refused unless it named its retreat cut or turned
the retreat off. If its library still had the option `clamp_game_time`, it
must also have asked for `clamp_game_time=off`. This holds for a baseline too.

The scorer checks every replay, two at a time unless `--jobs` says otherwise.
It compares the policy, the general's network and the general's manifest that
every Reason8 team's log names with the installed files recorded for the game,
and runs `bot check` with a 50 ms limit. The report lists the installed hashes
and, apart from them, the hashes that all teams of all games loaded, which are
the models the games played.

It also reads each Reason8 team's log for what the team played with: its AI
options, the command budget, who commanded the army, the policy's skill, batch
cap and input logging, the army model's reaction delays, and the general's
exploration and retreat cut. It compares the cut with the one asked for, or
else with the manifest's, as the benchmark's plan recorded the manifest. For a
library that still had `clamp_game_time`, it also compares the general's clock
with what the option and the manifest ask for. For a newer one it refuses a
manifest with a `last_frame`, which such a library does not play. It refuses a
run where a team differs from what its game asked for, or where two teams or
two games differ from each other. The report lists what was asked (`options`)
apart from what was played (`settings`).

The scorer reads a log as `bot check` does and refuses what the check would
leave out: a line that is no record with a whole header or is of a newer
schema version, and a file that does not name Reason8. It also refuses a team
that wrote a record twice where it writes one at most, such as a total of the
game or of a minute. `bot check` fails a game with such a repeat, or with
action frames that do not match what their minute counted.

A game's saved options name what it asked for. Where they leave an option out,
the scorer asks for every limit on, the army general in command, no
exploration and no input logging.

The scorer returns a failure status when any check fails. It keeps the results
in `scoreboard-checks/` in the data directory and reuses them while the
replay, the logs and the checker stay the same. `--cache DIR` puts them
elsewhere.

Read the scoreboard as follows.

- Wins use every start, including draws at the cap. The 95% Wilson interval
  shows the uncertainty in the win rate. Each minute includes only games that
  reached it. End includes all games.
- Standing compares the sides' total surviving finished metal. Trade compares
  enemy metal lost with ours, excluding reclaims and unfinished units.
  Commander counts show our losses first, then theirs.
- For ground and naval fighters, `army_dmg` compares damage dealt with damage
  taken, valued in metal. `own_bars` divides damage taken by our lost fighter
  metal. `own_healed` compares observed health regained with health lost,
  weighted by metal. Hits between samples can hide healing. All three leave
  out scouts.
- `army_kill` compares the fighter and ground scout metal they lost with ours.
  Armada loses far more scouts than Cortex, so a ratio without them favours
  Armada. Aircraft and commanders are not counted, nor are units that cannot
  hurt others, such as naval jammers and interceptor-only antinuke ships.
- `mex20` gives each game equal weight through the geometric mean of our
  extractor count divided by theirs at 20:00. The two counts alongside it are
  totals. The benchmark floors ratio denominators at one.
- Production counts completions. Gantries also show model choices, orders
  placed and construction starts. T2 economy metal includes fusions, advanced
  fusions, second-tier geothermal plants and advanced converters, with their
  underwater versions and Armada's cloakable fusion. The geothermal plants
  include the safe one (`armgmm`) and the armed ones (`corbhmth`,
  `legrampart`). Metal per game after 20:00 includes zeros for early endings.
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

A game counts only when its export ends as a game can. The rules may end it at
or before the time cap, with one winner, a shared victory or none, and such a
victory counts on the cap's own frame too. A game that the cap itself cuts off
has no winner. A shutdown before the cap, a missing end record, a winner that
did not play or an engine that stopped short of the exported end make the game
failed, and `result.json` says why (`end_problem`). So does an end record that
the widget cannot write: a second one, one without whole numbers for its frame
and winners, or one that names a winner twice. A damaged line of the state
does too, unless it is a last line that was cut off. Such a state file is not
converted into tables.

A resumed run and `eval scoreboard` read each saved game's end record again,
up to eight games at once: from the raw state file and from the `game` table
converted from it, whichever are there. They refuse a game that has neither,
or whose end record in one is unreadable or differs from `result.json`. The
other tables are not checked. Deleting the raw state file is fine while the
`game` table remains.

If inputs differ, a saved game fails that check, or a nonempty game folder
lacks a verifiable result, the command stops and leaves the folder intact.
Choose a fresh output directory for a changed run. Move an unfinished game
aside to replay just that game.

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
  first ally team and the opponent (`--opponent`, stock BARb) the second. In
  game `b` they swap. So each AI plays every position once per seed with the
  same faction, and a seed gives 16 pairs of teams on the same spot.
: Neither BARb nor the bot plays a seed the same way twice, so the games of a
  seed are no more alike than any two
  ([Telling runs apart](#telling-runs-apart)). Two runs are compared by their
  games' means.

Measures
: The host spectates with the state export widget. It records every team's
  resources and units every 5 game seconds and every hit between the sides
  (`reason8 headless run --snapshots`).
: At a fixed minute, the harness takes the metal and energy income, the cost
  of the finished units still standing (`built_metal`, `built_energy`) and
  their count, from the last snapshot at or before that time.
: It takes the same measures at the end of each team's opening: its first
  contact, when the enemy first hits a unit other than a scout
  ([ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)),
  or 8 minutes.

Report
: For each measure, the evaluated AI's share of the opponent's, where 100% is
  equal. It is a geometric mean with a 95% Student's *t* interval over the
  games, which are independent draws and not paired by seed.
: Compare the two runs' built-metal shares at 10:00 and 20:00. The change must
  be at least as good at both times. `--at-seconds` (repeatable) gives other
  times.
: Runs on several maps add a table by map. Games played to a victory add the
  win rate, over all games and among decisive ones, and the median duration.

Economy at first contact
: Reported for information only, since the two sides get different amounts of
  time. In a test of 60 games the bot had 103.4% of BARb's built metal at
  first contact and 92-93% at fixed minutes from 3:00 to 7:00: its median
  contact came at 4:13, BARb's at 3:21.

## Telling runs apart

**Summary.** Two runs of 10 games of the same setup differ at 20:00 by as much
as any army change measured (50% and 32% of BARb's built metal), because games
of one seed do not repeat: BARb and the bot part within seconds whatever the
seed, so seeds are no pairs and every game is an independent draw. The fights
at the bot's threats and the economy at 10:00 tell runs apart with 10 to 20
games where built metal at 20:00 needs 40 or more
([`measuring-fights.md`](../research/measuring-fights.md)).

`reason8 eval fights RUN [OTHER]` measures what happened at every threat to
the bot's teams, whether the army model is on or off. For each threat it
takes:

- the value the team lost, and the value its whole side lost and killed,
  within 1,000 map units, from its first event to 30 s after its last;
- the structures and extractors lost;
- the enemy army in sight that died or left in those 30 s;
- the value of own fighters that came within 30 s;
- with the army model, whether and how soon it sent units, and which it took
  from BARb.

The share destroyed that was the enemy's compares the two sides: what the
bot's side killed at the threats, divided by what both sides lost there. The
value, structures and extractors lost per threat are the threatened team's
own.

Per game it averages these over the threats and adds economy measures: built
metal at 4:00, 10:00, 15:00 and 20:00, fighters' value at 10:00, value lost at
home by 10:00, extractors standing and the land army's time on the enemy's
side.

With one run it prints each measure with a 95% interval. With two it prints
each difference with Welch's 95% interval, which allows the runs to vary by
different amounts. It also prints the smallest difference that 10, 20 and 40
games a run would find (95% confidence, 80% power). `--out` writes the tables
behind it.

For a null test, play the same setup twice into separate run folders and pass
those folders to `reason8 eval fights`. Over 6 such pairs and 18 measures, 7
of 108 differences left out zero (1 in 20 expected). The table gives the
smallest differences those runs could detect with the army model off.

**The first row rests on less.** The share destroyed that was the enemy's was
redefined after those tests and measured again on the 30 games still kept,
with one null pair instead of six. That pair did not differ
([details](../research/measuring-fights.md#every-measure-under-the-null-test)).

| measure, per game                    | found with 10 games | 20 games | 40 games |
| ------------------------------------ | ------------------- | -------- | -------- |
| share destroyed that was the enemy's | 20%                 | 14%      | 10%      |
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

## Comparing under the same limits

Build `BARbLimited` with `reason8 bot build --limits-only` and pass
`--opponent BARbLimited` to `reason8 eval games` to apply the human-like
limits to both sides. An early comparison with the opening-table bot found
that applying the human-like limits to BARb itself cost about 12% of its built
metal at 4:00 (4,280 versus 4,876). That is the reason for the matched
comparison in [ADR 0004](../decisions/0004-play-under-human-like-limits.md).

## Scripted scenarios

**Summary.** Short games from fixed situations show what the army does there.
The shipped army general knows only games of eight a side on three maps, so
`layout` defaults to `"8v8"`, placing all 16 teams at the map's recommended
8v8 start spots with `Reason8` on the active seat(s) (`[bot]` or multi-seat
`[[bots]]`) and passive `NullAI` with zero units on the remaining seats so
`army_control=general` loads unmodified. Legacy 1v1 scenarios set
`layout = "1v1"` explicitly, still fail under `army_control=general`, and need
`--ai-option army_control=barb` or `army_control=threats`. Running an `8v8`
scenario requires cached 8v8 map metadata (`data/maps-metadata/`, fetched by
`reason8 maps fetch` and read through `team_game_layout`). When `seat` is set
in an `8v8` scenario, that seat's recommended 8v8 start spot sets
`StartPosX`/`StartPosZ`; when `seat` is omitted, the runner reserves explicit
seats first, derives bot and enemy ally teams, and assigns the nearest
remaining compatible 8v8 start spot from `start`.

Until the bot acts, a game repeats to a tenth of a second. What the bot then
does differs from game to game whatever the seed, so two builds are compared
like two runs. With 10 games each, the smallest differences found in the
legacy calibration are 0.8 of the 4 extractors of the raid, 2 to 6 fighters,
and half of the commander's health. Whether the commander lives is too coarse
for 10 games.

Scenarios are checks to run next to the paired games, which still judge a
change
([ADR 0019](../decisions/0019-check-fixed-situations-with-scripted-scenarios.md)).

`reason8 eval scenario NAME` plays the scenario of
`reason8/evaluation/scenarios/NAME.toml`, 10 games by default (parallelized
with `--jobs N`), and measures each from its state export and the bot's event
file ([`event-file.md`](event-file.md)). `all` plays every matching scenario
of the repo into its own folder under `--out`; pass `--layout 8v8`,
`--layout 1v1`, or `--layout all` to choose layouts explicitly (when omitted,
`all` selects `8v8` if `army_control=general` is passed via `--ai-option` or
is the installed AI's default in `AIOptions.lua`, else all scenarios). The
runner validates unit types, seats, and AI options for every selected scenario
before launching the first game. `reason8 eval scenario-compare` compares two
folders, and `reason8 eval scenario-from-state` writes a scenario from a game
the bot played ([workflow](workflows.md#scripted-scenarios)).

- **The situation comes from the game's own scenario support.** The gadget
  "Scenario Loadout" places the units listed in the mod option
  `scenariooptions` of the start script (unit type, place, team) before the
  first frame, in place of the commanders, as it does for the game's
  single-player scenarios. Each active bot team gets its base that way and
  plays it through the engine's interface for AIs as in any game: it is told
  of its units, finds its start position among the map's and sees the enemy by
  sight and radar only. Legacy `"1v1"` scenarios run one bot team against one
  scripted team; `"8v8"` scenarios run one (`[bot]`) or more (`[[bots]]`)
  active bot teams against one scripted enemy team, with passive zero-unit
  `NullAI` filling unused 8v8 seats. Single-seat `8v8` drills set
  `share_builders = "off"` in `[ai_options]` so empty passive seats do not
  trigger tech-role handovers.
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
- **A game counts only when its records show that the army controller asked
  for played.** With `event_file=off` the engine log cannot show a general, so
  such a game fails. A game saved before this check is checked when it is
  resumed or compared, which needs its `run/` folder.
- **Not used:** the game's Mission API can spawn units and give orders from a
  mission file, but loads that file through the game's file system, so a
  mission of ours would have to be packed into an archive the game loads;
  stock BARb given the enemy's units decides for itself where they go.
- **A scenario is a file**: the map, the game time, optional `layout` and
  `[ai_options]`, each team's faction, optional 8v8 `seat`, start point and
  units with their places, and the enemy's orders. The legacy raid's file,
  shortened:

```toml
description = "A raid on the bot's outlying extractors from the north-east"
map = "Supreme Isthmus v2.1"
minutes = 5
layout = "1v1"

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
  `reason8 eval scenario-from-state` writes the scenario from the state file
  of a game between AIs: every finished unit a team has at a minute, in its
  place (using both position lines and 5-second snapshots up to that minute).
  By default it writes `"8v8"` scenarios preserving the map's 8v8 seat indices
  (pass `--enemy-seat` to override the enemy slot, repeat `--extra-team` to
  include additional allied bot seats under `[[bots]]`, or pass `--layout 1v1`
  for legacy single-seat drills). The enemy gets the oldest fighters of the
  opposing teams, until they are worth what the selected bot teams' own
  fighters are.
- **What it leaves out:** the units' health, units under construction, the
  stock of metal and energy, wrecks, and any allies not selected with
  `--extra-team` (all allies in `"1v1"` layout). It refuses the state of a
  replay, since a scenario file is committed and nothing of players' games
  goes into one.

The three legacy 1v1 scenarios (`layout = "1v1"`), all at the front position
P5 of Supreme Isthmus, the bot as Armada against Cortex units:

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

The six 8v8 general drills (using the default `"8v8"` layout), all runnable
with shipped `army_control=general`:

`raid_land_extractors`
: Rosetta front (`P4`, seat 3) at 10:00 defending four outlying extractors
  against 10 fast Cortex raiders (`6 corak`, `4 corgator`) from the east
  flank. 5 minutes.

`skirmish_front_chokepoint`
: Rosetta front (`P3`, seat 2) at 10:00 with T1 and T2 bot labs meeting an
  equal-value Cortex T1/T2 combat group down the front lane. 5 minutes.

`raid_sea_coastline`
: Supreme Isthmus sea seat (`P8`, seat 7) at 14:00 with shipyard, 13 coastal
  tidals and fleet defending against six Cortex ships (`3 corpship`,
  `3 corroy`). 5 minutes.

`raid_air_backline`
: All That Glitters two-seat drill (`P2` Air seat 1 and `P3` Tech seat 2) at
  12:00 defending backline factories against eight Cortex bombers (`corshad`)
  and six fighters (`corveng`) starting out of sight and radar range. 5
  minutes.

`commander_under_fire_budget`
: 8v8 version of `commander_in_danger` on Supreme Isthmus (`P5`, seat 4) with
  `command_budget = "defer"`. 4 minutes.

`closing_push_20m`
: All That Glitters front (`P13`, seat 12) at 20:00 with a 2× army lead
  pushing a defended enemy commander (`P8`, seat 7) 2,500 map units away. 6
  minutes.

The printed summary opens with the scenario duration and starting fighting
army, builder build power, extractors, and enemy force (including whether the
enemy has a commander), followed by:

- **`Health checks:`** covering hard runtime health (`governor_ok` requiring
  full `defer` window passes across every completed game and `max_decision_ms`
  staying at or below 50 ms across every completed game). It never prints
  `all clear` when any game failed, when either check has partial coverage, or
  when command-budget limits were not enforced.
- **`Outcome:`** summarizing objective results (extractors lost vs start, bot
  commander survival or loss, enemy commander kills when present, fighter
  trade %, and fighting army start to end metal).

Every row shows explicit `unit` and `guide` columns. Inactive legacy
threat-model rows are omitted when the threat model did not fire;
`general_decisions` stays visible with `(event data incomplete)` whenever
`army_control=general` was requested and event coverage is broken.

The measures, per game:

`*_lost` and `lost_value`
: The bot's finished units the game destroyed, by kind (`extractors_lost`,
  `structures_lost`, `fighters_lost` for mobile non-builders, `builders_lost`,
  `commander_lost`), and their value (metal plus a sixtieth of energy). A unit
  that can neither build, assist nor resurrect is no builder, even where the
  engine lists it as one (spies, antinuke ships, the Webber). Lua script
  removals (`weapon = -21`) where a builder upgrades a T1 extractor to a T2
  extractor on the same spot are excluded from losses.

`extractors_end`, `extractors_mean`
: The bot's extractors standing at the end, and averaged over the game's time:
  those it had, less the ones lost, plus the ones it built.

`commander_health`
: The lowest sampled health percentage across bot commanders (floored by the
  exporter, so 0 means destroyed or under 1%).

`enemy_commander_lost`
: Count of enemy commanders destroyed.

`fighter_exchange_pct`, `army_arrived_30s`
: Enemy fighter metal killed divided by total combat fighter metal lost across
  the scenario (`50%` = even, `> 50%` = favorable trade), and net friendly
  fighter metal arriving within 1,000 map units of first opposing-team contact
  over the strictly bounded 30 s window (`None` if the game ends before 30 s
  elapse). Both use `is_combat_fighter` (armed mobile combat units including
  armed scouts and crawling bombs, excluding unarmed transports, radar,
  unarmed scouts, spies and interceptor-only antinukes). Unnamed deaths are
  attributed via a lightweight 30 s opposing-hit recency approximation, and
  detonated crawling or kamikaze bombs count as their own side's combat
  fighter loss.

`fighting_army_metal_end`, `build_power_per_metal_s`
: Surviving bot combat fighter metal at game end (`is_combat_fighter`), and
  standing eligible-builder build power (from post-processed header
  `loaded[].bp`, in `BP per metal/s`, reference `40-60` in 8v8) divided by
  final combined metal income per second (`None` when income is missing for
  any active seat or nonpositive).

`governor_ok`, `max_decision_ms`, `general_decisions`
: Whether every active bot seat enforced `command_budget=defer` within budget
  windows (`1` for passing `defer`, `0` for failed `defer` or mode mismatch,
  `None` when `command_budget` is `off` or `count`), the slowest logged
  builder, general, retreat, or legacy army decision (ms, including
  `general_minute.max_ms`), and the per-seat sum of army general decisions
  (`None` when event coverage is incomplete).

`enemy_killed`, `killed_value`, `damage_dealt`, `damage_taken`
: The enemy's units destroyed and their value; the damage each side's units
  did to the other's.

`metal_income`
: The bot's metal income at the end, per second.

`seen_s`, `first_hurt_s`, `first_loss_s`, `fighters_hit_s`
: The game second the bot first had an enemy unit in sight or on radar, the
  damage-window second the enemy first hit a unit of the bot (any hit), the
  game second the bot first lost a unit, and the damage-window second a bot
  mobile non-builder first hit an enemy unit.

`threats`, `answers`, `sends`, `units_sent`
: From the event file: the threats the library opened, the orders the army
  model gave (send, pull back, move in place), the sends among them and how
  many units the first send ordered. `first_threat_s`, `first_answer_s` and
  `first_send_s` give the second of the first of each.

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
- **Cost.** Earlier 1v1 measurements took 44 s (38 to 56, 31 s loading) and
  5.4 GB at most on a busy machine; single-game 8v8 drills run in roughly 21
  to 31 s and ~4.8–5.3 GB on an unloaded host (3 MB per game folder).
  `--jobs N` runs games in parallel while respecting `--free-memory` (default
  8 GB): 10 games of each of the six 8v8 drills (60 games) take an estimated
  5–8 minutes at `--jobs 6` (extrapolated from single-game timings), and 10
  games of the three legacy 1v1 scenarios (30 games) take about 4 minutes at
  `--jobs 6`.
- **Best for army, commander, and C++ checks — not builder macro screening.**
  Because "Scenario Loadout" spawns units at frame 0, synthetic mid-game
  scenarios reset `time_s = 0` and start with empty builder order history.
  That makes them well suited for army, commander retreat, and C++ execution
  checks, while short real 8v8 games (`eval games --minutes 5` for ~4–6 min
  opening/sea checks, `--minutes 10.5` for ~10 min Tier 2 macro checks) are
  preferred for screening builder policy changes.
- **Not covered:** active AI allies beyond the explicitly configured
  `[[bots]]` seats (remaining `8v8` seats are passive `NullAI`), full 8v8
  multi-front macro dynamics, Legion faction, and late-game builder macro
  timing.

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
