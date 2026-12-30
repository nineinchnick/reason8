# Ruled-out ideas and negative experiments

This log records ideas that were tested or measured and dropped, so future
work does not repeat them after the pinned Status issue is trimmed or scratch
folders are cleared. Check this page before proposing a new experiment or
opening an issue on a related symptom.

Keep each entry short: what was tested, the result that ruled it out, and what
change in evidence or setup would justify trying it again.

## Economy and tier-2 transition

Pausing tier-1 factories while building the first tier-2 factory
: *Tested:* A throwaway rule paused tier-1 factory orders in `tech` and
  `front/tech` seats while their first tier-2 factory was under construction
  (24 matched starts, 48 games to 15:30 across all three maps).
: *Result:* Cut tier-1 factory spend during the build by 65–76% and shortened
  `tech` build time from 103.3 s to 88.3 s, but `front/tech` stayed at 116.1 s
  and tier-2 extractors finished by 15:00 moved by only +0.08 per side (12.96
  to 13.04, 95% interval -3.34 to +3.50, p = 0.96).
: *Reopen if:* A different bottleneck keeps tier-2 factories stalled on metal
  after early metal income and tier-2 constructor counts are fixed.

Holding gifted tier-2 constructors until the giver finishes a first structure
: *Tested:* Modified the builder-sharing rule of
  [ADR 0021](../decisions/0021-share-second-tier-builders-and-pay-for-them.md)
  so the giver kept each new tier-2 constructor until its first ordered
  structure finished (24 matched starts, 48 games to 15:30; gifting right
  after the site started failed the 80% smoke gate because 15 of 19 unassisted
  frames decayed in 10–13 s).
: *Result:* 90.5% of gifted constructors finished a tier-2 extractor for the
  giver (vs 0.0% baseline), but holding each constructor for a median 100.3 s
  halved gifts to teammates by 10:00 (2.88 to 1.42) without increasing total
  tier-2 constructors (3.21 to 3.25). Giver tier-2 extractors at 10:00 moved
  only from 0.62 to 0.88 (threshold 1.50), and whole-side tier-2 extractors at
  15:00 moved by -0.88 (13.75 to 12.88, 95% interval -4.81 to +3.06).
: *Reopen if:* The giver produces far more tier-2 constructors than teammates
  need and still starves for its own extractors.

Camera-away filter to replace the 1,500-metal factory pause cap
: *Tested:* Measured 1.9M camera and cursor packets across 41 reference human
  replays (656 players) to check whether long human factory pauses happened
  because players were looking elsewhere.
: *Result:* The camera is away from a working factory 56–57% of the time and
  away from a pausing factory 60–61% of the time. Dropping pauses a player
  never looked at removes only 12% of tier-1 pause examples (0–15 min) and 9%
  of tier-2+ pause examples (10–30 min), and only 3% in tech seats.
: *Reopen if:* Selection or cursor-distance filtering is shown to separate
  unintentional stalls from deliberate pauses on a larger replay sample.

BAR default build-priority widget (low-priority factories)
: *Tested:* Set factories to low build priority on completion in two variants
  on the authentic economy screen: Variant 1 kept mobile constructors high,
  and Variant 2 matched BAR's default widget by setting only commanders high.
: *Result:* Variant 1 failed Stage 2 at 13.01k fighting army and 15.94% share
  at 10:00 (vs 14.77k and 18.52% for shipped `v4`). Variant 2 passed Stage 2
  (14.99k army) and cut 10–20 min metal stall from 59.2% to 40.0%, but doubled
  construction turrets by 20:00 (97 vs 48.5; 72.4 build power per metal/s) and
  failed Stage 3 at 37.78k army and 17.07% share (vs 44.07k and 23.37%).
: *Reopen if:* A builder policy that controls turret count still stalls tier-2
  extractors behind factory queues.

## Policy training and weights

Boosting `stay_idle` (2.3x) and repeating queues in `v5.2` factories
: *Tested:* Trained `v52_s2w_seed0` (2.3x boost on early factory `stay_idle`)
  and `v52_s2w_lowpause_seed0` (without the boost, plus repeating factory
  queues and strike-aircraft proximity inputs) on the authentic economy
  screen.
: *Result:* `v52_s2w_seed0` failed Stage 2 at 11.7k army at 10:00 (floor
  13.5k). `v52_s2w_lowpause_seed0` restored 10:00 army (13.61k, 18.59% share)
  and cut 5–10 min empty tier-1 factory time (20.58% to 11.91%), but never
  started a tier-2 factory on Glitters or Isthmus. Factory orders are only
  6.2% of commands and strike-aircraft proximity reacts too late for anti-air.
: *Reopen if:* Factory queue lengths and proactive anti-air are learned inside
  a unified player action loop rather than bolted onto `v4`.

Stage 2 tier-2 weight boosts on legacy `v4` (with and without equal map weights)
: *Tested:* Evaluated `v4_s2w_seed0` (restored tier-2 factory weights) and
  `v4_s2w_on_s1_mapbal_seed1` (same weights on an equal-map Stage 1 model)
  across 24 full 45-minute games each on Orb against stock BARb.
: *Result:* Both went 29.2% wins (7–2–15 and 7–1–16) against shipped `v4`'s
  41.7% (10–0–14), cut 20:00 fighting army by ~20% (40.1k and 39.2k vs 49.3k),
  and more than doubled total commander deaths (63 and 60 vs 28). Equal map
  weights raised Rosetta air-seat openings to 7/8 (vs 0/8 shipped on those
  starts), but that seat fielded only 1.3k army at 20:00 vs 8.4k shipped.
  Global Stage 2 multipliers also broke 0–10 min role specialization across
  tech, air, front and sea seats.
: *Reopen if:* Role-preserving training objectives replace global Stage 2
  class multipliers.

Own-game reinforcement learning to pick army units over resurrection bots
: *Tested:* Offline causal check using the bot's own logged random draws at
  tier-1 bot labs across full games to see whether choosing an army unit
  instead of a resurrection bot increased army metal five minutes later.
: *Result:* Whole-game effect was +57 army metal (95% interval -39 to +145).
  Before 10:00 it cost 131 metal earned over the next five minutes (-205 to
  -56), and after 10:00 the effect was +31 (-94 to +163), with three runs
  disagreeing (-26, +90, +163, p = 0.004). Confirming an effect of 31 would
  require roughly 2,600 games.
: *Reopen if:* Resurrection-bot overproduction persists after tier-2 economy
  and factory weights are fixed and shows a clear survival or win-rate cost.

Global Stage 2 anti-air reweighting after first aircraft sighting
: *Tested:* Measured human vs bot anti-air choice across 406 held-out human
  games after the first enemy aircraft was sighted.
: *Result:* Players chose anti-air in 3.98% of decisions and shipped `v4`
  assigned it 4.96% (0.80x vs the 2.0x bar; Stage 2 already raised it 24% over
  Stage 1). The real gap is only when enemy strike aircraft are close (within
  2,000 map units, where factories are 2.24x below humans), which `v4` has no
  input to see.
: *Reopen if:* A model that already receives nearby-aircraft inputs still
  under-builds anti-air against nearby bombers in live games.

## Combat and army control

Naval fleet-grouping target for the army general
: *Tested:* Audited 300 naval raids across 24 Supreme Isthmus games (72 full
  games total) to check how often the bot fought outnumbered locally while
  holding enough ships within a minute's sail through water.
: *Result:* Happened in 71 of 300 raids (23.7%, 95% interval 17.1–30.4%, below
  the 33.3% bar) and accounted for only 0.7% of total metal lost across all 72
  games (2.5% on Isthmus). Among raids where the bot had ships in that sea,
  its 39.7% rate overlapped humans' 30.7%.
: *Reopen if:* Sea-to-sea ship losses become a major driver of Isthmus losses
  once overall sea vs land spending balance is fixed.

Changing `unit_classes.json` for mobile antinukes to fix combat drills
: *Tested:* Audited the three combat drills (commander under fire, naval
  skirmish, anti-air) to check whether engine or unit-class mislabeling caused
  failures.
: *Result:* None of the three drill failures came from `unit_classes.json`.
  (Mobile antinukes were later excluded from fighting army in evaluation tools
  instead.)
: *Reopen if:* A live army-general failure traces directly to a unit's class
  in `unit_classes.json`.

Standalone per-unit-class models (fighter control and worker retreat trees)
: *Tested:* Offline fighter-control confirmation across 60 unseen human
  matches (two seeds) and live screening of commander, ground-builder and
  resurrection-bot retreat trees (11 games on Fractal).
: *Result:* Offline fighter control removed 96–100% of excess zero-air
  attack-moves, but fighters are ~5% of late army spend and an earlier BARb
  handoff won 3/12 vs 4/12. Live worker retreat trees passed health checks
  (11/11 games, peak 23.54 ms) but failed Stage 2 on both seeds (13.49k and
  13.11k army at 10:00), trailed shipped `v4` in 20:00 builder survival (70.5%
  vs 75.1%), and lost 68/126 retreating resurrection bots. Both were rejected
  in favor of one unified player action loop covering all unit types.
: *Reopen if:* A unified player action loop proves unable to learn retreats or
  fighter patrols without separate per-class controllers.

## Command governor and action counting

Coarse 1,024-unit destination cells for movement action keys in ADR 0004
: *Tested:* Added `(floor(x / 1024), floor(z / 1024))` to `MOVE`, `PATROL` and
  `FIGHT` action keys and recounted 180 human games (1 s cap 8 to 9, 60 s cap
  68 to 69, 5 min cap 318 to 321) plus one 10:30 live game.
: *Result:* Rejected before merge. Fixed grid boundaries split nearby per-unit
  offsets across edges while merging unrelated destinations inside one
  1,024-unit square, left `REPAIR`, `ATTACK` and `BUILD` uncovered, created a
  live-vs-replay mismatch on formation drags, and risked choking multi-cell
  army bursts before unified unit selection exists.
: *Reopen if:* Explicit group selection fails to keep one emitted command
  aligned with one player click.

## Evaluation false alarms

Training for 0–10 minute extractor losses or whole-game `ArmyShare` vs `BARbLimited`
: *Tested:* Audited why shipped `v4` lost 6.3 extractors by 10:00 (vs 2.1 for
  `BARbLimited`) and had 46.6% whole-game `ArmyShare`.
: *Result:* Human sides lose 8.8 extractors by 10:00 on the same three maps
  (more than `v4`); `BARbLimited` is an outlier that covers 95% of extractors
  with turrets (humans 27%, `v4` 37%). `ArmyShare` is the enemy's share of
  destroyed fighters, not army owned: `BARbLimited` loses 91% of every fighter
  it builds, capping `v4` at 49% even while `v4` owns 3.3x–10x its army. Human
  winners average 50.9%.
: *Reopen if:* Early extractor losses exceed human rates or directly cause
  early collapses against stock BARb.
