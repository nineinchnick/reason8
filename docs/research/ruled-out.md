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

## Policy training and weights

Boosting `stay_idle` (2.3x) in `v5.2` Stage 2 factory weights
: *Tested:* Trained `v52_s2w_seed0` with higher tier-1 army weights alongside
  a 2.3x boost on early factory `stay_idle` pauses, then ran the authentic
  economy screen.
: *Result:* Passed offline gates (75.9% tier-1 army, 34.3% strict tier-2
  constructors) and Stage 1, but failed Stage 2 at 11.7k fighting army at
  10:00 (floor 13.5k, shipped `v4` 15.4k). Tier-1 factories issued fewer total
  army orders (147 vs 174) and picked `stay_idle` 32 of 117 times.
: *Reopen if:* Tested without the `stay_idle` boost (tracked separately).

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
