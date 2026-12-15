# Tactical officer screen

These 45-second fights test a change to the general against stock BARb. Use
the runner here. The regular scenario runner assigns NullAI to the opponent
and expects scripted orders.

## What the fights preserve

Each file identifies the source AI game, state frame and center. At a
five-second snapshot, a Reason8 ground fighter had taken enemy damage within
three seconds. The loadout includes finished raiders, assault units, artillery
and defenses within 850 map units, enough to include supporting artillery.
Static units come from finish and destruction events. Positions come from the
snapshot for mobile units. The player with the most local combat metal on each
side supplies that side's start. Each commander starts there.

The early fights favor raiders at minutes 8-15. Mid-game fights favor a mix of
artillery, assault units and defenses at minutes 15-28. Pressure fights favor
damaged groups with under 70% of the opposing metal. Each split uses all three
maps. No source game appears twice.

The engine starts both sides at full health with fresh orders and a fresh
clock. It gives each side one controller. The general sees opening time. The
retreat model sees no damage history until the first hits. Neither side
inherits its factories. Treat the results as tests of immediate contact, with
base fallback available for retreats.

## Running on orb

Use a fresh scratch folder for each build. Install the experimental library,
scripts, general, retreat trees and policy alongside stock BARb in a dedicated
engine copy named `candidate`. With the officer off, the general follows the
original retreat and placement rules. All arms log accepted retreat starts.
The runner reads game content from `~/data/bar`. Use the project's Python
environment and put the checkout on `PYTHONPATH`. Reserve two engine slots and
18 GB in one job on orb. The smoke check needs the policy tables in `policy`
and the demo parser under `~/data/tools`.

```sh
python -m tools.tactical.search >search.jsonl
python -m tools.tactical.report . >report.json
bash "$PYTHONPATH/tools/tactical/smoke.sh"
python -m tools.tactical.smoke
```

Search reuses completed settings in the same folder. It compares two earlier
post-hit cuts (0.65 and 0.50) against 0.80 and two short pullbacks (240 and
420 map units) against the original trip home. The cuts test moderate and
large changes in timing. The distances test a short and a longer first leg
inside the 600-unit support radius. Only the best withdrawal setting goes into
engagement training. All variants require over 98% health to return.

The AI option is `tactical_officer=MODE.DISTANCE.SPACING.HEALTH.METAL.REPAIR`.
The default is `off`. Use `local` for withdrawal alone and `full` for both
parts. Zero distance keeps the original haven destination. Search varies
spacing from 65% to 100% of range to keep targets within reach. Each signed
weight (-100 to 100) multiplies the logarithm of one plus the corresponding
target attribute. This reduces the influence of extreme values. Higher scores
win. The officer groups orders by target and skips unchanged targets. It
ignores small changes to a current move (under 64 map units).

Two rounds of three settings use training seeds 1 and 2. The two best scores
set the next center and spread. A floor of half the previous spread keeps
similar winners from ending exploration. A trade gain of 0.25, a drop of 15
percentage points in deaths and a rise of 15 points in survival each earn one
point. This gives each outcome gate equal weight. The best valid setting
across rounds goes to `winner.json` before any held-out game runs.

The report pools destroyed and lost combat metal. Deaths per accepted retreat
include repeat starts and count active retreats in the denominator. The
opening cohort includes all friendly mobile ground fighters in the loadout.
Follow-up tracks each fighter through 20 seconds after its first accepted
retreat, even after it rejoins. Later starts without 20 seconds left count as
late. The cohort survival measure counts all opening fighters alive at 45
seconds, including those that never withdrew.

The 95% Student-t intervals use the change in pooled measures when each group
is left out in turn (jackknife). Grouping by seed measures repeat variation.
Grouping by fight checks sensitivity to fight selection. The two mid-game
fights give only one degree of freedom. Undefined ratios or intervals appear
as null. Check both five-minute peaks for every team in `smoke.check` because
a successful live governor check alone cannot establish the replay limit.
