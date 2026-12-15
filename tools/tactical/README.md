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

Use a fresh scratch folder on orb with two dedicated copies of the engine.
Install the pinned library in `engine` and the experimental library and
options in `candidate`. Both need the same general, retreat trees, builder
policy and stock BARb. The runner reads game content from `~/data/bar`. Put
the checkout on `PYTHONPATH` and use the project's Python environment. Allow
eight engine slots and check memory before starting.

```sh
python -m tools.tactical.screen engine train 2 > train.jsonl
python -m tools.tactical.screen engine held 1 > initial.jsonl
python -m tools.tactical.screen engine held 6 --first-seed 11 > baseline.jsonl
python -m tools.tactical.search > search.jsonl
python -m tools.tactical.report .
```

Search samples four settings per round on the ten training fights with seeds 1
and 2. Two rounds keep the engine budget to 160 games. The best two settings
determine the next center and spread. A floor of half the previous spread
prevents two similar settings from ending exploration. The score gives equal
weight to 0.25 more trade and 15 percentage points fewer deaths during
retreat. The best valid setting across rounds goes to `winner.json`. Both
held-out arms use exactly those settings.

The AI option is `tactical_officer=MODE.DISTANCE.RECOVERY.SPACING.FOCUS`. The
default is `off`. Use `local` for retreat alone and `full` for both parts.
Distance ranges from 100 to 600 map units to stay local. Recovery ranges from
30% to 95% health to allow partial repairs. Spacing ranges from 50% to 110% of
own range to allow a step outside it. Focus ranges from 0% to 100% of target
health. The officer uses remaining hit points as a proxy for the damage needed
to remove a visible target. It chooses at most one shared target per tick. The
human command governor handles every gesture.

The report pools destroyed and lost combat metal, and counts deaths per
accepted retreat. A unit can retreat again after recovery. Active retreats at
cutoff contribute to starts. The 95% Student-t intervals use the change in
pooled ratios when each of six groups is left out in turn (jackknife).
Grouping by seed measures repeat variation on these same fights. Grouping by
fight checks sensitivity to the selection of fights.
