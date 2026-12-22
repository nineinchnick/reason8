# Can the player steer a ground scouting trip and raid along the way?

**The comparison starts after the player sends scouts deep.** An early
scouting trip can turn into an attack on an exposed extractor. The player may
find nothing, detour around a laser tower or turn back. Keep all of these
cases. Requiring a known economy target would leave out part of the job and
give the model information the player may have learned later.

**Training is on hold.** A fresh blind review must confirm at least 90% of
suggested runs. Check which players, maps, failures, reinforcements and
withdrawals the examples cover. Report missed raids too. Finding at least 80%
of marked raids matters when learning when to send scouts.

## Check the inputs

Point `REASON8_DATA_DIR` at the saved tables and state exports. Run
`uv run python -m tools.raid_execution snapshots.jsonl` for forward passes
without fitting or scoring. Each line gives one assignment. This example
checks the next decisions after three scouts received a deep move at frame
`4733`. The destination of a move alone cannot establish the intended area.

```json
{
  "match": 10020815,
  "team": 2,
  "known_frame": 4733,
  "frame": 4734,
  "through_frame": 4795,
  "objective": "scout and raid",
  "area": null,
  "members": ["13456@3118", "15824@3373", "8562@2875"]
}
```

If the assignment stays constant, set `through_frame` to its last reviewed
frame, inclusive. Omit it for a single frame. Write rows in increasing order
within each match without overlaps. Start a new row when a member joins or
leaves or the area changes. The reader never fills gaps. Comparisons reject
gaps and totals over 20,000 frames across all matches before fitting.

Set `known_frame` to the last frame of evidence needed to establish the
current assignment. Comparisons require it to precede the first decision in
the row. The model never sees that timestamp. The reader checks the dates,
ownership and readiness. A reviewer still needs to check what the orders
establish. A queued move may be replaced before the scouts take that route.

Use current `unit_id@from_frame` lives. Include reinforcements only after they
join. Drop a member at the first decision after death. Use a reviewed `[x, z]`
in map units for the area. Keep it `null` while unknown. Never fill it from a
later waypoint, attack or kill. Never copy the final roster back to departure.

Use one continuous stretch per match, including waits. Start the frame after
the assignment becomes clear. A turn toward home alone cannot tell us the
player abandoned the trip. Stop before a different job or when the assignment
becomes uncertain. Sparse snapshots and unknown objectives are for input
checks only.

Run `uv run pytest tests/models/test_raid_execution.py` with that cache to
check saved games. The training test uses invented observations.

## Comparison plan

After recognition passes, use fresh assignments on the existing training and
validation game split. Keep the original openings out. Include the flag
`--recognition-verified` only for this run. The flag attests to the review
result. The command cannot verify human judgments.

**Hypothesis.** Knowing which units share the scouting job and where the
player wants them to go helps the model steer around defences and attack
visible targets without wasting orders.

**Change.** Give the model a membership flag per unit. When the area is known,
also supply each unit's position relative to it. An explicit flag
distinguishes an unknown area from the map corner. The objective
`scout and raid` identifies eligible examples. Since every example has the
same job, the model cannot learn anything from its name.

**Baseline.** Hide the membership flags and area. Keep the same
initialization, training order, army, queues and contacts in both runs. Both
models use the reviewed roster to restrict orders and score the units the
player selected. Both can attack or prioritize only enemies in sight. The
comparison measures steering with a known group. It cannot tell us when to
launch or who to send.

**Pass rule.** Require at least two percentage points more complete gesture F1
on unseen games, the project's floor for an offline screen. F1 divides twice
the correct count by the sum of predictions and actual orders. Require that
gain across all orders combined and separately in a strict majority of at
least two validation games. A game with no supported orders cannot count as a
win. This prevents a single long raid from deciding the result.

Require no drop in unit F1, route or target recall, exposed gesture F1 or the
number of fully matched Shift appends. Require zero outside recipients and no
larger absolute error in actions per minute. Missing routes, direct attacks,
exposed actions or Shift appends block a pass. Before training, the comparison
scans the validation games for those orders. If any kind is missing or at most
half the games contain supported orders, it stops and reports the gap. On
failure stop before fitting the general. On success review the per-game
differences before testing launch decisions. This cannot establish survival in
play.

**Budget.** Start with at most 20,000 frames across reviewed stretches, up to
15 minutes on three CPU threads, 6 GB RAM and no GPU. This allows about 7 ms
per frame per model per pass plus replay loading. The sparse two-game check
used about 1 GB. Dense training cost remains an estimate. Limit the process to
three cores and set `POLARS_MAX_THREADS=3`. Stop at the budget. If coverage
falls short, report the missing cases before expanding.

Use the army network's 32-wide query size, unit scores and destination cells
for a small CPU screen. Use one paired initialization (seed zero), three
passes as in the project's development screen and AdamW's default learning
rate. Accumulate gradients over 32 frames to smooth individual orders while
holding one frame's gradients at a time. Report the average training error
during each pass and validation error after it, parameter count and frame
counts. This screen does not vary size, training length or seed.

## How to read the scores

**Only free decisions count toward a pass.** Both the pooled and per-game
reports include two diagnostics for interpreting a model that tends to wait.

`timing` counts one decision per supported frame. It adds the probabilities of
a first order with and without Shift. If the sum beats stopping, the model
favours acting. Ties count as waits. Even when acting wins this test, stopping
can beat each complete sequence. Compare misses and false alarms with the mean
probability of acting on order frames and on waits.

`steering` scores only frames where the player acted. The model must issue a
first order. It chooses the command, Shift, recipients, destinations and how
many more orders to give. The command and Shift match rates each count matches
across all actual gestures, including misses in the denominator. With no order
frames, `steering` is `null`. These frames alone cannot measure actions per
minute.

`frames_with_area` counts scored frames with a reviewed area.
`extractor_target_recall` counts both direct attacks (`ATTACK`) and target
priorities (`UNIT_SET_TARGET`) on visible extractors. It measures the share
where the model chose the same command and target for the same unit. With no
such orders the result is `null`. It misses automatic fire and does not
measure damage.

Each frame uses observations through the previous frame. The reader
reconstructs actual queues and keeps sight, radar and memory separate. The
model predicts an ordered sequence of gestures. A priority tells units what to
fire at while keeping their movement queues. The score counts it under
`priority` even with Shift. Only other orders replace or append to a queue.
Stopping immediately keeps the queues. The offline decoder allows eight
gestures in one frame to bound computation while allowing multiple waypoints.
Longer reference sequences stop the run.

Compare gestures by frame and order within the frame. Count a formation once,
with one destination per recipient. Count held updates at their actual frames.
Actions per minute measure replay gestures on supported frames, not physical
clicks. The reader excludes a whole frame for mixed selections, ambiguous
orders, hidden targets or attacks and priorities aimed at ground points or
areas. Same-frame formations with identical sender, command and options lack
reliable drag boundaries. They can appear as one formation. If the combined
selection mixes jobs or repeats a recipient, the reader excludes the frame.
The report counts exclusions by reason. They can bias the action rate.

A complete match requires the same recipients, command and Shift flag, with
each route point within one army cell (64 map units) or the exact visible
target. Route and target recall require the correct command and destination
per recipient, including missed orders in the denominator. Detours and
withdrawals remain ordered route points. The tool assigns no private intent.
Exposed frames have a member within the listed weapon range of a defence in
team sight. Range alone cannot establish that the defence could fire or
explain why the player changed course.
