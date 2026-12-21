# Can the player carry out an assigned ground raid?

**Replay fitting is on hold.** A fresh blind review must confirm at least 90%
of suggested raids. Report missed raids too. Finding at least 80% of marked
raids matters when learning when to send scouts. This comparison starts with
the assignment already given.

Check the range of examples, including failed attempts, reinforcements and
withdrawals. A deep scout run alone does not establish an order to destroy
economy. A later waypoint cannot supply the area for the order that set it.
The final list of units can include scouts still in production at departure.

## Check the inputs

Point `REASON8_DATA_DIR` at the saved tables and state exports. Run
`uv run python -m tools.raid_execution snapshots.jsonl` for forward passes
without fitting or scoring. Each line gives one assignment. This example
covers the departure and the next frame with an unknown area.

```json
{
  "match": 10272391,
  "team": 8,
  "frame": 4054,
  "through_frame": 4055,
  "objective": "destroy eco",
  "area": null,
  "members": ["21328@2844", "29148@3342", "7387@3088"]
}
```

If the assignment stays constant, set `through_frame` to its last reviewed
frame, inclusive. Omit it for a single frame. Write rows in increasing order
within each match without overlaps. Start a new row when a member joins or
leaves or the area changes. The reader never fills gaps. Comparisons reject
gaps and totals over 20,000 frames across all matches before fitting.

Supply the assignment known before the order at `frame`. Use a reviewed
`[x, z]` in map units and current `unit_id@from_frame` lives. Use `null` for
an unknown objective or area. Never use a later destination, kill, outcome
note or the eventual roster. The reader checks readiness and ownership. Only
the reviewer can establish when a ready unit joins or leaves.

Use one continuous raid per match. Include every frame from departure through
the last supported decision, including waits. Drop a member at the first
decision after death. End the input before the player changes objective. For
input checks alone, sparse snapshots are fine.

Run `uv run pytest tests/models/test_raid_execution.py` with that cache to
check both saved games. The fitting test substitutes invented observations.

## Comparison plan

After recognition passes, use fresh assignments on the existing training and
validation game split. Keep the original openings out. Include the flag
`--recognition-verified` only for this run. The flag attests to the review
result. The command cannot verify human judgments.

**Hypothesis.** Current membership and the assigned area help the player steer
around visible defences without wasting orders.

**Change.** Give the model the objective, position relative to the area and a
membership flag for each unit. Only `destroy eco` has support here. One
objective cannot test generalization across objectives.

**Baseline.** Hide all three inputs. Keep the same initialization, training
order, army, queues and contacts in both runs. Both models use the reviewed
roster to restrict orders and to score which units the player selected during
training. Both can attack only enemies in sight. The comparison measures what
explicit assignment features add given a known roster. It cannot tell us the
value of assigning units in the first place.

**Pass rule.** Require at least two percentage points more complete gesture F1
on unseen games, the project's floor for an offline screen. F1 divides twice
the correct count by the sum of predictions and actual orders. Require that
gain across all orders combined and separately in a strict majority of at
least two validation games. A game with no supported orders cannot count as a
win. This prevents a single long raid from deciding the result.

Require no drop in unit F1, route or target recall, exposed gesture F1 or the
number of fully matched Shift orders. Require zero outside recipients and no
larger absolute error in actions per minute. Missing routes, attacks, exposed
actions or Shift orders block a pass. On failure stop before fitting the
general. On success review the per-game differences before testing launch
decisions. This cannot establish survival in play.

**Budget.** Start with at most 20,000 frames across complete raids, up to 15
minutes on three CPU threads, 6 GB RAM and no GPU. This allows about 7 ms per
frame per model per pass plus replay loading. The sparse two-game check used
about 1 GB. Dense training cost remains an estimate. Limit the process to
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

Each frame uses observations through the previous frame. The reader
reconstructs actual queues and keeps sight, radar and memory separate. The
model predicts an ordered sequence of replacements and Shift appends. Stopping
immediately keeps the queues. The offline decoder allows eight gestures in one
frame to bound computation while allowing multiple waypoints. Longer reference
sequences stop the run.

Compare gestures by frame and order within the frame. Count a formation once,
with one destination per recipient. Count held updates at their actual frames.
Actions per minute measure replay gestures on supported frames, not physical
clicks. The reader excludes a whole frame for mixed selections, ambiguous
orders or hidden attack targets. Same-frame formations with identical sender,
command and options lack reliable drag boundaries. They can appear as one
formation. If the combined selection mixes jobs or repeats a recipient, the
reader excludes the frame. The report counts exclusions by reason. They can
bias the action rate.

A complete match requires the same recipients, command and queue mode, with
each route point within one army cell (64 map units) or the exact visible
target. Route and target recall count correct recipient destinations among all
expected ones, including missed orders in the denominator. Detours and
withdrawals remain ordered route points. The tool assigns no private intent.
Exposed frames have a member within the listed weapon range of a defence in
team sight. Range alone cannot establish that the defence could fire or
explain why the player changed course.
