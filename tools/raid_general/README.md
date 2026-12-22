# When to send ground scouts

**Use this offline check only after assigned raids improve execution.** A
player can give the same four units a different job without selecting a new
group. Compare the general's choice with leaving the current assignment alone.
Score the orders for that job separately.

## Check the observations

Use a data directory with checked game states, current army unit classes,
maps, game packages and the policy dataset. Run the following from the
repository root. This checks two previously reviewed openings on CPU. It does
not train a model.

```sh
uv run python - <<'PY'
from tools.raid_general.observations import observations

rows = [
    dict(match=match, team=team, frame=frame)
    for match, team, frames in [
        (9882649, 0, [1991, 1992, 2152]),
        (10647372, 11, [4735, 5187, 5215]),
    ]
    for frame in frames
]
for key, view in observations("validation", rows):
    print(key, sorted(view.units))
PY
```

Expect zero, one and three available scouts in the first opening. Two more
joined later. In the second opening the same four units moved from a raid to
defence. A separate order to one unit need not end the assignment.

The comparison uses direct hits, losses and observed threats. It excludes
damage inferred from later health samples. It also omits the largest army seen
so far because that peak depends on which frames a reviewer chose. The current
and remembered enemy armies stay on the map.

## Reviewed decisions

Use one row per opportunity, including explicit waits. This invented example
shows a player adding a second unit to an existing raid.

```json
{
  "match": 1,
  "team": 2,
  "frame": 3200,
  "current": {
    "objective": "destroy eco",
    "area": [5000, 6200],
    "members": ["100@2100"]
  },
  "other_jobs": ["102@2200"],
  "answer": {
    "objective": "destroy eco",
    "area": [5000, 6200],
    "members": ["100@2100", "101@2500"]
  }
}
```

- Supply the job and other commitments known through the previous frame. A
  life key combines the unit ID and the frame its ownership began.
- The supported objectives are `destroy eco` for a raid, `reveal area` for
  scouting and `intercept raiders` for defence. Give a point in world units
  inside the reviewed area. Score the general's map cell, not a waypoint.
- Use `null` for no assignment. Two nulls mean wait. A null answer to a
  current job releases its members. Omit uncertain decisions. A mission viewer
  export alone lacks the area and who had joined at each decision.
- For outcome scoring, attach `events` once per mission, on its last reviewed
  decision. Each entry describes one frame, in chronological order. Supply
  `joined` and `destroyed` lists of life keys, and `completed` or
  `changed_objective` when supported. Include the initial members in the first
  entry. Only mark `uncompensated_loss` when the attempt ended with a poor
  trade and no offsetting achievement. If sight or distraction could change
  the verdict, leave it open. The first supported ending counts. Conflicting
  and unknown endings stay unscored. Record losing most of the group
  separately. Even the last scout can destroy the objective as it dies. These
  events never enter the network.

## Comparison

After the execution check passes, call
`tools.raid_general.comparison.compare(training, held_out, epochs=3, seed=0)`
with lists of reviewed rows. Use separate games from the clean training and
validation splits. Keep development examples out. The model uses the general's
map and one of its convolution blocks. This small CPU screen keeps width at
the general's default and uses the project's three-pass development schedule.
It does not test sensitivity to size, seed or longer training.

Count an assignment as correct only when the objective, area cell and
participants all agree. Check waits, departures, reinforcements, redirects and
releases separately. Without a ready scout and without a current job, the row
counts only toward availability. A better overall count cannot justify more
false departures or unnecessary diversions. Missing decision types need
further evidence. No result here demonstrates survival in play.
