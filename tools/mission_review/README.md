# Reviewing missions in human games

Use a blind review to find what the detector misses. A player watches a clip
and marks the jobs they see before the tool shows its guesses. This is a
review of objectives. After you lock a review, compare each guess with the
times and participants you recorded.

## Follow three Rascals from home

From the repository root, with the validation army steps, policy timelines and
format 8 state files available, run

```sh
uv run python -m tools.mission_review raid.html --random 0 --clip 10272391:8:130:265
```

Open `raid.html` in a browser. The file contains just Team 8's clip, from 2:10
to 4:25. Two Rascals wait on their side while the third catches up.

1. Under **Player activity**, click the first **MOVE** at **2:15.1**. The
   viewer selects all three Rascals. Click **Set start** to mark the order
   that sends them out together.
2. Press **Play** with the whole map in view. Follow the yellow rings. The
   group crosses the middle around **2:22**. By the first **ATTACK** on an
   extractor at **3:01**, the raid has been underway for 46 seconds.
3. Keep watching as the group changes targets. Type **Raid** in the mission
   field. Switch **Orders** to **Losses & kills**. Shift-click the last
   Rascal's death at **4:09.5** to keep all three selected. Click **Set end**
   and then **Add mission**. You should see one raid with three units.

This example shows how to follow a mission. To measure missed missions, review
random clips without hints about which units to watch.

## Open a blind review

```sh
uv run python -m tools.mission_review review.html
```

Open `review.html` in a current browser. No server, game engine or GPU is
needed. Installed game packages add English names. Installed maps and `7z` add
terrain. Otherwise the viewer uses unit codes and a grid.

The exporter uses `REASON8_DATA_DIR` when set. Otherwise it reads the local
`data/` directory. If a linked worktree lacks the army dataset directory, the
exporter looks for the replay data in the main checkout's `data/`. It reads
all tables from one cache. To select a different cache, point
`REASON8_DATA_DIR` at the directory containing `datasets/` and `state-v8/`.

The default export has three random one-minute clips. The tool samples
distinct eligible validation games, then one of the 16 player slots and a
whole-second start uniformly per game. It keeps quiet minutes. An empty
**Orders** list means the player issued no recorded army orders in that
window. Units may still be carrying out earlier orders. Use `--seconds` to
change the length. Each `--clip` adds a hand-picked window by match ID, player
slot, start second and end second. Use separate files for repeated games.
Scores for selected windows stay separate. An interesting example can be very
unrepresentative.

## Make the reference

1. Play the clip. Watch the green player. Click an order to jump to it and
   select its recipients. Use **Focus units** to zoom. Check combat, kills and
   reclaim work in the activity menu.
2. Follow the objective through changes of unit or target. A withdrawal
   between two attacks on the same economy can be one raid. Mark a
   simultaneous defence separately. Shift-click or Shift-drag to add
   participants. Include everyone involved at any point in the job.
3. At each boundary click **Set start** or **Set end**. Use the edge of the
   clip if the job continues outside it. Give the mission a type and record
   evidence or caveats. Use **Add mission**. Repeat for overlapping jobs.
4. Finish the blind review even when the answer is no missions. When evidence
   is insufficient, set the clip aside. Finishing locks the human answers.
5. Check every guess against the recorded objectives. Pair it once with a
   mission of the same type that shares a unit and overlaps in time. Reject
   guesses that describe another purpose, even when the units match. Mark
   duplicate guesses as false alarms. You can pair separate parts of one raid
   with the same mark. Each part must cover some time within that raid that
   the other parts do not cover.
6. Open **Scores** and **Export reviews**. Import the JSON to resume on
   another machine. Browser storage for local files varies. Export before
   replacing a file or moving to a different browser.

The map is a spectator reconstruction. It shows positions sampled every second
and the team's recorded sight and radar intervals. The combat log can reveal
hidden units. The activity menu shows player army gestures and sampled reclaim
work. It omits automated widget orders, factory queues and other builder work.

## Inspect an order before and after the player gives it

With parsed commands and selections in `tables/` and army queues in
`state-v8/`, choose **Original orders** under **Player activity**. Without
those files the exporter reports the missing evidence and leaves the other
views available. Existing reviews still load.

Click a frame to select all the army recipients. The map shows the preceding
frame with a dotted line for each unambiguous move. Hover over a hollow gold
square to see when the team last saw that building. If the building falls
outside sight, the marker stays until the recorded sight grid shows its square
again. A diamond shows radar alone. **Unseen enemies** stays off in this view.
Press **Play** to follow recorded positions. This remains a spectator tool.
Radar uses recorded positions and the combat log can reveal hidden enemies.

Read commands in replay order. A click keeps the full selection, including
non-army and stale IDs. A formation gives each recipient its own command.
**Prior queue** shows the last snapshot before the frame, including inherited
orders after a transfer. Two commands on the same frame share that snapshot.
**Shift** adds a waypoint. **INSERT** shows the queue index or command tag. If
the preceding point is uncertain, the viewer marks the destination without
drawing a route. At completion the last queued destination can match an
earlier direct order or the factory rally point. **Unknown** means the viewer
could not match the source.

To check both scout trips, run

```sh
uv run python -m tools.mission_review scouts.html --random 0 \
  --clip 10272391:8:130:265 --clip 9973535:2:50:135
```

In the first clip, compare the Twin Guard's position at frames 7328 and 7347.
In the second, inspect the remembered extractor at 3024, the four destinations
at 3049 and the Shift waypoint at 3621. For attacked targets, **Losses &
kills** also shows which ally got the kill.

## Check the outcome after locking

The gold marks and **Game milestones** appear only after you lock a clip. Jump
to the event or the last recorded army order before it. The prior order can
belong to another group. A strike can start before the clip or continue after
it. The buttons jump within the clip. Use a longer selected window to see the
rest.

In the Rascal example, the milestone tracks damage to the enemy economy. The
player's order to leave home gives the earlier start of the raid.

Reason8
[reconstructs the game's milestones](../../docs/research/player-objectives.md#what-the-game-marks)
from saved replays. The viewer reads `milestones.parquet` and
`players.parquet` from `data/player-objectives` by default. Pass
`--objectives DIR` to use another output from
`uv run reason8 analysis player-objectives`. Without the default tables the
viewer still works. It distinguishes missing or truncated records from a quiet
clip.

The percentage describes the victim's loss in the category shown. Attacker
credit can span both economy and military losses, and several players can
contribute to one strike. Unit value includes energy divided by 60 plus metal.
Compare the times with your missions and the detector's guesses. Investigate a
strike with no overlapping guess before calling it a miss. A bombing order can
precede the first kill. A successful defence can leave no strike at all.

Only locked windows include milestones in an exported review. Adding or
refreshing milestones preserves existing annotations and pairings. They never
enter the score.

## Check what one mission cost

After **Export reviews**, use the same replay cache. Clip and mission numbers
start at 1 in the viewer's order. Both default to 1.

```sh
uv run python -m tools.mission_review.costs missions.json --clip 1 --mission 1
```

The JSON covers one locked human mission, including both boundary frames. It
lists the marked units, player army orders that include them and deaths by
frame and unit ID. The review does not give individual joining times. If a
mark touches a clip edge, the mission may continue outside it. Check
`at_clip_start`, `at_clip_end`, the replay's `last_frame` and `complete`.

`own` counts finished participants lost. `named_finishes` counts finished
enemies whose destruction names a participant as the killer. The army table
uses the metal price from the newest available unit definition for each type.
The replay version may have used a different price.

If two missions claim the same death, both show `overlap` and neither counts
it. The check covers one export. Do not add across exports. Reclaims,
unfinished units and missing prices stay out of both totals.

Each named finish falls into one of three totals. For `participants_only`,
every positive damage report must name a participant during the mission and
the final sample must confirm the killer. A known attacker can die during that
sample. `shared` includes other recorded attackers. `uncertain` takes
precedence when the history is incomplete, anonymous or ambiguous. Check
`reports` for each sample's ending frame (`tick`), source and reason.

The replay records the last attacker over 30-frame intervals. It can credit an
earlier attacker for anonymous damage. It cannot prove who fired each shot,
what the player intended or what scouting was worth. Partial damage has no
metal value here.

## Review early ground reconnaissance

A player can send scouts deep, find wind turbines instead of extractors or
withdraw without finding anything. Keep the existing review names. Use `Scout`
for watching the front and `Raid` for attempting to go deep, even when the
player never attacks. These can be stages of one trip.

Use the same command with a manifest containing the viewer's `windows` array
or an exported review. Use one opening per game. The HTML shows suggestions
for raid attempts. The adjacent JSON also records possible front coverage, the
earlier detector's results under `baseline` and separate outcomes for locked
marks in review order.

```sh
uv run python -m tools.mission_review.raids review.json comparison.html
```

- **Deep trips.** Midfield has depth zero. The mirror of the allied start line
  has depth one. A destination past halfway between them is deep. A direct
  order counts when it lasts through the next recorded position or the player
  repeats the deep order during the advance. A queued move needs a recorded
  second of progress before replacement. Setting target priority leaves the
  route intact. `furthest` reports the depth the unit reached.
- **Opportunistic raids.** After ordering an advance across midfield, the
  player can also confirm the attempt by targeting a visible extractor. The
  tool requires neither damage nor a kill. A target order alone cannot start a
  raid.
- **Mixed groups.** After a joint advance across midfield, tanks can carry on
  when the scout dies. Separate orders can form one trip when the units' sight
  circles overlap as they cross. Parallel trips can still look like one trip.
  A survivor can extend the estimate past the end of the job.
- **Front coverage.** `front` reports intervals when a scout outside a deep
  trip came within sight range of midfield. It cannot distinguish scouting
  from reinforcement or defence. These intervals are for inspection only.
- **Personal cost and damage.** `reviewed_outcomes` counts orders to marked
  units, their deaths and enemy economy damage in hit points. Wind and
  extractor damage are subsets. The replay names the last attacker in each
  one-second report. The tool excludes partial reports and ambiguous changes
  of ownership. A final list of participants cannot date every join.
- **Team intelligence.** First visual sightings exclude radar and repeat
  sightings. The tool checks distance at the first position sample within the
  next second while the contact remains visible. Compare
  `team_new_in_scout_range` with `team_new_positions_checked` and
  `team_new_enemies`. Terrain and allies prevent assigning credit to a
  particular scout. The first mobile T2 and T3 sighting fields approximate the
  game's alerts from unit definitions. Overlapping marks can share outcomes.
  Do not sum them.

For a fresh blind check, generate the comparison from a manifest before
watching the openings. Lock the marks in a separate blind viewer of the same
clips. Import the export into the comparison, judge each suggestion and export
the pairings. The following command checks that the original marks did not
change. It scores the deep `Raid` suggestions only.

```sh
node tools/mission_review/scores_raids.cjs comparison.html blind.json paired.json
```

If the player has already assigned the raid, a missed example costs us a
chance to learn the orders. `meetsExecutionPrecision` checks that the reviewer
confirmed at least 90% of suggestions. Check the area, timing and participants
separately. Count how many different games and maps remain and look for failed
attempts, withdrawals and reinforcements before using the examples.

When learning when to send scouts, missing raids can make it look like the
player chose to wait. `meetsGeneralRates` also requires the detector to find
at least 80% of marked raids. Leave unknown decisions unscored. A missing
denominator gives `null`. Neither result alone authorizes training.

## Compare detectors

The default raid search follows the player's ground groups inside the clip.
The army table links orders up to a minute apart when the selections share at
least half of their combined units. A stop, guard, patrol, wait or complete
change of participants breaks the sequence. An attack or target order against
an enemy extractor marks the sequence as a possible raid.

The guess spans the group's first and last orders and includes everyone
selected in that sequence. If all units in the final selection die or leave
the player within the clip without further orders, the guess extends to the
last loss. This can include unrelated moves or miss a retreat. A long pause
can split a raid. Auto-fire alone, a failed approach without a target order
and attacks on other economic buildings can all escape this search. Bombing
guesses still mark individual bomber attack orders.

After locking, compare the green bar for your mission with each orange guess.
Both use the full clip as their scale. The viewer shows guesses of the same
kind that overlap in time and share a unit, including those you reject. More
than one can mean that the search split a mission. Only you can confirm that
the objectives agree. A single instant cannot match an extended raid.

Time overlap is the shared duration divided by the combined interval. Missing
and extra participants count separately. The JSON export includes these
comparisons for each locked mission, in review order. Start and end
differences are in frames. Negative values mean the guess came early. These
diagnostics do not decide the pairing.

To reopen a saved review beside new guesses, use **Import** or include the
export in a separate file. For example, with the Rascal export saved as
`missions.json`, run

```sh
uv run python -m tools.mission_review raid-comparison.html --random 0 \
    --clip 10272391:8:130:265 --reference missions.json
```

The new file contains your notes. It saves changes separately in the browser.
A different set of clips needs its own review.

To replace all guesses, run the same export with `--predictions guesses.json`.
Use a list like this one for the selected window above. Times are absolute
game frames at 30 frames per second. A participant key combines the unit ID
with the first frame of the current ownership interval to distinguish reused
IDs and transfers. Both are available in the policy units timeline.

```json
[
  {
    "match": 10272391,
    "team": 8,
    "start": 4054,
    "end": 7486,
    "kind": "Raid",
    "units": ["7387@3088", "21328@2844", "29148@3342"]
  }
]
```

When the evidence is identical but the guesses change, the reference stays
locked and the pairings reset. An older match between a click and an extended
raid also needs a fresh verdict. Use the same mission names across detectors.
The export lists the windows and reviews in clip order. Each pairing refers to
a zero-based human mission index, `-1` for a false alarm or `null` for an
unresolved guess.

Precision is the share of guesses confirmed. Recall is the share of human
missions found. Two confirmed parts count as two correct suggestions
(`confirmed`) and one raid found (`matched`). The tool excludes unfinished and
uncertain clips, reports their coverage and leaves empty denominators blank.
Inspect those exclusions and the actual counts before interpreting a
percentage. Keep a separate set of games away from anyone developing the
detectors. A practice session cannot certify an error rate.

Run the viewer tests with `node --test tools/mission_review/*.test.cjs` and
the exporter tests with `uv run pytest tests/analysis/test_mission_review.py`.
Set `REASON8_DATA_DIR` to the validation cache to include both saved scout
clips in the viewer tests.
