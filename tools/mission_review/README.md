# Reviewing missions in human games

Use a blind review to find what the detector misses. A player watches a clip
and marks the jobs they see before the tool shows its guesses. This is a
review of objectives. It does not grade the exact boundaries or every unit
assignment.

## Open a review

From the repository root, with the validation army steps, policy timelines and
format 8 state files available, run

```sh
uv run python -m tools.mission_review review.html --clip 10272391:8:200:250
```

Open `review.html` in a current browser. Choose clip 4 to watch Team 8 from
3:20 to 4:10. No server, game engine or GPU is needed. Installed game packages
add English names. Installed maps and `7z` add terrain. Otherwise the viewer
uses unit codes and a grid.

The exporter uses `REASON8_DATA_DIR` when set. Otherwise it reads the local
`data/` directory. If a linked worktree lacks the army dataset directory, the
exporter looks for the replay data in the main checkout's `data/`. It reads
all tables from one cache. To select a different cache, point
`REASON8_DATA_DIR` at the directory containing `datasets/` and `state-v8/`.

Three random one-minute clips make a short practice session. The tool samples
distinct eligible validation games, then one of the 16 player slots and a
whole-second start uniformly per game. It keeps quiet minutes. Use `--seconds`
to change the length. Each `--clip` adds a hand-picked window by match ID,
player slot, start second and end second. Use separate files for repeated
games. Scores for selected windows stay separate. An interesting example can
be very unrepresentative.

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
   duplicate guesses as false alarms.
6. Open **Scores** and **Export reviews**. Import the JSON to resume on
   another machine. Browser storage for local files varies. Export before
   replacing a file or moving to a different browser.

The map is a spectator reconstruction. It shows positions sampled every second
and the team's recorded sight and radar intervals. The combat log can reveal
hidden units. The activity menu shows player army gestures and sampled reclaim
work. It omits automated widget orders, factory queues and other builder work.
A unit can still be carrying out an earlier order.

## Check the outcome after locking

The gold marks and **Game milestones** appear only after you lock a clip. Jump
to the event or the last recorded army order before it. The prior order can
belong to another group. A strike can start before the clip or continue after
it. The buttons jump within the clip. Use a longer selected window to see the
rest.

For example, to see the approach and the full strike in the selected raid, run

```sh
uv run python -m tools.mission_review raid.html --random 0 \
    --clip 10272391:8:160:265
```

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

## Compare detectors

The included baseline guesses a raid from an explicit attack on an extractor
and a bombing run from a bomber attack order. It counts separate gestures, so
it can split a single raid. Other jobs are fair to annotate. A detector with
no guesses for a type will miss all human examples of that type.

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
    "start": 6599,
    "end": 7106,
    "kind": "Raid",
    "units": ["7387@3088", "21328@2844", "29148@3342"]
  }
]
```

Import the saved reference into the new file. When the evidence is identical
but the guesses change, the reference stays locked and the pairings reset. Use
the same mission names across detectors. The export lists the windows and
reviews in clip order. Each pairing refers to a zero-based human mission
index, `-1` for a false alarm or `null` for an unresolved guess.

Precision is the share of guesses confirmed. Recall is the share of human
missions found. The tool excludes unfinished and uncertain clips, reports
their coverage and leaves empty denominators blank. Inspect those exclusions
and the actual counts before interpreting a percentage. Keep a separate set of
games away from anyone developing the detectors. A practice session cannot
certify an error rate.

Run the scoring tests with `node --test tools/mission_review/scores.test.cjs`
and the exporter tests with
`uv run pytest tests/analysis/test_mission_review.py`.
