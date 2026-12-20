# Commands

Every `reason8` command, with its main options. Everything runs as
`uv run reason8 <command>`; `--help` on any of them says more.
[`workflows.md`](workflows.md) shows, for each usual task, the commands in
order and what each one talks to.
[Machine-learning terms](architecture.md#the-terms).

`download`
: Download the match dumps and the replays of the training slice, politely
  (`--limit N --since YYYY-MM-DD --until YYYY-MM-DD`, `--retry-missing`,
  `--dry-run`; [workflow](workflows.md#getting-replays-and-match-data)).

`sync push|pull [replays|tables|matches|models|datasets|samples|state|state-NAME]`
: Copy the data directory to or from the private S3 bucket: with no area, what
  is expensive to recompute ([what and why](#using-the-s3-bucket);
  `--since YYYY-MM-DD --until YYYY-MM-DD` for some days, `--match`,
  `--dry-run` for the files and bytes per area, `--jobs N` threads).

`parse [paths] --jobs N --out DIR --since D --until D --force`
: Parse replays into the Parquet tables (commands, selections, events, chat,
  map drawings, start picks, shares, statistics, players, games), the replays
  not parsed yet or all of them
  ([workflow](workflows.md#parsing-replays-into-tables)).

`header REPLAY`
: Print which engine, game version and map a replay needs.

`widgets`
: Read the user widgets each player had installed from the replays.

`make-fixture REPLAY DEST`
: Make the anonymised test fixture from a parsed replay in the tables.

`maps fetch`, `maps check`
: Fetch BAR's pinned map list; measure how far real starts are from the
  recommended start positions.

`headless setup|run|batch|list|state|tables`
: Fetch an engine, game and map; run a game or play back a replay headlessly;
  play many replays and keep their state; write a batch's replay list from a
  sample, in parts for several machines or only its first games (`--first`),
  without the games the clean-games table does not call clean
  (`--clean-games DIR`); summarise a state file; convert state files to
  Parquet tables and check them (`--check`)
  ([workflow](workflows.md#re-simulating-replays-for-game-state)).

`cloud up|content|run|status|down|worker`
: Re-simulate a batch of replays on EC2 spot instances: deploy the stack of
  the workers; pack the engines, game versions and maps into the bucket; queue
  the games of a list and start instances; see how far it is and what it cost
  so far; stop it. `worker` is what runs on each instance, not by hand
  ([reference](cloud.md),
  [ADR 0013](../decisions/0013-re-simulate-in-bulk-on-spot-instances.md)).

`jobs add|status|pause|resume|rebalance|reprioritize|cancel|retry|wait|collect|set-collect|logs|dispatch`
: The job queue on Fractal: add a job or a batch of them (`--each`,
  `--each-line FILE`, `--count N`), with what it needs (`--threads`,
  `--memory-gb`, `--engines`, `--gpu`, `--host`, `--commit`, `--result`), what
  the dispatcher brings back to Fractal's data folder once it is done
  (`--collect SOURCE TARGET`, `--collect-files LIST`, `--collect-remove`) and
  its `--priority` (`filler`, `normal`, `urgent`); see what runs where, why a
  host starts nothing (a low disk, or who paused it and why) and what waits to
  be collected; pause the attended hosts (or named ones, `--all`) at once,
  their copies included, and resume them, with `--reason` and `--by` (agents
  give both); move queued jobs from paused or named hosts to a resumed host
  with [`rebalance`](machines.md#moving-queued-jobs); change the priority of
  jobs by name pattern; cancel or retry jobs; wait until jobs are done or
  failed, through pauses (exit 1 on a failure); collect outputs now (all, a
  host or named jobs), recover listed files from failed jobs
  (`--collect-on-failure` on `add` or `set-collect`) and declare what to
  collect for jobs already added; show a job's output; run the dispatcher
  ([reference](machines.md#the-job-queue)).

`contact`
: Measure first contact in re-simulated replays, where the opening dataset
  ends each opening (`--report` prints the tables).

`dataset`
: Build the opening dataset `openings_v2`, which gives the decision table its
  players and splits, from the tables of the parsed replays (`--stats` prints
  the tables of [`openings-dataset.md`](openings-dataset.md);
  [workflow](workflows.md#building-the-opening-dataset)).

`clean-games`
: Write game and player verdicts and reasons to `games.parquet` and
  `players.parquet`. Check header rules, stops, idle players, widgets,
  far-below-lobby players and periodic orders from the parsed-replay tables,
  and takeovers from the state in `--state DIR` (repeatable, default
  `data/state-v8`); `--state-only` keeps the replays' signals and checks the
  state again, after a re-simulation batch
  ([research](../research/clean-games.md),
  [ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md)).

`baseline`
: Fit, score and save the counting baselines of the next build order on the
  opening dataset.

`context sample|build|check|measure`
: Draw the games the decision table is built from, clean games only
  (`--clean-games DIR`); build it from the orders of re-simulated games and
  their state, whole games by default (`--span`, `--games-per-chunk`,
  `--keep-roles-of`; a stopped build goes on where it stopped); check the
  join; measure what the state adds
  ([workflow](workflows.md#building-the-decision-table)).

`context policy`
: Build the policy table: the decision table's orders with their place or
  target, and each game's units, features, metal spots, positions, structures'
  health and sight over time (`--workers`, `--games-per-chunk`; a stopped
  build goes on where it stopped)
  ([reference](context-dataset.md#the-policy-table-policy_v2)).

`context rebuild`
: Rebuild from the re-simulated games, in order, the decision table, the
  policy table, the neural policy's samples, the army table and the army
  model's samples (`--only policy` stops before the army's); steps already
  complete are skipped and a stopped step goes on where it stopped
  (`--memory`, `--workers`, `--suffix` for a trial on a sample,
  `--numbering-from` for later games read with earlier samples). An output
  made from other inputs is refused, or with `--replace` built anew in
  `.replacing/` and swapped in once complete
  ([workflow](workflows.md#rebuilding-the-tables-from-state-format-8)).

`workflow plan`
: Print what a build from the re-simulated games would do, changing nothing
  but its own cache (`--no-cache` reads everything again): per step of
  `context rebuild` (same options) whether it is reused, renewed, runs,
  resumes or is refused, and why, with the estimated time, memory and disk
  peak of the steps that run, and the steps after the samples as not tracked
  yet. Check the game versions, the games' state tables, each step's inputs,
  the separate data disk's mount and the host's disk floors (`--host`). Exit
  with 1 when a check fails or the rebuild would stop at a step
  ([workflow](workflows.md#planning-a-build)).

`workflow run`
: Build what `workflow plan` (same options) finds out of date: renew the
  records it marks `renew` first, compare the steps it marks `compare`, then
  clean games here, then `context rebuild` as a job of the queue on this host,
  waited for through pauses (`--in-place` runs it here). Start nothing and
  exit with 1 when the plan fails a check; say `nothing to do` when everything
  is built ([workflow](workflows.md#running-a-build)).

`workflow compare`
: Build the 20 comparison games of `--sample` with the code as it is, through
  the last table whose code changed since its record (the decision or the
  policy table), into `data/scratch/workflow-compare/`, and write for each
  such table whether the stored one holds the same rows of them, in
  `data/cache/workflow-compare/`. `workflow run` starts it and plans again
  from the verdicts ([workflow](workflows.md#planning-a-build)).

`context queues`
: Count how many of the units the policy and army tables give an order took it
  in their queues (state format 8), and which took it that the tables lack
  ([research](../research/tables-of-format-8.md#queues)).

`analysis army --classes-only`
: Refresh `answering/unit_classes.parquet` from the installed game versions
  and unit vocabulary of `policy_v2` (or `--policy DIR`). The army builders
  check those inputs and the classification code before reuse. Keep earlier
  analysis parts and trained models with their original definitions.

`context army`, `context army-baselines`
: Build the army table: every army step of the policy table's clean games
  (`--clean-games DIR`) with its units, place or target and what the place
  lies at, every threat with what the player did after it and at a quiet
  moment, the decision points of a model that answers threats one by one, and
  the moments a team decides at for all its open threats together, with the
  threats joined and the player's gestures, and what happened at each threat
  (`--limit`, `--workers`, `--games-per-chunk`; a stopped build goes on where
  it stopped); score on its validation games the rules such a model has to
  beat, and print what the table holds ([reference](army-dataset.md),
  [research](../research/army-baselines.md)).

`policy prepare|train|score|export|vectors|rollout|draws`
: Prepare builder steps and idle factory checks for clean players in
  header-valid games checked in state (`--clean-games DIR`). Write each sample
  with its entities, strategy and batch orders to
  `data/cache/policy_samples_v6`. Read structure progress from the state
  tables (`--state-dir`). Train the policy by imitation on the GPU
  (`--no-entities`, `--no-strategy` for the ablations, `--epochs`,
  `--training-games`, `--width` for a network with every hidden size
  multiplied, `--entity-size` for the size of an entity's encoding,
  `--attention-layers` and `--attention-heads` for attention between the
  entities, `--attention-nearest` to let only the entities nearest to the
  builder attend, `--attention-spots` for how many of them are the nearest
  metal spots); score saved policies on a split against the first of them and
  the nearest-candidate baselines
  ([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md),
  [`neural-policy.md`](../research/neural-policy.md)); write a trained policy
  to the file the bot's library reads (`.r8onnx` next to it, with players'
  looks from the training's folder of looks or `--looks`), and the test
  vectors the library is checked with (`tests/models/policy_vectors.json`,
  `--attention` for `policy_attention_vectors.json`; with `--model`, a trained
  policy's, next to it) ([`policy-file.md`](policy-file.md)); decide the
  batches of held-out steps from the policy's own earlier orders, as the
  library does, and set them beside the players'; compare rules for drawing
  among early orders with `draws`
  ([workflow](workflows.md#training-the-neural-policy)).

`army prepare|train|score|rollout|export|vectors|reactions|outcomes|outcome-scores`
: Write the samples the army model learns from (one per gesture of every
  moment of the army table's clean games, `--clean-games DIR`, and one for
  "nothing more", with the open threats, the team's vector from the decision
  table, the entities near the threats and the player's gesture, into
  `data/cache/army_samples_v6`; without the gestures that only pass by a
  threat, or with `--targets all` every gesture, into
  `army_samples_v6_uncleaned`
  ([`army-dataset.md`](army-dataset.md#the-samples-and-their-targets)); a
  stopped run goes on where it stopped); train the model by imitation on the
  GPU (`--without enemies|remembered|hurt` for the ablations, `--epochs`,
  `--patience` to stop once the answer's validation loss stops falling,
  `--training-games`); score saved models on a split against rules fitted on
  the training split (whether to answer and go on, which threat, units and
  place); decide the moments of held-out games from the model's own earlier
  orders, drawn and most likely, set them beside the players' and, with
  `--against`, beside another rollout on the same threats, with how often a
  unit order took the unit from another threat's answer, how many moments have
  no answer and how often an answer turns a unit to another kind of answer
  within 7 s, for the model and the players; write a model to the file the
  bot's library reads and the test vectors the library is checked with
  ([`army-model-file.md`](army-model-file.md)); export the players' times to
  their first answer to a threat, the bot's reaction delays
  (`ai/Reason8/army_reactions.json`)
  ([ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md),
  [`army-model.md`](../research/army-model.md)); write how the fight went
  after every moment of the army table, the metal the player's side destroyed
  and lost at the open threats, into `data/datasets/army_v5_outcomes`
  ([`army-dataset.md`](army-dataset.md#the-outcome-of-each-moment)); and
  measure on test games how much of that the state at the moment and the
  player's answer tell, with models fitted on `--training-parts` chunks of the
  samples of every gesture, and set answered moments beside those left alone
  ([`army-outcomes.md`](../research/army-outcomes.md)).

`bot export-reactions`, `bot export-factory-counts`, `bot export-next-order`, `bot build`
: Export the bot's reaction delays, how many units a player's factory order
  makes, and what it needs besides the model to decide builders' next orders,
  into `ai/Reason8`; build the Reason8 AI from BARb, our build of BARb's
  library, `ai/Reason8` and the neural policy (`--policy`, by default
  `neural_policy_v4_attention_stage2_opt1_v4`). The Reason8 build requires an
  exported `.r8onnx` file. `--army-model` also installs an experimental army
  enabled in a game with `army_control=threats`. For `army_control=general`,
  pass `--army-general MODEL` with the
  [combined export](../research/learned-retreat.md). The default army
  controller remains BARb. `--limits-only` builds `BARbLimited`, stock BARb
  under the bot's limits, without a policy, and with the marker
  `reason8/honours_cheating` that lets it take BARb's option `cheating`. A
  `BARbLimited` folder built before the marker existed ignores the option with
  the current library until it is built again with `--limits-only`
  ([workflow](workflows.md#exporting-for-the-bot-and-building-it),
  [`policy-file.md`](policy-file.md#in-the-bot)).

`bot game`, `bot check`
: Write the start script of an 8v8 AI game; check from a replay, the bot's
  event file ([`event-file.md`](event-file.md)) and the engine log
  (`--infolog`, required) that the model decided the AI's orders; with
  `--state`, compare the inputs the library logged with the state export of
  the same game, the policy's entities and the army's threats and inputs among
  them. A mismatch in a policy map input fails the check. With `--policy`, set
  the game's looks at idle builders beside the players' looks of the file, by
  kind of builder, the share left at the first look against players' in the
  minutes the game covered: idle stretches longer than players' are a fault,
  shorter ones are allowed (ADR 0004). With `--max-decision-ms 50`, fail when
  a builder decision, general placement or retreat check takes over 50 ms;
  with an army model, what it answered and every unit handed back
  ([workflow](workflows.md#running-a-headless-game-and-checking-it)).

`eval games|compare|report|openings|breakdown|fights`
: Play 8v8 games against stock BARb (or `--opponent BARbLimited`), to 20:30
  (`--minutes` for short 5 m / 10.5 m screens or another length; `--maps all`
  for all three maps; `--full-game` for `deathmode=com` to victory or cap), or
  interleave baseline and candidate runs in one batch with `eval compare`.
  `eval report` prints built metal and economy shares at 10:00 and 20:00
  (`--at-seconds` for other times) with per-game Student's *t* 95% intervals,
  plus `## By map` for multi-map runs and `## Win rate` for full games. Tell
  the bot's builds until first contact from human openings with `openings`;
  break every team's game down by minute across the full game (`--minutes` to
  cap; made, lost and where, killed, standing, army, stalls, idle build power)
  with `breakdown` (`--summary` for per-AI totals); measure the fights at
  every threat and the economy at 10:00 of one run, or compare two with
  `fights` ([workflow](workflows.md#paired-evaluation-games)).

`eval production RUN [RUN ...]`
: Read saved `eval games` runs for Reason8 against stock BARb. Compare the
  metal cost of finished units standing at 10:00 and of fighters finished by
  factories through 5:00, 10:00, 15:00 and 20:00. Production excludes
  resurrected units and includes fighters lost after completion. The JSON
  gives both metal sums and their ratio on matched map, seed, faction and
  start position, overall and by map and faction. With multiple runs it
  reports each run and the pooled matched starts. The command exits with an
  error for incomplete matches, missing measurements or mixed builds. Use
  `--data-dir` to point to the installed game data if it lives outside
  `data/bar`.

`eval scenario|scenario-compare|scenario-from-state`
: Play short games from a fixed situation (a scenario file: a raid on the
  bot's extractors, a push on its front, its commander in danger; `all` plays
  every one; `--jobs N` runs games in parallel) and measure what the bot lost,
  killed and answered; compare two builds by the games each played, with an
  interval per measure; write a scenario from a minute of a game the bot
  played ([workflow](workflows.md#scripted-scenarios),
  [ADR 0019](../decisions/0019-check-fixed-situations-with-scripted-scenarios.md)).

`analysis opening-shift|map-meta|apm|reactions|play-quality|player-objectives|orders|army|pings|state-trial`
: The measurements behind the research on balance patches, on the opening meta
  of each start position, on how many actions per minute people take, on how
  long they take to give an idle unit new orders, on scores of how well a
  player played the opening, on objectives per player (the game's milestones
  and strikes, and measures by role, against the team's result), on how many
  orders one action holds, and on army orders, threats, the answers to them
  and fights, and on how often players ping the map near threats (`--report`
  prints the tables). Run a trial of a new state format: what whole games cost
  and what the new lines add (`--verify` checks the games played, the report
  compares them with their earlier runs)
  ([workflow](workflows.md#a-trial-of-a-new-state-format)).

## Using the S3 bucket

The shared copy of the data directory lives in a private S3 bucket
([ADR 0010](../decisions/0010-download-and-store-the-data.md)). Using it is
opt-in: ask the maintainer for access, configure AWS credentials as usual
(`aws configure` or `aws login`), and name the bucket:

```sh
export REASON8_S3_URI=s3://<bucket>       # or pass --s3-uri to each command
uv run reason8 sync push --dry-run        # what a push would copy, per area
uv run reason8 sync push                  # data/ -> bucket: the default areas
uv run reason8 sync pull                  # bucket -> data/: the same
uv run reason8 sync pull datasets samples # areas outside the default
uv run reason8 sync pull tables --since 2026-11-01 --until 2026-11-08  # a week
```

With no area named, `sync` copies what is expensive to recompute:

`replays`, `matches`
: The downloaded replays and their manifest, and the match dumps: BAR's
  servers give one replay a second, and old replays expire there.

`tables`
: The parsed tables and their index: parsing every replay again takes hours.

`state-v8`
: The whole games the current tables are built from, re-simulated in the state
  format the code names: re-simulating them takes days.

`models`
: Every network and baseline in `models/` (`.pt`, `.r8onnx`, `.r8army`,
  `.json`): each network took GPU hours to train. The `.checkpoint.pt` files
  of trainings that did not finish are left out.

Other areas are copied only when named:

`datasets`
: The newest complete version of each derived table in `datasets/`: the
  decision, policy, army and openings tables. They rebuild from the state in
  hours, and their formats change often.

`samples`
: The newest complete version of each sample cache in `cache/`: the samples of
  the builders' policy and of the army model. They rebuild from the tables in
  hours, and a new format is often being built.

`state`, other `state-NAME`
: Re-simulated games in earlier formats: `state` holds the 10-minute games of
  state format 5.

The newest complete version is the highest-numbered `<name>_v<n>` directory
that has its `manifest.json`, which every build writes last, on the side
copied from. A version built on a branch not merged yet goes as soon as it is
complete, and a new version needs no change to `sync`.

Earlier versions stay local, so the bucket holds one complete copy of each.
Each version of the builders' samples hard-links the arrays it shares with the
one before (`policy_samples_v6` with `v4` and `v2`), but S3 has no hard links:
the three would take about 240 GB there instead of the 86 GB of the newest
alone. The bucket holds every file of the newest in full, so a pull gives a
complete cache that needs no earlier version; it takes the full size on disk
and shares no space with other versions.

`sync` copies files that are missing or differ in size, merges the manifest
and the parse index, and never deletes anything: a version that is no longer
the newest stays in the bucket until the maintainer removes it. All the
transfers of a run share `--jobs` threads (8 by default), which also send the
parts of large files in parallel. A file whose transfer was interrupted is
missing on the other side, so running the same command again copies it again,
whole, and skips what already arrived. With the bucket configured,
`reason8 download` looks there before asking BAR's servers and uploads what it
downloads from them.

An interrupted transfer of a large file leaves its parts already sent in the
bucket, unseen by `aws s3 ls` but billed as storage. The bucket has a
lifecycle rule that discards such unfinished uploads 7 days after they
started, long after any run that could still finish them. A new bucket gets
the same rule with:

```sh
aws s3api put-bucket-lifecycle-configuration --bucket <bucket> \
  --lifecycle-configuration '{"Rules": [{"ID": "abort-incomplete-multipart-uploads",
    "Status": "Enabled", "Filter": {},
    "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 7}}]}'
```
