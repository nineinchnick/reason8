# Commands

What every `reason8` command does, grouped by the task it serves. Run one as
`uv run reason8 <command>`. `--help` on it lists all its options; this page
names only the ones that change what a command does.

To see commands in the order you run them, read
[`workflows.md`](workflows.md). To release a new model, start at
[Shipping a new model](workflows.md#shipping-a-new-model).
[Machine-learning terms](architecture.md#the-terms).

## Options that mean the same everywhere

`--out PATH`
: Where the result goes. Most commands have a default in the data directory.
  `headless batch` and `bot export-next-order` call it `--out-dir`.

`--data-dir DIR`
: The *content folder* with the installed engines, game versions and maps, as
  `headless setup` fetches them (`data/bar` in the examples). It is not the
  data directory, which only the variable `$REASON8_DATA_DIR` sets.

`--dry-run`
: Print what would happen and change nothing.

`--jobs N`, `--workers N`
: How much runs at once. `--jobs` counts items such as games, replays or days.
  `--workers` counts the processes that build a table or samples.

`--force`, `--overwrite`, `--replace`
: `--force` does finished data work again. `--overwrite` allows a finished
  model or export to be replaced. `--replace` builds a table or samples anew
  beside the old ones and then swaps them in.

`--host NAME`
: A host of the [job queue](machines.md#the-job-queue), by its name in
  `hosts.toml`.

`--policy`, `--policy-table`
: `--policy` is the builders' trained model. `--policy-table` is the table it
  learns from. `context army` and `analysis army` call that table `--policy`.

## Data

`download`
: Download the match dumps and the replays to learn from, politely
  (`--limit N`, `--since`, `--until`, `--retry-missing`;
  [workflow](workflows.md#getting-replays-and-match-data)).

`sync push|pull [AREA ...]`
: Copy the data directory to or from the private S3 bucket. Without an area it
  copies what is expensive to recompute ([areas](#using-the-s3-bucket)).
  `--since`, `--until` and `--match` narrow the files.

`parse [PATH ...]`
: Parse replays into Parquet tables: commands, selections, events, chat,
  players and more. It skips replays parsed before
  ([workflow](workflows.md#parsing-replays-into-tables)).

`header REPLAY`
: Print which engine, game version and map a replay needs.

`widgets`
: Read from the replays which user widgets each player had installed.

`make-fixture REPLAY DEST`
: Make the anonymised test fixture from a parsed replay.

`maps fetch`, `maps check`
: Fetch BAR's pinned map list. Measure how far real starts are from the
  recommended start positions.

`contact`
: Find when players first met the enemy in the re-simulated replays. The
  opening dataset ends each opening there.

`dataset`
: Build the opening dataset `openings_v2`, which gives the decision table its
  players and splits (`--stats` prints [its tables](openings-dataset.md);
  [workflow](workflows.md#building-the-opening-dataset)).

`clean-games`
: Decide which games and players are good examples to learn from, with the
  reasons ([research](../research/clean-games.md)). `--state-only` checks only
  the re-simulated state again, after a new batch.

`baseline`
: Train, score and save the counting baselines, simple models of the next
  build order to compare against.

## Re-simulating replays

`headless setup`, `headless run`, `headless batch`
: Fetch an engine, game and map. Play one game or play back one replay without
  graphics. Play many replays and keep their state
  ([workflow](workflows.md#re-simulating-replays-for-game-state)).

`headless list`
: Write the list of replays for a batch from a sample. `--parts` or
  `--weights` split it between machines, and `--first` takes only the first
  games.

`headless state`, `headless tables`
: Summarise a state file. Convert state files to Parquet tables, or check them
  with `--check`.

`cloud up|content|run|status|down|worker`
: Re-simulate a batch on EC2 spot instances ([reference](cloud.md)). `up`
  creates the workers' stack, `content` uploads engines, games and maps, `run`
  queues the games of a list, `status` shows progress and cost, and `down`
  stops it. `worker` runs on each instance, not by hand.

## The job queue

These commands run on the host with the dispatcher.
[`machines.md`](machines.md#the-job-queue) explains the queue and what a job
must be.

`jobs add`
: Add a job, or several with `--each`, `--each-line FILE` or `--count N`.
  State what it needs (`--threads`, `--memory-gb`, `--engines`, `--gpu`,
  `--host`), its `--priority`, and either `--reads DIR` for each folder of
  samples it reads or `--no-samples`. `--stage` syncs local inputs to the host
  before launch; `--result` and `--collect` bring its outputs back.

`jobs status`, `jobs logs JOB`, `jobs wait JOB ...`
: Show what runs where, what waits and why a host starts nothing. Print the
  end of a job's output. Wait until jobs are done (exit 0) or one has failed
  (exit 1).

`jobs pause`, `jobs resume`
: Stop the jobs of the attended hosts, named ones or `--all`, and let them
  take work again. Agents give `--reason` and `--by`.

`jobs is-paused HOST`
: Tell a script by the exit code whether a host is paused (0) or not (1).
  `--assert-running` turns it round, for scripts that must stop at a pause
  ([how](machines.md#the-job-queue)).

`jobs wake HOST`
: Wake a sleeping host now. `--wait` waits until it answers (exit 0) or gives
  up (exit 1). The dispatcher wakes resumed hosts by itself when a job waits
  ([how](machines.md#waking-a-sleeping-host)).

`jobs cancel`, `jobs retry`, `jobs reprioritize`, `jobs rebalance`
: Cancel jobs or put failed ones back. Change the priority of jobs by name.
  Move queued jobs [to another host](machines.md#moving-queued-jobs).

`jobs collect`, `jobs set-collect`
: Bring the declared outputs of finished jobs over now. Declare what to
  collect for jobs already added
  ([details](machines.md#bringing-outputs-back-to-fractal)).

`jobs dispatch`
: Run the dispatcher in the foreground. It normally runs as a system service.

## Tables and samples

`context sample`
: Draw the games that the decision table is built from.

`context build`, `context check`, `context measure`
: Build the decision table: each order of the re-simulated games with the
  state just before it. Check it against the state. Measure what each kind of
  state adds to a prediction ([workflow](workflows.md#one-table-by-hand)).

`context policy`
: Build [the policy table](context-dataset.md#the-policy-table-policy_v2): the
  same orders with their place or target, and each game's units, features and
  metal spots over time.

`context army`, `context army-baselines`
: Build [the army table](army-dataset.md): army orders, threats and what
  players did about them. Score the simple rules that an army model has to
  beat.

`context queues`
: Check how many units that the tables give an order really had it in their
  queue ([research](../research/tables-of-format-8.md#queues)).

`context rebuild`
: Build the tables and the policy's samples in order and skip what is finished
  (`--only policy` stops before the army table, `--only army` builds the army
  model's samples, which the default leaves out;
  [workflow](workflows.md#rebuilding-the-tables-from-state-format-8)).

`workflow plan`
: Print what a build from the re-simulated games would reuse and run, with the
  time, memory and disk it needs. Exit with 1 when a check fails
  ([workflow](workflows.md#planning-a-build)).

`workflow run`
: Build what the plan finds out of date, through the job queue or with
  `--in-place` here ([workflow](workflows.md#running-a-build)). With
  `--candidate NAME --train` it goes on to
  [an installed test bot](workflows.md#building-a-candidate-bot).

`workflow health`
: Report each saved model's errors on the games it trained on and on others.

`workflow compare`, `workflow run-step`
: Parts of `workflow run`, which starts them. `compare` checks whether changed
  code still gives the same rows. `run-step` runs one step of a candidate.

## Models

The builders' policy decides what builders and factories do. The army model
answers threats, and the army general places the whole army.

`policy prepare`, `policy train`
: Write the samples the policy learns from. Train it on the GPU to predict
  players' orders ([workflow](workflows.md#training-the-neural-policy)).

`policy score`, `policy rollout`, `policy draws`
: Score trained policies on games kept out of training. Let a policy decide
  whole batches from its own earlier orders, as in the game. Compare rules for
  picking among the likely first orders.

`policy export`, `policy vectors`
: Write a policy to the file the bot reads (`.r8onnx`). Write the test
  vectors, example inputs with the right answers, that the library is checked
  with ([`policy-file.md`](policy-file.md)).

`policy gate CANDIDATE.pt ...`
: Compare trained policies with the shipped one, or with `--baseline`, on held
  out games before you play any. It exits with 0 when every candidate is
  within the limits, 1 when one is not and 2 when they cannot be compared.
: *What it compares:* the log-loss (how surprised a policy is by what players
  did; lower is better), the share of orders guessed right, and how likely it
  is to choose extractors, energy, gantries or first-tier factories, early and
  late and per faction.
: *Limits:* the log-loss is held to `--anchor`, the policy the candidate was
  fine-tuned from, and the rest to the baseline. `--help` lists the options.
  `inf` turns off a `--max-` limit and `0` a `--min-` one.
: *Reading a pass:* worth playing, not proven better. The limits come from
  only four trainings played in games. Compare a policy trained from scratch
  with another trained from scratch, since the shipped one is fine-tuned.
: *Time:* three policies take about 20 minutes on 12 threads.
  `--limit-parts N` gives a quick look, and `--device cuda` uses the GPU, in
  the same full precision as the CPU.

`policy retrain --out DIR --name NAME`
: Prepare samples when there are none, then train, export, write test vectors
  and run the gate ([workflow](workflows.md#1-retrain-the-builders-policy)).
  It trains from scratch, or fine-tunes with `--init-from FILE.pt`, with the
  shipped settings. `--train-options` changes them.
: *Exit code:* 0 when the candidate passes, a failed step's own code, or 2
  when a check fails before the first step. `--dry-run` prints the checks and
  commands only. `--check-s3` also tests the S3 login.
: *Samples:* finished ones are used as they are. When they are out of date it
  stops. `--rebuild-samples` replaces them, and `--keep-samples` uses them
  anyway. Rebuild samples of `context rebuild` with that command.
: *Resuming:* `--resume` skips finished steps whose command and files are the
  same, and continues a stopped training from its checkpoint. The record is
  `DIR/retrain.json`. `DIR/NAME.provenance.json` is
  [the part of it that a release publishes](shipped-models.md#how-a-model-was-made).

`army export-general RUN --packed DIR --out DIR`
: Write the folder the bot reads for an army general from its training run,
  and check it. `--retreat-from` adds the learned retreat of an existing
  general. `provenance.json` in the folder records how it was made
  ([workflow](workflows.md#2-export-the-army-general),
  [the files](army-general-file.md)).

`army prepare`, `army train`, `army score`, `army rollout`
: The same steps as the policy's, for the army model that answers threats
  ([`army-dataset.md`](army-dataset.md#the-samples-and-their-targets),
  [`army-model.md`](../research/army-model.md)). `train --without enemies`
  leaves out one group of inputs. `rollout --against` compares two models on
  the same threats.

`army export`, `army vectors`
: Write an army model to the file the bot reads (`.r8army`), and its test
  vectors ([`army-model-file.md`](army-model-file.md)).

`army reactions`
: Write how long players take to answer a threat, which the bot copies
  (`ai/Reason8/army_reactions.json`).

`army orders`
: Extract the army orders of some matches, with or without a threat.

`army outcomes`, `army outcome-scores`
: Write how the fight went after each moment of the army table. Measure how
  much of that the state and the player's answer foretell
  ([`army-outcomes.md`](../research/army-outcomes.md)).

## The bot

`bot build`
: Install Reason8 into an engine copy (`--engine-copy`) or an AI folder
  (`--skirmish-dir`), with the [shipped models](shipped-models.md) or the ones
  you name. `--limits-only` builds `BARbLimited`: stock BARb under the bot's
  limits ([workflow](workflows.md#exporting-for-the-bot-and-building-it)).

`bot promote`
: Check a trained candidate and copy it to the data directory's `models/`. A
  policy's `.pt` file goes along, from the same folder or `--checkpoint`.
  `--ship` makes it the default of `bot build` and of a release. `--sync`
  uploads the models to S3 ([workflow](workflows.md#5-promote-it)).
: *Provenance:* the record of how the candidate was made goes along, from next
  to it or `--provenance FILE`. `--benchmark FILE` adds the result of
  `eval scoreboard --json FILE`
  ([what is checked](shipped-models.md#how-a-model-was-made)).

`bot export-reactions`, `bot export-factory-counts`, `bot export-next-order`
: Write the data files that the bot uses besides its models into `ai/Reason8`:
  reaction delays, units per factory order, and usual metal spots.

`bot game`
: Write the start script of an 8v8 game between AIs, for `headless run`.

`bot check REPLAY --infolog FILE`
: Check from a replay and its logs that the model decided the orders and the
  bot kept its limits. `--state` compares the model's inputs with the recorded
  state. `--max-decision-ms 50` fails on slow decisions, and
  `--governor defer` on a game played without the action budget
  ([workflow](workflows.md#running-a-headless-game-and-checking-it)).

## Evaluation

[Paired evaluation games](workflows.md#paired-evaluation-games) says which of
these to use when.

`eval games`, `eval compare`
: Play 8v8 games against BARb or another `--opponent`, each seed from both
  sides. `compare` plays two versions of the bot in one batch. `--minutes`
  sets the length, and `--full-game` plays to a commander's death.

`eval report`
: Compare the economy with the opponent's at 10:00 and 20:00, per map, with
  the win rate of full games.

`eval benchmark`
: Play balanced starts, with both sides and both faction orders on each map,
  here or with `--host` as jobs of the queue. It records which build was
  submitted, and a worker with other files refuses to play
  ([reference](evaluation.md#matched-benchmarks)).

`eval scoreboard RUN`
: Check the games of a benchmark and print wins, economy, fights and decision
  times. `--baseline RUN` compares the same starts. `--json FILE` writes the
  numbers, which `bot promote --benchmark` reads.

`eval diagnose RUN`
: Print a plain-English diagnostic report explaining why a benchmark won, drew
  or lost: red flags with check status, broken-down alive metal, Build Power
  per Metal/s, empty factory time by tier, tech milestones, role totals and
  per-seat combat commander losses, and symmetric local fight exchanges by
  domain and engagement type. Standing metal, economy/factories and milestones
  include Stock BARb and cached 60-game human 8v8 (>= 25 min) references; the
  role table includes Stock BARb and Human army columns in single-arm mode,
  while `--baseline RUN` compares Candidate vs Baseline on matched starts
  (keeping Human combat commander losses as reference). `--json` writes
  structured JSON.

`eval screen-eco`
: Run the fast authentic-clock 8v8 economy and builder screen from frame 0 in
  three fail-fast stages (`5m`: 3 starts to 5.5 min, `10m`: 3 starts to 10.5
  min, `20m`: 2 starts to 20.5 min). `--seed N` selects the match seed
  (default `671`; use e.g. `--seed 672` to confirm borderline Stage 2 or Stage
  3 failures). Enforces hard health gates (0 broken/crashed/wrong-clock
  starts, complete release/governor accounting and defer windows under ADR
  0004, `<= 50 ms` unrounded decision latency) and calibrated v4/BARb
  regression ceilings on army, factory utilization, Build Power per Metal/s,
  and tech timing. Stops after the first failing stage unless `--no-fail-fast`
  is set. `--dry-run` prints planned starts, resolved or unresolved AI
  options, and thresholds without launching engines; `--resume` preflights all
  selected stages and reuses matching saved starts; `--score-only` (alias
  `--measure-again`) re-scores saved stage folders; `--baseline DIR` adds
  matched baseline values (pre-validated before live launch; isolated from
  candidate verdict during scoring); `--json` writes strict JSON to stdout
  (with progress sent to stderr) or a file. Exits 0 only on full ADR 0004
  `PASS` (non-default limits report `PASS (limits off)` and exit 1).

`eval fights RUN [OTHER]`
: Measure the fights at every threat, and tell whether two runs differ
  ([how](evaluation.md#telling-runs-apart)).

`eval breakdown RUN ...`
: Break each team's game down by minute: what it made, lost and killed, and
  when it stalled. `--humans MAP` does the same for human games.

`eval production RUN ...`
: Compare the finished units standing at 10:00 and the fighters produced by
  20:00, on matched starts against stock BARb. It fails on incomplete matches
  and mixed builds.

`eval openings RUN`
: Measure how easily a program tells the bot's openings from human ones
  ([method](evaluation.md#human-likeness)).

`eval scenario NAME`, `eval scenario-compare`, `eval scenario-from-state`
: Play short games from a fixed situation. Compare two builds by them. Write a
  new scenario from a game between AIs
  ([workflow](workflows.md#scripted-scenarios)).

## Analysis

The measurements behind the research docs. Most print the tables of an earlier
run with `--report`.

`analysis apm|orders|reactions`
: How many actions a minute people take, how many orders one action holds, and
  how long people take to notice an idle unit.

`analysis opening-shift|map-meta|play-quality|player-objectives`
: How openings change between balance patches, what players build at each
  start position, how well one player played, and which of a player's
  objectives tell the team's result.

`analysis army|pings`
: Army orders, threats and fights, and how map pings follow threats.
  `analysis army --classes-only` refreshes `answering/unit_classes.parquet`,
  the unit classes that the army's steps read.

`analysis state-trial`
: What whole games cost in a new state format, and what the format adds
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
the newest stays in the bucket until the maintainer removes it. With the
bucket configured, `reason8 download` looks there before asking BAR's servers
and uploads what it downloads from them.

All the transfers of a run share `--jobs` threads (8 by default), which also
send the parts of large files in parallel. A file whose transfer was
interrupted is missing on the other side, so running the same command again
copies it again, whole, and skips what already arrived.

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
