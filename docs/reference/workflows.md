# Workflows

Which commands to run, and in which order, for each usual task. To train a new
model and release it, follow [Shipping a new model](#shipping-a-new-model)
from top to bottom. The other sections cover one task each.

| you want to                         | read                                                                        |
| ----------------------------------- | --------------------------------------------------------------------------- |
| train, check and release a model    | [Shipping a new model](#shipping-a-new-model)                               |
| set up a new machine                | [Sharing the data through the bucket](#sharing-the-data-through-the-bucket) |
| add replays to learn from           | [Getting replays and match data](#getting-replays-and-match-data)           |
| recover the state of replayed games | [Re-simulating replays](#re-simulating-replays-for-game-state)              |
| rebuild the tables and samples      | [Planning a build](#planning-a-build)                                       |
| build the bot and check one game    | [Exporting for the bot](#exporting-for-the-bot-and-building-it)             |
| compare two versions of the bot     | [Paired evaluation games](#paired-evaluation-games)                         |
| play against the bot                | [Playing a lobby game](#playing-a-lobby-game-with-the-bot)                  |

[`commands.md`](commands.md) lists every command, and
`uv run reason8 <command> --help` its options. The
[README](../../README.md#how-it-works) shows how the parts fit together.
[Machine-learning terms](architecture.md#the-terms) are explained in plain
words.

These names appear in the diagrams:

`reason8`
: The command line of this repo (`reason8/cli.py`), run as
  `uv run reason8 <command>`.

The data directory
: `data/` in the repo, or `$REASON8_DATA_DIR`: replays, tables, state files,
  datasets and models. Git-ignored; replays hold players' names. The layout is
  in [`dataset.md`](dataset.md#data-layout).

The content folder
: `data/bar` in the examples, given with `--data-dir`: engines, game versions
  and maps for the headless engine, fetched by `reason8 headless setup`. It is
  a different folder from the data directory.

The headless engine
: `spring-headless`, the game engine without graphics, run by
  `reason8 headless run` and the commands built on it.

The state export widget
: `reason8/headless/widgets/reason8_state_export.lua`, installed into every
  headless run: a spectator that writes the game state to a file.

BARb and our library
: BARb is the AI that ships with BAR. The Reason8 AI is BARb's library, built
  by us with a command governor, the model's next orders and live state
  (`ai/native`), and BARb's scripts with our hooks (`ai/Reason8`). See
  [`in-game.md`](in-game.md).

## Shipping a new model

From training to archives that people can install. Each step catches a problem
before the next, more expensive one, so stop at the first that fails.

```mermaid
flowchart LR
    samples[("samples")]
    armyrun[("army training run")]
    retrain["1. policy retrain<br/>train and gate"]
    export["2. army export-general"]
    build["3. bot build"]
    benchmark["4. eval benchmark"]
    scoreboard["eval scoreboard"]
    promote["5. bot promote<br/>--ship --sync"]
    tag["6. push a tag v*"]
    release["GitHub release:<br/>Linux and Windows zips"]

    samples --> retrain --> build
    armyrun --> export --> build
    build --> benchmark --> scoreboard --> promote --> tag --> release
```

The two models are independent. Skip step 1 or step 2 when only the other
model changed.

This path starts from finished samples. When the games or tables changed too,
let [`workflow run --candidate`](#building-a-candidate-bot) rebuild them and
train both models. It leaves an installed test bot, which goes on at step 4.

### 1. Retrain the builders' policy

The policy is the network that gives builders and factories their orders.
`policy retrain` trains it, exports it for the bot and runs `policy gate`. The
gate compares it with the shipped policy on games kept out of training, which
costs minutes instead of hours of play.

The shipped policy was trained in two stages. Stage 1 learns to predict
players' orders. Stage 2 trains that model further (*fine-tuning*) and gives
more weight to players who did well and to orders that matter more.

```sh
# what would run, and whether every file it needs is there
uv run reason8 policy retrain --name neural_policy_v6_seed1 \
    --out data/runs/v6-stage1 --dry-run

# stage 1, compared with the shipped policy's own stage 1
uv run reason8 policy retrain --name neural_policy_v6_seed1 \
    --out data/runs/v6-stage1 \
    --baseline data/models/neural_policy_v4_attention_seed1.pt

# stage 2, compared with the shipped policy
uv run reason8 policy retrain --name neural_policy_v6 \
    --out data/runs/v6-stage2 \
    --init-from data/runs/v6-stage1/neural_policy_v6_seed1.pt
```

The command exits with 0 when the candidate passes the gate and with 1 when it
fails. The report is `gate.md` in the run's folder. After a stop, repeat the
same command with `--resume`. To judge other files, run
[`policy gate`](commands.md#models) by itself.

When the baseline was trained on other samples than yours, the gate also needs
its exported `.r8onnx` next to its `.pt`. The dry run says so.

Next to the exported policy the run writes `neural_policy_v6.provenance.json`:
the commands, commits and file hashes of these steps, which a release
[publishes](#what-a-release-says-about-its-models).

A pass says that the candidate is worth playing, not that it plays better.
Train a candidate at least twice, with another `--train-options='--seed 2'`,
`--name` and `--out`, and play each training
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).

#### On a GPU host through the queue

The [job queue](machines.md#the-job-queue) runs the same command on another
machine. The samples and the baseline model must be on that host.

```sh
uv run reason8 jobs resume ryzen     # when it is paused
uv run reason8 jobs add --name retrain-v6 --host ryzen --commit HEAD \
    --gpu --threads 4 --memory-gb 18 --attempts 1 \
    --reads "<samples on that host>" --result run \
    'run="$REASON8_JOB_DIR/run"
     reason8 policy retrain --name neural_policy_v6_seed1 --out "$run" \
         --samples "<samples on that host>" \
         --baseline "$REASON8_DATA_DIR/models/neural_policy_v4_attention_seed1.pt" \
         $([ -f "$run/retrain.json" ] && echo --resume)'
```

The dispatcher wakes a sleeping host for a queued job when `hosts.toml` says
[how to wake it](machines.md#waking-a-sleeping-host). To wake it now, run
`uv run reason8 jobs wake ryzen --wait`. Neither starts work on a paused host.

After a pause the job goes on from its checkpoint. The run's folder comes back
to `data/jobs/results/<job id>/run`. A candidate that fails the gate ends as a
failed job and its folder stays on the host. Its report is in
`uv run reason8 jobs logs <job id>`.

### 2. Export the army general

The army general is the network that places the whole army. Its training has
no `reason8` command yet: follow
[the training recipe](../research/learned-retreat.md#train-with-the-same-games-and-settings).
Then turn the training run into the folder that the bot reads:

```sh
uv run reason8 army export-general <training run> \
    --packed <packed examples> \
    --unit-classes <examples>/unit_kinds.parquet \
    --retreat-from army_general_v5 \
    --out data/scratch/army_general_v6
```

`--retreat-from` copies the learned retreat of an existing general, which
decides when a damaged unit pulls back. The command checks the exported
network against PyTorch and every file against its recorded hash before it
puts the folder in place. It exports a general that only places the army. One
that also decides pushes comes from
[`tools.export_army_general_push`](army-general-file.md#a-general-that-decides-pushes).
The folder's `provenance.json` holds this command, the command and commit that
started the training, and its settings. For a run trained before the trainer
recorded its command, it holds the settings alone.

### 3. Build the candidate

Install the candidate into an engine copy of its own, so that the released
build stays as it is:

```sh
uv run reason8 bot build --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --policy data/runs/v6-stage2/neural_policy_v6.r8onnx \
    --army-general data/scratch/army_general_v6 \
    --engine-copy data/bar/engine-variants/candidate
```

The benchmark needs a build with an army general. When you skipped step 2,
leave `--army-general` out: the build then takes the shipped one.

Check [one game](#running-a-headless-game-and-checking-it) before a whole
benchmark. The other options are in
[Exporting for the bot and building it](#exporting-for-the-bot-and-building-it).

### 4. Benchmark it

`eval benchmark` plays full games from balanced starts: each seed gives both
sides and both faction orders on all three maps, 12 games. With `--host`
(repeatable) it adds one job per game to the queue. Unless `--host-engine-dir`
is given, each job uses `--stage-verified` to sync and verify the full
`--engine-dir` tree into a content-hashed folder under each host's data folder
(keep the source folder untouched on Fractal — including not playing local
games from it — until all benchmark games finish), and each worker reads its
`REASON8_BAR_DIR` from `hosts.toml`:

```sh
# fast authentic-clock economy and builder screen (5m -> 10m -> 20m, fail-fast)
uv run reason8 eval screen-eco --dry-run
uv run reason8 eval screen-eco \
    --engine-dir data/bar/engine-variants/candidate \
    --game "Beyond All Reason test-32018-ad135b9" \
    --out data/eval/screen-candidate

# the plan and its jobs; remove --dry-run to submit them
uv run reason8 eval benchmark --dry-run --host orb --host ryzen \
    --engine-dir data/bar/engine-variants/candidate \
    --game "Beyond All Reason test-32018-ad135b9" \
    --seeds 111-114 --full-game --minutes 45 --out data/eval/candidate

# once every game is back
uv run reason8 eval scoreboard data/eval/candidate \
    --baseline data/eval/base --json data/eval/candidate/scoreboard.json
uv run reason8 eval diagnose data/eval/candidate \
    --baseline data/eval/base --candidate-label "Candidate" \
    --baseline-label "Baseline"
```

`--baseline` names an earlier benchmark of the shipped bot on the same starts.
The scoreboard compares wins, economy, fights and decision times, and fails
when a replay breaks the bot's limits;
[Matched benchmarks](evaluation.md#matched-benchmarks) explains the scoreboard
columns. Keep the JSON file for the next step. `eval diagnose` turns the same
validated benchmark games into a plain-English Markdown (and optional
`--json`) report in about 1-2 minutes for 24 games in a single process. It
reports automatic red flags and check status, coverage notes, broken-down
standing metal, Build Power per Metal/s, empty Tier 1 and Tier 2+ factory
time, tech milestones, role totals and per-seat combat commander losses, and
symmetric local fight exchanges by domain and engagement type (its header
includes an inline reading guide). Standing metal, economy and factories, and
milestones include Stock BARb and 60-game human 8v8 (>= 25 min) references. In
single-arm mode the role table includes Stock BARb and Human army columns,
while `--baseline` compares Candidate vs Baseline (keeping Human combat
commander losses as reference); local fights compare candidate against
baseline. Before 48 full games, run the
[cheaper screens](machines.md#the-four-tier-fast-fail-evaluation-funnel).

### 5. Promote it

`bot promote` checks the candidate's files, copies them to `data/models/`,
names them in [`shipped_models.toml`](shipped-models.md) and uploads the
models to the bucket that the release reads. With a policy it also copies the
trained weights, the `.pt` file next to it, because the next gate compares
with them:

```sh
export REASON8_S3_URI=s3://<bucket>
uv run reason8 bot promote --ship \
    --policy data/runs/v6-stage2/neural_policy_v6.r8onnx \
    --benchmark data/eval/candidate/scoreboard.json
uv run reason8 bot promote --ship --sync \
    --army-general data/scratch/army_general_v6 \
    --benchmark data/eval/candidate/scoreboard.json
```

`--benchmark` adds the wins and the scoreboard's command to the model's
[provenance](shipped-models.md#how-a-model-was-made). The benchmark must have
played this very model. A report that does not list what its games played is
refused. Score the saved games again where
[the scorer still takes them](evaluation.md#matched-benchmarks), else play new
ones.

To see first what a command would copy and change, run it with `--dry-run` and
without `--sync`. Pass `--sync` on the last command only, since it uploads all
of `data/models/`. `--sync-dry-run` promotes and only lists the upload. Then
commit `shipped_models.toml` in a pull request, with every doc that names the
old model.

### 6. Tag the release

After the pull request is merged, push a tag. GitHub Actions builds, checks
and packs the bot for Linux and Windows and leaves a draft release:

```sh
gh workflow run release.yml          # a dry run on main: no release
git fetch origin && git tag v1.0.0 origin/main && git push origin v1.0.0
```

Try an archive from the draft, then publish it on GitHub.
[Cutting a release](#cutting-a-release) has the settings and what to do when
it fails.

## Sharing the data through the bucket

At the end of a working session, and on a new machine before anything else.
`sync push` copies what is expensive to recompute from the data directory to
the private S3 bucket. `sync pull` brings it to another machine:

```sh
export REASON8_S3_URI=s3://<bucket>
uv run reason8 sync push --dry-run   # the files and bytes per area
uv run reason8 sync push             # data/ -> bucket
uv run reason8 sync pull             # bucket -> data/, on the other machine
uv run reason8 sync push datasets samples   # only when named
```

By default it copies the replays, the parsed tables, the match dumps, the
re-simulated games of the current state format and the networks in `models/`.
Datasets and sample caches go only when named. Nothing is deleted on either
side, and a run that stops is finished by running it again.
[Using the S3 bucket](commands.md#using-the-s3-bucket) says what each area
holds and why.

## Getting replays and match data

Once on a new machine, and whenever there should be more games to learn from.
With access to the private S3 bucket, pull what others downloaded and parsed
instead of asking BAR's servers again. `reason8 download` takes the match
dumps, selects the training slice ([`dataset.md`](dataset.md)) and fetches its
replays one at a time, about one request a second.

```mermaid
sequenceDiagram
    actor Person
    participant Download as reason8 download
    participant Dumps as BAR match dumps
    participant Bucket as S3 bucket
    participant Storage as BAR replay storage
    participant Data as data directory
    Person->>Download: reason8 download --limit 100
    Download->>Dumps: matches, match_players
    Dumps-->>Data: matches/*.parquet
    Download->>Download: select the slice, order the queue
    loop each match until 100 replays are on disk
        alt in the bucket
            Bucket-->>Data: the replay
        else not in the bucket
            Storage-->>Data: the replay
            Download->>Bucket: upload it
        end
        Download->>Data: replays/date=DAY/*.sdfz, row in manifest.parquet
    end
```

Without a bucket configured the downloader only asks BAR's replay storage. A
replay already on disk is never asked for again.

```sh
uv run reason8 download --limit 100 --dry-run   # the first 100 of the queue
uv run reason8 download --limit 100             # and download them

# with the bucket
export REASON8_S3_URI=s3://<bucket>
uv run reason8 sync pull replays tables matches # bucket -> data/
uv run reason8 sync push                        # data/ -> bucket: everything

uv run reason8 maps fetch                       # once: BAR's pinned map list
```

## Parsing replays into tables

After downloading replays. A replay file stores the players' commands; parsing
turns them into Parquet tables (commands, selections, events, chat, start
picks, statistics, players, games and more) that every later pass reads
([`replay-format.md`](replay-format.md)). Replays parsed before are skipped.

```mermaid
sequenceDiagram
    actor Person
    participant Parse as reason8 parse
    participant Parser as sdfz-demo-parser
    participant Reader as reason8/replays/sdfz.py
    participant Data as data directory
    Person->>Parse: reason8 parse
    Parse->>Data: which replays the games tables list
    loop each replay, several at once
        Parse->>Parser: the replay
        Parser-->>Parse: header, players, statistics, packets
        Parse->>Reader: the replay
        Reader-->>Parse: the numeric command ids the parser drops
    end
    Parse->>Data: tables/date=DAY/DAY.TABLE.parquet
    Parse->>Data: tables/_index.jsonl, one line per replay
```

```sh
tools/fetch-parser.sh                                    # once: the pinned parser
uv run reason8 parse                                     # every new replay
uv run reason8 parse --since 2026-11-01 --until 2026-11-08   # some days
uv run reason8 widgets                                   # players' user widgets
uv run reason8 header REPLAY.sdfz                        # engine, game, map
```

`reason8 widgets` reads the widgets each player had installed straight from
the replays, into `data/widgets/`; the opening dataset flags openings played
with build-automation widgets from it.

## Building the opening dataset

After parsing, and again whenever more replays are parsed or more games are
re-simulated. The opening dataset `openings_v2` holds every player's build
orders up to their first contact with the enemy
([`openings-dataset.md`](openings-dataset.md)). Its games are split into
training, validation and test games.

Other steps read it as data. The decision table takes its players and splits
from it, the bot its usual metal spots, and the counting baselines (simple
models to compare against) are trained and scored on it. First contact is
measured on [re-simulated games](#re-simulating-replays-for-game-state) and
estimated per position for the others.

`reason8 clean-games` then says which games and players are good examples to
learn from ([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md)).
Drawn samples, re-simulation lists and the army's samples use whole clean
games. The builders' samples also keep the clean players of other games.

```mermaid
sequenceDiagram
    actor Person
    participant Contact as reason8 contact
    participant Dataset as reason8 dataset
    participant Baseline as reason8 baseline
    participant Data as data directory
    Person->>Contact: reason8 contact
    Contact->>Data: reads state/ and tables/
    Contact->>Data: contact/first_contact.parquet
    Person->>Dataset: reason8 dataset
    Dataset->>Data: reads tables/, maps-metadata/, contact/, widgets/
    Dataset->>Data: datasets/openings_v2/
    Person->>Baseline: reason8 baseline
    Baseline->>Data: reads datasets/openings_v2/
    Baseline-->>Person: scores on the validation split
    Baseline->>Data: models/ngram_v2.json
```

```sh
uv run reason8 contact                  # re-simulated games -> first contact
uv run reason8 dataset                  # -> data/datasets/openings_v2/
uv run reason8 dataset --stats          # the tables of openings-dataset.md
uv run reason8 clean-games              # -> data/datasets/clean_games/
uv run reason8 baseline                 # train, score validation, save
uv run reason8 baseline --split test    # score the counting baseline on held-out games
```

## Re-simulating replays for game state

A replay does not hold the state of the game: units, resources, what each team
saw. Playing it again in the headless engine with the state export widget
recovers it
([ADR 0012](../decisions/0012-re-simulate-replays-headlessly-for-game-state.md),
[`state-extraction.md`](../research/state-extraction.md)). Do it for one
replay to look at a game, and in a batch for first contact, reaction times and
the decision table. Only the exact engine and game version of the replay play
it back correctly, so they are fetched first.

### One replay

```mermaid
sequenceDiagram
    actor Person
    participant Setup as reason8 headless setup
    participant Sources as GitHub and BAR's CDN
    participant Run as reason8 headless run
    participant Engine as headless engine
    participant Widget as state export widget
    participant Files as state file
    Person->>Setup: --replay REPLAY.sdfz
    Setup->>Sources: engine, game version and map of its header
    Sources-->>Setup: into the content folder
    Person->>Run: --snapshots --out STATE REPLAY.sdfz
    Run->>Engine: start, with the widget installed
    loop every game second until the end or --max-frame
        Engine->>Widget: units, resources, events
        Widget->>Files: JSON lines
    end
    Run-->>Person: speed, memory, desync warnings
```

```sh
uv run reason8 headless setup --data-dir data/bar --replay REPLAY.sdfz
uv run reason8 headless run --data-dir data/bar --threads 1 --snapshots \
    --out X.jsonl REPLAY.sdfz
uv run reason8 headless state X.jsonl --builds   # sizes, counts, first builds
uv run reason8 headless tables X.jsonl           # Parquet tables next to it
```

A run that reports a desync was not re-simulated correctly and exits non-zero.

### A batch

A batch plays the games of a sample: by default the context sample, the games
the decision table is built from. `reason8 context sample` draws it once, with
a seed, and `reason8 headless list` writes the replays of its games that have
no state file yet and that the clean-games table calls clean, in parts when
several machines share the work. The parts do not overlap, so no two machines
play the same game.

```mermaid
sequenceDiagram
    actor Person
    participant Sample as reason8 context sample
    participant List as reason8 headless list
    participant Batch as reason8 headless batch
    participant Setup as headless setup
    participant Run as headless run
    participant Tables as headless tables
    participant Data as data directory
    Person->>Sample: once, --seed 48
    Sample->>Data: logs/context-sample.parquet and .json
    Person->>List: --out context.txt --parts 3
    List->>Data: reads the sample, which games have state
    List-->>Person: context.1.txt to context.3.txt, one per machine
    Person->>Batch: --list context.1.txt --jobs 6
    loop each replay without a state file
        Batch->>Setup: fetch what it needs, one replay at a time
        Batch->>Run: play it, up to --jobs engines at once
        Run->>Data: state-v8/date=DAY/NAME.jsonl.gz
        Batch->>Tables: convert it
        Tables->>Data: state-v8/date=DAY/NAME.TABLE.parquet
    end
    Batch-->>Person: one JSON line per replay
```

```sh
uv run reason8 context sample          # once: -> data/logs/context-sample.parquet
uv run reason8 headless list --state-dir data/state-v8 \
    --out data/workers/context.txt --weights 6,4,3
# on each machine, its part: whole games, 6 engines at once
uv run reason8 headless batch --data-dir data/bar --out-dir data/state-v8 \
    --jobs 6 --list data/workers/context.1.txt
uv run reason8 headless tables --state-dir data/state-v8 --check
uv run reason8 clean-games --state-only   # check the new games for takeovers
```

`context sample` also writes how the sample was drawn: the rule, the seed and
the counts per map. It does not overwrite a sample without `--force`. The
lists it leads to start with `#` lines that name the sample.

An engine needs 5 to 6 GB of memory, which decides `--jobs`. A stopped batch
can be run again: it skips replays with a state file. To share out what is
left, write the lists again. Without `--max-frame` a batch plays every game to
its end.

After a batch, `reason8 clean-games --state-only` checks the new games for a
player who took over a stopped teammate's army. That rule needs the state, and
the models' samples refuse games that were not checked.

The tables read `data/state-v8`, the whole games in state format 8. A new
format gets a folder of its own (`state-<name>`), so two formats never mix.
`reason8 headless tables --help` describes the tables of a game.

### A trial of a new state format

Before every game is played again in a new state format, a trial of the
sample's first games tells what it costs and what it adds. The games are
played to their end into an area of their own, checked, and compared with the
earlier runs of the same games; the JSON lines are deleted once the tables are
checked.

```sh
uv run reason8 headless list --out data/state-v8-trial/trial.txt --first 100 \
    --state-dir data/state-v8-trial/state
uv run reason8 headless batch --data-dir data/bar --out-dir data/state-v8-trial/state \
    --jobs 2 --timeout 10800 --set Reason8Timing=1 \
    --list data/state-v8-trial/trial.txt >> data/state-v8-trial/batch.log
uv run reason8 analysis state-trial --verify --prune   # checks, sizes per line
uv run reason8 analysis player-objectives --state-dir data/state-v8-trial/state \
    --out data/state-v8-trial/player-objectives --last-minute 60
uv run reason8 analysis state-trial > data/state-v8-trial/report.md
```

`Reason8Timing=1` makes the widget log its own time; the batch log then has,
per game, the simulation time to each game minute, so one whole run also tells
what a cut at any minute would have cost. The widget's `Reason8DamageEvents=1`
and `Reason8PositionUnits=3` write the alternatives format 8 chose against
(every damage event, the positions of the units engaged only) as extra lines,
to measure them again.

### A batch in the cloud

The same batch can run on EC2 spot instances: the games of a list go to a
queue, each instance plays five at a time and writes their state to the bucket
with the layout above, and the instances terminate themselves when the queue
is empty ([`cloud.md`](cloud.md),
[ADR 0013](../decisions/0013-re-simulate-in-bulk-on-spot-instances.md)).

```mermaid
flowchart LR
    list["list of replays"]
    queue[("SQS queue<br/>one game each")]
    workers["spot instances<br/>reason8 cloud worker"]
    bucket[("bucket<br/>replays/, state-v8/")]
    local[("data/state-v8/")]
    list -- "cloud run" --> queue
    queue --> workers
    bucket -- "replays" --> workers
    workers -- "state files, tables" --> bucket
    bucket -- "sync pull state-v8" --> local
```

```sh
uv run reason8 sync push replays            # the replays of the list, if not there yet
uv run reason8 cloud up                     # the stack, at the pushed HEAD
uv run reason8 cloud content --data-dir data/bar   # engines, games, maps
uv run reason8 cloud run --list data/workers/context.txt --instances 10 \
    --out-area state-v8
uv run reason8 cloud status
uv run reason8 sync pull state-v8           # -> data/state-v8
```

A list written for local machines works unchanged: only the replays' names
count. Games whose state is already in the bucket are left out, so pushing the
local state first (`reason8 sync push state-v8`) keeps them from being played
again.

## Rebuilding the tables from state format 8

Once the whole games of state format 8 are re-simulated. A game is complete
when its `game` table exists in `data/state-v8`. One command rebuilds the
decision table, the policy table, the builders' samples and the army table,
each from the ones before it ([`context-dataset.md`](context-dataset.md),
[`army-dataset.md`](army-dataset.md)).

It leaves out the samples of the [army model](army-model-file.md), the
experimental threat responder that is off by default. Nothing else reads them,
and the army general extracts its own examples. To train that model again, ask
for them with `--only army`, which also brings the tables they need up to date
and skips the builders' samples.

[`workflow plan` and `workflow run`](#planning-a-build) wrap this command with
checks and the job queue. Use them for a normal build and the command itself
for a trial.

```sh
# a hard memory bound for all of it; --memory sizes the steps' processes in it
systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0 \
    uv run reason8 context rebuild --memory 24 --workers 6
# then the checks
uv run reason8 context check --table data/datasets/context_v4
uv run reason8 context queues
```

After a stop or a crash, run the same command again: it skips finished steps
and goes on with the unfinished one. Keep the inputs fixed while it runs.

Each step writes `rebuild.json`, a record of its inputs and code, and refuses
to go on when they changed. Small files and code count by content. Large
tables count by name, size and time, so copying them can invalidate a build.
Installing an unrelated game version does not.

When it reports changed inputs, an incomplete chunk or an older build without
a record, there are 2 ways on, recommended first:

- Build beside the old data with a fresh `--suffix`.
- Keep the names, and first move aside the affected outputs, everything built
  from them, unfinished `.building` folders and the policy's saved steps
  (`data/scratch/policy_samples_v5-steps`). When only the saved steps are
  incomplete, moving that folder is enough.

`--suffix=-sample` with `--sample` builds a trial on a few games into names
that end in `-sample`. `--inputs` names another definition of the inputs and
answers, from which the decision table takes its unit roles.

For the 2,986 games these steps wrote 103 GB in 2.6 hours with up to 6
processes in 19 GB. The army model's samples took another 22 GB and 2.4 hours.
`--memory` bounds what the processes of one step take together. The policy
table needs the most: 21 GB for its heaviest chunk of games. Leave a few GB
more under the system's limit for the command's own process, which was not
measured. The time and size of each step are in
[`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild).

### One table by hand

To build or check a single table while working on its code:

```sh
# data/state-v8 -> data/datasets/context_v4/, the decision table
uv run reason8 context build \
    --keep-roles-of data/models/whole_game/inputs_and_answers_v2.json
uv run reason8 context check     # compare it with the state, on 20 games
uv run reason8 context policy    # -> data/datasets/policy_v2/, the policy table
uv run reason8 policy prepare    # -> data/cache/policy_samples_v5/
```

The decision table joins every order players gave their builders with the
state of the game just before it
([ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)).
The policy table adds where each order went and what it was done on
([`context-dataset.md`](context-dataset.md#the-policy-table-policy_v2)). Its
manifest says which sample it was built from.

For tables built before player verdicts, first run
`reason8 clean-games --state-only`. Keep mixed games in the source tables, so
that their clean players are used. When the player selection changed or the
samples predate `selection.sha256`, give `policy prepare` fresh folders for
`--out` and `--steps`.

## Planning a build

`workflow plan` says what a build from the re-simulated games would do. Run it
before a rebuild, or to see what a finished build would redo. It takes the
options of `context rebuild` and changes nothing but its own cache.

```sh
uv run reason8 workflow plan --memory 24 --workers 6
uv run reason8 workflow plan --sample games.parquet --suffix=-sample   # a trial
```

Each finished step keeps a record of what its output was made from: hashes of
its code, settings and inputs, and the names, sizes and times of its files.
The plan compares these records with what is on disk. A record cannot notice a
file rewritten with the same size and times, or an input that the step does
not declare.

Per step, the plan prints what each input reads, a reason and one of these
actions:

`reuse`
: The record still matches. Nothing runs.

`run`
: The output is missing or an input changed. The steps after it run too.

`resume`
: Unfinished work from the same inputs. The step goes on where it stopped.

`refuse`
: `context rebuild` would stop here. The reason names what is in the way.

`renew`
: An input changed, but in a way that cannot change the output. The run writes
  the record again and rebuilds nothing. One change counts today: a `uv.lock`
  that only gained packages. The rule cannot notice a package that changes a
  step's result merely by being installed.

`compare`
: Only the code of the decision table or the policy table changed. The run
  builds 20 games with the new code and compares their rows with the stored
  table. Equal rows renew the record, and any difference rebuilds the table.
  *Accepted risk:* a change that affects only other games goes unseen.

The 20 comparison games are chosen by a fixed rule: typical sizes, spread over
the maps. The samples and the army table are never compared, since a build of
a few games numbers and classes units differently. A change of their code
rebuilds them in full.

### Replacing an output

A step whose inputs changed builds its new output in `.replacing/`, next to
the old one. The new output takes the old one's place once it is complete. A
table with failed games never does. The disk check counts both copies.

Nothing may read the old folder during the swap. The plan checks the
[sample folders that queued jobs declare](machines.md#what-a-job-must-be),
paused jobs included. It cannot see a training launched by hand, so let that
finish first. For another set of games use a new `--suffix`: a changed
`--sample` on an existing decision table stops the plan.

### Clean games

Clean games is the step that picks the games and players worth learning from.
It needs the unit classes, which the rebuild makes from the policy table.
Without them it waits, and the next plan runs it. When it runs again, the
later steps are reused only if its files came out the same.

With no unit classes yet, newly re-simulated games would stop the rebuild at
the policy samples, or at the army table with `--only army`. The army's steps
wait only for games that passed the other checks of clean games. The policy
samples wait for flagged games too, since they keep the clean players of
those. The plan then refuses and names the number of such games and one of
them.

### What the plan prints and when it fails

For each step to build, the plan gives the processes that `--memory` allows,
the time, the memory, the largest disk use and what stays on disk. `unknown`
marks a number nobody measured, `+ main` a step whose own process was not
measured, and `*` a disk peak assumed to be twice the output. The estimates
scale measured runs by the number of games ([sources](#build-estimates)).

It exits with 1 and names the cause when:

- a game version that the games need is not installed under `data/bar`, or a
  file of its package is missing;
- a re-simulated game lacks a state table;
- none of the re-simulated games has its replay in the parsed tables;
- an input of a step to build is missing;
- the run would renew a table's record that unfinished work of a step it
  leaves out was made from. That work could not go on afterwards;
- a step writes to `/mnt/wsl/reason8-data` while that disk is not mounted;
- a disk would fall under the floor that `data/jobs/hosts.toml` sets for this
  host or `--host`. A disk that is a file on another drive also counts there;
- `context rebuild` would refuse a step.

The plan goes to stdout and its progress to stderr. It remembers what it read
in `data/cache/workflow-plan/`: on 5,520 games a plan took 33 s with an empty
cache and 3 s with a full one. `--no-cache` reads everything again.

### Build estimates

The plan uses saved runs to estimate elapsed time, RAM and disk space. Its
`GB` means GiB (1,073,741,824 bytes). `disk after` counts the files the step
keeps. `disk peak` includes temporary files. The queue reserves RAM for the
whole job. These allowances can exceed or fall short of actual use.

Builder training

: The two builder checkpoints record 75.52 and 11.71 minutes on 2,986 games
  under `training.minutes`. The plan scales both times by game count. The
  2026-12-20 builder jobs reserved two CPU threads and 18 GiB each. Each model
  and run log took under 2.8 MB. The plan allows 0.004 GiB per copy and 0.04
  GiB during checkpoint replacement. Both checkpoints coexist and each stores
  the equivalent of five copies of the model weights.

Builder export

: One CPU export of the shipped second stage checked 64 decisions from
  `policy_samples_v4`. On two cores, `/usr/bin/time -v` reported 7.35 s and
  1,180,660 KiB of peak RAM (1.21 decimal GB). The plan requests one thread
  and 1.21 GiB. The model and test vectors totalled 5,528,358 bytes. With the
  temporary checkpoint they occupied 8,235,924 bytes. Rounding up in decimal
  GB and reserving those amounts in GiB gives 0.0056 after and 0.0083 at peak.
  These estimates stay fixed.

Army training and export

: The December 17-18, 2026 runs used two CPU threads. The plan requests four
  without assuming a speedup. It scales extraction and packing time and output
  by game count, plus retreat training time. It keeps the general's 24,032
  training updates and both models' sizes fixed.

  | Step             | Games |      Time | Saved files |
  | ---------------- | ----: | --------: | ----------: |
  | General examples | 3,446 | 404.1 min |   13.57 GiB |
  | Pack examples    | 3,446 |  36.8 min |   17.42 GiB |
  | Train general    | 3,446 |  57.7 min |    52.17 MB |
  | Export general   | 3,446 |       6 s |    14.22 MB |
  | Retreat examples | 2,174 |  15.4 min |   1.063 GiB |
  | Train retreat    | 2,174 |      31 s |    18.65 MB |

  The pack size and the times to pack and train the general come from
  `scratch/general-inputs` and its job records. The other readings come from
  `scratch/derived-consistency`. The general's extraction time sums individual
  games. The plan estimates export time from the 6 s between the last training
  record and the prediction check. The retreat output includes a copy of the
  general.

  Disk estimates allow for archives beside the finished pack and two
  checkpoints during replacement. For temporary files, the plan allows as much
  disk as DuckDB's memory limit. DuckDB can write more. RAM figures are
  budgets. Scaling the retreat job's 12 GiB reservation from 2,174 to 5,520
  games gives the 31 GiB request the queue uses at every sample size.

Bot tables

: On four threads, the three exports took 35.31 s. Only the time for factory
  counts (23.50 s on 2,986 games) scales with game count. Reactions took 0.17
  s and opening orders 11.64 s. The plan scales the 10.01 GiB factory peak by
  the increase from 3.23 to 6.54 million factory decisions for 5,520 games and
  rounds up to 21 GiB. It allows 0.00025 GiB for the three JSON files, just
  over twice the shipped tables' 108 KiB.

Installation

: The plan uses the upper end of the
  [first build time](in-game.md#our-barb-library) on four cores (5 to 7
  minutes). Successful jobs reserved 9 GiB of RAM. A Linux engine copy with
  the bot took 0.17 GiB. The native library's source, dependencies and build
  files took another 2.21 GiB. The plan doubles their combined size and rounds
  up to 5 GiB for downloads and compilation. It allows 0.2 GiB after the
  installer removes the build files.

## Running a build

`workflow run` takes the same options, makes the same plan and builds what it
finds out of date. When the plan fails a check, it starts nothing and exits
with 1. When everything is up to date, it says `nothing to do` in seconds.

```sh
uv run reason8 workflow run --memory 24 --workers 6             # through the queue
uv run reason8 workflow run --memory 24 --workers 6 --in-place  # in this terminal
```

It renews records first, then compares, then builds, and plans again after
each. It ends with 0 when a plan finds nothing left to do, and with 1 when a
step failed or work is left after three rounds.

Clean games runs here
: It takes minutes. If a run is killed at the moment the new table replaces
  the old one, the table is gone, and the next plan refuses until
  `reason8 clean-games` builds it in full.

The rebuild goes through the job queue
: It takes hours, so the run adds it as one job for this machine and waits. A
  pause of the host stops the job. The queue starts it again and it goes on
  from the steps it finished. If a pause hits between a table's last rename
  and its record, the next attempt refuses the table until you move it aside.
: The job runs the committed code. The run therefore refuses when a tracked
  file differs from the commit, and when `--host` names another machine.
: Started again while its job is still going, the run waits for that job. It
  refuses when the job has another commit or command. `--in-place` also
  refuses until that job has ended.

One run at a time
: The run holds a lock in `data/cache/workflow-run/`, and so do the steps it
  started. After you kill a run, the next one refuses until its last step has
  ended.

## Building a candidate bot

To go from re-simulated games to an installed test bot in one command. Use it
when the games or tables changed, or when the builders' and the army's models
should come from the same data. To retrain only the builders' policy on
finished samples, [`policy retrain`](#1-retrain-the-builders-policy) is
shorter.

```sh
uv run reason8 workflow plan --candidate trial --train --memory 24 --workers 6
uv run reason8 workflow run --candidate trial --train --memory 24 --workers 6
```

`--candidate NAME` exports the models and installs them in an engine copy at
`data/candidates/NAME/bot/`. `--train` allows training on the way, which takes
hours of GPU time. Without it, the plan stops when a model would need
training. Without `--candidate`, the build ends at the samples.

Read the plan before running it, and check the free GPU memory. To resume a
build, use its name again (`ls data/candidates/`) with the same games and
options.

### What a candidate shares and repeats

The candidate shares the decision and policy tables with ordinary builds; its
name alone does not isolate them. For other games, give both commands the same
new `--sample` and `--suffix`. Both models read
`answering/unit_classes.parquet`. If it disagrees with the policy table, the
plan stops. Find out which build uses the file before you regenerate it.

Training, export and installation count the whole Git checkout as an input. A
new commit makes their outputs out of date, and uncommitted changes do so on
every run. The queue runs the committed code, so build a changed working tree
with `--in-place`. Only when you have checked that a code change leaves the
outputs valid, keep them with `--reuse-across-code-changes`.

When a job stops, repeat `workflow run`. A retry can reuse the checkpoints of
both trainings, the games already extracted for the army and finished retreat
batches. Other steps start again. The previous complete folder stays until its
replacement succeeds. Do not store other work inside a step's folder. After a
change to the code that extracts the army's examples, the extractor asks for
fresh ones.

### Checking and testing it

`data/candidates/trial/health/health.md` compares each model's errors on the
games it learned from with errors on games it did not. A large gap means the
model memorised its games. A missing measure stays `unknown`.

A finished build leaves the [release choices](shipped-models.md) unchanged. Go
on with [the benchmark](#4-benchmark-it), using `data/candidates/trial/bot/`
as the engine folder. To [promote](#5-promote-it) the models afterwards, give
them names, since each is called `model` here, and say where the policy's
trained weights are, since they are in another folder:

```sh
uv run reason8 bot promote --ship --name neural_policy_v6 \
    --policy data/candidates/trial/builder-export/model.r8onnx \
    --checkpoint data/candidates/trial/builder-stage2/model.pt
uv run reason8 bot promote --ship --sync --name army_general_v6 \
    --army-general data/candidates/trial/army-model/model
```

A candidate's models have no provenance yet, so a release says "not recorded"
for them. `--benchmark` still adds their games.

## Training the neural policy

For experiments with the builders' policy. To retrain the shipped recipe, use
[`policy retrain`](#1-retrain-the-builders-policy), which runs these steps
with the shipped settings, its checks and the gate.

The samples come from [a build](#planning-a-build). The policy itself is
decided in
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md).
The network and its scores are in
[`neural-policy.md`](../research/neural-policy.md), and the file the bot reads
in [`policy-file.md`](policy-file.md).

```mermaid
flowchart LR
    tables[("decision and<br/>policy tables")]
    samples[("samples")]
    model[("model, .pt")]
    file[("policy file,<br/>.r8onnx")]
    bot["Reason8 AI"]
    tables -- "policy prepare" --> samples
    samples -- "policy train" --> model
    model -- "policy export" --> file
    file -- "bot build" --> bot
```

```sh
# the shipped network's stage 1, on the GPU; change what you want to test
uv run reason8 policy train --epochs 10 --no-strategy --seed 1 \
    --attention-layers 2 --attention-nearest 96 --attention-spots 24 \
    --name my_policy

uv run reason8 policy score data/models/my_policy.pt --split validation
# the batches it gives when it decides them from its own orders, as in the game
uv run reason8 policy rollout data/models/my_policy.pt
# compared with the shipped policy, before playing games
uv run reason8 policy gate data/models/my_policy.pt \
    --baseline data/models/neural_policy_v4_attention_seed1.pt

# for the bot: my_policy.r8onnx and my_policy.vectors.json next to the model
uv run reason8 policy export data/models/my_policy.pt
uv run reason8 policy vectors --model data/models/my_policy.pt
```

The network reads each number about the team as its distance from the training
mean, in units of the number's usual spread. Counts of rare buildings hardly
vary, so the first one a player owns late in a game could read as 20 to 50
times the usual spread. Training from scratch therefore divides by at least
0.20 (`--scale-floor`) and cuts the result to at most 6 either way
(`--numeric-clip`, `none` for no limit). The exported graphs hold the measured
means and spreads, with the floor already applied, and the limit, so the bot
reads the numbers the same way. The file's header names the limit but not the
floor. A policy fine-tuned with `--init-from` keeps the scaling and the limit
of the policy it starts from, and a stopped training those of its checkpoint.

The bot plays `neural_policy_v4_attention_stage2_outcomes533_v4_t2only`. It
was fine-tuned from `neural_policy_v4_attention_seed1` with more weight on
good outcomes and important orders, and with a penalty (the *KL anchor*) that
keeps it close to that first model. In both, the entities nearest to the
builder
[take each other into account](../research/neural-policy.md#attention-between-nearby-entities).

## Exporting for the bot and building it

After a new model, and whenever the game version the bot plays changes.
`bot build` puts the AI folder together from BARb, our library, the files in
`ai/Reason8` and the models, and writes it to the engine copy or Skirmish AI
folder you name ([`in-game.md`](in-game.md#what-we-built)).

```mermaid
flowchart LR
    exports["bot export-reactions<br/>export-factory-counts<br/>export-next-order"]
    source[("ai/Reason8:<br/>scripts and data files")]
    barb[("BARb's scripts<br/>and engine files")]
    library["our library,<br/>ai/native/build.sh"]
    models[("data/models")]
    build["bot build"]
    folder[("AI/Skirmish/Reason8")]

    exports --> source --> build
    barb --> build
    library --> build
    models --> build
    build --> folder
```

### Build it

```sh
# Linux: a copy of the engine with Reason8 inside, for headless games
uv run reason8 bot build --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-copy data/bar/engine-variants/reason8

# Windows, from WSL: the same with a content folder on the Windows drive;
# the library is built as SkirmishAI.dll because the engine is a Windows one
uv run reason8 bot build --data-dir /mnt/c/<folder>/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --skirmish-dir /mnt/c/<folder>/bar/engine/recoil_2026.09.03/AI/Skirmish
```

The build stops without the policy file, which is never committed since it is
made from players' data. By default it installs the
[shipped models](shipped-models.md) from `data/models/`. The first build of
the library takes 5 to 7 minutes. Later builds reuse it until `ai/native`
changes.

`--policy NAME --short-name Reason8Other`
: Install another policy next to the default one. Check its games with
  `reason8 bot check --ai Reason8Other`.

`--limits-only`
: Build `BARbLimited`: stock BARb under Reason8's limits and without a model,
  so BARb decides every order. Rebuild an old `BARbLimited` folder if it
  ignores BARb's option `cheating`: only current builds install the marker
  that allows it.

`--library stock`
: Keep the engine's own library. The model cannot decide with it.

### Refresh its data files

These files change when the tables or the game version do. Each command writes
one file into `ai/Reason8`, to commit:

```sh
uv run reason8 bot export-reactions        # reactions.json
uv run reason8 bot export-factory-counts   # factory_counts.json
uv run reason8 bot export-next-order --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9"   # next_order.json
```

`export-reactions`
: How long the bot waits before it notices an idle unit, and how many orders
  it gives at once
  ([ADR 0004](../decisions/0004-play-under-human-like-limits.md)), from
  `data/reactions/idle.parquet` of `reason8 analysis reactions`.

`export-factory-counts`
: How many units a player's factory order makes, by unit type and phase of the
  game, from the decision table and the re-simulated games.

`export-next-order`
: The usual metal spots of each start position, from the openings, and BARb's
  task for each structure.

## Running a headless game and checking it

After every build, to see that the bot loads and plays. A failure is silent in
the game: a team whose AI did not load stands still. `bot check` reads the
replay, the bot's event file, the engine log and optionally the game state,
and says what happened ([`event-file.md`](event-file.md)).

```mermaid
sequenceDiagram
    actor Person
    participant Game as reason8 bot game
    participant Run as reason8 headless run
    participant Engine as headless engine
    participant Check as reason8 bot check
    Person->>Game: --map MAP --game GAME --out script.txt
    Person->>Run: --engine-dir COPY script.txt
    Run->>Engine: start the 8v8 game with Reason8
    Engine-->>Person: demos/GAME.sdfz, infolog.txt, reason8/events/
    Person->>Run: optional: --snapshots --out STATE GAME.sdfz
    Run-->>Person: the game's state
    Person->>Check: GAME.sdfz --infolog infolog.txt [--state STATE]
    Check-->>Person: per team: orders, budget, inputs, verdict
```

```sh
uv run reason8 bot game --map "Supreme Isthmus v2.1" \
    --game "Beyond All Reason test-32018-ad135b9" --minutes 10 \
    --out data/runs/team-isthmus/script.txt
uv run reason8 headless run --data-dir data/bar --threads 2 \
    --engine-dir data/bar/engine-variants/reason8 \
    --run-dir data/runs/team-isthmus --timeout 1500 \
    data/runs/team-isthmus/script.txt
# optional: replay the game to record its state
uv run reason8 headless run --data-dir data/bar --threads 1 --snapshots \
    --out data/runs/team-isthmus.state.jsonl \
    data/runs/team-isthmus/demos/*.sdfz
uv run reason8 bot check data/runs/team-isthmus/demos/*.sdfz \
    --infolog data/runs/team-isthmus/infolog.txt \
    --state data/runs/team-isthmus.state.jsonl \
    --max-decision-ms 50 --governor defer
```

`bot check` exits with 0 only when the AI loaded without errors, its command
governor kept the action budget and the model decided orders for every team.

`--state STATE`
: Compute the inputs of every logged decision again from the state and say
  which differ ([`in-game.md`](in-game.md#the-models-inputs)). The units and
  features given to the policy and the army model are compared too. The check
  fails when the policy's differ
  [more than in a sound game](in-game.md#limits-on-the-builders-inputs). A
  difference in one of its twelve map inputs fails, unless
  [a unit just destroyed or captured explains it](in-game.md#checking-map-inputs).

`--max-decision-ms 50`
: Fail when a decision takes longer than 50 ms, the limit for a stall.

`--governor defer`
: Fail unless every team played with the action budget. Without it, a game
  with `command_budget=off` passes.

`--policy FILE.r8onnx`
: Compute again whether each batch should have ended, from the logged inputs.
  Another answer than the library's fails the check.

`--policy-table DIR`, `--inputs FILE`
: For a policy trained on an earlier policy table or another definition of the
  inputs and answers.

## Paired evaluation games

To judge a change to the bot. The measure is the metal value of finished units
and structures still standing, as a share of stock BARb's. The changed bot
must do at least as well as the bot without the change, at 10:00 and at 20:00.
Each plays 10 seeds from both sides, in the same batch
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md),
[`evaluation.md`](evaluation.md)).

| question                                    | play              | read                               |
| ------------------------------------------- | ----------------- | ---------------------------------- |
| did a builder or eco change break macro?    | `eval screen-eco` | inline gate table (`--score-only`) |
| does the opening or the economy regress?    | `eval games`      | `eval report`                      |
| is a change better than the bot without it? | `eval compare`    | `eval report`, `eval fights`       |
| does the bot win full games?                | `eval benchmark`  | `eval scoreboard`, `eval diagnose` |
| what happened in one situation?             | `eval scenario`   | `eval scenario-compare`            |

Start with the cheapest that can reject the change
([the four tiers](machines.md#the-four-tier-fast-fail-evaluation-funnel)).
Every game needs about 6 GB of memory, which decides `--jobs`.

```sh
G="Beyond All Reason test-32018-ad135b9"

# fast fail-fast economy screen: 5m (3g) -> 10m (3g) -> 20m (2g)
uv run reason8 eval screen-eco --dry-run
uv run reason8 eval screen-eco --data-dir data/bar --game "$G" \
    --engine-dir data/bar/engine-variants/candidate \
    --jobs 3 --out data/eval/screen-candidate

# a quick look: 5 minutes for openings and the sea, 10.5 for the economy
uv run reason8 eval games --data-dir data/bar --game "$G" \
    --engine-dir data/bar/engine-variants/reason8 \
    --seeds 6 --minutes 5 --jobs 6 --out data/eval/opening-screen

# Reason8 against stock BARb: 10 seeds from both sides, to 20:30
uv run reason8 eval games --data-dir data/bar --game "$G" \
    --engine-dir data/bar/engine-variants/reason8 \
    --seeds 10 --jobs 7 --out data/eval/reason8-vs-barb
uv run reason8 eval report data/eval/reason8-vs-barb    # at 10:00 and 20:00

# a change against the bot without it, played in one batch
uv run reason8 eval compare --data-dir data/bar --game "$G" \
    --engine-dir-a data/bar/engine-variants/reason8 \
    --engine-dir-b data/bar/engine-variants/candidate \
    --out-a data/eval/without-change --out-b data/eval/with-change
uv run reason8 eval fights data/eval/without-change data/eval/with-change
```

Full games to a commander's death are [step 4](#4-benchmark-it) of shipping a
model. The games use the bot's human-like limits. To measure its decisions
without them, add `--ai-option reaction_delays=off`,
`--ai-option command_budget=off` and `--ai-option batch_cap=1`.

Repeat a command to [resume its games](evaluation.md#resuming-a-run). Use a
fresh output folder when the build or the settings change.

To see where the economy went, minute by minute, and to compare it with human
games:

```sh
uv run reason8 eval breakdown data/eval/reason8-vs-barb \
    --out data/eval/reason8-vs-barb/breakdown
uv run reason8 eval breakdown --humans "Supreme Isthmus" --games 300 \
    --out data/eval/humans-supreme-isthmus/breakdown
```

## Scripted scenarios

To see what the bot does in one situation every time: short games that start
from a fixed base and a fixed enemy group. Play them before the 20 games of an
army change, and after any change to see what it broke. The paired games still
judge the change
([ADR 0019](../decisions/0019-check-fixed-situations-with-scripted-scenarios.md)).

Use them for the army, the commander and C++ checks. For what builders build,
play authentic-clock 8v8 games instead (`eval screen-eco` or
`eval games --minutes 5`): a scenario starts its clock at zero and without
earlier orders, which misleads the policy.
[`evaluation.md`](evaluation.md#scripted-scenarios) describes the scenarios
and what they measure.

```mermaid
sequenceDiagram
    actor Person
    participant Scenario as reason8 eval scenario
    participant File as scenarios/NAME.toml
    participant Engine as headless engine
    participant Game as the game's loadout gadget
    participant AI as Reason8 AI
    participant Widget as orders widget
    participant Compare as reason8 eval scenario-compare
    Person->>Scenario: all --out DIR, once per build
    Scenario->>File: map, minutes, units, the enemy's orders
    loop each scenario, 10 games, --jobs at once
        Scenario->>Engine: start script with the units as scenariooptions
        Game->>Engine: place every unit before the first frame
        Engine->>AI: its team's units, as in any game
        Widget->>Engine: the enemy's orders at their seconds
        Engine-->>Scenario: state file, event file, replay, log
    end
    Scenario-->>Person: each measure's mean and spread over the games
    Person->>Compare: DIR of one build, DIR of the other
    Compare-->>Person: each measure's difference with its interval
```

```sh
# all six 8v8 general drills, 10 games each (~5–8 min estimated at --jobs 6 for 60 games);
# passing army_control=general (or using a build whose default is general) filters `all` to 8v8
uv run reason8 eval scenario all --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --jobs 6 \
    --ai-option army_control=general --ai-option command_budget=defer \
    --out data/eval/scenarios/general-candidate
# one scenario only, into a folder of its own
uv run reason8 eval scenario raid_land_extractors ... \
    --out data/eval/scenarios/raid-land
# legacy 1v1 scenarios only (pass --layout 1v1 with army_control=barb or threats)
uv run reason8 eval scenario all --layout 1v1 --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --jobs 6 --ai-option army_control=barb \
    --out data/eval/scenarios/legacy-barb

# two builds, or two settings of one: every scenario both played
uv run reason8 eval scenario-compare data/eval/scenarios/general-base \
    data/eval/scenarios/general-candidate

# a new scenario from minute 11 of a game the bot played: team 4's base, and
# as much of the army of teams 12 and 13 as the bot's own army is worth
# (writes an 8v8 scenario by default; add --extra-team for multi-seat drills,
# or pass --layout 1v1 for legacy single-seat drills)
uv run reason8 eval scenario-from-state \
    data/eval/reason8-vs-barb/006-a/state.jsonl.gz --data-dir data/bar \
    --team 4 --minute 11 --enemy-team 12 --enemy-team 13 \
    --enemy-at 6900 4900 --enemy-path 5720,6184 4595,7440 \
    --layout 1v1 \
    --description "A push on the bot's front at a mid-game army size" \
    --out reason8/evaluation/scenarios/push_on_front.toml
```

A scenario is a file in `reason8/evaluation/scenarios/`, or any path. It names
the map, the game time, optional `layout` (`"8v8"` default or `"1v1"`), every
unit with its place and the enemy's orders. Write a small one by hand.
`eval scenario-from-state` takes a mid-game base from a game between AIs. It
refuses the state of a replay, since nothing of players' games goes into a
scenario.

A game takes under a minute (~21–31 s on 8v8 drills, 44 s on earlier 1v1 runs)
and ~5.4 GB of memory. All six 8v8 drills with 10 games each (60 games) take
an estimated 5–8 minutes at `--jobs 6` (extrapolated from single-game
timings), and the three legacy 1v1 scenarios (30 games) take about 4 minutes.
A game with a `result.json` is not played again. After adding a measure,
`--measure-again` measures the saved games. The command prints health checks,
objective outcomes, and a per-measure table and writes the table as
`spread.json`.

## Playing a lobby game with the bot

To play a released version, follow the install steps in its
[GitHub release](https://github.com/nineinchnick/reason8/releases). The rest
of this section is for a build of your own.

Point the build at a test copy of the game's data, with the same engine and
game version as your BAR install. Then copy the AI folder into the install by
hand. The build writes only to the path you give it.

```mermaid
sequenceDiagram
    actor Person
    participant Build as reason8 bot build
    participant Copy as test copy
    participant Install as BAR install
    participant Lobby as BAR lobby
    participant Check as reason8 bot check
    Person->>Build: --data-dir, --game, --skirmish-dir of the test copy
    Build->>Copy: engine/ENGINE/AI/Skirmish/Reason8
    Note over Person,Lobby: manual
    Person->>Install: copy the Reason8 folder into engine/ENGINE/AI/Skirmish
    Person->>Lobby: add the AI Reason8, as any skirmish AI
    Lobby->>Install: play the game
    Install-->>Person: data/demos/GAME.sdfz, data/infolog.txt, data/reason8/events/
    Note over Person,Check: back in the repo
    Person->>Check: GAME.sdfz --infolog infolog.txt
    Check-->>Person: per team: the model's orders, budget
```

```sh
# from WSL, for the Windows client: the library is built as SkirmishAI.dll
uv run reason8 bot build --data-dir "/mnt/c/<test copy>/data" \
    --game "<the game version the lobby plays>" \
    --skirmish-dir "/mnt/c/<test copy>/data/engine/<engine>/AI/Skirmish"
# by hand: copy <test copy>/data/engine/<engine>/AI/Skirmish/Reason8
# into <BAR install>/data/engine/<engine>/AI/Skirmish/

# after the game: what the bot did, from its replay, its event file (found in
# <BAR install>/data/reason8/events/ by the replay's start time) and the
# engine's log
uv run reason8 bot check "<BAR install>/data/demos/GAME.sdfz" \
    --infolog "<BAR install>/data/infolog.txt"
```

`bot check` says, per Reason8 team, what came of the model's decisions, how
long it waited to react and whether it kept its action budget. To compare the
model's inputs too, set the AI option `log_inputs=on` before the game. Then
replay it headlessly and pass the state, as in
[Running a headless game](#running-a-headless-game-and-checking-it).

Keep one version of Reason8 installed: the lobby sends no version, so the
engine loads the highest. An engine update replaces the engine folder and the
AI in it, and the library must match the engine, so build and copy again. The
AI option `skill` sets the skill the model is told. More on the options is in
[`in-game.md`](in-game.md#installing-it-in-a-real-game).

## Cutting a release

Step 6 of [shipping a new model](#shipping-a-new-model). It releases the
models that [`shipped_models.toml`](shipped-models.md) names on `main`, so
[promote](#5-promote-it) them first. A tag `v*` starts
[`release.yml`](../../.github/workflows/release.yml), which builds the AI for
Linux and Windows and leaves a draft release. Nobody else sees the draft until
you publish it.

```mermaid
sequenceDiagram
    actor Person
    participant Plan as plan
    participant Libraries as library-linux, library-windows
    participant Load as load
    participant Release as release
    participant GitHub as GitHub release
    Person->>Plan: push the tag v1.0.0
    Plan->>Plan: tag, secrets and game version
    Plan->>Libraries: build with ai/native/build.sh, run the native tests
    Libraries->>Load: load each library on its own system
    Load->>Release: fetch the models and BARb's scripts, pack, check
    Release->>GitHub: draft with two archives and SHA256SUMS.txt
    Person->>GitHub: try an archive, publish
```

```sh
gh workflow run release.yml          # a dry run on main: everything but the release
git fetch origin && git tag v1.0.0 origin/main && git push origin v1.0.0
```

The repository needs these settings once:

- secret `REASON8_S3_URI`: the bucket, `s3://<bucket>`;
- secret `AWS_ROLE_ARN`: the role that may read the models
  ([below](#the-role-that-reads-the-models));
- variable `AWS_REGION`: the bucket's region.

A run started by hand has these inputs:

`dry_run` (on by default)
: Build and check the archives without a release. The summary of the run shows
  the release's text. With the real models it runs only from `main` or a tag
  `v*`, the refs the role trusts. Turn it off only on a tag `v*`.

`test_models`
: In a dry run, pack the small random networks of `tests/models` instead of
  the models. It needs no secrets and runs from any branch. Only these
  archives are kept as artifacts of the run: anyone signed in to GitHub can
  download the artifacts of a public repository.

`draft` (on by default)
: Turn it off to publish at once. A pushed tag always makes a draft.

`game_version`
: The game version whose BARb scripts go in, by default the one in
  `ai/Reason8/base.json`. The packing stops when that version changed a script
  ours replaces.

A tag with a release or a draft is refused. To repeat a release, delete its
draft and run the workflow again on the tag. Never move a published tag.

The archives are put together by `tools/release.py` with the code of
`bot build`. The workflow installs neither the engine nor the game: ours
replaces the one file the build takes from the engine, and BARb's scripts come
from BAR's repository at the game version's commit, a few megabytes instead of
the whole game from BAR's servers.

### What a release says about its models

The release's text ends with "Build and training commands". It lists, in the
order they ran, the commands that made the policy, the army general, each
library and the archives, with their commits and the first digits of the
files' hashes. `provenance.json` in each archive has the same with the full
hashes.

The models' part comes from
[`bot promote`](shipped-models.md#how-a-model-was-made) through the bucket. A
model without it is released as "not recorded".

A release is public, so no path of the machine that ran a command may be in
it. Commands show `$DATA_DIR`, `$REPO` or only a file's name, as `<model.pt>`.
The packing and the check stop when a record still holds a path, or belongs to
another file than the one released.

### The role that reads the models

The workflow holds no AWS key. GitHub signs a token that says which repository
and ref the job runs for, and AWS exchanges it for a session of one role that
ends within the hour. Set it up once in the bucket's AWS account:

1. Reuse the account's IAM identity provider
   `token.actions.githubusercontent.com`. An account holds one, which all
   repositories share. Check that its audiences include `sts.amazonaws.com`.
   If the account has none, add it: type OpenID Connect, URL
   `https://token.actions.githubusercontent.com`, audience
   `sts.amazonaws.com`.

2. Create a new role for this repository alone, such as
   `reason8-release-models`. Do not add this repository to another one's role,
   or another repository to this role: the provider only says who a job is,
   and the role decides what it may do. Its trust policy lets in `main` and
   the tags `v*` only:

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Effect": "Allow",
         "Principal": {
           "Federated": "arn:aws:iam::<account>:oidc-provider/token.actions.githubusercontent.com"
         },
         "Action": "sts:AssumeRoleWithWebIdentity",
         "Condition": {
           "StringEquals": {
             "token.actions.githubusercontent.com:aud": "sts.amazonaws.com"
           },
           "StringLike": {
             "token.actions.githubusercontent.com:sub": [
               "repo:nineinchnick@795177/reason8@1467631280:ref:refs/heads/main",
               "repo:nineinchnick@795177/reason8@1467631280:ref:refs/tags/v*"
             ]
           }
         }
       }
     ]
   }
   ```

   The numbers are the ids of the owner and the repository. GitHub puts them
   in the token of every repository created since July 2026, so a policy with
   `repo:nineinchnick/reason8:` alone refuses this one.
   `gh api repos/nineinchnick/reason8/actions/oidc/customization/sub` shows
   the prefix.

3. Give the role this policy and no other. It reads the models in Reason8's
   bucket and lists the names of the bucket's files:

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Effect": "Allow",
         "Action": "s3:GetObject",
         "Resource": "arn:aws:s3:::<bucket>/models/*"
       },
       {
         "Effect": "Allow",
         "Action": "s3:ListBucket",
         "Resource": "arn:aws:s3:::<bucket>"
       }
     ]
   }
   ```

   Without `s3:ListBucket`, S3 answers a missing model with "access denied".
   When `REASON8_S3_URI` has a prefix, it goes before `models/*`.

4. Save the role's ARN as the secret `AWS_ROLE_ARN`.

## Adding a step to the workflow

For contributors. A step is a `Step` (`reason8/workflow/steps.py`), declared
in the package that makes it, as `reason8/openings/clean_games_step.py` does.
It holds the step's name, its command, what it reads and writes, the
fingerprints of its inputs and what keeps it from being built yet.

1. Declare the step, with fingerprints, so that it is tracked. When an input
   can change while the output stays the same, declare a check in
   `still_the_same`.
2. List it in `chain()` (`reason8/workflow/chain.py`) with a measured run, so
   that the plan can check the disk. One `context rebuild` runs all of its
   steps, so a new step goes before or after them, not between.
3. Keep the declaration out of the files a record hashes. A change there makes
   every output built from them out of date.

A step of the rebuild itself also says where it builds, which files it needs
and what it does with unfinished work, as the five in
`reason8/workflow/rebuild_steps.py` do. The workflow's own code stays as it
is.
