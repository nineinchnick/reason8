# Workflows

The usual tasks, one section each, in the order the data flows: getting and
parsing replays, the opening dataset, re-simulating replays for their state,
the decision table and the models trained on it, building the bot, and playing
it. Each says when you do it, what happens between the parts, and the
commands. The overview of how they fit together is in the
[README](../../README.md#how-it-works); every command is listed in
[`commands.md`](commands.md), and has more in
`uv run reason8 <command> --help`.
[Machine-learning terms](architecture.md#the-terms).

The parts that appear in the diagrams:

`reason8`
: The command line of this repo (`reason8/cli.py`), run as
  `uv run reason8 <command>`.

The data directory
: `data/` in the repo, or `$REASON8_DATA_DIR`: replays, tables, state files,
  datasets and models. Git-ignored; replays hold players' names. The layout is
  in [`dataset.md`](dataset.md#data-layout).

The content folder
: `data/bar` in the examples: engines, game versions and maps for the headless
  engine, fetched by `reason8 headless setup`.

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

## Sharing the data through the bucket

At the end of a working session, and on a new machine before anything else.
One command copies what is expensive to recompute from the data directory to
the private S3 bucket, and the same one with `pull` brings it to another
machine:

```sh
export REASON8_S3_URI=s3://<bucket>
uv run reason8 sync push --dry-run   # the files and bytes per area
uv run reason8 sync push             # data/ -> bucket
uv run reason8 sync pull             # bucket -> data/, on the other machine
uv run reason8 sync push datasets samples   # only when named
```

It copies the replays, the parsed tables, the match dumps, the re-simulated
games of the current state format (`state-v8`, days to re-simulate) and the
networks in `models/` (GPU hours each), without the half-trained
`.checkpoint.pt` files. The datasets and sample caches rebuild from the state
in hours and change format often, so they go only when named, and then only
the newest complete version of each: the builders' samples hard-link the
arrays of earlier versions, and S3 would store each as a full copy. Earlier
state formats (`state`, other `state-NAME`) also go only when named, and the
rest of `data/` stays local. Nothing is deleted on either side, and a run that
stops is finished by running it again
([details](commands.md#using-the-s3-bucket)).

## Getting replays and match data

Once on a new machine, and whenever the slice should grow. With access to the
private S3 bucket, pull what others downloaded and parsed instead of asking
BAR's servers again. `reason8 download` takes the match dumps, selects the
training slice ([`dataset.md`](dataset.md)) and fetches its replays one at a
time, about one request a second.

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
orders up to their first contact, split by game into train, validation and
test ([`openings-dataset.md`](openings-dataset.md),
[ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)).
It is used as data: the decision table takes its players and splits from it,
the counting baselines are trained and scored on it, and the bot's usual metal
spots per position come from it. `reason8 clean-games` then says which of its
games and players are clean
([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md)). Context
draws, re-simulation lists and army samples use whole games. Builder samples
keep eligible players in mixed games too. First contact is measured on
re-simulated games (next section) where there are some, and taken per position
elsewhere.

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

`context sample` writes, next to the sample, how it was drawn: the rule, the
seed, the counts per map and the source dataset; it does not overwrite a
sample without `--force`. Each list starts with `#` lines naming the sample it
came from, which the batch skips. An engine needs 5 to 6 GB of memory, which
decides `--jobs`. A batch can be stopped and run again: replays with a state
file are skipped. To share out what is left, write the lists again. After a
batch, `reason8 clean-games --state-only` checks the new games for the one
rule that needs the state, a takeover of a stopped teammate's army; the
samples of the models refuse games that were not checked. The tables read
`data/state-v8`, the whole games re-simulated in state format 8. A new state
format gets an area of its own (`state-<name>`), so two formats never mix.

The tables of a game, one file each, described in
`reason8 headless tables --help`: `game`, `resources`, `events`, `units`,
`hits`, `damage`, `features`, `reclaim`, `work` and `visibility`, and from
state format 8 `unit_damage`, `health`, `positions`, `queues`, `army_queues`,
`unit_states`, `targets`, `coverage`, `stockpiles` and `team_stats`. Without
`--max-frame` a batch plays every game to its end.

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

Once, when the whole games of state format 8 are all re-simulated (a game is
complete when its `game` table exists in `data/state-v8`). One command
rebuilds the decision table, the policy table, the neural policy's samples,
the army table and the army model's samples, each from the tables before it
([`context-dataset.md`](context-dataset.md),
[`army-dataset.md`](army-dataset.md),
[`tables-of-format-8.md`](../research/tables-of-format-8.md)):

```sh
# a hard memory bound for all of it; --memory sizes the steps' processes in it
systemd-run --user --scope -p MemoryMax=30G -p MemorySwapMax=0 \
    uv run reason8 context rebuild --memory 24 --workers 6
# then the checks
uv run reason8 context check --table data/datasets/context_v4
uv run reason8 context queues
```

After a stop or a crash, run the same command again. Each step records its
inputs and code in `rebuild.json` before writing chunks. The record includes
the previous table's record, so replacing a table invalidates the steps that
read it. The rebuild checks completed files as well as the manifest. It hashes
Python, SQL and small definitions by content. This includes the unit files for
the game versions in the sample. Installing unrelated game versions does not
invalidate the rebuild. For large tables and arrays it checks file names,
sizes and modification and change times. Copying these files can invalidate a
build. Keep the inputs fixed while a build runs.

If the command reports changed inputs, an incomplete chunk or an older build
without a record, use a fresh `--suffix` to keep the old data intact. To keep
the same names, move the affected outputs and their dependent outputs aside
first. Include unfinished `.building` directories and the policy's saved steps
(`data/scratch/policy_samples_v5-steps`). Policy samples also require the
current eligible players in `selection.sha256`. If only the saved steps are
incomplete, move just the steps directory aside and rerun.

The decision table keeps the unit roles of the definition of the inputs and
answers the samples read (`--inputs`, `whole_game/inputs_and_answers_v2.json`
by default). `--suffix=-sample` with `--sample` builds the same into names
ending in `-sample`, for a trial on a few games.

For the 2,986 games it wrote 125 GB in 5.1 hours with 6 processes in 19 GB.
`--memory` is what the processes of a step may take together, by the peak one
was measured to take (at most 4.5 GB, the policy table's); the policy table
gets as many processes as fit beside its one heaviest chunk of games, which
takes 21 GB, so 1 in 24 GB and 2 in 26 GB. What the command's own process
takes besides has not been measured; leave a few GB more under the system's
limit. The limit counts the files just written as well, so the rebuild may
reach it without harm. The sizes and times of each step are in
[`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild).
On 60 games the five steps took 25 minutes, each with one or two processes.

## Planning a build

Before a rebuild, and to see what a finished build would redo.

A step's record is a small file next to its output. It says what the output
was made from: a hash of the step's code, of its settings and of each input,
and the names, sizes and times of the files the step left. A step whose record
still matches is reused. `context rebuild` writes the records of its steps
itself (`rebuild.json`). For clean games the workflow writes `workflow.json`
around `reason8 clean-games --state-only`, which writes none. It removes the
old record before the command starts and writes the new one after the command
succeeded, so a step stopped halfway has no record. A record holds hashes of
the inputs, not the inputs. It cannot notice a change that leaves a file's
size and times as they were, or an input the step reads that its record does
not name. `reason8 workflow plan` takes the options of `context rebuild` and
plans that run, then the steps after it up to the bot folder. It changes
nothing but its own cache.

```sh
uv run reason8 workflow plan --memory 24 --workers 6
uv run reason8 workflow plan --sample games.parquet --suffix=-sample   # a trial
```

Under each step the plan lists what each of its inputs reads, from what the
step declares about itself (`reason8/workflow/steps.py`). For a tracked step
these are the inputs its record holds, so the plan shows what it compares.

Each step is `reuse`, `run`, `resume` or `refuse`, with the reason: which
recorded input changed, or which leftover is in the way. `refuse` means that
`context rebuild` would stop at the step. A step after a step that runs again
runs too.

A step whose output was made from other inputs runs again apart from it, in
`.replacing/` next to it, and the new output takes the old one's place once it
is complete; a table with failed games never does. The run passes `--replace`
to the rebuild for this; a `context rebuild` started by hand without it
refuses the step, as before. Until the swap the old output stays as it was,
and the disk check counts both, with what the step writes to scratch. Nothing
may read the old folder during the swap. The plan checks the
[sample folders declared by local jobs](machines.md) in the queue, including
paused jobs. A training launched by hand does not appear in the queue. Before
replacing samples, let those readers finish. For another set of games, use a
new `--suffix`. A changed `--sample` on an existing decision table stops the
plan.

The plan reads the same `rebuild.json` records as the rebuild and the same
fingerprints of the inputs. Of the tables it reads only small files: the
games' `game` tables and the lists of games and players. With everything built
and nothing changed it ends with `nothing to do`. If the decision table was
made for other games than `--sample` names, a line under it says how many it
shares with the sample.

A step is `renew` when its output is complete and every input that changed
still makes the same output. Its line says which input changed and why it
counts as the same, and that the run writes the record anew and rebuilds
nothing. Today one change counts: a `uv.lock` that only gained packages. Every
package it locked before is locked as it was, its own fields are the same, and
the project still declares every dependency it declared. The earlier lock is
the one in git with the fingerprint the record holds. A step after a renewed
one whose input is that record is renewed too.

A lock with any other change leaves the step out of date as before, with a
line under it that names the change. So does a gained package when another
input changed too. Unfinished work made from a record the run would renew is
refused, since the rebuild would refuse it after the renewal. The rule cannot
notice a package that changes what a step computes merely by being installed,
such as a plugin another package loads by itself.

A step is `compare` when nothing but its code changed: an edit of the decision
table's or the policy table's code. The run then builds 20 comparison games
with the code as it is now, each table into `data/scratch/workflow-compare/`,
and compares every file of the build with what the stored table holds of those
games. The decision table is built with the stored table's unit roles, and so
its columns, which its whole training split chose. Equal rows renew the
record, and the steps after it with it. Any difference rebuilds the table
apart from the old one, as a changed input does. The verdict of each table is
kept in `data/cache/workflow-compare/`, bound to the record, the code it
compared and the comparison's own code.

The risk accepted with it: a change of the code that alters only the rows of
games outside the 20 goes unseen, and the stored table keeps the old rows of
those games. The samples and the army table are not compared, and a change of
their code rebuilds them in full. The samples number units and categories over
all the games of a build, and the army table classes units by the builders of
all its games, so a build of a few games comes out otherwise where nothing
changed.

The comparison games are chosen by a rule, not listed: of the sample's clean
games, the same number on each map (7, 7 and 6), those whose count of rows in
the stored decision table lies between the 25th and 75th percentile of their
map, taken in the order of a hash of their match id. The choice stays the same
while the table does, and it never takes a game far larger than the rest, such
as the one whose policy chunk takes 21 GB. Counting the rows reads one column
of the table: 8 s on the 5,520 games. The comparison stops, and takes no other
games, when a chosen game's state is missing on the host, when a map has too
few games for its share, or when the sample or the games' state is not what
the stored tables were built from.

Clean games is reused while its code, the unit classes, the events tables of
the re-simulated games and its own files are as recorded. A table without a
record yet runs once, which takes minutes: it is built, not adopted. Without
the unit classes, which the rebuild makes from the policy table, it waits: the
next plan after the rebuild runs it. When clean games runs again, the steps
after it are reused only if its files came out byte for byte as before, since
the rebuild's records hold the content of those files. Otherwise they run
again apart from their outputs, like any step whose inputs changed. Without a
candidate name, the workflow stops at samples. The plan lists the later
commands for reference.

The rebuild makes the unit classes that clean games needs only after the
policy samples, and the policy samples need every game's state checked by
clean games. With no unit classes yet, newly re-simulated games therefore
would stop the build at the policy samples, after the tables before them. The
plan refuses then, with the number of such games and one of them.

For each step to build, it gives the processes `--memory` allows, the time,
the memory, the most disk the step holds at once and what it leaves. A refused
step counts as built once what is in its way is moved aside. For tables and
samples, the plan scales the measured runs by the number of games
([`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild),
and the policy table of 5,520 games, which held 58 GB while it wrote 31 GB). A
number nobody measured reads `unknown`. `+ main` marks a step whose own
process was not measured. The decision and army tables' disk peaks were not
measured either. They read as twice the size, marked `*`, because a table's
parts stay on disk while its split files are written. For training, exports
and installation, see [build estimates](#build-estimates).

While it works, it says on stderr what it reads, how many games, game versions
or days, how long it took and how much came from its cache. The plan itself
goes to stdout.

The plan keeps what it read in `data/cache/workflow-plan/`: each game's `game`
table, the hash of the unit files of a set of game versions and each day's
list of parsed replays. Each result is keyed by its file's path, size,
modification time and change time, the same as the rebuild's fingerprints of
large files. A file that is new or has another key is read again. A game
version's files sit in the pool under their checksum, so for them the cache
checks only that each is there with its size. A cache file is ignored and
written anew when it cannot be read, fails its checksum, or was written by
other code of the plan or the rebuild or for another data directory. On the
5,520 games of the rebuild of 2026-12-18, on a busy machine, a plan took 33 s
with an empty cache and 3 s with a full one, 2 s of it loading the code. The
cache misses a file rewritten with other content but the same size and times.
Only a clock set back or a disk with coarse times can do that. `--no-cache`
reads everything again and writes the cache anew.

It exits with 1, naming what failed, when:

- a game version that the games' state names is not installed under
  `data/bar`, or a file of its package is missing;
- a re-simulated game lacks one of its state tables. With another
  `--state-dir`, it also fails when the army table, which always reads
  `data/state-v8`, would find fewer games there;
- none of the re-simulated games has its replay in the parsed tables;
- an input of a step to build is missing;
- a step writes to `/mnt/wsl/reason8-data` while that disk is not mounted;
- a disk would fall under its host's floor while the steps write. The floor is
  the largest `disk_floor_gb` or `disk_stop_gb` in `data/jobs/hosts.toml` of
  the paths on that disk, for the local host or `--host`. A path with a floor
  that cannot be found fails too. A table is written into its `.building`
  folder and the policy samples' saved steps into `data/scratch`. A disk whose
  file system is a file on another drive, named in the host's `disk_files`,
  charges that drive only with what the file can still grow, up to the file
  system's size: deleting files never shrinks it;
- `context rebuild` would refuse a step. Besides the records it checks what
  the rebuild checks before a step: the unit classes of the army table, the
  players and saved steps of the policy samples, and the targets of the army
  samples.

A resumed step counts its whole size again, so the disk check is on the safe
side then.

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

## Building a candidate bot

Use `--candidate NAME` to export completed models and install them in a
separate engine copy. Add `--train` to allow training or resuming models on
the way to that copy. Without `--train`, the plan stops before doing work if
any required model would need training. Without `--candidate`, the workflow
stops at training samples. To install exported model files directly, use
[`bot build`](#exporting-for-the-bot-and-building-it).

For a new build, choose a folder name such as `trial`. To resume a build, run
`ls data/candidates/` and use the existing folder name. If you set
`REASON8_DATA_DIR`, look under that directory instead of `data/`. Keep the
same game selection and options when you retry.

First check the plan. It shows which steps the workflow will repeat and how
much disk space they need. The plan reads files without starting training.
Training can use the GPU for hours. Check free GPU memory before running with
`--train`.

```sh
uv run reason8 workflow plan --candidate trial --train --memory 24 --workers 6
uv run reason8 workflow run --candidate trial --train --memory 24 --workers 6
```

The builder and army share the decision and policy tables with ordinary
builds. When changing the games, give both commands the same new `--sample`
and `--suffix`. The candidate name alone does not isolate those tables. Use
`--only policy` without a candidate to stop at the builder samples.

Candidate training, export and installation stages use the whole Git checkout
as a code input. A different commit invalidates their outputs. Uncommitted
changes, including untracked files that Git sees, invalidate them on each
invocation. The queue runs the committed code. For a build with working-tree
changes, use `--in-place`.

Use `--reuse-across-code-changes` only when you have checked that the code
change leaves the completed outputs valid. The override still checks the
commands, input files, previous stages and completed outputs. It preserves the
recorded code of reused stages. An unfinished checkpoint still needs an exact
code and input match.

The builder learns player orders in two stages. The army general and retreat
model read the policy table and saved games directly. This path skips the
older army table and its samples. Both paths use the shared
`answering/unit_classes.parquet`. If it disagrees with the policy, the plan
stops. Check which build uses the existing file before regenerating it.

By default, `workflow run` queues each candidate step on this host. In the
queue, `workflow run-step` is the internal command for one step. It checks its
inputs against the plan before starting and again before publishing. If a job
stops, repeat `workflow run`. The workflow keeps the previous complete folder
until the replacement succeeds. When inputs still match, a retry can reuse
builder and army checkpoints, completed games from army extraction and
finished retreat batches. Other steps start again. Do not store other work
inside a step's folder.

For `trial`, inspect `data/candidates/trial/health/health.md` for training
results. The report compares errors during training with errors on games the
model did not learn from. A missing measure stays unknown. The workflow
installs the models and exported tables into the engine copy at
`data/candidates/trial/bot/`. Test that copy in games before changing
[which models ship](shipped-models.md). A successful build leaves the release
choices unchanged.

### Checking the army extraction recipes

The general writes a recipe ID in each game's `done.json`. The retreat
extractor records it in `extract.json`. The ID comes from the extraction code
and SQL. If those change, the ID changes automatically and the extractor
requires fresh examples. The candidate workflow separately checks the Git
checkout before reusing a completed stage.

## Running a build

`reason8 workflow run` takes the options of `workflow plan`, makes the same
plan and builds what it finds out of date. When the plan fails a check it
starts nothing and exits with 1. With nothing to do it says so in seconds,
from the plan's cache. It renews the records the plan marks `renew`, in the
order of the chain and each checked again from what is on disk, then plans
again before it decides what to build. It first waits for an earlier run's
rebuild job, which reads those records. A run stopped halfway leaves the
records it renewed, and the next run renews the rest. A step marked `compare`
is compared before anything is built (`workflow compare`, through the queue
like the rebuild, or here with `--in-place`), and the run plans again from its
verdicts.

```sh
uv run reason8 workflow run --memory 24 --workers 6             # the rebuild through the queue
uv run reason8 workflow run --memory 24 --workers 6 --in-place  # the rebuild here
```

It runs the steps with [doit](https://pydoit.org/), each only when a fresh
plan still finds it out of date, and keeps doit's own file in
`data/cache/workflow-run/`. The records decide, not that file.

Clean games runs here
: `clean-games --state-only` takes minutes. The run takes the fingerprints of
  its inputs, removes the old record, and writes the new one after the command
  succeeded. An events table that changes while it runs therefore makes the
  next plan run it again. The command removes the old table just before it
  renames the new one into place. A run killed between the two loses the
  table, and the next plan refuses until `reason8 clean-games` builds it in
  full.

The rebuild goes through the job queue
: `context rebuild` takes hours. The run adds it as one job for this machine,
  on the commit checked out, and waits for it as `reason8 jobs wait` does. A
  pause of the host stops the job and the queue starts it again, and the
  rebuild goes on from the steps it finished. A pause fails the build in one
  case: between a table's final rename and the record the rebuild writes after
  it. The next attempt then refuses the table until it is moved aside. The job
  asks for the most processes and memory of the steps the plan builds. It runs
  the committed code, so the run refuses while a tracked file differs from it.
  It also refuses a `--host` that is another machine: the plan checked this
  machine's data folder. A run started again while its job has not ended waits
  for that job instead of adding another, if it runs the same commit and
  command. It waits before any step runs, since clean games changes what the
  rebuild reads, and refuses for a job of another commit or command, also one
  of another `--suffix`: all suffixes read one clean games table. `--in-place`
  runs the rebuild here instead, and refuses while such a job has not ended,
  since that job does not hold the run's lock.

One run at a time
: The run holds a lock in `data/cache/workflow-run/` while it lasts, and the
  steps it started inherit it. Killing the run leaves a step in place running,
  and the next run refuses until that step has ended too, so two never write
  the same table.

After the steps ran it plans again, up to three times. It ends with 0 when a
plan finds nothing left to do, and with 1 when a step failed or work is still
left after three rounds. Clean games stopped halfway, even by killing the run,
leaves no record, so the next run builds it again. With `--only policy` the
rebuild makes no unit classes, so without them clean games stays left out and
the run still ends with `nothing to do`.

### Tracking another step

A step is a `Step` (`reason8/workflow/steps.py`), declared in the package that
makes it, as clean games is in `reason8/openings/clean_games_step.py`. It
holds the step's name and title, its command, what each input reads, the
folder it writes, the fingerprints of its inputs, and what keeps it from being
built yet (`in_the_way`). A step with fingerprints is tracked. List it in
`chain()` (`reason8/workflow/chain.py`) and give it a measured run there, so
that the plan can check the disk. One `context rebuild` runs all of its steps,
so a step whose record the workflow writes goes before them or after them, not
between. The plan and the run then treat it as they treat clean games, and the
workflow's code stays as it is. A step of the rebuild also says the folder it
builds in (`building_in`), the files it needs (`required_files`), what it does
with unfinished work (`on_unfinished_work`) and what refuses it once its
records have decided (`in_the_way_after_record`), as the five in
`reason8/workflow/rebuild_steps.py` do; `upstream` names the earlier step
whose record an input reads. An input whose fingerprint can change while the
output stays the same declares a check in `still_the_same`, as the two steps
that read `uv.lock` do. Keep the step out of the files a record hashes: a
change to one of those makes every output built from it out of date.

## Building the decision table

After a batch of the context sample has played. The decision table joins every
order players gave their builders in their whole games with the state of the
game just before it ([`context-dataset.md`](context-dataset.md),
[ADR 0015](../decisions/0015-learn-from-orders-joined-with-the-state-before-them.md)).
It grows as more games of the sample are re-simulated, so build it again after
a batch. Its manifest says which sample it was built from and how that was
drawn.

```mermaid
sequenceDiagram
    actor Person
    participant Context as reason8 context
    participant Data as data directory
    participant Content as content folder
    Person->>Context: context build
    Context->>Data: reads openings_v2, the sample, state tables, replay tables
    Context->>Content: unit files of each game version
    Context->>Data: datasets/context_v4/
    Person->>Context: context check
    Context->>Data: compares rows of some games with the state tables
```

```sh
uv run reason8 context build --keep-roles-of data/models/whole_game/inputs_and_answers_v2.json
                                              # data/state-v8 -> data/datasets/context_v4/
uv run reason8 context check                  # the join, on 20 games
```

Sample preparation and the exports read
`data/models/whole_game/inputs_and_answers_v2.json` in the default data
directory. The file defines the models' shared inputs and the policy's
possible orders.
[Inputs and answers](context-dataset.md#the-inputs-and-answers-the-models-share).

## Training the neural policy

After the decision table, to train the policy of
[ADR 0006](../decisions/0006-one-network-decides-building-and-the-army.md),
which decides places and targets too. The policy table adds to the decision
table's orders where each went and what it was done on, and the game's
entities over time
([`context-dataset.md`](context-dataset.md#the-policy-table-policy_v2)). The
samples hold both, with the inputs and answers of their definition
([`context-dataset.md`](context-dataset.md#the-inputs-and-answers-the-models-share)).

For tables built before player verdicts, run
`reason8 clean-games --state-only`. Include mixed games in the source tables
to recover their clean players. If the player selection changed or the cache
predates `selection.sha256`, use fresh directories for `--out` and `--steps`.
When using a custom output directory, pass it to `policy train --samples`.

Training runs on the GPU. The network and its scores are in
[`neural-policy.md`](../research/neural-policy.md), the file the bot reads in
[`policy-file.md`](policy-file.md).

```mermaid
flowchart LR
    decisions[("context_v4")]
    definition[("whole_game/inputs_and_answers_v2")]
    policy_table[("policy_v2")]
    state[("state-v8")]
    samples[("cache/policy_samples_v5")]
    model[("neural_policy_v2*.pt")]
    file[(".r8onnx")]
    bot["Reason8 AI"]
    decisions -- "context policy" --> policy_table
    decisions & policy_table & definition & state -- "policy prepare" --> samples
    samples -- "policy train" --> model
    model -- "policy export" --> file
    file -- "bot build" --> bot
```

```sh
uv run reason8 context policy    # context_v4 + data/state-v8 -> data/datasets/policy_v2/
uv run reason8 policy prepare    # -> data/cache/policy_samples_v5/
uv run reason8 policy train --epochs 10 --no-strategy --seed 1 \
    --attention-layers 2 --attention-nearest 96 --attention-spots 24 \
    --name neural_policy_v4_attention_seed1
uv run reason8 policy score data/models/neural_policy_v4_attention_stage2_opt1_v4.pt --split test
# the batches it gives when it decides them from its own orders, as in the game
uv run reason8 policy rollout data/models/neural_policy_v4_attention_stage2_opt1_v4.pt
# the file the library reads (.r8onnx next to it) and the test vectors
uv run reason8 policy export data/models/neural_policy_v4_attention_stage2_opt1_v4.pt
uv run reason8 policy vectors --model data/models/neural_policy_v4_attention_stage2_opt1_v4.pt
```

The bot plays `neural_policy_v4_attention_stage2_opt1_v4`, Stage 2 outcome-
and action-weighted fine-tuning (0.05 forward KL anchor) on top of
`neural_policy_v4_attention_seed1`, whose entities nearest to the builder
attend to each other
([`neural-policy.md`](../research/neural-policy.md#attention-between-nearby-entities)).
`bot build` installs it by default; `--policy <name>` builds it with another
(next section). A candidate to replace it is trained at least twice and each
training played
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).

## Exporting for the bot and building it

After a new model or dataset, and whenever the game version the bot plays
changes. The exports write data files into `ai/Reason8`. The build puts the AI
folder together from BARb, our library, those files and the policy. It writes
to the engine copy or Skirmish AI directory you specify.
[`in-game.md`](in-game.md#what-we-built).

```mermaid
sequenceDiagram
    actor Person
    participant Reactions as reason8 bot export-reactions
    participant Counts as reason8 bot export-factory-counts
    participant NextOrder as reason8 bot export-next-order
    participant Repo as ai/Reason8
    participant Models as data/models
    participant Build as reason8 bot build
    participant Native as ai/native/build.sh
    participant Engine as engine folder
    Person->>Reactions: no arguments
    Reactions->>Repo: reactions.json, from reactions/idle.parquet
    Person->>Counts: no arguments
    Counts->>Repo: factory_counts.json, from the decision table and its state
    Person->>NextOrder: --data-dir data/bar --game GAME
    NextOrder->>Repo: next_order.json from openings_v2
    Person->>Build: --engine-copy DIR or --skirmish-dir DIR
    Build->>Engine: BARb's own files
    Build->>Native: our library for the engine's tag and platform
    Native-->>Build: libSkirmishAI.so or SkirmishAI.dll, cached
    Build->>Repo: our scripts and data files
    Build->>Models: the policy, neural_policy_v4_attention_stage2_opt1_v4 or --policy NAME
    Build->>Engine: AI/Skirmish/Reason8/VERSION/, with the model's file
```

`reason8 bot export-reactions` writes the bot's reaction delays and batches
([ADR 0004](../decisions/0004-play-under-human-like-limits.md)) from the
reaction times of `reason8 analysis reactions`
(`data/reactions/idle.parquet`). `reason8 bot export-factory-counts` writes
how many units a player's factory order makes, by unit type and phase of the
game, from the factory orders of the decision table and the units those
factories started in the re-simulated games. `reason8 bot export-next-order`
writes the usual metal spots of each position, from the openings. The neural
policy decides every builder's next order for the whole game. `bot build`
copies it from the data directory's `models/` (`--policy`:
`neural_policy_v4_attention_stage2_opt1_v4` by default, another name there or
a path); it is built from players' data and is never committed, and without it
build stops. The game's BARb scripts come from the game package in the content
folder. The first library build takes 5 to 7 minutes; later builds reuse it
until `ai/native` changes.

```sh
uv run reason8 bot export-reactions
uv run reason8 bot export-factory-counts
uv run reason8 bot export-next-order --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9"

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

`--limits-only` builds `BARbLimited`, stock BARb under Reason8's limits: it
has no model, so BARb decides every order. Only this build installs the marker
`reason8/honours_cheating`, which lets the library take BARb's option
`cheating`; a `BARbLimited` folder built before the marker existed ignores the
option until it is built again. `--library stock` keeps the engine's own
library, with which the model cannot decide either. To play another policy
next to the default one, build it under another short name:
`--policy NAME --short-name Reason8Other`, and check its games with
`reason8 bot check --ai Reason8Other`.

## Running a headless game and checking it

After every build, to see that the bot loads and plays. A failure is silent in
the game: a team whose AI did not load stands still. `reason8 bot check` reads
the replay, the bot's event file and the engine log, and optionally the state,
to say what happened ([`in-game.md`](in-game.md#how-to-run-it),
[`event-file.md`](event-file.md)).

```mermaid
sequenceDiagram
    actor Person
    participant Game as reason8 bot game
    participant Run as reason8 headless run
    participant Engine as headless engine
    participant AI as Reason8 AI
    participant Check as reason8 bot check
    Person->>Game: --map MAP --game GAME --out script.txt
    Person->>Run: --engine-dir COPY script.txt
    Run->>Engine: start the 8v8 game
    Engine->>AI: load for eight teams
    AI->>Engine: orders, through the command governor
    Engine-->>Person: demos/GAME.sdfz, infolog.txt, reason8/events/
    Person->>Run: --snapshots --out STATE GAME.sdfz
    Run-->>Person: the game's state, optional
    Person->>Check: GAME.sdfz --infolog [--state]
    Check-->>Person: per team: the model's orders, budget, inputs, verdict
```

```sh
uv run reason8 bot game --map "Supreme Isthmus v2.1" \
    --game "Beyond All Reason test-32018-ad135b9" --minutes 10 \
    --out data/runs/team-isthmus/script.txt
uv run reason8 headless run --data-dir data/bar --threads 2 \
    --engine-dir data/bar/engine-variants/reason8 \
    --run-dir data/runs/team-isthmus --timeout 1500 \
    data/runs/team-isthmus/script.txt
uv run reason8 headless run --data-dir data/bar --threads 1 --snapshots \
    --out data/runs/team-isthmus.state.jsonl \
    data/runs/team-isthmus/demos/*.sdfz
uv run reason8 bot check data/runs/team-isthmus/demos/*.sdfz \
    --infolog data/runs/team-isthmus/infolog.txt \
    --state data/runs/team-isthmus.state.jsonl \
    --max-decision-ms 50
# --policy-table names another policy table than the current one, for a
# policy trained on an earlier table
# --state also compares the logged vector of the decision table's inputs,
# named by the definition of the inputs and answers (--inputs to name another)
# compute the policy's stop answers again from the logged inputs
#   --policy data/models/neural_policy_v4_attention_stage2_opt1_v4.r8onnx
```

With `--state`, `reason8 bot check` also computes the inputs of each decision
the library logged again from the state file and says which differ
([`in-game.md`](in-game.md#the-models-inputs)). `--max-decision-ms 50` fails
the check if any `slow_decision` event exceeds 50 ms (the Tier 0 stall gate).
A difference in any of the twelve map inputs used by the policy also fails the
state check. The report names the first mismatch per team and input.
`reason8 bot check` exits non-zero unless the AI loaded without errors, its
command governor kept the budget and the model decided orders for every team.
With `--state` the entities the library gave the policy and the army model are
compared with those the state export gives, placed as the state format each
model was trained on places them: the game's event file names it for each
model (`state_format` of its `model` record).

## Paired evaluation games

Judge a change on the metal value of finished units and structures still
standing at 10:00 and 20:00, as a share of stock BARb's. A change must be at
least as good at both minutes. Each run plays 10 seeds from both sides to
20:30, with the run without the change played in the same batch.
[ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md) and
[`evaluation.md`](evaluation.md).

`eval breakdown` says where the economy went, minute by minute, and does the
same for human games. `eval fights` compares two runs by the fights at every
threat and the economy at 10:00, and says whether they differ; a run against
its repeat is the null test
([`evaluation.md`](evaluation.md#telling-runs-apart)).

```mermaid
sequenceDiagram
    actor Person
    participant Games as reason8 eval games
    participant Engines as headless engines
    participant Out as eval folder
    participant Report as reason8 eval report
    participant Breakdown as reason8 eval breakdown
    Person->>Games: --seeds 10 --jobs 7 --out DIR
    loop each seed, games a and b, --jobs at once
        Games->>Engines: 8v8, Reason8 against BARb, host with the widget
        Engines-->>Out: replay, log, state file, result.json
    end
    Games->>Out: games.json and teams.parquet
    Person->>Report: DIR
    Report-->>Person: Reason8's share of BARb's economy, with intervals
    Person->>Breakdown: DIR --out DIR/breakdown
    Breakdown-->>Person: made, lost, killed, stalls, idle, by minute
```

```sh
# once: the AI in a copy of the engine (previous sections)
# default options (human-like limits on, batch_cap=16); add
# --ai-option reaction_delays=off --ai-option command_budget=off
# --ai-option batch_cap=1 to measure decisions without the limits
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --seeds 10 --jobs 7 \
    --out data/eval/reason8-vs-barb
uv run reason8 eval report data/eval/reason8-vs-barb    # at 10:00 and 20:00
uv run reason8 eval breakdown data/eval/reason8-vs-barb \
    --out data/eval/reason8-vs-barb/breakdown
# human players on the same map, for comparison
uv run reason8 eval breakdown --humans "Supreme Isthmus" --games 300 \
    --out data/eval/humans-supreme-isthmus/breakdown
# fast real 8v8 opening/sea screen (--minutes 5, ~4–6 min) or Tier 2 macro
# screen (--minutes 10.5, ~10 min)
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --seeds 6 --minutes 5 --jobs 6 \
    --out data/eval/reason8-opening-screen
# Phase 3 multi-map full-game confirmation (--maps all --full-game --minutes 45)
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --maps all --opponent BARbLimited --full-game --minutes 45 \
    --seeds 10 --jobs 7 --out data/eval/reason8-vs-barblimited-full
uv run reason8 eval report data/eval/reason8-vs-barblimited-full
# the A/A test
uv run reason8 eval games ... --ai BARb --out data/eval/barb-vs-barb
# a change against the bot without it, played in the same batch
uv run reason8 eval fights data/eval/without-change data/eval/with-change
```

Repeat the command to [resume verified games](evaluation.md#resuming-a-run).
Use a fresh output directory when changing the build or game settings. A game
needs about 6 GB of memory, which decides `--jobs`; what the games cost in
time is in [`evaluation.md`](evaluation.md#what-the-games-cost), and the
fast-fail evaluation funnel and two-host job routing live in
[`machines.md`](machines.md).

## Scripted scenarios

To see what the bot does in one situation every time, next to the paired
games, which show a raid or a push a few times a game at moments of their own:
short games that start from a fixed base and a fixed enemy group
([ADR 0019](../decisions/0019-check-fixed-situations-with-scripted-scenarios.md),
[`evaluation.md`](evaluation.md#scripted-scenarios)). The paired games still
judge a change; the scenarios say whether the bot still defends. Because
"Scenario Loadout" places units at frame 0, synthetic mid-game scenarios reset
`time_s = 0` and start with empty builder order history — use them for army,
commander, and C++ checks, and prefer short real 8v8 games (`--minutes 5` or
`--minutes 10.5`) for builder policy macro screening. Do it before the 20
games of an army change, and after any change to see what it broke.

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
# once per build: the AI in a copy of the engine, here with the army model
# besides the neural policy (the AI option army_control=threats turns it on)
uv run reason8 bot build --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" --army-model army_v6 \
    --engine-copy data/bar/engine-variants/reason8

# every scenario, 10 games each, parallelized with --jobs 6 (~4 min for 30 games)
uv run reason8 eval scenario all --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --jobs 6 \
    --ai-option reaction_delays=off --ai-option command_budget=off \
    --ai-option batch_cap=1 --ai-option army_control=threats \
    --out data/eval/scenarios/army-on
# one scenario only, into a folder of its own
uv run reason8 eval scenario raid_on_extractors ... \
    --out data/eval/scenarios/raid-army-on

# two builds, or two settings of one: every scenario both played
uv run reason8 eval scenario-compare data/eval/scenarios/army-off \
    data/eval/scenarios/army-on

# a new scenario from minute 11 of a game the bot played: team 4's base, and
# as much of the army of teams 12 and 13 as the bot's own army is worth
uv run reason8 eval scenario-from-state \
    data/eval/reason8-vs-barb/006-a/state.jsonl.gz --data-dir data/bar \
    --team 4 --minute 11 --enemy-team 12 --enemy-team 13 \
    --enemy-at 6900 4900 --enemy-path 5720,6184 4595,7440 \
    --description "A push on the bot's front at a mid-game army size" \
    --out reason8/evaluation/scenarios/push_on_front.toml
```

A scenario is a file in `reason8/evaluation/scenarios/`, or any path: the map,
the game time, every unit of the bot's team and of the enemy's with its place,
and the enemy's orders (move, fight or patrol along a path, from a second on).
A small one is written by hand; a base of the middle of a game is taken from
the state file of a game between AIs with `eval scenario-from-state` (the
state of a replay is refused: nothing of players' games goes into a scenario)
and edited by hand where the situation should differ.

A game takes under a minute and 5.4 GB of memory. `--jobs N` (default 1) runs
games in parallel while each waits until 8 GB are available (`--free-memory`);
10 games of all three scenarios (30 games) take about 4 minutes at `--jobs 6`
(about 23 minutes serially at `--jobs 1`). A game with a `result.json` is not
played again; the command prints the table of all games in the folder, and
writes it as `spread.json`. After a new measure, `--measure-again` measures
the games played before again from the files they kept. Every scenario game
runs with the engine's cheats and god mode on, which the host needs to order
the enemy's units; `result.json` says so.

## Playing a lobby game with the bot

To play a released version, follow the install steps in its
[GitHub release](https://github.com/nineinchnick/reason8/releases). The rest
of this section is for a build of your own.

To play with the bot in the BAR client, point the build at a test copy of the
game's data with the same engine and game version. Then copy the AI folder
into the BAR install by hand. The build writes to the path you supply.
[`in-game.md`](in-game.md#installing-it-in-a-real-game).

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

`reason8 bot check` gives, per Reason8 team, what came of the model's
decisions, the reaction waits and the command governor's budget. To compare
the model's inputs, set the AI option `log_inputs=on` before starting the
lobby game. Then play the replay again headlessly
(`reason8 headless setup --replay`, then
`reason8 headless run --snapshots --out STATE`) and add `--state STATE`; the
vector of the decision table's inputs is then compared too.

The lobby sends the short name and no version, so the engine loads the highest
version installed: keep one. An engine update replaces the engine folder and
the AI in it, and the library must match the engine, so build and copy again
after an update. The AI option `skill` sets the skill the model is told.

## Cutting a release

When a new model has passed its gate and
[`shipped_models.toml`](shipped-models.md) names it. A tag starts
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
uv run reason8 sync push models      # the models must be in the bucket
gh workflow run release.yml          # a dry run on main: everything but the release
git tag v1.0.0 origin/main && git push origin v1.0.0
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
