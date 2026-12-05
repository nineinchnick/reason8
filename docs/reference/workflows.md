# Workflows

The usual tasks, one section each, in the order the data flows: getting and
parsing replays, the opening dataset, re-simulating replays for their state,
the decision table and the models trained on it, building the bot, and playing
it. Each says when you do it, what happens between the parts, and the
commands. The overview of how they fit together is in the
[README](../../README.md#how-it-works); every command is listed in
[`commands.md`](commands.md), and has more in
`uv run reason8 <command> --help`.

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
uv run reason8 sync push                        # data/ -> bucket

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
spots per position come from it. First contact is measured on re-simulated
games (next section) where there are some, and taken per position elsewhere.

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
uv run reason8 baseline                 # train, score validation, save
uv run reason8 baseline --split test    # the numbers of results.md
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
no state file yet, in parts when several machines share the work. The parts do
not overlap, so no two machines play the same game.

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
        Run->>Data: state/date=DAY/NAME.jsonl.gz
        Batch->>Tables: convert it
        Tables->>Data: state/date=DAY/NAME.TABLE.parquet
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
```

`context sample` writes, next to the sample, how it was drawn: the rule, the
seed, the counts per map and the source dataset; it does not overwrite a
sample without `--force`. Each list starts with `#` lines naming the sample it
came from, which the batch skips. An engine needs 5 to 6 GB of memory, which
decides `--jobs`. A batch can be stopped and run again: replays with a state
file are skipped. To share out what is left, write the lists again. The tables
read `data/state-v8`, the whole games re-simulated in state format 8;
`data/state-v7` holds the first 20 minutes of the same games in format 7. A
new state format gets an area of its own (`state-<name>`), so two formats
never mix.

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
    bucket[("bucket<br/>replays/, state-v7/")]
    local[("data/state-v7/")]
    list -- "cloud run" --> queue
    queue --> workers
    bucket -- "replays" --> workers
    workers -- "state files, tables" --> bucket
    bucket -- "sync pull state-v7" --> local
```

```sh
uv run reason8 sync push replays            # the replays of the list, if not there yet
uv run reason8 cloud up                     # the stack, at the pushed HEAD
uv run reason8 cloud content --data-dir data/bar   # engines, games, maps
uv run reason8 cloud run --list data/workers/context.txt --instances 10 \
    --max-frame 36000 --out-area state-v7
uv run reason8 cloud status
uv run reason8 sync pull state-v7           # -> data/state-v7
```

A list written for local machines works unchanged: only the replays' names
count. Games whose state is already in the bucket are left out, so pushing the
local state first (`reason8 sync push state-v7`) keeps them from being played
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
systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
    uv run reason8 context rebuild --memory 19 --workers 6
# then the checks
uv run reason8 context check --table data/datasets/context_v4
uv run reason8 context queues
```

A step whose output has its manifest is skipped, and a stopped step keeps the
chunks it wrote: after a stop or a crash, run the same command again. The
policy samples keep their steps in `data/scratch/policy_samples_v2-steps`
until they are done. The decision table keeps the unit roles of the trees'
file the samples read (`--trees`, `whole_game/builder_v2.json` by default).
`--suffix=-sample` with `--sample` builds the same into names ending in
`-sample`, for a trial on a few games.

For the 2,986 games it wrote 125 GB in 5.1 hours with 6 processes in 19 GB.
`--memory` is what the processes of a step may take together, by the peak one
was measured to take (at most 4.5 GB, the policy table's and the army
samples'); the policy table gets as many processes as fit beside its one
heaviest chunk of games, which takes 14 GB, so 2 in 19 GB. The command's own
process adds up to 4.7 GB, while the policy samples score the held-out steps
with the trees, so leave that much more under the system's limit. The limit
counts the files just written as well, so the rebuild may reach it without
harm. The sizes and times of each step are in
[`tables-of-format-8.md`](../research/tables-of-format-8.md#sizes-and-time-of-the-full-rebuild).
On 60 games the five steps took 25 minutes, each with one or two processes.

## Building the decision table and measuring models on it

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
    Person->>Context: context measure --split test
    Context->>Context: train trees with and without each kind of context
    Context-->>Person: top-1, top-3 and log-loss against the baselines
```

```sh
uv run reason8 context build --keep-roles-of data/models/whole_game/builder_v2.json
                                              # data/state-v8 -> data/datasets/context_v4/
uv run reason8 context check                  # the join, on 20 games
# what the state adds, on the openings-only table context.md measured
uv run reason8 context build --span opening --state-dir data/state \
    --out data/datasets/context_v2
uv run reason8 context measure --split test   # reads context_v2 by default
```

The learned model of
[ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)
is trained on this table and written as a file the bot reads
([`builder-model.md`](builder-model.md)):

```sh
uv run reason8 model train --out data/models/whole_game   # -> builder_v2.json, builder_v2_no_skill.json
uv run reason8 model score data/models/whole_game/builder_v2.json --split test
uv run reason8 model vectors --model data/models/whole_game/builder_v2.json
```

## Training the neural policy

After the decision table, to train the policy of
[ADR 0006](../decisions/0006-one-policy-decides-what-where-and-on-what.md),
which decides places and targets too. The policy table adds to the decision
table's orders where each went and what it was done on, and the game's
entities over time
([`context-dataset.md`](context-dataset.md#the-policy-table-policy_v2)). The
samples hold both with the trees' scores of the held-out steps, so the trees
are trained first. Training runs on the GPU. The network and its scores are in
[`neural-policy.md`](../research/neural-policy.md), the file the bot reads in
[`policy-file.md`](policy-file.md).

```mermaid
flowchart LR
    decisions[("context_v4")]
    trees[("whole_game/builder_v2")]
    policy_table[("policy_v2")]
    samples[("cache/policy_samples_v2")]
    model[("neural_policy_v2*.pt")]
    file[(".r8policy")]
    bot["Reason8 AI"]
    decisions -- "context policy" --> policy_table
    decisions & policy_table & trees -- "policy prepare" --> samples
    samples -- "policy train" --> model
    model -- "policy export" --> file
    file -- "bot build --policy" --> bot
```

```sh
uv run reason8 context policy    # context_v4 + data/state-v8 -> data/datasets/policy_v2/
uv run reason8 policy prepare    # -> data/cache/policy_samples_v2/
uv run reason8 policy train --epochs 10 --no-strategy --seed 1 \
    --name neural_policy_v2_no_strategy
uv run reason8 policy score data/models/neural_policy_v2_no_strategy.pt --split test
# the batches it gives when it decides them from its own orders, as in the game
uv run reason8 policy rollout data/models/neural_policy_v2_no_strategy.pt
# the file the library reads (.r8policy next to it) and the test vectors
uv run reason8 policy export data/models/neural_policy_v2_no_strategy.pt
uv run reason8 policy vectors --model data/models/neural_policy_v2_no_strategy.pt
```

The bot plays a policy when built with `--policy <name>` (next section; today
`neural_policy_v2_no_strategy`, the training of seed 1 of three:
[`policy-on-whole-games.md`](../research/policy-on-whole-games.md)). A
candidate to replace it is trained at least twice and each training played
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md)).
Without `--policy` the trees play
([ADR 0007](../decisions/0007-play-trees-that-decide-each-builders-next-order.md)).

## Exporting for the bot and building it

After a new model or dataset, and whenever the game version the bot plays
changes. The exports write data files into `ai/Reason8`; the build puts the AI
folder together from BARb, our library and those files, and installs it into a
headless engine or a BAR install ([`in-game.md`](in-game.md#what-we-built)).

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
    Counts->>Repo: factory_counts.json, from context_v3 and state-v7
    Person->>NextOrder: --data-dir data/bar --game GAME
    NextOrder->>Repo: next_order.json from openings_v2, stand_in.json from context_v3
    Person->>Build: --engine-copy DIR or --skirmish-dir DIR
    Build->>Engine: BARb's own files
    Build->>Native: our library for the engine's tag and platform
    Native-->>Build: libSkirmishAI.so or SkirmishAI.dll, cached
    Build->>Repo: our scripts and data files
    Build->>Models: --model whole_game/builder_v2, or --policy NAME
    Build->>Engine: AI/Skirmish/Reason8/VERSION/, with the model's file
```

`reason8 bot export-reactions` writes the bot's reaction delays and batches
([ADR 0004](../decisions/0004-play-under-human-like-limits.md)) from the
reaction times of `reason8 analysis reactions`
(`data/reactions/idle.parquet`). `reason8 bot export-factory-counts` writes
how many units a player's factory order makes, by unit type and phase of the
game, from the factory orders of the decision table and the units those
factories started in the re-simulated games. `reason8 bot export-next-order`
writes the usual metal spots of each position, from the openings, and the
stand-in. The learned model decides every builder's next order for the whole
game. `bot build` copies it from the data directory's `models/` (`--model`:
`whole_game/builder_v2` by default, another name there or a path, `none` for
none; `--policy NAME` plays the neural policy instead); it is built from
players' data and is never committed. Without it the AI plays `stand_in.json`,
a stand-in that knows only the builder and the minute, and its log says which
one plays. The game's BARb scripts come from the game package in the content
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
has no model, so BARb decides every order. `--library stock` keeps the
engine's own library, with which the model cannot decide either. To play the
model without skill next to the one with it, build it under another short
name: `--model whole_game/builder_v2_no_skill --short-name Reason8NoSkill`,
and check its games with `reason8 bot check --ai Reason8NoSkill`.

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
    Person->>Check: GAME.sdfz --infolog [--state --model FILE]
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
    --max-frame 7500 --out data/runs/team-isthmus.state.jsonl \
    data/runs/team-isthmus/demos/*.sdfz
uv run reason8 bot check data/runs/team-isthmus/demos/*.sdfz \
    --infolog data/runs/team-isthmus/infolog.txt \
    --state data/runs/team-isthmus.state.jsonl
# with the learned model: also compare its logged inputs with the state
#   --model data/models/whole_game/builder_v2.json
# with the neural policy: compute its decisions again from the logged inputs
#   --policy data/models/neural_policy_v2_no_strategy.r8policy
# with models trained on another policy table than policy_v1: the table whose
# unit types number their inputs
#   --policy-table data/datasets/policy_v2
```

With `--model` (the file the AI was built with) and the learned model playing,
`reason8 bot check` also computes the inputs of each decision the library
logged again from the state file and says which differ
([`in-game.md`](in-game.md#the-models-inputs)). `reason8 bot check` exits
non-zero unless the AI loaded without errors, its command governor kept the
budget and the model decided orders for every team. With `--state` the
entities the library gave the policy and the army model are compared with
those the state export gives, placed as the state format each model was
trained on places them: the game's event file names it for each model
(`state_format` of its `model` record), so a game of the models of format 7
and one of models trained on the tables of format 8 are checked by the same
command.

## Paired evaluation games

To judge a change of the bot where it counts: its economy at fixed minutes
against stock BARb on the same spots
([ADR 0003](../decisions/0003-set-the-goal-and-judge-it-in-the-game.md);
[`evaluation.md`](evaluation.md) has the commands of every comparison so far).
Each seed is played twice with the sides swapped; a comparison is 10 seeds a
run, the run without the change played in the same batch. `eval breakdown`
says where the economy went, minute by minute, and does the same for human
games. `eval fights` compares two runs by the fights at every threat and the
economy at 10:00, and says whether they differ; a run against its repeat is
the null test ([`evaluation.md`](evaluation.md#telling-runs-apart)).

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
    Games->>Out: teams.parquet
    Person->>Report: DIR
    Report-->>Person: Reason8's share of BARb's economy, with intervals
    Person->>Breakdown: DIR --out DIR/breakdown
    Breakdown-->>Person: made, lost, killed, stalls, idle, by minute
```

```sh
# once: the AI in a copy of the engine (previous sections)
uv run reason8 eval games --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --minutes 20.5 --timeout 1800 --seeds 10 --jobs 7 \
    --out data/eval/reason8-vs-barb
uv run reason8 eval report data/eval/reason8-vs-barb --at-seconds 1200
uv run reason8 eval breakdown data/eval/reason8-vs-barb \
    --out data/eval/reason8-vs-barb/breakdown
# human players on the same map, for comparison
uv run reason8 eval breakdown --humans "Supreme Isthmus" --games 300 \
    --out data/eval/humans-supreme-isthmus/breakdown
# the A/A test
uv run reason8 eval games ... --ai BARb --out data/eval/barb-vs-barb
# a change against the bot without it, played in the same batch
uv run reason8 eval fights data/eval/without-change data/eval/with-change
```

A game with a `result.json` is not played again, so an interrupted run goes on
with the same command. A game needs about 6 GB of memory, which decides
`--jobs`; what the games cost in time is in
[`evaluation.md`](evaluation.md#what-the-games-cost).

## Scripted scenarios

To see what the bot does in one situation every time, next to the paired
games, which show a raid or a push a few times a game at moments of their own:
short games that start from a fixed base and a fixed enemy group
([ADR 0020](../decisions/0020-check-fixed-situations-with-scripted-scenarios.md),
[`evaluation.md`](evaluation.md#scripted-scenarios)). The paired games still
judge a change; the scenarios say whether the bot still defends. Do it before
the 20 games of an army change, and after any change to see what it broke.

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
    loop each scenario, 10 games, one at a time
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
# once per build: the AI in a copy of the engine, here with the neural policy
# and the army model (the AI option army_model turns the model on)
uv run reason8 bot build --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --policy neural_policy_v1_no_strategy --army-model army_v2 \
    --engine-copy data/bar/engine-variants/reason8

# every scenario, 10 games each, with the options of the paired games
uv run reason8 eval scenario all --data-dir data/bar \
    --game "Beyond All Reason test-32018-ad135b9" \
    --engine-dir data/bar/engine-variants/reason8 \
    --ai-option reaction_delays=off --ai-option command_budget=off \
    --ai-option batch_cap=1 --ai-option army_model=on \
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

A game takes under a minute and 5.4 GB of memory. The games are played one at
a time, and each waits until 8 GB are available (`--free-memory`); 10 games of
the three scenarios take 23 minutes. A game with a `result.json` is not played
again; the command prints the table of all games in the folder, and writes it
as `spread.json`. After a new measure, `--measure-again` measures the games
played before again from the files they kept. Every scenario game runs with
the engine's cheats and god mode on, which the host needs to order the enemy's
units; `result.json` says so.

## Playing a lobby game with the bot

To play with the bot yourself, in the BAR client, and look at the game
afterwards, for example in the Windows client
([`in-game.md`](in-game.md#installing-it-in-a-real-game)). Our tools never
write into the real install: the bot is built into a test copy of the game's
data with the same engine and game version, and copied into the install by
hand.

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
the logged state and the model's inputs with the game, play the replay again
headlessly (`reason8 headless setup --replay`, then
`reason8 headless run --snapshots --out STATE`) and add `--state STATE` and
`--model FILE`.

The lobby sends the short name and no version, so the engine loads the highest
version installed: keep one. An engine update replaces the engine folder and
the AI in it, and the library must match the engine, so build and copy again
after an update. The AI option `skill` sets the skill the model is told.
