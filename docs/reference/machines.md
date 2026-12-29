# Using the two hosts and compute well

Where a job runs, what it may use and how to find out cheaply that an idea
does not work. Two local machines do nearly all the work. Two MacBooks help
when they are around, and cloud instances are for bulk work only.

| host                | in the queue | memory        | GPU             | used for                     |
| ------------------- | ------------ | ------------- | --------------- | ---------------------------- |
| Fractal             | `fractal`    | 56 GB in WSL  | RTX 4090, 24 GB | everything; the main host    |
| Ryzen               | `ryzen`      | 32 GB         | RTX 5080, 16 GB | second trainings, some games |
| MacBook             | `orb`        | 94 GB in a VM | none            | games and re-simulations     |
| Intel MacBook, 2019 | `janmac`     | 60 GB in a VM | none            | games                        |

- Before starting something heavy, check the
  [budgets](#resource-budgets-per-workload).
- To run something for hours, use [the job queue](#the-job-queue).
- To test a change to the bot, start with
  [the cheapest check](#the-four-tier-fast-fail-evaluation-funnel).

## Resource budgets per workload

Check what is already running before starting a heavy job (`nvidia-smi`,
`free -h`, `ps`). Keep at least 8 GB of RAM free so headless engines and
DuckDB workers never trigger out-of-memory kills.

| workload                                    | CPU threads | RAM per worker | GPU VRAM | concurrency (56 GB / 32 GB host)         |
| ------------------------------------------- | ----------- | -------------- | -------- | ---------------------------------------- |
| headless 8v8 game (to 20:30)                | ~1.2 cores  | 5.4–5.9 GB     | none     | 6–7 / 3–4 games                          |
| headless replay re-simulation               | ~1.2 cores  | 5.4–6.8 GB     | none     | 6–7 / 3–4 games                          |
| scripted scenario (8v8 ~21–31 s / 1v1 44 s) | ~1 core     | 5.4 GB         | none     | 6–7 / 3–4 games (`--jobs N`)             |
| policy or army training (GPU)               | 2–4 loaders | 4–8 GB         | 2–6 GB   | 1 training per GPU                       |
| DuckDB / Polars sample rebuilds             | 2–4 / proc  | 2.5–4.5 GB     | none     | 4–6 / 2–4 procs (`POLARS_MAX_THREADS=4`) |

Notes on common traps:

- **Size headless `--jobs` to available RAM.** Each headless engine uses
  5.4–6.8 GB of RAM, so use `floor((MemAvailable_GB - 8) / 6.5)`: 6–7 jobs on
  the 56 GB host and 3–4 jobs on the 32 GB host. With kernel page merging
  (KSM) on, an engine holds about 1.8 GB once it has played two minutes, but
  still its full size while it loads
  ([what fills an engine's memory](../research/state-extraction.md#what-fills-an-engines-memory)).
  Keep the formula until a run with more engines shows what else limits them.
- **Avoid CPU affinity contention.** The Recoil engine can pin itself onto
  isolated or overlapping cores; assign each engine to dedicated physical
  cores when running concurrent batches.
- **Always cap `POLARS_MAX_THREADS=4`** (or `2` when running 8+ workers) on
  multi-process dataset and sample rebuilds so Polars does not spawn dozens of
  competing thread pools per worker.
- **Never run two GPU trainings on the same card at once**, and keep one
  headless games batch at a time per host unless RAM headroom is checked
  explicitly. A GPU training can run safely alongside a headless CPU batch on
  the same host as long as combined RAM stays below ~80% of available memory.

### Engines when decision times are judged

**When a run has to show that no decision takes more than 50 ms, run at most 4
engines on `orb` and 1 on `janmac`.** Free memory allows more, but a slower or
emulated processor then misses the limit. Measured in full games with
`army_general_v5`:

`orb`, which runs x86 code under Rosetta
: With 6 engines, all 32 games of a batch had a decision over 50 ms. With 4,
  60 games had none.

`janmac`
: One game alone peaked at 19.6 ms for the army and 28.8 ms for builders. With
  4 engines, some builder decisions took up to 74 ms. With 3, all 9 full
  games, including ones with the shipped models, had a decision over 50 ms: up
  to 186 ms for the army and 84 ms for builders. 2 engines have not been
  measured.

### Sample builds beside a GPU training

**Build the builders' samples with `--workers 3 --sql-memory 6GB`, under a
systemd limit of `MemoryMax=30G`.** These take more than the table's figure
for sample rebuilds.

- At the default of 2 GB, each worker's DuckDB wrote 19 to 32 GB of temporary
  files in 17 minutes. The samples disk could not keep up, and reads fell to
  2.6 MB/s.
- With 6 GB each, 4 workers peaked at 30.4 GB of memory, not counting the file
  cache. That leaves no room under the limit, hence 3.

## Threads per engine

**When all games of a comparison play on Ryzen, use `--threads 4` for full
games with at most 3 engines. Otherwise keep the default of 1.** More threads
change when the bot's orders arrive, so games are only comparable at the same
number, and `eval scoreboard` refuses runs that differ in it.

Each row is one batch of full games of the same starts, played together. The
batches of a host ran one after the other with the same number of engines. The
last column divides the time by what the games' unit counts predict, because
games of one seed do not repeat.

| host, engines | threads | median game | whole batch | cores per engine | change for equal work (95%) |
| ------------- | ------- | ----------- | ----------- | ---------------- | --------------------------- |
| Ryzen, 3      | 1       | 859 s       | 1,128 s     | 1.2              |                             |
| Ryzen, 3      | 2       | 673 s       | 861 s       | 1.7              | -13% (-18% to -7%)          |
| Ryzen, 3      | 4       | 602 s       | 718 s       | 2.1              | -16% (-23% to -9%)          |
| MacBook VM, 6 | 1       | 1,298 s     | 1,728 s     | 1.1              |                             |
| MacBook VM, 6 | 2       | 1,189 s     | 1,279 s     | 1.4              | -13% (-20% to -6%)          |

- **Ryzen's raw times overstate the gain.** More of its games with 2 and 4
  threads happened to end early or stay small. Expect the last column.
- **Ryzen passed** the line set beforehand: median game and whole batch both
  at least 10% shorter. Four threads are not shown to beat two.
- **The MacBook VM missed it** on the median game (-8%). For equal work it
  gained about as much as Ryzen, so a larger test may still change this.
- **Nothing broke.** All 21 full games passed `bot check --state`, without a
  crash, a desync or a decision over 50 ms.
- **Not measured:** Fractal, more than 3 engines on Ryzen, and whether threads
  change how well the bot plays. Short games are
  [slower with more threads](../research/state-extraction.md).

## Splitting work across the two hosts

1. **Train two seeds in parallel across the two GPUs.** When a candidate model
   needs two training seeds, run seed 1 on the RTX 4090 host and seed 2 on the
   RTX 5080 host at the same time, cutting wall time in half.
2. **Pair CPU evaluation with GPU training.** Run the next architecture
   ablation on one host's GPU while the other host runs headless evaluation
   games on its CPU cores.
3. **Sync large data over the LAN, not through S3.** `data/cache/` and
   `data/datasets/` are tens of gigabytes. Transfer models, tables and sample
   caches directly between the two hosts with `rsync` over SSH instead of
   uploading and downloading 80+ GB through S3. Reserve S3 for durable backups
   and cloud spot bursts.
4. **Reserve cloud spot instances for bulk backfills (> 5,000 games).** Both
   local hosts running 9–11 engines combined process ~35–45 whole 8v8 games
   per hour at zero marginal cloud cost (~3 days for 2,500–3,000 games). Spot
   instances only pay off when backfilling 10,000+ games at once.

## The samples disk on Fractal

Fractal keeps the builders' and the army's samples on its second NVMe drive,
the Windows drive D:. WSL reads a Windows drive through a file bridge that is
slow, most of all for many small files. So the samples live in an ext4 disk
file on that drive, `D:\wsl\reason8-samples.vhdx`, which WSL attaches as a
disk of its own and mounts at `/mnt/wsl/reason8-data`.

| where a file is written          | write    | read     | 2,000 small files |
| -------------------------------- | -------- | -------- | ----------------- |
| `/mnt/d`, through the bridge     | 96 MB/s  | 190 MB/s | 4 s               |
| `/mnt/wsl/reason8-data`, on ext4 | 1.6 GB/s | 4.4 GB/s | 0.04 s            |

The disk holds 576 GB, in `builders-samples/` and `army-samples/`. Its file
grows as the disk fills, up to 600,000 MB.

- **It is not mounted after a reboot or a restart of WSL.** Attach it again
  from Windows or from WSL:

  ```sh
  wsl.exe --mount --vhd 'D:\wsl\reason8-samples.vhdx' --name reason8-data
  ```

- **A job checks the mount before it writes**, with
  `mountpoint -q /mnt/wsl/reason8-data`, and stops when the check fails.
  `/mnt/wsl` is held in memory: a folder made there without the disk fills the
  machine's RAM, so a job never creates the mount point or a folder under it
  with `mkdir -p`.

- **Do not detach the disk while WSL runs.** `wsl --unmount` can leave WSL
  with a record that the file is still attached. Only `wsl --shutdown` clears
  it, and that stops every job on Fractal.

- **Write live games to `/`, never to this disk.** Give `eval` commands and
  headless runs on Fractal an `--out` under the data directory, for example
  `data/scratch/NAME`. An engine writes its log, state and events from the
  game loop. While a sample build filled this disk, all three engines that
  wrote to it stood still for 15% to 17% of the time. A finished game may be
  moved here.

- Use nothing else on D: for the project. A path under `/mnt/d` is as slow as
  the table shows.

## The scratch ledger

`data/scratch/INDEX.md` lists the experiments, audits and smoke runs under
`data/scratch/`, one row for each active or major folder: its size, status,
verdict or purpose and main report. It is local, like the folders themselves.

- **Read it before** looking for an earlier verdict or freeing disk space.
- **Add a row** when you start such a folder, and put the verdict in it when
  the work ends.
- **Keep active folders.** The ledger marks what may be deleted when disk
  space is needed.

## The job queue

Games, re-simulations and trainings that run for days go through one queue on
Fractal (the main host), which hands them to Fractal, the Ryzen PC (the second
host) and the MacBook VM by the budgets above. One command stops the hosts
that have to be free when the maintainer is away, and one gives them work
again:

```sh
uv run reason8 jobs resume   # after getting home: Ryzen and the VM take work
uv run reason8 jobs pause    # before leaving: their jobs stop and go back to the queue
uv run reason8 jobs pause fractal   # before playing on Fractal; resume it after
uv run reason8 jobs wake ryzen --wait   # wake a sleeping host now
uv run reason8 jobs status      # host health and progress by batch
uv run reason8 jobs status -v   # individual jobs, attempts, PIDs and full failure IDs
uv run reason8 jobs collect orb   # before the MacBook leaves: its finished outputs come now
uv run reason8 jobs wait JOB    # until it is done (exit 0) or failed (exit 1), through pauses
```

`jobs status` puts higher priorities first. Each running batch gets one row
with its active, queued, done and failed counts. Cancelled jobs count only in
the totals at the top.

`rate` counts jobs per hour over the last two hours. For younger batches it
uses the time since the first launch. Final failures count once. Retries and
pauses take time but add no completions. `ETA` gives the local date and time
(`MM-DD HH:MM`) when the active and queued jobs would finish at that pace.
After two hours without a completion, the rate reads `0.0/h` and the ETA reads
`-`. Standalone jobs and younger batches without a completion show `-` for
both.

`oldest` measures the longest running attempt. `seen` measures time since the
host last replied. The queue head has first claim on a slot that fits it.
Other jobs can start while it waits. Use `-v` for individual attempts and the
last log line the dispatcher saved for each recent failure.

A bare `pause` or `resume` acts on the hosts marked `attended = true` (Ryzen
and the VM); a host name or `--all` acts on any host. A pause stops the jobs
within seconds, whether or not the dispatcher runs, and is kept on disk, so it
holds through reboots and restarts. Nothing pauses by itself: playing a game
on Fractal needs `pause fractal` (a low disk holds a host back without pausing
it, see [where a job starts](#where-a-job-starts)).

`--reason TEXT` and `--by NAME` say why and who, beside the OS user that is
always recorded; `jobs status` shows them next to the paused host, and
`events.jsonl` with every pause and resume. The maintainer's plain `pause` and
`resume` need neither. **An agent always gives both**, naming itself with
`--by`, so whoever finds a host paused knows who to ask and when it may be
resumed:

```sh
uv run reason8 jobs pause fractal --by resim-agent --reason "C: under 30 GB, clearing caches"
```

A pause stops the queue's own jobs. **Work started by hand checks for itself**
before its next epoch or chunk. A shell script stops at a pause with

```sh
uv run reason8 jobs is-paused fractal --assert-running || exit 1
```

Python code calls `require_unpaused("fractal")` from `reason8.jobs.guard`,
which raises `HostPaused`. Without `--assert-running` the command exits with 0
when the host is paused and 1 when it is not.

The check asks the queue in `REASON8_DATA_DIR`. When the variable is not set,
it asks the main checkout's queue, also from a git worktree that has a queue
of its own. To ask the worktree's queue instead, name it from the worktree's
folder:

```sh
uv run reason8 jobs is-paused fractal --root data/jobs
REASON8_DATA_DIR=data uv run reason8 jobs is-paused fractal   # the same
```

It exits with 2, and Python raises `CannotTell`, when it cannot find out:

- `REASON8_DATA_DIR` or `--root` names a folder without a queue;
- a folder on the way to the queue, or git's record of the worktree, cannot be
  read;
- `hosts.toml` does not name the host, or cannot be read. A recorded pause
  still counts then.

A machine where no queue was named and none is found has nothing to obey. The
queue's own jobs on another host need no queue there, because the queue stops
them.

**A host whose pause record is damaged counts as paused**, for the check and
for the dispatcher: its jobs stop and go back to the queue. When
`host-state.json` as a whole cannot be read, all hosts count as paused.
`jobs status` says what is wrong, and
[the records can be repaired](#repairing-damaged-pause-records).

```mermaid
flowchart LR
    Add["reason8 jobs add"] --> Queue["queued/ on Fractal"]
    Queue --> Dispatcher["dispatcher on Fractal"]
    Dispatcher -->|"local shell"| Fractal
    Dispatcher -->|SSH| Ryzen
    Dispatcher -->|SSH| VM["MacBook VM"]
    Dispatcher --> Done["done/ or failed/"]
```

### What a job must be

A pause kills a job at once, and the job starts again later from the
beginning, possibly on another host. So every job must:

- be safe to run again: skip what is done (`headless batch` skips games that
  have a state file; a killed game leaves none, so it is played again) and
  never leave half-written output that a second run trips over;
- be small enough that losing a run is cheap: a chunk of replays, a few
  evaluation seeds; a training resumes from its last checkpoint;
- keep its processes in its own environment: they are found and stopped by the
  `REASON8_JOB_TOKEN` variable they inherit, not by name;
- exit with 0 when it succeeded. It fails after `--attempts` failures (default
  3); a pause is not a failure.

When a job reads training samples, pass `--reads DIR` with the absolute path
of every sample folder it can read, including defaults. If the paths differ
across eligible hosts, list them all. For a job that reads no samples, pass
`--no-samples`. The workflow supplies these declarations for its own jobs. For
example, a job that reads the same samples under different paths on two hosts
declares:

```sh
--reads /srv/data/cache/custom --reads /mnt/data/cache/custom
```

Before submitting jobs with `--reads`, `--stage`, `--stage-verified`, or
auto-staged benchmarks, restart a dispatcher running an older version. Older
dispatchers discard unknown job fields. If a local job has no `--reads`
declaration or lists a relative path, the workflow cannot safely replace
samples until the job ends or you cancel and resubmit it.

A job finds these variables in its environment:

- `REASON8_JOB_DIR`: a folder of its own on its host, kept between attempts on
  that host, for checkpoints. Another host does not have them, so a training
  that resumes from a checkpoint names its host with `--host`.
- `REASON8_JOB_ID` and `REASON8_JOB_ATTEMPT`.

Three options say which code and inputs it runs with and what it leaves:

- `--commit REF` runs the job in that commit's tree, unpacked on the host from
  a `git archive`, with the host's virtual environment. Without it, the job
  runs in the host's checkout. A job whose commit is no longer in Fractal's
  repository when it is to start fails at once.
- `--stage SOURCE TARGET` (repeatable) syncs a file or directory on Fractal
  (relative to Fractal's data folder or absolute) to a canonical relative
  `TARGET` under the host's data folder (`data_directory` or
  `REASON8_DATA_DIR`, which must be absolute or `~`-prefixed, must agree when
  both are set, and is exposed to workers as `REASON8_DATA_DIR`). Symlinks in
  `SOURCE` are copied as their targets (`rsync -L`), target path components
  cannot traverse symlinks or use the reserved `.reason8-stage` folder, and
  overlapping mutable targets serialize on a host so a later job cannot
  overwrite inputs another running job reads. With
  `--stage-verified SOURCE TARGET DIGEST`, both sides check the full manifest
  SHA-256 (compute it with
  `uv run python -c "from pathlib import Path; from reason8.jobs.stage import manifest_digest; print(manifest_digest(Path('PATH'))[0])"`)
  and publish the copy atomically from `.reason8-stage/` so concurrent jobs
  with the same digest share the target safely; any later mutable write to an
  overlapping target invalidates that verification marker. On Fractal, a
  source and target at the same contained path are skipped. A missing or
  changed source fails the job immediately without retries; a pause, cancel,
  dropped connection, or low disk stops the transfer and frees the host.
  Mutable `--stage` disk checks conservatively count the full source size even
  on re-sync (use `--stage-verified` for large reusable directories), and
  transfers run inside the host's pass so keep staging inputs modest in size.
- `--result PATH` (in the job's folder, or absolute) is copied to
  `data/jobs/results/<job id>/` on Fractal with `rsync` when the job succeeds.
  A job that exits with 0 and left nothing there fails, without a retry.

### Bringing outputs back to Fractal

Outputs that belong in Fractal's data folder, such as re-simulated games'
state files, are declared when the job is added, and the dispatcher brings
them over after the job is done. Nobody runs a copy by hand:

```sh
uv run reason8 jobs add --no-samples ... --result out \
    --collect state-v8 state-v8 --collect-files out/collect.txt '...'
```

`--collect SOURCE TARGET` (repeat for more)
: SOURCE is a file or folder on the host, absolute or relative to its data
  folder (`data_directory` in `hosts.toml`, or its `REASON8_DATA_DIR`). TARGET
  is a folder under Fractal's data folder. A folder's files keep their paths
  below it.

`--collect-files LIST`
: Bring only the paths LIST names, relative to SOURCE, one a line. The job
  writes LIST into a `--result` folder. Give a list whenever other jobs still
  write into SOURCE. Without one the whole folder comes, and a file still
  being written would be copied as it is then and found to differ afterwards.

`--collect-remove`
: Remove the host's copies once Fractal's are verified. By default they stay.

A job that ran on Fractal with its outputs already in place needs no copy. One
that wrote them elsewhere on Fractal is copied the same way.

The job is `done` as soon as it ends well, so its slot is free while its
outputs travel. One copy per host runs at a time, in a thread of the
dispatcher, with `rsync` over the host's SSH command:

- a file Fractal has with the same size and time is skipped; a file with the
  same name and other content is a **conflict**: nothing is overwritten, the
  job waits with its collection in conflict and `jobs status` names the files.
  Move Fractal's file aside (nothing deletes on Fractal) and run
  `jobs collect JOB`;
- each file is written to a temporary name and renamed when complete, so a
  reader never sees half a file; rsync checks each file's checksum, and the
  dispatcher then compares every file's size and time with the host's;
- no copy starts when it would take any disk Fractal watches below its floor
  (`disk_floor_gb`, or `disk_stop_gb` when higher, of the local host): the
  target's, and `/mnt/c`, whose drive holds the WSL disk file that grows with
  the copy;
- a copy killed hard (not by a pause) can leave rsync's hidden temporary file,
  `.NAME.XXXXXX`, next to where the file belongs; it never takes the file's
  name, and nothing removes it;
- `collect_mb_per_second` in a host's settings limits the copy's bandwidth;
  none is set on the LAN.

A **pause** frees the host at once, copies included. The running copy stops
within a second, the part of the file copied so far is kept in
`data/jobs/collect/`, and the copy continues from there after `resume`. The
same holds when the dispatcher stops or dies during a copy.

When a host does not answer (the MacBook left), its jobs' collections wait
until it does. A copy that fails otherwise is tried again ten minutes later.
Neither marks the job failed. Per host, `jobs status` lists the jobs whose
outputs wait, their size once the host has listed them, the copy that runs,
the failures and conflicts, and why nothing is copied (paused, unreachable,
disk low).

```sh
uv run reason8 jobs collect           # everything that waits, now, in the foreground
uv run reason8 jobs collect orb       # before the MacBook leaves, also when paused
uv run reason8 jobs collect 'resim-clean-orb-*'   # named jobs, retrying conflicts
uv run reason8 jobs set-collect 'resim-*' --collect state-v8 state-v8 \
    --collect-files out/collect.txt  # declare it for queued, running and done jobs
```

`set-collect` takes the same options as `add` and replaces the declarations of
the queued, running and done jobs that match. It also updates failed jobs when
enabling or disabling collection after failure.

### Collecting finished files after a failure

`jobs status` counts cancellations separately from failures, including old
records in `failed/`. Use `--failed N` to see the newest N failures. A pause
can increase a job's attempt number without using up a retry.

When a job can finish some files before failing, add `--collect-on-failure` to
`jobs add` or apply it to existing jobs:

```sh
uv run reason8 jobs set-collect 'export-*' --collect exports exports \
    --collect-files out/complete.txt --collect-on-failure
uv run reason8 jobs collect 'export-*'  # collect now instead of waiting
```

The job decides which files are complete. Write their relative paths to a
temporary file in `REASON8_JOB_DIR`, then rename it to the declared list
before exiting. An empty list means nothing is ready. On a final nonzero exit,
the collector reads the list directly from the host. A missing list or one
older than the attempt leaves collection waiting. The job stays failed and
`jobs status` reports the number of files recovered.

This option requires one `--collect` directory and `--collect-files`. The host
keeps its copies, so `--collect-remove` cannot be combined with it.
Cancellations never qualify. Successful jobs still use the list in their
`--result` folder.

### Where a job starts

A job states what it needs: `--threads`, `--memory-gb` (its peak), `--engines`
(headless engines at once), `--gpu`, and the hosts it may run on (`--host`,
repeated; any host when left out). The dispatcher starts the first queued job
(by [priority](#which-job-starts-first)) that fits on a resumed host:

- memory: the host's free memory now, less what our running jobs have not
  reached yet of their stated peak, less the job's, must stay above the host's
  floor (8 GB on Fractal and the VM, 4 GB on Ryzen). A job's highest memory so
  far counts as reached, so engines that shrank under kernel page merging hold
  nothing back;
- engines: every headless engine on the host counts, ours and others', up to
  the host's limit (`max_engines`);
- threads: our jobs' threads up to the host's processors;
- GPU: one job per GPU, and none while other GPU memory is in use (nvidia-smi
  on WSL lists no processes, so the memory in use is the sign).
- staged inputs: a job with `--stage` only starts on a host that declares
  `data_directory` or `REASON8_DATA_DIR` in `hosts.toml`.

Work started outside the queue counts through the free memory and the engines,
so agents can keep starting jobs by hand while the queue takes over.

A host's disks have floors too, in `hosts.toml`. Under a path's
`disk_floor_gb` of free space no job starts on the host. Under its lower
`disk_stop_gb` the running jobs are stopped and queued again. Between the two,
running jobs are left alone. A path that cannot be checked holds the host as
well.

On Fractal both `/` and `/mnt/c` are watched: WSL crashes when the Windows
drive that holds its disk file fills up, since the file cannot grow.
`jobs status` shows each host's free disk space and, under the hosts, why a
resumed host starts nothing:
`fractal starts nothing: disk low: /mnt/c 23 GB < 25 GB`.

### Moving queued jobs

`jobs rebalance` moves waiting jobs to a resumed host. By default it selects
only jobs whose allowed hosts are all paused. To take work from a busy host,
use `--from`. That selects jobs pinned to that host alone. Names, batches and
IDs accept shell patterns. Quote them so the shell leaves them intact.

```sh
uv run reason8 jobs rebalance --to orb 'resim-clean-*' --dry-run
uv run reason8 jobs rebalance --to orb 'resim-clean-*'
uv run reason8 jobs rebalance --from fractal --to orb --limit 4 'resim-clean-*'
```

`--limit` counts jobs in dispatch order. Without a limit, all matches move.
The dispatcher still decides how many can run at once. Each job keeps its ID,
batch name, priority and attempt history. Even when the name mentions the old
host, the host column in `jobs status` shows where it runs. The command skips
jobs the dispatcher claimed during the move. It leaves running jobs and host
pause settings alone.

For ordinary jobs, check that the command, inputs and collection paths work on
the destination before moving them. For bulk replay jobs that run
`bash resim-job.sh LIST BAR STATE` with a collection file list, the command
copies replays from Fractal and rewrites the lists, command and collection
source. If the copy fails, the jobs keep their assignments. The destination
needs the same runner, output helper, engines, games and maps. Partial work
stays on the old host, so a stopped job may repeat some replays.

Keep the original lists in the folders named by `lists` relative to
`<data>/scratch/resim-bulk/`. Each list name must be unique across these
folders. Set the destination paths in
`<data>/scratch/resim-bulk/rebalance.toml` on Fractal. Use absolute paths on
each host. For example, a VM with a data folder at `/home/user/data` uses

```toml
lists = ["fractal/jobs-lists", "jobs/lists-ryzen", "jobs/lists-orb"]

[hosts.orb]
script = "/home/user/data/resim-bulk/resim-job.sh"
replays = "/home/user/data/replays"
bar = "/home/user/data/bar-resim"
state = "/home/user/data/state-v8"
```

`--dry-run` checks the local lists and replay files without contacting the
destination. On a move, `rsync` copies the selected files from
`<data>/replays/date=.../` and puts the new lists in `rebalanced-lists/`
beside the script. The paused host can stay offline.

### Which job starts first

A job has a priority, `--priority filler`, `normal` (the default) or `urgent`.
A host starts the highest priority that fits first, and the oldest first
within a priority. Bulk re-simulation is `filler`: work that soaks up idle
hosts and gives way to anything else.

On a full host a higher job would wait for hours behind running filler jobs.
So when a job above `filler` still does not fit after a minute in the queue,
the dispatcher stops running `filler` jobs on a host and queues them again, if
that makes room. The newest go first, as few as are needed, and none when
stopping all of them would not make room.

The stopped jobs start again later from the beginning, as after a pause, which
[every job has to survive](#what-a-job-must-be). Jobs of the other priorities
are never stopped for another job. Stopping a filler job never makes room on
the GPU, since what GPU memory it frees is not known.

```sh
uv run reason8 jobs add --no-samples --name resim-s4 --priority filler ...   # bulk work
uv run reason8 jobs reprioritize filler 'resim-*'   # waiting and running jobs by name
uv run reason8 jobs reprioritize urgent eval-candidate
```

`reprioritize` matches the jobs' names, batches or ids, with `*` and `?` as in
the shell. `jobs status` shows each running job's priority and how many wait
at each level.

### How it keeps a job from running twice

The queue is files under `data/jobs/`: `queued/`, `running/`, `done/` and
`failed/` hold one JSON file per job, moved between them by an atomic rename,
and `events.jsonl` logs every move. A host claims a job by renaming it, and
the claim is written before the launch. On the host the job runs in a session
of its own under a wrapper that records its PID, start time and boot id before
the command starts. Then:

- a restarted dispatcher finds its running jobs by that record and adopts
  them;
- a host that does not answer (asleep, away) keeps its jobs as they were: they
  may still run, or be frozen in a sleeping laptop. When it answers again, the
  dispatcher first carries out what was asked meanwhile (a pause, a cancel),
  then starts anything new;
- a job whose processes are gone without an exit code is a failed attempt;
- a job goes back to the queue only when none of its processes is left. The
  headless engines start in sessions of their own, so a job is stopped by its
  environment variable, by PID, never by a pattern on the command line.

Ryzen goes to sleep unless kept awake. While it is resumed and has work, and
for `keep_awake_grace_seconds` (10 minutes) after a job ends there, the
dispatcher runs its own copy of a PowerShell loop that holds Windows awake,
next to anyone else's; the loop ends within a minute of a pause, or ten
minutes after the dispatcher stopped.

### Waking a sleeping host

When a resumed host does not answer and a queued job could run there, the
dispatcher sends it a Wake-on-LAN packet, at most once every
`wol_cooldown_seconds`. A paused host is never woken by the dispatcher. To be
woken, a host needs `wol_mac` (or `wol_command`) in `hosts.toml`, and
Wake-on-LAN turned on in its firmware and its network card's settings.
`events.jsonl` logs every packet as `wake sent`, or `wake failed` with the
reason. A packet sent does not mean the host received it.

Fractal is a WSL machine, whose own broadcasts stay in WSL's virtual network,
so the packet is sent by Windows PowerShell. Set `wol_broadcast` to the LAN's
broadcast address if the host does not wake: the default can leave by another
network card. `wol_command` replaces the sender altogether.

`reason8 jobs wake HOST` sends a packet on demand, also to a paused host,
which stays paused. With `--wait` it repeats the packet until the host answers
or `wol_wait_seconds` pass (exit 1).

### Repairing damaged pause records

**Never delete or move `host-state.json` while the dispatcher runs.** Without
the file, a host that is not attended counts as resumed, and its jobs start at
once.

When `jobs status` calls the record of one host damaged, `jobs pause HOST` or
`jobs resume HOST` writes a new one. When it names the whole file, replace the
file in one step with one that pauses every host of `hosts.toml`:

```sh
cd data/jobs   # on Fractal, in the main checkout
cat > host-state.json.repaired <<END
{
  "fractal": {"paused": true, "since": $(date +%s)},
  "ryzen": {"paused": true, "since": $(date +%s)},
  "orb": {"paused": true, "since": $(date +%s)},
  "janmac": {"paused": true, "since": $(date +%s)}
}
END
python3 -m json.tool host-state.json.repaired && mv -fT host-state.json.repaired host-state.json
```

Then resume only the hosts that may work, for example
`uv run reason8 jobs resume fractal`. `events.jsonl` still holds every earlier
pause and resume, with who asked and why.

### Setting it up

The host settings are one file, `data/jobs/hosts.toml`, not committed because
it holds the machines' addresses; `reason8/jobs/hosts.example.toml` shows
every setting. The dispatcher runs on Fractal as a systemd user service,
[`tools/reason8-jobs.service`](../../tools/reason8-jobs.service), which leaves
the jobs running when it stops; `uv run reason8 jobs dispatch` runs it in the
foreground. Restart it after changing `hosts.toml`.

On every host whose kernel has KSM (`/sys/kernel/mm/ksm` exists; the MacBook
VM's OrbStack kernel lacks it), `sudo tools/enable-ksm.sh` installs a system
service that turns it on at each boot; `--remove` turns it off again. Only
processes that opt in are scanned, and `reason8 headless run` opts in its
engines.

### Re-simulation and evaluation games as jobs

A bulk re-simulation is one job per chunk of replays (250 games), each a
`headless batch` that skips the games already played. The lists name the
replays by the host's own paths, so the chunks for a host are written with its
replay folder, and the host needs the replays (copied with `rsync`) and the
engines (`headless setup`):

```sh
uv run reason8 jobs add --no-samples --name resim-s3 --priority filler --host fractal --host orb \
    --engines 4 --threads 5 --memory-gb 27 --each-line chunks.txt \
    'reason8 headless batch --data-dir "$REASON8_DATA_DIR/bar" --jobs 4 \
       --out-dir "$REASON8_DATA_DIR/state-v8" --max-frame 0 --list {item}'
```

`chunks.txt` lists one chunk list per line. Ryzen takes chunks of its own with
`--engines 3 --jobs 3` (or fewer when other engines run there). The tables
come to Fractal's `data/state-v8` when the job also writes the list of its
games' files and declares it
([bringing outputs back](#bringing-outputs-back-to-fractal)).

For partial recovery, the replay script can publish its file list with
[`tools/replay_outputs.py`](../../tools/replay_outputs.py). On each attempt
write fresh `batch.jsonl` from `headless batch` and `check.jsonl` from
`headless tables --check` in `$REASON8_JOB_DIR/out`. Run the following step
even when a replay fails, then preserve the batch's exit status:

```sh
uv run python tools/replay_outputs.py "$state" "$REASON8_JOB_DIR/out"
```

Use the absolute state folder as `$state`. The script needs the current
`clean-games` table on that host. It writes `out/collect.txt` for clean games
with successful playback and checked state. For older jobs, run it on the last
attempt's saved reports before using `jobs set-collect`. Declare
`--result out --collect "$state" state-v8 --collect-files out/collect.txt --collect-on-failure`.
Before training, refresh the state checks on Fractal with
`uv run reason8 clean-games --state-only`.

Full games go in with
[`eval benchmark --host`](evaluation.md#matched-benchmarks). It queues one job
per game, and the dispatcher brings each result back to one folder for
`eval scoreboard`.

An `eval compare` is one job on one host, because it plays the baseline and
the candidate in the same batch. A stopped job starts again, and
`eval compare` refuses the folder of a game killed halfway. So the job clears
its output folders first:

```sh
uv run reason8 jobs add --no-samples --name compare-candidate --host fractal \
    --engines 6 --threads 8 --memory-gb 40 --result without --result with \
    'cd "$REASON8_JOB_DIR" && rm -rf without with && reason8 eval compare \
       --data-dir "$REASON8_DATA_DIR/bar" --game "Beyond All Reason test-32018-ad135b9" \
       --engine-dir-a "$REASON8_DATA_DIR/bar/engine-variants/reason8" \
       --engine-dir-b "$REASON8_DATA_DIR/bar/engine-variants/candidate" \
       --jobs 6 --out-a without --out-b with'
```

## The four-tier fast-fail evaluation funnel

Move every change through the cheap checks first, and stop at the first one it
fails. A full 20-game paired comparison (or a multi-map full-game run) takes
1–4 hours of headless CPU time. Even then, 20 games show a difference in built
metal at 20:00 only when it is as large as ×1.38
([`evaluation.md`](evaluation.md#telling-runs-apart)).

| tier | check                                                                                                                                                                             | wall time | purpose and stop rule                                                 |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | --------------------------------------------------------------------- |
| 0    | fast dev training + 1-game `bot check --state --max-decision-ms 50`                                                                                                               | 2–5 min   | verify loss trend, C++/Python input parity, no >50 ms stalls          |
| 1    | `eval scenario all --jobs 6 --ai-option army_control=general` (60 games, 6 8v8 drills) or `--layout 1v1 --ai-option army_control=barb` (30 games) or `eval screen-eco --stage 5m` | 1.5–6 min | scenarios for army/commander/C++; `screen-eco --stage 5m` for opening |
| 2    | `eval screen-eco` (`5m -> 10m -> 20m` fail-fast, 8 games, `--jobs 3` on 56 GB host) or 12-game 10-minute 8v8 screen (`--minutes 10.5`)                                            | 8–11 min  | kill army starvation, T2+ factory stalls, BP bloat early              |
| 3    | interleaved 20+20 games to 20:30 (`eval compare`)                                                                                                                                 | 45–90 min | confirm economy/fight winners with Student's *t*                      |
| 4    | full games on all maps (`eval benchmark`, `eval scoreboard`)                                                                                                                      | 2–4 hr    | confirm the win rate and the economy on each map                      |

Rules for applying the funnel:

- **Screen training changes on a fast dev slice first** (for example, 600
  training games for 3 epochs) before launching a full-dataset multi-seed
  training.
- **Match the Tier 1 screen to what changed.** For the army, the commander and
  C++ execution, use the scripted scenarios. For what builders build, use
  `eval screen-eco` (authentic-clock 8v8 from frame 0, on the 56 GB host at
  `--jobs 3`: `5m` in ~1.5 min for openings, `10m` in ~3 min for early army
  and T2 timing, `20m` in ~7 min for Tier 2+ factory utilization, ~8–11 min
  total, stopping at the first failing stage with `--fail-fast`). A scenario
  starts its clock at zero and without earlier orders, which misleads the
  policy.
- **Play baseline and candidate in the same batch** with `eval compare`
  (interleaved across the same time window and host load), because between-run
  variance across nights is 2–4× larger than within-run variance.
- **Use per-game Student's *t* (`eval report` and `eval fights`) rather than
  seed-paired bootstrap**, because games of the same seed diverge within
  seconds and seed-paired bootstrap under-estimates uncertainty.

## Expensive work to avoid

- **Bulk replay re-simulation without a data bottleneck.** The existing ~3,000
  whole format-8 games already yield 81.7M builder rows and 14M army moments,
  while several format-8 signals (queues, damage, resource overflow) are not
  yet consumed. Re-simulating thousands more replays expands disk and rebuild
  time by 60%+ for roughly +1 point of offline accuracy. When re-simulation is
  needed, cap at `--max-frame 54000` (30:00) or `72000` (40:00) unless
  late-game tail minutes (>35:00, running near 1× speed) are explicitly
  required.
- **Full-dataset multi-seed runs for speculative tweaks.** Prove a clear
  hypothesis on Tier 0–2 first.
- **Keeping and syncing redundant raw `.jsonl.gz` state dumps** once Parquet
  tables are verified with `headless tables --check` (raw dumps are over half
  of `state-v8`'s 62 GB footprint).
- **Chasing sub-2-point offline accuracy gains** without a specific in-game
  failure mechanism: identical 67.1%–67.2% seeds already span 38% to 88% of
  BARb's built metal at 20:00.
