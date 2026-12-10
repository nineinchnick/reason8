# Using the two hosts and compute well

Reason8 is developed on two local machines with high-core CPUs and modern
GPUs: the main host (56 GB RAM available in WSL, RTX 4090 with 24 GB VRAM) and
the second host (32 GB RAM, RTX 5080 with 16 GB VRAM). Used well, those two
machines replace most cloud spot runs and cut experiment turnaround from hours
to minutes.

## Resource budgets per workload

Check what is already running before starting a heavy job (`nvidia-smi`,
`free -h`, `ps`). Keep at least 8 GB of RAM free so headless engines and
DuckDB workers never trigger out-of-memory kills.

| workload                        | CPU threads | RAM per worker | GPU VRAM | concurrency (56 GB / 32 GB host)         |
| ------------------------------- | ----------- | -------------- | -------- | ---------------------------------------- |
| headless 8v8 game (to 20:30)    | ~1.2 cores  | 5.4–5.9 GB     | none     | 6–7 / 3–4 games                          |
| headless replay re-simulation   | ~1.2 cores  | 5.4–6.8 GB     | none     | 6–7 / 3–4 games                          |
| scripted scenario (1v1, 44 s)   | ~1 core     | 5.4 GB         | none     | 6–7 / 3–4 games (`--jobs N`)             |
| policy or army training (GPU)   | 2–4 loaders | 4–8 GB         | 2–6 GB   | 1 training per GPU                       |
| DuckDB / Polars sample rebuilds | 2–4 / proc  | 2.5–4.5 GB     | none     | 4–6 / 2–4 procs (`POLARS_MAX_THREADS=4`) |

Notes on common traps:

- **Size headless `--jobs` to available RAM.** Each headless engine uses
  5.4–6.8 GB of RAM, so use `floor((MemAvailable_GB - 8) / 6.5)`: 6–7 jobs on
  the 56 GB host and 3–4 jobs on the 32 GB host. Testing engine settings that
  skip unused rendering assets (textures, audio, particles) is the cheapest
  way to raise concurrency on the 32 GB host.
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

## The four-tier fast-fail evaluation funnel

A full 20-game paired comparison (or a multi-map full-game run) takes 1–4
hours of headless CPU time, and built metal at 20:00 has a minimum detectable
effect of ×1.38 in 20 games
([`evaluation.md`](evaluation.md#telling-runs-apart)). Do not pay that cost on
unscreened ideas. Move every change through cheaper gates first:

| tier | check                                                               | wall time | purpose and stop rule                                        |
| ---- | ------------------------------------------------------------------- | --------- | ------------------------------------------------------------ |
| 0    | fast dev training + 1-game `bot check --state --max-decision-ms 50` | 2–5 min   | verify loss trend, C++/Python input parity, no >50 ms stalls |
| 1    | `eval scenario all --jobs 6` (30 games) or 8v8 `--minutes 5`        | 4–6 min   | scenarios for army/commander/C++; 5m 8v8 for opening/sea     |
| 2    | 12-game 10-minute 8v8 screen (`--minutes 10.5`)                     | ~10 min   | kill macro regressions early (>8% behind or >2× overflow)    |
| 3    | interleaved 20+20 games to 20:30 (`eval compare`)                   | 45–90 min | confirm economy/fight winners with Student's *t*             |
| 4    | multi-map full-game (`--maps all --full-game --minutes 45`)         | 2–4 hr    | confirm `## By map` economy and `## Win rate` across maps    |

Rules for applying the funnel:

- **Screen training changes on a fast dev slice first** (for example, 600
  training games for 3 epochs) before launching a full-dataset multi-seed
  training.
- **Match the Tier 1 screen to what changed.** Synthetic mid-game scenarios
  (`Scenario Loadout`) reset `time_s = 0` and builder order history, so they
  are best for army, commander, and C++ execution checks; use real short 8v8
  games (`--minutes 5` for ~4–6 min opening/sea checks, `--minutes 10.5` for
  \~10 min Tier 2 macro checks) for builder policy macro screening.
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
