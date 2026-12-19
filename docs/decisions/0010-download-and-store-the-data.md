# 0010. Download in a fixed order, keep the data in a private bucket by day

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

The slice ([ADR 0009](0009-choose-the-games-to-learn-from.md)) holds about 43k
games. Their replays come from BAR's community-funded object storage, which
should be asked for each file once, and bulk downloads need the BAR
infrastructure developers' agreement first
([`dataset.md`](../reference/dataset.md)). Replays older than a year may
expire there, so a replay we lose may be gone for good.

Any run downloads a prefix of some order. Newest first covers one engine and a
handful of game versions; evenly spaced in time picks a different set for each
limit; a random order covers engines and versions in proportion and lets a
larger sample extend a smaller one, but Rosetta, with 1.1k games against about
20k on each other map, would hardly appear.

Work runs in several worktrees and on several machines, each needing the same
data: about 175 GB of replays in 43k files and about 64 GB of parsed tables
for the whole slice, while much of the work needs only some days of the
window. Parsing the slice takes 88.5 hours of compute and re-simulating it
much longer. Replays contain player names, which are personal data.

## Decision

**Download order.** `reason8 download` walks the slice in a fixed
pseudo-random order within each map (SHA-256 of `"<seed>:<match_id>"`, seed
0), the maps taking turns, so every prefix has about the same number of games
per map. `--limit N` means N replays of this order on disk; replays that are
gone are skipped and replaced by the next ones. Requests to BAR keep one
connection, about one request a second, and stop on 429 or 503.

**Storage.** The data lives in a private S3 bucket (eu-central-1, all public
access blocked, encrypted at rest, no versioning) that mirrors the git-ignored
data directory. The bucket is the shared cache; a local data directory is a
working copy that can be rebuilt from it.

- Replays, the parsed tables and the state of re-simulated games are kept in
  daily partitions by the day the match started, Hive style
  (`replays/date=YYYY-MM-DD/`), the same in the bucket and on disk;
  `reason8.paths.partition()` is the one place that knows the layout
  ([`dataset.md`](../reference/dataset.md#data-layout)).
- The parsed tables have one file per table and day, not per replay: 43k small
  files per table would make a scan spend its time opening files. A day is
  rewritten whole when replays of that day are parsed.
- `reason8 sync push|pull` copies files that are missing or differ in size,
  merges the bookkeeping files, and never deletes anything on either side.
  `reason8 download` looks in the bucket before asking BAR's servers and
  uploads what it gets from them.
- `sync` with no area copies what is expensive to recompute: the replays, the
  parsed tables, the match dumps, the state of the current format (days to
  re-simulate) and the networks (GPU hours to train). The derived datasets and
  sample caches rebuild from the state in hours and change format often, so
  they go only when named, and then only the newest complete version of each:
  sample caches hard-link the arrays they share with earlier versions, and S3
  would store each version as a full copy.
- A version of a dataset or sample cache identifies one build. Before copying
  files, sync reserves the version for the source manifest. The destination
  keeps that record under `.sync/`, outside the tables that rebuilds check.
  Only a full transfer publishes the root manifest, after all its files
  arrive. A retry with the same manifest can repair missing or truncated
  files. If the manifests differ, sync stops to keep the two builds separate.
  Use a new version for a different build.
- The bucket is opt-in (`REASON8_S3_URI` or `--s3-uri`), so a fresh clone
  works without AWS. Nothing in it is public, and nothing derived from it is
  published without anonymising it first.

**Compute** runs locally first; bulk re-simulation runs on spot instances in
the bucket's region
([ADR 0013](0013-re-simulate-in-bulk-on-spot-instances.md)).

## Consequences

- Samples are reproducible from the window and the seed, and every larger
  sample contains the smaller ones. Per map a sample is uniform; across maps
  Rosetta is over-represented, so statistics over the slice weight by map.
- Each replay is asked from BAR's servers once for all machines, and expired
  replays we already have stay available.
- A machine can pull, parse or build from some days without listing or copying
  the rest, and tools that read Hive partitions see the date as a column.
- Storing the slice costs about $6 a month; jobs in eu-central-1 read it for
  free, and pulling it outside AWS costs about $0.09 per GB above the free 100
  GB a month.
- Without versioning an overwrite or delete cannot be undone, so `sync` never
  deletes and only the maintainer manages the bucket. Contributors need
  credentials from the maintainer; without them everything still works from
  BAR's servers.
- Revisit when training needs a different mix, when storage costs grow past
  the slice, or when contributors without AWS access need the data.
