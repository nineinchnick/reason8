# The match data, the slice and the data directory

Where the data comes from, which games the training slice holds, how its
replays are downloaded, and how the data directory is laid out. The numbers of
the dumps are from
[`notebooks/01_matches.ipynb`](../../notebooks/01_matches.ipynb), on the dump
of 2026-11-21. Which games are learned from is decided in
[ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md), how they are
downloaded and stored in
[ADR 0010](../decisions/0010-download-and-store-the-data.md); the selection is
`reason8.data.matches.select_matches()`.

## Sources

Where the data comes from.

[`data-processing`](https://github.com/beyond-all-reason/data-processing) public dumps — e.g. `https://data-marts.beyondallreason.dev/matches.parquet`
: Match metadata, rebuilt twice a week: map, game type, winner, duration, game
  version, player skill (OpenSkill), and `replay_file_name`.

BAR public object storage — `https://storage.uk.cloud.ovh.net/v1/AUTH_10286efc0d334efd917d476d7183232e/BAR/demos/<replay_file_name>`
: The replay files themselves. The replay site notes downloads *may be expired
  if older than a year*.

[`sdfz-demo-parser`](https://github.com/beyond-all-reason/demo-parser) (used by [bar-lobby](https://github.com/beyond-all-reason/bar-lobby))
: Parses `.sdfz` into JSON: header, players, end-of-game stats and the packet
  stream, including **build commands resolved to unit names**.

`https://api.bar-rts.com/replays`
: The replay search API bar-lobby uses (`?players=…&limit=…&page=…`,
  `/replays/<id>`).

Tournaments, leagues and casts
: A smaller hand-picked set of expert games (Alpha Cup, weekly leagues,
  YouTube casts), meant for evaluation and extra weight; not used yet.

## The dumps

[`data-processing`](https://github.com/beyond-all-reason/data-processing)
publishes four Parquet files at
`https://data-marts.beyondallreason.dev/<name>.parquet`, rebuilt twice a week.
`reason8.data.matches.download_dumps()` caches them in `data/matches/` (or
`$REASON8_DATA_DIR/matches/`).

| file                    | size   | rows  | what                                   |
| ----------------------- | ------ | ----- | -------------------------------------- |
| `matches`               | 57 MB  | 1.58M | one row per game, June 2022 onward     |
| `match_players`         | 291 MB | 16.4M | one row per player per game            |
| `players`               | 1.5 MB | 164k  | user id, name, country                 |
| `player_skill_snapshot` | 4.3 MB | 127k  | current skill per player and game type |

Columns that matter:

- `matches`: `match_id`, `replay_id`, `replay_file_name`, `start_time`, `map`,
  `team_count`, `game_type`, `winning_team`, `game_duration` (s), `is_ranked`,
  **`engine`**, `game_version`, `is_public`, `has_deleted_player`.
- `match_players`: `match_id`, `team_id`, `user_id`, `party_id`, `left_after`
  (s), `old_skill`/`new_skill` (OpenSkill mu),
  `old_uncertainty`/`new_uncertainty` (sigma), `faction`. No start positions:
  those come from the replay itself.

## Findings

- **Game types.** Large Team (6v6–8v8, almost always 8v8) is the biggest
  queue: 615k games, ~75k per quarter. Duel 302k, Small Team 217k. "Team" was
  split into Small/Large Team in mid-2024.
- **Maps.** In ranked Large Team over the last 6 months, *Supreme Isthmus
  v2.1* (41%) and *All That Glitters v2.2.3* (36%) dominate; no other map has
  more than 3k games.
- **Factions.** Armada 52%, Cortex 43%, Legion 3% (in the data since 2025) in
  the slice.
- **Skill.** `old_skill` is OpenSkill mu (new accounts start at 25 ± 8.33).
  Large Team players: p25 ~18, p75 ~29, p90 ~38, p99 ~55. Lobby averages are
  much narrower (mixed lobbies).
- **Replays.** 99.1% of matches have a `replay_file_name`; the missing ones
  are mostly the newest games (not processed yet). 875k matches with a replay
  are older than a year, but a HEAD probe of one replay per quarter found
  everything since 2023 still downloadable (2022: 404). The "may be expired
  after a year" warning doesn't affect a 6-month slice.
- **`is_public` is true for every row**: private/passworded lobbies
  (tournaments) are not in the dumps at all. Expert games have to come from
  elsewhere.
- **Versions.** The dumps include the **engine version** (`engine`, also the
  suffix of the replay file name) and the exact `game_version`
  (`Beyond All Reason test-<build>-<sha>`). A new engine ships every 1–3
  months; the game version changes every few days.

## The slice

Defaults of `reason8.data.matches.select_matches()`
([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md)):

maps
: `Supreme Isthmus v2.1`, `All That Glitters v2.2.3`, `Rosetta 1.4.4`: the
  three most played Large Team maps (exact versions: layouts change between
  versions)

game type
: `Large Team`, ranked, exactly two teams of 8

time
: last 182 days of the dump (pinned in the notebook to 2026-05-23 ..
  2026-11-22)

duration
: ≥ 600 s

early leavers
: no player left before 600 s

skill
: lobby average `old_skill` ≥ **that map's** median over the games passing all
  other filters (Isthmus 22.1, Glitters 21.2, Rosetta 34.3)

replay
: `replay_file_name` present

Funnel over the three maps: 112,960 games → 94,531 ranked Large Team → 93,546
8v8 → 93,435 with replay → 89,916 ≥ 10 min → 85,825 no early leaver → **42,913
at or above their map's median skill**.

| map                      | candidates | median cutoff (mu) | in slice |
| ------------------------ | ---------- | ------------------ | -------- |
| Supreme Isthmus v2.1     | 44,263     | 22.1               | 22,132   |
| All That Glitters v2.2.3 | 39,278     | 21.2               | 19,639   |
| Rosetta 1.4.4            | 2,284      | 34.3               | 1,142    |

No other map has more than ~400 games after the same filters.

42,913 games × 16 players = 687k players' games: about 22k per start position
on Isthmus, 20k on Glitters and 1.1k on Rosetta, since each of the 16
recommended start positions of a map ([`maps/`](../research/maps/README.md))
is played once per game. Rosetta lobbies are much stronger than on the other
maps, so the median is taken per map; one global median would keep fewer
Glitters games and more Rosetta ones.

### Skill cutoff vs. the leaderboard

BAR publishes season leaderboards (top 100 per game type) at
[bar-rts.com/leaderboards](https://bar-rts.com/leaderboards), JSON at
`https://bar-rts.com/api/leaderboard` (seasons) and
`https://bar-rts.com/api/leaderboard/<season>`. The leaderboard rating is
exactly **mu − 3σ** (checked against `player_skill_snapshot`). Top 500 is not
published, so it is estimated by ranking players active in the window by mu −
3σ.

| reference                | rating (mu − 3σ) | mu        | games with lobby avg ≥ mu (3 maps) |
| ------------------------ | ---------------- | --------- | ---------------------------------- |
| per-map median (default) |                  | 21.2–34.3 | 42,913                             |
|                          |                  | 25        | 26,706                             |
|                          |                  | 30        | 13,577                             |
| top 500 (estimated)      | 30.8             | 38.4      | 3,625                              |
| Season 3 Large Team #100 | 40.5             | 49        | 132                                |

A top-500 lobby average leaves under 4k games and a top-100 one almost none,
because even strong lobbies are mixed, so the slice keeps the median lobby
cutoff per map and picks strong players out per player
([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md)): it holds
101k players' games by top-500-level players (mu ≥ 38.4, 783 distinct players)
and 29k by top-100-level players.

### Engine and game versions in the slice

| engine         | games   | share    | game versions | dates               |
| -------------- | ------- | -------- | ------------- | ------------------- |
| 2025.06.19     | 1,096   | 2.6%     | 9             | 2026-05-23 .. 05-26 |
| 2025.06.24     | 12,681  | 29.6%    | 57            | 2026-05-26 .. 07-13 |
| 2026.06.11     | 463     | 1.1%     | 4             | 2026-07-13 .. 07-15 |
| 2026.06.12     | 5,307   | 12.4%    | 40            | 2026-07-15 .. 08-05 |
| 2026.07.04     | 22,487  | 52.4%    | 89            | 2026-08-05 .. 11-16 |
| 2026.09.02     | 65      | 0.2%     | 2             | 2026-11-16          |
| **2026.09.03** | **814** | **1.9%** | 4             | 2026-11-16 .. 11-21 |

199 distinct game versions in total. Re-simulating a replay needs its exact
engine and game version, which `reason8 headless setup` fetches; reading the
orders from the replay's commands needs neither. The data keeps the whole
window, across balance patches
([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md));
`select_matches(min_build=...)` cuts at a patch if that ever changes
([`game-versions.md`](../research/game-versions.md)).

### Clean games

`reason8 clean-games` writes two verdicts under `datasets/clean_games/`
([ADR 0009](../decisions/0009-choose-the-games-to-learn-from.md),
[measurements](../research/clean-games.md)).

- `games.parquet` records `clean`, `reasons` and `state_checked` for every
  game. Context draws, re-simulation lists and army samples use this verdict.
- `players.parquet` records signals, `clean` and `reasons` per
  `(match_id, team_id)` only for games that pass the header. Builder samples
  require the game to have a state check for takeovers and keep each clean
  player. The manifest counts clean games and clean player-games separately,
  including provisional verdicts before re-simulation.

Funnel after the slice: 42,913 games → 42,904 parsed → 42,095 pass the header
rules of the opening dataset → 41,676 without a mode that changes play or an
end before 10:00 → **22,203 clean before re-simulation**. Of the 4,498 games
re-simulated in state format 8, 2,174 are clean after the takeover check.

| map                      | parsed | header rules | clean before re-simulation | re-simulated | clean |
| ------------------------ | -----: | -----------: | -------------------------: | -----------: | ----: |
| Supreme Isthmus v2.1     | 22,126 |       21,390 |                     10,886 |        2,023 |   957 |
| All That Glitters v2.2.3 | 19,636 |       19,178 |                     11,016 |        2,025 | 1,108 |
| Rosetta 1.4.4            |  1,142 |        1,108 |                        301 |          450 |   109 |
| all                      | 42,904 |       41,676 |                     22,203 |        4,498 | 2,174 |

The counts per split and the player-minutes are in
[`clean-games.md`](../research/clean-games.md#counts).

## Downloading the replays

`uv run reason8 download --limit N` (`reason8/data/download.py`) downloads the
replays of `select_matches()` into `data/replays/`, in daily partitions (see
[Data layout](#data-layout)). It uses one connection, at most one request per
second and a User-Agent naming the project and its repository. Files already
on disk are never asked for again, and each replay is written to a `.part`
file and renamed when complete. Every match it touches gets a row in
`data/replays/manifest.parquet` with the match's map, time, engine and game
version, and a `status`: `ok`, `missing` (404 or 410, not asked for again) or
`error` (retried by later runs, at most 3 times). A 429 or 503 answer stops
the run. `--limit N` stops once N replays of the download order are on disk,
so rerunning it downloads nothing; missing replays are replaced by the next
ones in the order. The order is recorded as
[ADR 0010](../decisions/0010-download-and-store-the-data.md): pseudo-random
within each map, with the maps taking turns.

Downloaded replays are also kept in a private S3 bucket, the shared copy of
the data directory
([ADR 0010](../decisions/0010-download-and-store-the-data.md)). When it is
configured (`REASON8_S3_URI` or `--s3-uri`), `download` looks for each missing
replay in the bucket first and copies it from there without a request to BAR's
servers, and uploads every replay it does get from BAR's servers to the
bucket. The manifest's `source` column records where each replay came from:
`bar`, `s3`, or empty when the file was already on disk (and in rows written
before the column existed). The bucket's manifest is updated by
`uv run reason8 sync push replays`; pulling it on a new machine
(`sync pull replays`) also tells `download` which replays BAR's servers
answered 404 for, so they aren't asked for again.

```sh
uv run reason8 download --limit 100 --since 2026-05-23 --until 2026-11-22
```

At one request a second the limit, not bandwidth, sets the pace: the first 100
replays took 102 s. Replays average about 4 MB (Glitters 3.4, Isthmus 4.1,
Rosetta 4.8 MB; the largest 17 MB, a 78-minute game), so the whole slice is
about 175 GB and 12 hours of downloading. **Ask BAR's infrastructure
developers before bulk downloads:** the storage is community-funded, and the
acceptable rate and volume are theirs to set.

## Data layout

Replays, the Parquet tables of the parsed replays and state files are kept in
daily partitions by the day the match started, Hive style, the same in the
data directory and in the bucket
([ADR 0010](../decisions/0010-download-and-store-the-data.md)):

```
data/
  replays/
    manifest.parquet
    date=2026-11-01/2026-11-01_10-26-55-123_Rosetta 1.4.4_2026.09.03.sdfz
  tables/             # the parsed replays: one file per table and day, see replay-format.md
    _index.jsonl      # every replay parsed, failures included
    date=2026-11-01/2026-11-01.commands.parquet
    date=2026-11-01/2026-11-01.games.parquet
  state/              # re-simulated games, 10 minutes, state format 5
    date=2026-11-01/2026-11-01_10-26-55-123_Rosetta 1.4.4_2026.09.03.jsonl.gz
    date=2026-11-01/2026-11-01_10-26-55-123_Rosetta 1.4.4_2026.09.03.game.parquet
  state-v8/           # whole games in format 8: the input to the current tables
  matches/            # the match dumps, not partitioned
```

The areas are replays, tables, match dumps and re-simulated state.
`reason8 sync` can copy any state version with `state-<name>`; by default it
copies `state-v8` and not `state`. In the bucket, `cloud/` also holds the
failure records, logs and batch records of the cloud workers
([`cloud.md`](cloud.md)); it is not synced.

The other parts of the data directory are below. Of them `reason8 sync` also
copies the networks of `models/` by default, and the newest complete version
of each dataset in `datasets/` and each sample cache in `cache/` when named
([what and why](commands.md#using-the-s3-bucket)); the rest is local:

`datasets/`
: `openings_v2` ([`openings-dataset.md`](openings-dataset.md)), the verdicts
  of `clean_games` ([clean games](#clean-games)), the decision table
  `context_v4`, the policy table `policy_v2` and the army table `army_v5`.
  [Decision and policy tables](context-dataset.md) and
  [army table](army-dataset.md).

`models/`
: The counting baselines, the definition of the inputs and answers the models
  share (`whole_game/inputs_and_answers_v2.json`,
  [`context-dataset.md`](context-dataset.md#the-inputs-and-answers-the-models-share)),
  and the neural policies ([`policy-file.md`](policy-file.md)).

`cache/`, `scratch/`
: Samples for the policy (`cache/policy_samples_v5`) and the army model
  (`cache/army_samples_v6`), and intermediate files from preparing them
  (`scratch/`, not synced).

`contact/`, `widgets/`, `logs/`
: First contact of the re-simulated games, the players' user widgets, and the
  context sample (`logs/context-sample.parquet`).

`bar/`
: The content folder of the headless engine: engines, game versions and maps
  (`reason8 headless setup`).

`native/`, `tools/`
: The cached builds of our BARb library, and the pinned replay parser.

`eval/`, `runs/`
: Evaluation games (`reason8 eval games`) and single headless runs, by
  convention.

`apm/`, `reactions/`, `orders/`, `play-quality/`, `player-objectives/`
: The outputs of the `analysis` commands.

The day is the first ten characters of the replay's file name; a file whose
name doesn't start with a date (our own test games) goes to `date=unknown`.
`reason8.paths.partition()` is the one place that knows this. Commands that
read a directory find the files in every partition; `sync`, `parse` and the
passes over the parsed replays (`dataset`, `contact`, `maps check`, the
`analysis` commands) take `--since` and `--until` (exclusive) to read only
some days.

Data files at the top of a partitioned directory (the earlier, flat layout)
stop `download`, `parse`, `sync`, `headless batch` and `dataset` until they
are moved into their partitions.

## Reproducing

```python
from datetime import datetime
from reason8.data.matches import download_dumps, scan_dump, select_matches

download_dumps()
chosen = select_matches(
    scan_dump("matches"),
    scan_dump("match_players"),
    since=datetime(2026, 5, 23),
    until=datetime(2026, 11, 22),
)
chosen.select("match_id", "replay_file_name")
```

Without `since`/`until` the window is the last 182 days of whatever dump is
cached, so it moves with each rebuild.

The parsed replays of the slice become the opening dataset with
`reason8 dataset` ([`openings-dataset.md`](openings-dataset.md)).
