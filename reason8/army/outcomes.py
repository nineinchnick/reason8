"""How the fight went after each moment of the army table: what the player's side destroyed
and what it lost at the open threats, from the moment on.

The army model learns what players answered at a moment (`reason8.army.samples`), never
whether the answer won the fight. This gives every moment its outcome, from the army table
alone (`reason8.context.army`): its ``hurt`` rows hold every unit destroyed, with its
place, owner, destroyer and metal cost, and every time an enemy hurt a unit, which tells
the units an enemy destroyed from those their owner blew up or replaced (`Deaths.of`); its
``threats`` hold every event of a threat. Two definitions, both per moment:

until the threats close
    A threat is open from each of its events until `OPEN_AFTER` after it, at most
    `OPEN_LONGEST` after its first (`open_stretches`, as the table's moments have it). The
    fight of a moment is every unit destroyed after the moment, while a threat open at the
    moment stays open, within `AROUND` of any event of that threat up to then: the rest of
    what `reason8.analysis.threat_outcomes` measures for a whole threat. A unit near two
    open threats counts once.
a fixed time after the moment
    Every unit destroyed in the `HORIZON` after the moment within `AROUND` of where an open
    threat was at the moment (``moment_threats``): the same length for every moment and a
    place known at the moment, where the first ends sooner the later the moment comes.

Each gives three sums of metal cost: ``killed`` (enemy units the player's side destroyed),
``lost`` (the player's own units) and ``lost_side`` (units of the player's side, the
player's among them); the fixed time's columns end in ``_after``. `net` and `exchange`
make the scores of them: the difference, and the difference as a share of all that was
destroyed, which a big fight does not dominate.

`build` writes them for every moment of the table, one file per chunk of games, made by
`workers` processes; a chunk that is there is kept.
"""

from __future__ import annotations

import json
import multiprocessing
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis.threat_outcomes import near_any
from reason8.context import army

SECOND = army.SECOND
OPEN_AFTER = army.OPEN_AFTER
OPEN_LONGEST = army.OPEN_LONGEST
#: A destroyed unit belongs to a threat within this distance of one of its events, as for
#: the outcome of a whole threat.
AROUND = float(army.AROUND_THREAT)
#: A unit destroyed with no destroyer named was destroyed by the enemy team that hurt it at
#: most this long before: aircraft crash some seconds after the hit that brought them down
#: (89% of those with no destroyer were hurt within it); units blown up by their owner,
#: replaced by an upgrade or taken apart were not (91% of such structures).
HIT_BEFORE = 30 * SECOND
#: The fixed time after a moment of the second definition.
HORIZON = 60 * SECOND
SPLITS = army.SPLITS
GAMES_PER_CHUNK = 25
WORKERS = 2
#: The sums of each definition, and the columns of the fixed time's.
SUMS = ("killed", "lost", "lost_side")
AFTER = "_after"
#: Player slots and threat or moment indices packed into one sorted key.
_SHIFT = 32


def default_dir() -> Path:
    return army.dataset_dir().parent / f"{army.NAME}_outcomes"


def net(killed: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """Metal destroyed less metal lost."""
    return np.asarray(killed, np.float64) - np.asarray(lost, np.float64)


def exchange(killed: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """`net` as a share of everything destroyed, from -1 (only lost) to 1 (only
    destroyed); 0 when nothing was destroyed."""
    killed, lost = np.asarray(killed, np.float64), np.asarray(lost, np.float64)
    total = killed + lost
    return np.divide(killed - lost, total, out=np.zeros_like(total), where=total > 0)


@dataclass(frozen=True, kw_only=True)
class Deaths:
    """A game's units destroyed by an enemy, in the order of their frames."""

    unit_id: np.ndarray
    frame: np.ndarray
    x: np.ndarray
    z: np.ndarray
    team: np.ndarray
    side: np.ndarray  # the ally team of the unit
    by_side: np.ndarray  # the ally team of its destroyer
    metal: np.ndarray

    @classmethod
    def of(cls, hurt: pl.DataFrame, sides: Mapping[int, int]) -> Deaths:
        """From the ``hurt`` rows of one game; `sides` gives each team's ally team. A team
        without one is on no side (-1 the unit's, -2 the destroyer's).

        In tables built before `reason8.analysis.army.lost_to_the_enemy`, the ``lost`` rows
        are every unit destroyed other than by its own side, and 45% of them name no
        destroyer (40 validation games): such a unit goes to the enemy team that last hurt
        it within `HIT_BEFORE`, and is left out when none did. Tables built since hold only
        the rows this keeps."""
        hits = (
            hurt.filter((pl.col("how") != "lost") & (pl.col("by_team") >= 0))
            .select("unit_id", pl.col("frame").alias("_hit"), pl.col("by_team").alias("_by"))
            .sort("_hit")
        )
        lost = (
            hurt.filter(pl.col("how") == "lost")
            .sort("frame")
            .join_asof(
                hits,
                left_on="frame",
                right_on="_hit",
                by="unit_id",
                tolerance=HIT_BEFORE,
                check_sortedness=False,
            )
            .with_columns(
                pl.when(pl.col("by_team") >= 0)
                .then(pl.col("by_team"))
                .otherwise(pl.col("_by"))
                .alias("by_team")
            )
        )
        lost = lost.filter(pl.col("by_team") >= 0)
        lookup = np.full(max([*sides, 0]) + 2, -1, np.int64)
        for team, side in sides.items():
            lookup[team] = side

        def side_of(teams: np.ndarray, missing: int) -> np.ndarray:
            known = (teams >= 0) & (teams < lookup.size - 1)
            found = lookup[np.where(known, teams, lookup.size - 1)]
            return np.where(found >= 0, found, missing)

        team = lost["team"].to_numpy().astype(np.int64)
        by_team = lost["by_team"].to_numpy().astype(np.int64)
        return cls(
            unit_id=lost["unit_id"].to_numpy().astype(np.int64),
            frame=lost["frame"].to_numpy().astype(np.int64),
            x=lost["x"].to_numpy().astype(np.float64),
            z=lost["z"].to_numpy().astype(np.float64),
            team=team,
            side=side_of(team, -1),
            by_side=side_of(by_team, -2),
            metal=np.nan_to_num(lost["metal"].fill_null(0.0).to_numpy().astype(np.float64)),
        )

    def by_unit(self) -> dict[int, np.ndarray]:
        """The positions of each unit's deaths, ordered by frame and, within a frame, by
        position: more than one when the game gave its number again to a later unit."""
        if self.unit_id.size == 0:
            return {}
        # the last key sorts first; the sort is stable, so equal frames keep their rows
        order = np.lexsort((self.frame, self.unit_id))
        units, starts = np.unique(self.unit_id[order], return_index=True)
        return {
            int(unit): positions
            for unit, positions in zip(units, np.split(order, starts[1:]), strict=True)
        }


@dataclass(frozen=True, kw_only=True)
class Stretches:
    """The stretches threats are open for (`open_stretches`), by threat and start."""

    threat: np.ndarray  # the threat of each stretch, as numbered in the events
    start: np.ndarray
    end: np.ndarray
    first_event: np.ndarray  # the threat's first event
    events_end: np.ndarray  # one past the stretch's last event


def open_stretches(event_threat: np.ndarray, event_frame: np.ndarray) -> Stretches:
    """The stretches each threat is open for, from its events: from each event until
    `OPEN_AFTER` after it, at most `OPEN_LONGEST` after the threat's first, overlapping
    ones joined (`reason8.context.army.open_spans`, for every threat at once). The events
    are in the order of their threats and, within a threat, of their frames."""
    event_threat = np.asarray(event_threat, np.int64)
    event_frame = np.asarray(event_frame, np.int64)
    count = event_frame.size
    if count == 0:
        empty = np.zeros(0, np.int64)
        return Stretches(threat=empty, start=empty, end=empty, first_event=empty, events_end=empty)
    index = np.arange(count)
    is_first = np.r_[True, event_threat[1:] != event_threat[:-1]]
    first = np.maximum.accumulate(np.where(is_first, index, 0))
    limit = event_frame[first] + OPEN_LONGEST
    kept = np.nonzero(event_frame <= limit)[0]  # the events while the threat can be open
    frames = event_frame[kept]
    starts = np.r_[True, (frames[1:] - frames[:-1] > OPEN_AFTER) | is_first[kept][1:]]
    opening = np.nonzero(starts)[0]
    closing = np.r_[opening[1:] - 1, kept.size - 1]
    return Stretches(
        threat=event_threat[kept[opening]],
        start=frames[opening],
        end=np.minimum(frames[closing] + OPEN_AFTER, limit[kept[closing]]),
        first_event=first[kept[opening]],
        events_end=kept[closing] + 1,
    )


def _ranges(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every index of the ranges [low, high): which range each is of, and the index."""
    counts = np.maximum(high - low, 0)
    owner = np.repeat(np.arange(low.size), counts)
    before = np.cumsum(counts) - counts
    return owner, np.arange(int(counts.sum())) - np.repeat(before - low, counts)


def fight_sums(
    pair_moment: np.ndarray,
    pair_death: np.ndarray,
    moment_team: np.ndarray,
    moment_side: np.ndarray,
    deaths: Deaths,
) -> dict[str, np.ndarray]:
    """The `SUMS` of each moment from the pairs of a moment and a destroyed unit of its
    fight; a pair given twice (a unit near two threats) counts once."""
    moments = moment_team.size
    count = max(deaths.frame.size, 1)
    # sorting and dropping repeats: `numpy.unique` hashes, ten times slower on these keys
    key = np.sort(pair_moment.astype(np.int64) * count + pair_death)
    key = key[np.r_[True, key[1:] != key[:-1]]] if key.size else key
    moment, death = np.divmod(key, count)
    side = moment_side[moment]
    metal = deaths.metal[death]
    known = side >= 0
    masks = {
        "killed": known & (deaths.by_side[death] == side) & (deaths.side[death] != side),
        "lost": deaths.team[death] == moment_team[moment],
        "lost_side": known & (deaths.side[death] == side),
    }
    return {
        name: np.bincount(moment[mask], metal[mask], moments).astype(np.float32)
        for name, mask in masks.items()
    }


def _key(slot: np.ndarray, index: np.ndarray) -> np.ndarray:
    return (np.asarray(slot, np.int64) << _SHIFT) | np.asarray(index, np.int64)


def until_close(
    threats: pl.DataFrame,
    moment_key: np.ndarray,
    moment_frame: np.ndarray,
    open_threats: pl.DataFrame,
    deaths: Deaths,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of a moment and a destroyed unit of the first definition (module docs),
    and how long after each moment its last open threat closes, in frames. `moment_key`
    (`_key`, sorted) and `moment_frame` are a game's moments; `open_threats` its
    ``moment_threats`` rows."""
    threats = threats.sort("player_slot", "threat_index")
    threat_key = _key(threats["player_slot"].to_numpy(), threats["threat_index"].to_numpy())
    events = (
        threats.select("event_frames", "event_x", "event_z")
        .with_row_index("threat")
        .explode("event_frames", "event_x", "event_z")
        .drop_nulls("event_frames")
    )
    event_x = events["event_x"].to_numpy().astype(np.float64)
    event_z = events["event_z"].to_numpy().astype(np.float64)
    stretches = open_stretches(events["threat"].to_numpy(), events["event_frames"].to_numpy())

    # the destroyed units of each stretch: while it is open, near an event of its threat
    low = np.searchsorted(deaths.frame, stretches.start, side="right")
    high = np.searchsorted(deaths.frame, stretches.end, side="right")
    members: list[np.ndarray] = []
    for stretch in range(stretches.start.size):
        inside = np.arange(low[stretch], high[stretch])
        places = slice(stretches.first_event[stretch], stretches.events_end[stretch])
        if inside.size:
            inside = inside[
                near_any(
                    deaths.x[inside], deaths.z[inside], event_x[places], event_z[places], AROUND
                )
            ]
        members.append(inside)
    sizes = np.array([found.size for found in members], np.int64)
    offset = np.concatenate([[0], np.cumsum(sizes)])
    member = np.concatenate(members) if members else np.zeros(0, np.int64)
    # stretches come by threat and start, and their members by frame: one sorted key
    span = (
        OPEN_LONGEST
        + 2
        + max(
            int(deaths.frame.max(initial=0)),
            int(stretches.end.max(initial=0)),
            int(moment_frame.max(initial=0)),
        )
    )
    member_key = np.repeat(np.arange(sizes.size), sizes) * span + deaths.frame[member]

    # the stretch of each threat open at each moment
    listed = open_threats.select("player_slot", "moment_index", "threat_indices").explode(
        "threat_indices"
    )
    slot = listed["player_slot"].to_numpy()
    moment = np.searchsorted(moment_key, _key(slot, listed["moment_index"].to_numpy()))
    threat = np.searchsorted(threat_key, _key(slot, listed["threat_indices"].to_numpy()))
    frame = moment_frame[moment]
    stretch_key = stretches.threat * span + stretches.start
    stretch = np.searchsorted(stretch_key, threat * span + frame, side="right") - 1
    found = (
        (stretch >= 0) & (stretches.threat[stretch] == threat) & (frame <= stretches.end[stretch])
    )
    moment, frame, stretch = moment[found], frame[found], stretch[found]
    closes = np.zeros(moment_key.size, np.int64)
    np.maximum.at(closes, moment, stretches.end[stretch] - frame)

    # of its members, those destroyed after the moment
    after = np.searchsorted(member_key, stretch * span + frame, side="right")
    owner, index = _ranges(after, offset[stretch + 1])
    return moment[owner], member[index], closes


def fixed_time(
    moment_key: np.ndarray,
    moment_frame: np.ndarray,
    open_threats: pl.DataFrame,
    deaths: Deaths,
    horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of a moment and a destroyed unit of the second definition: destroyed
    within `horizon` after the moment and `AROUND` of where an open threat was then."""
    slot = open_threats["player_slot"].to_numpy()
    moment = np.searchsorted(moment_key, _key(slot, open_threats["moment_index"].to_numpy()))
    frame = moment_frame[moment]
    owner, death = _ranges(
        np.searchsorted(deaths.frame, frame, side="right"),
        np.searchsorted(deaths.frame, frame + horizon, side="right"),
    )
    x = open_threats["x"].to_numpy().astype(np.float64)[owner]
    z = open_threats["z"].to_numpy().astype(np.float64)[owner]
    near = (deaths.x[death] - x) ** 2 + (deaths.z[death] - z) ** 2 <= AROUND * AROUND
    return moment[owner][near], death[near]


def game_outcomes(
    threats: pl.DataFrame,
    moments: pl.DataFrame,
    open_threats: pl.DataFrame,
    deaths: Deaths,
    sides: Mapping[int, int],
) -> pl.DataFrame:
    """One row per moment of a game (``player_slot``, ``moment_index``, ``frame``) with
    the `SUMS` of both definitions and ``until_s``, how long after the moment its last open
    threat closes. `threats`, `moments` and `open_threats` are the game's rows of the army
    table's ``threats``, ``moments`` and ``moment_threats``."""
    moments = moments.select("player_slot", "moment_index", "frame").sort(
        "player_slot", "moment_index"
    )
    team = moments["player_slot"].to_numpy().astype(np.int64)
    key = _key(team, moments["moment_index"].to_numpy())
    frame = moments["frame"].to_numpy().astype(np.int64)
    side = np.array([sides.get(int(value), -1) for value in team], np.int64)
    moment, death, closes = until_close(threats, key, frame, open_threats, deaths)
    found = fight_sums(moment, death, team, side, deaths)
    moment, death = fixed_time(key, frame, open_threats, deaths)
    later = fight_sums(moment, death, team, side, deaths)
    return moments.with_columns(
        *[pl.Series(name, found[name]) for name in SUMS],
        pl.Series("until_s", (closes / SECOND).astype(np.float32)),
        *[pl.Series(name + AFTER, later[name]) for name in SUMS],
    )


# --- every game of the table


def _games(directory: Path, table: str, split: str, match_ids: Sequence[int]) -> pl.LazyFrame:
    return pl.scan_parquet(directory / table / f"{split}.parquet").filter(
        pl.col("match_id").is_in(list(match_ids))
    )


def chunk_outcomes(
    army_dir: Path, policy_dir: Path, split: str, match_ids: Sequence[int], out: Path
) -> dict[str, Any]:
    """Write the outcomes of the moments of the games `match_ids` of `split` to the file
    `out`; how many and how long it took."""
    started = time.monotonic()
    threats = _games(army_dir, "threats", split, match_ids).select(
        "match_id", "player_slot", "threat_index", "event_frames", "event_x", "event_z"
    )
    moments = _games(army_dir, "moments", split, match_ids).select(
        "match_id", "player_slot", "moment_index", "frame"
    )
    open_threats = _games(army_dir, "moment_threats", split, match_ids).select(
        "match_id", "player_slot", "moment_index", "threat_indices", "x", "z"
    )
    hurt = (
        _games(army_dir, "hurt", split, match_ids)
        .filter((pl.col("how") == "lost") | (pl.col("by_team") >= 0))
        .select("match_id", "frame", "unit_id", "team", "by_team", "x", "z", "metal", "how")
    )
    by_game = [
        frame.collect().partition_by("match_id", as_dict=True)
        for frame in (threats, moments, open_threats, hurt)
    ]
    sides: dict[int, dict[int, int]] = {}
    for match_id, team, side in (
        pl.scan_parquet(policy_dir / "teams.parquet")
        .filter(pl.col("match_id").is_in(match_ids))
        .select("match_id", "team", "ally_team")
        .collect()
        .iter_rows()
    ):
        sides.setdefault(match_id, {})[int(team)] = int(side)
    rows = []
    for match_id in match_ids:
        game_threats, game_moments, game_open, game_hurt = (
            found.get((match_id,)) for found in by_game
        )
        if game_moments is None or game_threats is None or game_open is None:
            continue
        if game_hurt is None:
            game_hurt = hurt.head(0).collect()
        deaths = Deaths.of(game_hurt, sides.get(match_id, {}))
        rows.append(
            game_outcomes(
                game_threats, game_moments, game_open, deaths, sides.get(match_id, {})
            ).select(pl.lit(match_id, pl.Int64).alias("match_id"), pl.all())
        )
    count = 0
    if rows:
        found = pl.concat(rows)
        count = found.height
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".partial")
        found.write_parquet(partial)
        partial.rename(out)
    return {"part": out.name, "moments": count, "seconds": time.monotonic() - started}


def build(
    army_dir: Path,
    out: Path,
    policy_dir: Path | None = None,
    workers: int = WORKERS,
    games_per_chunk: int = GAMES_PER_CHUNK,
    splits: Sequence[str] = SPLITS,
    games: int | None = None,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, int]:
    """Write the outcomes of every moment of `splits` of the army table `army_dir` to
    `out`, a file per chunk of games under a directory per split, using `workers`
    processes; the moments written per split. Files already there are kept. With `games`,
    only the first that many games of each split."""
    if policy_dir is None:
        manifest = json.loads((army_dir / "manifest.json").read_text())
        policy_dir = army_dir.parent / manifest["policy_table"]["name"]
    written: dict[str, int] = {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = []
        for split in splits:
            match_ids = sorted(
                pl.scan_parquet(army_dir / "moments" / f"{split}.parquet")
                .select("match_id")
                .unique()
                .collect()["match_id"]
                .to_list()
            )[:games]
            for index, chunk in enumerate(batched(match_ids, games_per_chunk, strict=False)):
                part = out / split / f"part-{index:04d}.parquet"
                if part.is_file():
                    continue
                futures.append(
                    pool.submit(chunk_outcomes, army_dir, policy_dir, split, chunk, part)
                )
        log(f"{len(futures)} chunks to make")
        for future in futures:
            result = future.result()
            log(f"{result['part']}: {result['moments']} moments in {result['seconds']:.0f} s")
    for split in splits:
        written[split] = (
            pl.scan_parquet(out / split / "*.parquet").select(pl.len()).collect().item()
            if (out / split).is_dir()
            else 0
        )
    return written


def read(directory: Path, split: str, match_ids: Sequence[int] | None = None) -> pl.DataFrame:
    """The outcomes of a split written by `build`; with `match_ids`, of those games."""
    rows = pl.scan_parquet(directory / split / "*.parquet")
    if match_ids is not None:
        rows = rows.filter(pl.col("match_id").is_in(list(match_ids)))
    return rows.collect()
