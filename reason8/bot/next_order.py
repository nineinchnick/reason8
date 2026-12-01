"""What the in-game AI needs when the model decides builders' next orders (ADR 0007).

Usage::

    uv run reason8 bot export-next-order --data-dir data/bar \\
        --game "Beyond All Reason test-32018-ad135b9"

The bot, as one player, consults the model about the next order of every idle builder for
the whole game (``ai/native/NextOrder.cpp``, ``script/hard/reason8/next_order.as``), as a
person notices an idle builder and gives it something to do. The export writes two files
for it, all measured on the training split:

``ai/Reason8/next_order.json``, which stays:

- **The usual metal spots** (``metal_spots``): for each map and start position, the
  metal spots its players usually take, in the order they usually take them
  (`usual_metal_spots`), from the extractor orders of the openings (``openings_v2``).
  Openings whose first buildings are further than ``BUILT_AWAY_DISTANCE`` from their
  player's start are left out (`near_their_start`): their players started at another
  place than the replay says, so their spots are another position's. Extractors the
  model orders go there; where there is none, BARb places them.
- **BARb's task for each structure** (``tasks``), from the game's unit files
  (`reason8.game.unitdefs.build_task`): an order with no task cannot be carried out.

``ai/Reason8/stand_in.json``, for an AI built without the learned model:

- **The stand-in model** (``rows``): NOT the learned model. For each builder unit and
  minute of the first 20, how often the players' builders of that unit got each answer in
  that minute (`stand_in_rows`), from the decision table (``context_v3``). It
  knows nothing of the game state; it answers in place of the trees of ADR 0007 when the AI
  is built without them (``reason8 bot build --model none``).

Every number is an aggregate over many players; nothing names a player or a game.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.neighbors import KDTree

from reason8.game.unitdefs import UnitDef, build_task, game_unit_defs
from reason8.openings.dataset import BUILT_AWAY_DISTANCE, INCLUDED, first_places_distances
from reason8.paths import REPO_ROOT, data_dir

DEFAULT_OUT_DIR = REPO_ROOT / "ai" / "Reason8"
NEXT_ORDER_NAME = "next_order.json"
STAND_IN_NAME = "stand_in.json"  # temporary: until the learned model is in
# The minutes the model decides for (ADR 0007), those of the decision table: the stand-in
# answers for each of them.
MINUTES = 20
# A builder unit's minute with fewer rows takes the builder's answers over all minutes
# (``whole_window``); a builder unit with fewer rows in all gets no answers (BARb decides).
MIN_ROWS = 200
# The stand-in keeps at most this many answers per row, each at least this likely: the
# rest could not be chosen at the threshold of 10% anyway, and only rescaling needs them.
MAX_ANSWERS = 12
MIN_PROBABILITY = 0.01
# Extractor orders closer than this are on one metal spot: spots are hundreds of units
# apart, and the game snaps an extractor to its spot.
SPOT_RADIUS = 64.0
CELL = 16.0  # the grid the orders are counted on before they are merged into spots
# A spot is usual for a position when at least this share of its openings take it.
USUAL_SHARE = 0.25
# Positions with fewer openings get no usual spots.
MIN_OPENINGS = 20


def stand_in_rows(rows: pl.DataFrame | pl.LazyFrame) -> list[dict]:
    """The stand-in's table from decision table rows (``builder_unit``, ``answer``,
    ``time_s``): per builder unit and each of the `MINUTES`, the share of its rows with each
    answer, at most `MAX_ANSWERS` of at least `MIN_PROBABILITY`, most likely first. A minute
    with fewer than `MIN_ROWS` rows takes the builder unit's rows of all minutes."""
    answered = (
        rows.lazy()
        .filter(pl.col("answer").is_not_null(), pl.col("builder_unit").is_not_null())
        .select(
            "builder_unit",
            "answer",
            minute=(pl.col("time_s") // 60).cast(pl.Int32).clip(0, MINUTES - 1),
        )
        .collect()
    )
    per_minute = answered.group_by("builder_unit", "minute", "answer").len()
    whole = answered.group_by("builder_unit", "answer").len()
    totals = whole.group_by("builder_unit").agg(pl.col("len").sum().alias("total"))
    kept_units = sorted(totals.filter(pl.col("total") >= MIN_ROWS)["builder_unit"].to_list())

    def shares(counts: pl.DataFrame) -> dict[str, float]:
        total = counts["len"].sum()
        ordered = counts.with_columns(share=pl.col("len") / total).sort(
            ["share", "answer"], descending=[True, False]
        )
        return {
            row["answer"]: round(row["share"], 4)
            for row in ordered.head(MAX_ANSWERS).iter_rows(named=True)
            if row["share"] >= MIN_PROBABILITY
        }

    table = []
    for unit in kept_units:
        unit_whole = whole.filter(pl.col("builder_unit") == unit)
        for minute in range(MINUTES):
            counts = per_minute.filter(pl.col("builder_unit") == unit, pl.col("minute") == minute)
            rows_in_minute = int(counts["len"].sum())
            source = counts if rows_in_minute >= MIN_ROWS else unit_whole
            table.append(
                {
                    "builder": unit,
                    "minute": minute,
                    "rows": int(source["len"].sum()),
                    "whole_window": rows_in_minute < MIN_ROWS,
                    "answers": shares(source),
                }
            )
    return table


def _spot_centres(points: pl.DataFrame) -> list[tuple[float, float]]:
    """Metal spots of one map from extractor orders (``x``, ``z``).

    The grid cells with the most orders come first: each joins a spot within `SPOT_RADIUS`
    or starts one. Then, twice, every order goes to its nearest spot, a spot moves to the
    median of its orders, and of two spots closer than `SPOT_RADIUS` the one with fewer
    orders is dropped: players place an extractor a little off its spot's centre, and
    the first spots can lie between two such places."""
    cells = (
        points.select(
            cell_x=(pl.col("x") / CELL).round().cast(pl.Int32),
            cell_z=(pl.col("z") / CELL).round().cast(pl.Int32),
        )
        .group_by("cell_x", "cell_z")
        .len()
        .sort(["len", "cell_x", "cell_z"], descending=[True, False, False])
    )
    spots = _apart([(cell_x * CELL, cell_z * CELL) for cell_x, cell_z, _ in cells.iter_rows()])
    for _ in range(2):
        moved = (
            _nearest_spot(points, spots)
            .filter(pl.col("spot").is_not_null())
            .group_by("spot")
            .agg(pl.len(), pl.col("x").median(), pl.col("z").median())
            .sort(["len", "spot"], descending=[True, False])
        )
        spots = _apart([(float(x), float(z)) for x, z in moved.select("x", "z").iter_rows()])
    return spots


def _apart(candidates: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The candidates, in order, without those within `SPOT_RADIUS` of one kept before."""
    kept: list[tuple[float, float]] = []
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}  # by SPOT_RADIUS square
    for x, z in candidates:
        bucket_x, bucket_z = int(x // SPOT_RADIUS), int(z // SPOT_RADIUS)
        near = (
            spot
            for dx in (-1, 0, 1)
            for dz in (-1, 0, 1)
            for spot in buckets.get((bucket_x + dx, bucket_z + dz), ())
        )
        if not any((x - sx) ** 2 + (z - sz) ** 2 < SPOT_RADIUS**2 for sx, sz in near):
            kept.append((x, z))
            buckets.setdefault((bucket_x, bucket_z), []).append((x, z))
    return kept


def _nearest_spot(points: pl.DataFrame, spots: list[tuple[float, float]]) -> pl.DataFrame:
    """`points` with ``spot``: the index of the nearest of `spots`, null beyond
    `SPOT_RADIUS` (and when there are none)."""
    if not spots or points.height == 0:
        return points.with_columns(spot=pl.lit(None, dtype=pl.Int32))
    distances, nearest = KDTree(np.array(spots, dtype=np.float64)).query(
        points.select("x", "z").to_numpy().astype(np.float64), k=1
    )
    return points.with_columns(
        spot=pl.Series(np.where(distances[:, 0] <= SPOT_RADIUS, nearest[:, 0], -1)).cast(pl.Int32)
    ).with_columns(spot=pl.when(pl.col("spot") >= 0).then(pl.col("spot")))


def usual_metal_spots(
    orders: pl.DataFrame,
    openings: pl.DataFrame,
    starts: Mapping[tuple[str, str], tuple[float, float]],
) -> list[dict]:
    """Per map and position, the metal spots taken in at least `USUAL_SHARE` of its
    openings, in the order they are usually taken: by the median of the rank each opening
    took them at (the first spot an opening put an extractor on is rank 1), then by how
    many take them.

    `orders` are the extractor orders of the openings (``match_id``, ``player_slot``,
    ``seq_idx``, ``x``, ``z``, ``map``, ``position``), `openings` every opening counted
    (``match_id``, ``player_slot``, ``map``, ``position``), `starts` the start point of each
    (map, position)."""
    counted = openings.group_by("map", "position").agg(pl.len().alias("openings"))
    result = []
    for map_name in sorted(orders["map"].unique().to_list()):
        on_map = orders.filter(pl.col("map") == map_name, pl.col("x").is_not_null())
        centres = _spot_centres(on_map)
        visits = (
            _nearest_spot(on_map, centres)
            .filter(pl.col("spot").is_not_null())
            .sort("match_id", "player_slot", "seq_idx")
            .unique(["match_id", "player_slot", "spot"], keep="first", maintain_order=True)
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("match_id", "player_slot"))
        )
        for row in counted.filter(pl.col("map") == map_name).sort("position").iter_rows(named=True):
            position, total = row["position"], row["openings"]
            if total < MIN_OPENINGS or (map_name, position) not in starts:
                continue
            spots = (
                visits.filter(pl.col("position") == position)
                .group_by("spot")
                .agg(pl.len().alias("taken"), pl.col("rank").median().alias("median_rank"))
                .with_columns(share=pl.col("taken") / total)
                .filter(pl.col("share") >= USUAL_SHARE)
                .sort(["median_rank", "share", "spot"], descending=[False, True, False])
            )
            if spots.height == 0:
                continue
            start_x, start_z = starts[(map_name, position)]
            result.append(
                {
                    "map": map_name,
                    "position": position,
                    "start": [round(start_x), round(start_z)],
                    "openings": total,
                    "spots": [
                        {
                            "x": round(centres[spot["spot"]][0]),
                            "z": round(centres[spot["spot"]][1]),
                            "share": round(spot["share"], 3),
                            "median_rank": spot["median_rank"],
                        }
                        for spot in spots.iter_rows(named=True)
                    ],
                }
            )
    return result


def structure_tasks(unit_defs: Mapping[str, UnitDef]) -> dict[str, str]:
    """BARb's task type for every structure a task builds, by unit name."""
    return {name: task for name, unit in sorted(unit_defs.items()) if (task := build_task(unit))}


def extractor_names(unit_defs: Mapping[str, UnitDef]) -> list[str]:
    return sorted(name for name, unit in unit_defs.items() if build_task(unit) == "mex")


def near_their_start(
    openings: pl.DataFrame, distances: pl.DataFrame | pl.LazyFrame | None = None
) -> pl.DataFrame:
    """The openings whose first buildings are within `BUILT_AWAY_DISTANCE` of their own
    start, by ``first_places_distance`` (`reason8.openings.dataset.first_places_distances`):
    the column of `openings`, or from `distances` for a dataset built before it had one. An
    opening without the distance (no placed structure) is kept, as the dataset keeps it."""
    if "first_places_distance" not in openings.columns:
        if distances is None:
            raise ValueError("the openings have no first_places_distance and none was given")
        openings = openings.join(
            distances.lazy().collect(), on=["match_id", "player_slot"], how="left"
        )
    distance = pl.col("first_places_distance")
    return openings.filter(distance.is_null() | (distance <= BUILT_AWAY_DISTANCE))


def load_openings(
    dataset: Path, extractors: Iterable[str]
) -> tuple[pl.DataFrame, pl.DataFrame, dict, int]:
    """(extractor orders, openings, start points, openings left out as built away from
    their start) of the training split of the openings dataset, as `usual_metal_spots`
    takes them."""
    games = pl.read_parquet(dataset / "games.parquet", columns=["match_id", "map"])
    included = (
        pl.read_parquet(dataset / "openings.parquet")
        .filter(
            pl.col("status") == INCLUDED,
            pl.col("split") == "train",
            pl.col("position").is_not_null(),
        )
        .join(games, on="match_id")
    )
    distances = None
    if "first_places_distance" not in included.columns:  # a dataset built before it had them
        distances = first_places_distances(
            pl.scan_parquet(dataset / "train.parquet").select(
                "match_id", "player_slot", "seq_idx", "kind", "x", "z"
            ),
            included.select("match_id", "player_slot", "start_x", "start_z"),
        )
    openings = near_their_start(included, distances)
    starts = (
        openings.filter(pl.col("on_spot"))
        .group_by("map", "position")
        .agg(pl.col("start_x").median(), pl.col("start_z").median())
    )
    start_points = {
        (row["map"], row["position"]): (row["start_x"], row["start_z"])
        for row in starts.iter_rows(named=True)
    }
    counted = openings.select("match_id", "player_slot", "map", "position")
    orders = (
        pl.scan_parquet(dataset / "train.parquet")
        .filter(pl.col("unit").is_in(list(extractors)), pl.col("kind") != "factory")
        .select("match_id", "player_slot", "seq_idx", "order_index", "x", "z")
        .collect()
        .join(counted, on=("match_id", "player_slot"))
        .with_columns(seq_idx=pl.coalesce("seq_idx", "order_index"))
        .drop("order_index")
    )
    return orders, counted, start_points, included.height - openings.height


def export_next_order(
    orders: pl.DataFrame,
    openings: pl.DataFrame,
    starts: Mapping[tuple[str, str], tuple[float, float]],
    unit_defs: Mapping[str, UnitDef],
) -> dict:
    """next_order.json: what stays when the learned model is in."""
    return {
        "comment": (
            "Generated by `reason8 bot export-next-order` from the training split: what the "
            "bot uses when the model decides builders' next orders. "
            "Do not edit."
        ),
        "metal_spots": usual_metal_spots(orders, openings, starts),
        "tasks": structure_tasks(unit_defs),
    }


def export_stand_in(decision_rows: pl.LazyFrame | pl.DataFrame) -> dict:
    """stand_in.json: the stand-in model, which goes when the learned model is in."""
    return {
        "comment": (
            "Generated by `reason8 bot export-next-order` from the training split. NOT the "
            "learned model: per builder unit and minute, how often players' builders of that "
            "unit got each answer in that minute. It answers when the AI is built without the "
            "learned trees of ADR 0007. Do not edit."
        ),
        "rows": stand_in_rows(decision_rows),
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir", required=True, help="content dir with the game (reason8 headless setup)"
    )
    parser.add_argument("--game", required=True, help="the game version the AI will play")
    parser.add_argument("--context", type=Path, default=None, help="default: context_v3")
    parser.add_argument("--dataset", type=Path, default=None, help="default: openings_v2")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"where {NEXT_ORDER_NAME} and {STAND_IN_NAME} go (default: ai/Reason8)",
    )


def write(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    context = args.context or data_dir() / "datasets" / "context_v3"
    dataset = args.dataset or data_dir() / "datasets" / "openings_v2"
    unit_defs = game_unit_defs(Path(args.data_dir).resolve(), args.game)
    orders, openings, starts, built_away = load_openings(dataset, extractor_names(unit_defs))
    next_order = export_next_order(orders, openings, starts, unit_defs)
    rows = pl.scan_parquet(context / "train.parquet").select("builder_unit", "answer", "time_s")
    stand_in = export_stand_in(rows)
    write(args.out_dir / NEXT_ORDER_NAME, next_order)
    write(args.out_dir / STAND_IN_NAME, stand_in)
    print(
        f"{built_away} openings built away from their start left out; "
        f"{len(next_order['metal_spots'])} positions with usual metal spots, "
        f"{len(next_order['tasks'])} structures -> {args.out_dir / NEXT_ORDER_NAME}; "
        f"{len(stand_in['rows'])} stand-in rows -> {args.out_dir / STAND_IN_NAME}"
    )
    return 0


# --- the log of a game in which the model decided builders' orders (`reason8 bot check`)

DECIDED = re.compile(
    r"frame (\d+): (\w+) (\d+) (\w+): (drawn again: )?"
    r"(model chose|below threshold|nothing possible|no answers)(?: (\w+) [\d.]+)?"
)
NOT_CARRIED_OUT = re.compile(
    r"frame (\d+): (\w+) (\d+) (\w+): cannot carry out (\w+): (.*); "
    r"(?:left to BARb|drawn again|waits|decided again|falls back|the next one falls back)$"
)
#: The library marks a choice drawn again, in the same decision, after the order chosen
#: could not be given (ADR 0007).
AGAIN = "drawn again"
#: When nothing the decision drew can be given, the library falls back to the most likely
#: answer that can be, in the same decision.
FALLBACK = re.compile(r"frame (\d+): (\w+) (\d+) (\w+): falls back to (\w+) [\d.]+, ")
FELL_BACK = "fell back"
#: Why an order could not be given when the library's budget of site search refused a
#: search for it (ai/native/NextOrder.cpp): not that there is no site.
SEARCH_REFUSED = "the site search budget of this decision or frame is used up"
NOT_PLACED_AGAIN = re.compile(r"frame (\d+): \w+ \d+ \w+: \w+ not placed again: (.*)$")
ON_SPOT = re.compile(r"frame \d+: \w+ \d+: \w+ on (usual spot|BARb's metal spot)")
#: The bot gave an order's commands itself (ADR 0008): what, and where or on what.
GAVE = re.compile(
    r"frame (\d+): (\w+) (\d+) (\w+): gave (\w+): "
    r"(build|help build|repair|reclaim|resurrect|guard)(?: (\w+))?, (.*)$"
)
#: How one of the bot's own orders ended.
ORDER_END = re.compile(r"frame (\d+): (\w+) (\d+) (\w+): (\w+) ended ([a-z ]+) after (\d+) frames$")
WAITS = re.compile(r"frame (\d+): (\w+) (\d+) (\w+): waits \d+ s, then the model decides again$")
#: A construction turret put on fight, as players leave theirs: the model does not decide
#: for it (``FIGHT_LINE`` of ``ai/native/NextOrder.cpp``). How its order ended is not one of
#: the own orders' ends.
ON_FIGHT = re.compile(r"frame \d+: \w+ \d+ \w+: on fight next to its own place")
PLACED_AGAIN = re.compile(r"frame (\d+): (\w+) (\d+) (\w+): (\w+) placed again, ")
MODEL = re.compile(r"model (\S+) \((.*)")
MODEL_ROWS = re.compile(r", (\d+) rows for (\d+) builder units")
MODEL_TREES = re.compile(r": (\d+) trees, (\d+) nodes, (\d+) inputs")
MODEL_READ = re.compile(r", read in ([\d.e+-]+) s, ([\d.e+-]+) MB")
MODEL_SKILL = re.compile(r"; (skill .*)$")
POSITION = re.compile(r"position (\S+) \(start .*?\), (?:role (\S+), )?(\d+) usual metal spots")
INPUTS = re.compile(r"frame \d+: \w+ \d+ \w+: inputs ")
BARB_ORDERED = re.compile(r"frame \d+: \w+ \d+ \w+: BARb ordered (\S+)$")
CARRIED_OUT = re.compile(r"frame (\d+): (\w+) (\d+) \w+: carried out (\S+), chosen at frame (\d+)$")
#: The neural policy (ADR 0006): an order of a batch after the first, decided from the one
#: before it and queued after it; one carried out with the batch's first; the batch ending
#: on an order that cannot be given; a queued order whose target went away before it was
#: sent.
BATCH_CHOICE = re.compile(
    r"frame (\d+): (\w+) (\d+) (\w+): order (\d+) of the batch: (?:then (\S+) |none, )"
)
QUEUED = re.compile(
    r"frame (\d+): (\w+) (\d+) (\w+): queued (\w+): "
    r"(build|help build|repair|reclaim|resurrect|guard)(?: (\w+))?, (.*); order (\d+) of the batch$"
)
QUEUED_CARRIED_OUT = re.compile(
    r"frame (\d+): (\w+) (\d+) \w+: carried out (\S+), queued at frame (\d+)$"
)
BATCH_NOT_GIVEN = re.compile(
    r"frame \d+: \w+ \d+ \w+: order \d+ of the batch, \S+, cannot be given: "
)
QUEUED_LEFT_OUT = re.compile(r"frame \d+: \w+ \d+ \w+: queued \S+ left out: ")
#: How the place or target of an order was chosen, at the end of a "gave" or "queued" line.
POLICY_PICK = re.compile(
    r"the policy's choice (\d+), p [\d.]+, of \d+ it sees of \d+ (target|spot)s?"
)
NEAREST_UNSEEN = re.compile(r"the nearest of \d+ (target|spot)s?, none of which the policy sees")
POLICY_CELL = re.compile(r"the policy's place (\d+), p [\d.]+")
SITE_NEAR_POLICY = re.compile(r"near the policy's place, after (\d+) cells")
POLICY_TIME = re.compile(
    r"the policy's decisions take ([\d.e+-]+) ms to gather the inputs and ([\d.e+-]+) ms in "
    r"the network, a mean of (\d+)"
)
ENTITIES = re.compile(r"frame \d+: \w+ \d+ \w+: entities at ")
HELPS_BUILD = re.compile(r"frame \d+: \w+ \d+: \w+: helps build ")
ENDED = re.compile(r"model orders ended at frame (\d+), (\w+): (.*); BARb takes over")
CONTACT = re.compile(r"first contact at frame (\d+), (.*); the model goes on$")
UNFINISHED = "its task ended unfinished"
#: The reasons the library gives for an order that ended within a second (OrderBook.h): of a
#: BARb task it was given as, or, since the bot gives the commands itself, of the order.
AT_ONCE = ("its task ended at once", "its order ended at once")
FRAMES_PER_SECOND = 30
FRAMES_PER_MINUTE = 60 * FRAMES_PER_SECOND
#: An order whose builder is idle again, or decided for again, within this many frames
#: (one second) ended at once: it did not turn into work (``CARRIED_OUT_FRAMES`` of
#: ``ai/native/OrderBook.h``).
AT_ONCE_FRAMES = 30
OUTCOMES = ("model chose", "below threshold", "nothing possible", "no answers")
JOBS = ("assist", "reclaim", "repair", "resurrect")
#: The kinds of answer the check reports on, by what carries them out.
ANSWER_KINDS = (*JOBS, "extractor", "factory", "other structure", "unit")


def answer_kind(answer: str, builder_kind: str, tasks: Mapping[str, str]) -> str:
    """What kind of order `answer` is for a builder of `builder_kind`: a job, a unit a factory
    makes, or a structure by BARb's task for it (``tasks``, as in ``next_order.json``)."""
    if answer in JOBS:
        return answer
    if builder_kind == "factory":
        return "unit"
    task = tasks.get(answer)
    if task == "mex":
        return "extractor"
    if task == "factory":
        return "factory"
    return "other structure"


def default_tasks() -> dict[str, str]:
    """BARb's task of each structure, from the ``next_order.json`` the AI is built with."""
    path = DEFAULT_OUT_DIR / NEXT_ORDER_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("tasks", {})


def new_team() -> dict:
    return {
        "model": None,
        "model_rows": None,  # the stand-in's
        "model_trees": None,  # the learned model's
        "model_read_seconds": None,  # the first AI of the process reads the file
        "model_megabytes": None,  # its arrays
        "skill": None,
        "position": None,
        "role": None,
        "usual_spots": 0,
        "idle_builders": 0,  # times an idle builder needed an order and the model was consulted
        "outcomes": dict.fromkeys(OUTCOMES, 0),
        "not_given": 0,  # chosen, but no task could be made for it
        "drawn_again": 0,  # choices drawn again after an order that could not be given
        "fell_back": 0,  # decisions given the most likely answer that could be given
        # site searches the budget refused, for an order drawn or placed again, by minute
        "search_refused_by_minute": {},
        "unfinished": 0,  # chosen and given, but its task ended unfinished
        "not_given_reasons": {},
        "orders_chosen": {},
        "extractors": {"usual spot": 0, "BARb's metal spot": 0},
        "barb_orders": 0,  # orders BARb gave the builders left to it, while the model decided
        "carried_out": 0,  # the model's orders that entered its order history
        "helped_build": 0,  # orders carried out by helping build one the team was building
        "inputs_logged": 0,  # decisions whose inputs the library logged
        "contact_frame": None,  # the team's first contact, when the model went on past it
        "ended": None,
        # (frame, builder, builder kind, outcome or "failed", answer, reason) in log order,
        # the reason of a choice drawn again `AGAIN`; `summary` drops them
        "events": [],
        # (builder, the frame its order was chosen) of the orders carried out
        "carried": set(),
        # (frame, builder unit, what) of the bot's own orders (OWN_EVENTS); `summary` counts
        # them per minute and per builder unit
        "own": [],
        "own_ends": {},  # how the bot's own orders ended, by end
        # guards of a factory by kind of builder: how many ended, how long they lasted, and
        # how much of that fell in the first `EARLY_MINUTES`
        "guards": {},
        "open_guards": {},  # by builder unit: (frame, builder kind) of a guard not ended yet
        "towers_on_fight": 0,  # construction turrets put on fight (again after an empty queue)
        # the neural policy's: the batches, and how places and targets were chosen
        "policy": None,
    }


def new_policy() -> dict:
    return {
        "batches": 0,  # decisions with an order queued after the first
        "queued": 0,  # orders queued after the first of their batch
        "queued_carried_out": 0,
        "queued_chosen": {},  # by answer
        "queued_by_position": {},  # orders queued as the batch's second, third, ...
        "batch_ended_not_given": 0,  # a later order of the batch could not be given
        "queued_left_out": 0,  # its target went away before it was sent
        "targets": {"policy": 0, "its_first": 0, "nearest_unseen": 0},
        "spots": {"policy": 0, "its_first": 0, "nearest_unseen": 0},
        "places": {"policy_cell": 0, "its_first": 0, "site_finder": 0, "cells_rank": []},
        "entities_logged": 0,
        "gather_ms": None,  # the mean over the team's decisions, the last time it was logged
        "network_ms": None,
        "timed_decisions": None,
    }


def count_place(counts: dict, place: str) -> None:
    """How the policy chose the place or target of a given or queued order (`place`, the end
    of its line)."""
    if counts["policy"] is None:
        counts["policy"] = new_policy()
    policy = counts["policy"]
    if pick := POLICY_PICK.search(place):
        group = policy["targets" if pick.group(2) == "target" else "spots"]
        group["policy"] += 1
        group["its_first"] += int(pick.group(1)) == 1
    elif unseen := NEAREST_UNSEEN.search(place):
        policy["targets" if unseen.group(1) == "target" else "spots"]["nearest_unseen"] += 1
    elif cell := POLICY_CELL.search(place):
        policy["places"]["policy_cell"] += 1
        policy["places"]["its_first"] += int(cell.group(1)) == 1
        policy["places"]["cells_rank"].append(int(cell.group(1)))
    elif SITE_NEAR_POLICY.search(place):
        policy["places"]["site_finder"] += 1


#: Guards are also counted in the first minutes of the game, where a builder that guards
#: a factory with nothing to build with holds the opening back.
EARLY_MINUTES = 3


def count_guard(guards: dict, start: int, builder_kind: str, end: int, how: str) -> None:
    """A guard of a factory by a builder of `builder_kind` from frame `start` to `end`,
    ended `how`."""
    counts = guards.setdefault(
        builder_kind, {"guards": 0, "seconds": 0.0, "early_seconds": 0.0, "ended": {}}
    )
    early_end = min(end, EARLY_MINUTES * FRAMES_PER_MINUTE)
    counts["guards"] += 1
    counts["seconds"] = round(counts["seconds"] + (end - start) / FRAMES_PER_SECOND, 1)
    counts["early_seconds"] = round(
        counts["early_seconds"] + max(early_end - start, 0) / FRAMES_PER_SECOND, 1
    )
    counts["ended"][how] = counts["ended"].get(how, 0) + 1


def count_refused(counts: dict, frame: int) -> None:
    """A site search the budget refused at `frame`, counted by game minute."""
    minute = str(frame // FRAMES_PER_MINUTE)
    refused = counts["search_refused_by_minute"]
    refused[minute] = refused.get(minute, 0) + 1


def count_line(teams: dict[int, dict], team: int, text: str) -> None:
    """Add one ``Reason8 next order: team N: <text>`` log line to its team's counts."""
    counts = teams.setdefault(team, new_team())
    if ON_FIGHT.match(text):
        counts["towers_on_fight"] += 1
    elif INPUTS.match(text):
        counts["inputs_logged"] += 1
    elif BARB_ORDERED.match(text):
        counts["barb_orders"] += 1
    elif carried := CARRIED_OUT.match(text):
        counts["carried_out"] += 1
        counts["carried"].add((int(carried.group(3)), int(carried.group(5))))
        counts["own"].append((int(carried.group(1)), carried.group(2), "carried_out"))
    elif HELPS_BUILD.match(text):
        counts["helped_build"] += 1
    elif queued := QUEUED.match(text):
        count_place(counts, queued.group(8))
        policy = counts["policy"]
        policy["queued"] += 1
        answer = queued.group(5)
        policy["queued_chosen"][answer] = policy["queued_chosen"].get(answer, 0) + 1
        position = queued.group(9)
        policy["queued_by_position"][position] = policy["queued_by_position"].get(position, 0) + 1
        if position == "2":
            policy["batches"] += 1
        if queued.group(8).startswith("usual spot"):
            counts["extractors"]["usual spot"] += 1
        elif queued.group(8).startswith("metal spot"):
            counts["extractors"]["other free spot"] = (
                counts["extractors"].get("other free spot", 0) + 1
            )
    elif carried := QUEUED_CARRIED_OUT.match(text):
        counts["policy"] = counts["policy"] or new_policy()
        counts["policy"]["queued_carried_out"] += 1
    elif BATCH_CHOICE.match(text):
        pass  # counted by the orders queued
    elif BATCH_NOT_GIVEN.match(text):
        counts["policy"] = counts["policy"] or new_policy()
        counts["policy"]["batch_ended_not_given"] += 1
    elif QUEUED_LEFT_OUT.match(text):
        counts["policy"] = counts["policy"] or new_policy()
        counts["policy"]["queued_left_out"] += 1
    elif ENTITIES.match(text):
        counts["policy"] = counts["policy"] or new_policy()
        counts["policy"]["entities_logged"] += 1
    elif timing := POLICY_TIME.search(text):
        counts["policy"] = counts["policy"] or new_policy()
        counts["policy"]["gather_ms"] = float(timing.group(1))
        counts["policy"]["network_ms"] = float(timing.group(2))
        counts["policy"]["timed_decisions"] = int(timing.group(3))
    elif gave := GAVE.match(text):
        counts["own"].append((int(gave.group(1)), gave.group(2), "given"))
        command, place = gave.group(6), gave.group(8)
        if command == "guard":
            counts["open_guards"][int(gave.group(3))] = (int(gave.group(1)), gave.group(4))
        if "the policy's" in place or "none of which the policy sees" in place:
            count_place(counts, place)
        if command == "help build":
            counts["helped_build"] += 1
        elif place.startswith("usual spot"):
            counts["extractors"]["usual spot"] += 1
        elif place.startswith("metal spot"):
            counts["extractors"]["other free spot"] = (
                counts["extractors"].get("other free spot", 0) + 1
            )
    elif (end := ORDER_END.match(text)) and end.group(5) == "fight":
        pass  # a turret's fight: not one of the own orders
    elif end := ORDER_END.match(text):
        how = end.group(6)
        counts["own_ends"][how] = counts["own_ends"].get(how, 0) + 1
        if guard := counts["open_guards"].pop(int(end.group(3)), None):
            count_guard(counts["guards"], *guard, int(end.group(1)), how)
    elif placed := NOT_PLACED_AGAIN.match(text):
        if placed.group(2) == SEARCH_REFUSED:
            count_refused(counts, int(placed.group(1)))
    elif fallback := FALLBACK.match(text):
        counts["fell_back"] += 1
        counts["events"].append(
            (
                int(fallback.group(1)),
                int(fallback.group(3)),
                fallback.group(4),
                "model chose",
                fallback.group(5),
                FELL_BACK,
            )
        )
    elif waits := WAITS.match(text):
        counts["own"].append((int(waits.group(1)), waits.group(2), "waits"))
    elif placed := PLACED_AGAIN.match(text):
        counts["own"].append((int(placed.group(1)), placed.group(2), "placed_again"))
    elif decided := DECIDED.match(text):
        frame, kind, again, outcome, order = (
            int(decided.group(1)),
            decided.group(4),
            decided.group(5),
            decided.group(6),
            decided.group(7),
        )
        if again:
            counts["drawn_again"] += 1
            counts["own"].append((frame, decided.group(2), "redrawn"))
        else:
            counts["idle_builders"] += 1
            counts["outcomes"][outcome] += 1
        counts["events"].append(
            (frame, int(decided.group(3)), kind, outcome, order, AGAIN if again else None)
        )
        if outcome == "model chose":
            counts["orders_chosen"][order] = counts["orders_chosen"].get(order, 0) + 1
    elif failed := NOT_CARRIED_OUT.match(text):
        reason = failed.group(6)
        frame, unit, kind, answer = failed.group(1, 3, 4, 5)
        counts["events"].append((int(frame), int(unit), kind, "failed", answer, reason))
        if reason == UNFINISHED or reason.startswith(AT_ONCE):
            counts["unfinished"] += 1
            counts["own"].append((int(frame), failed.group(2), "ended_at_once"))
            return
        counts["own"].append((int(frame), failed.group(2), "refused"))
        if reason == SEARCH_REFUSED:
            count_refused(counts, int(frame))
        counts["not_given"] += 1
        counts["not_given_reasons"][reason] = counts["not_given_reasons"].get(reason, 0) + 1
    elif spot := ON_SPOT.match(text):
        counts["extractors"][spot.group(1)] += 1
    elif model := MODEL.match(text):
        counts["model"] = model.group(1)
        if rows := MODEL_ROWS.search(text):
            counts["model_rows"] = int(rows.group(1))
        if trees := MODEL_TREES.search(text):
            counts["model_trees"] = int(trees.group(1))
        if read := MODEL_READ.search(text):
            counts["model_read_seconds"] = float(read.group(1))
            counts["model_megabytes"] = float(read.group(2))
        if skill := MODEL_SKILL.search(text):
            counts["skill"] = skill.group(1)
    elif position := POSITION.search(text):
        counts["position"], counts["role"] = position.group(1), position.group(2)
        counts["usual_spots"] = int(position.group(3))
    elif contact := CONTACT.match(text):
        counts["contact_frame"] = int(contact.group(1))
    elif ended := ENDED.match(text):
        counts["ended"] = {
            "frame": int(ended.group(1)),
            "reason": ended.group(2),
            "detail": ended.group(3),
        }


#: What came of a choice (`decisions`): the model's order carried out, not given, ended at
#: once, or neither by the end of the log; left to BARb before a choice; or not given and
#: drawn again, when the decision's status is that of the choice drawn again.
STATUSES = ("carried_out", "not_given", "ended_at_once", "pending", "no_choice", "drawn_again")


def decisions(events: list[tuple], carried: set[tuple[int, int]]) -> list[tuple]:
    """(frame, builder kind, answer, status) of every choice of a team's events of
    `count_line`, the status one of `STATUSES`. A chosen order was not given when a failure
    of the same builder and answer that is not the end of its task follows in the decision's
    frame, and drawn again when a choice drawn again follows that; it ended at once when the
    builder's next decision or failure came within `AT_ONCE_FRAMES`; it was carried out when
    the log says so (`carried`, by builder and the frame it was chosen). Works for logs of
    every version: older libraries logged no task ends, but a builder idle again within a
    second is decided for again within a second."""
    by_unit: dict[int, list[tuple]] = {}
    for event in events:
        by_unit.setdefault(event[1], []).append(event)
    result = []
    for unit, unit_events in by_unit.items():
        for index, (frame, _, builder_kind, outcome, answer, _) in enumerate(unit_events):
            if outcome == "failed":
                continue
            later = unit_events[index + 1 :]
            chosen_later = [event for event in later if event[3] != "failed"]
            # the decision went on in the same frame, with an answer drawn again or the
            # one it fell back to: this choice is part of it, not a decision of its own
            superseded = (
                bool(chosen_later)
                and chosen_later[0][0] == frame
                and chosen_later[0][5] in (AGAIN, FELL_BACK)
            )
            if outcome != "model chose":
                result.append(
                    (frame, builder_kind, answer, "drawn_again" if superseded else "no_choice")
                )
                continue
            if any(
                event[3] == "failed"
                and event[0] == frame
                and event[4] == answer
                and event[5] != UNFINISHED
                and not event[5].startswith(AT_ONCE)
                for event in later
            ):
                status = "drawn_again" if superseded else "not_given"
            elif later and later[0][0] - frame <= AT_ONCE_FRAMES:
                status = "ended_at_once"
            elif (unit, frame) in carried:
                status = "carried_out"
            else:
                status = "pending"
            result.append((frame, builder_kind, answer, status))
    return sorted(result, key=lambda decision: decision[0])


def _tally(statuses: Iterable[str]) -> dict[str, int]:
    """The counts of a group of decisions: how many there were (``idle_builders``), how many
    the model chose an order for (``model_chose``), what came of those, and how many were left
    to BARb: before a choice, or because the order could not be given."""
    counts = dict.fromkeys(STATUSES, 0)
    for status in statuses:
        counts[status] += 1
    decided = sum(counts.values()) - counts["drawn_again"]  # one per decision: its last choice
    return {
        "idle_builders": decided,
        "model_chose": decided - counts["no_choice"],
        "carried_out": counts["carried_out"],
        "ended_at_once": counts["ended_at_once"],
        "left_to_barb": counts["no_choice"] + counts["not_given"],
    }


def at_once(decided: list[tuple]) -> dict[str, dict[str, int]]:
    """Per kind of answer (`ANSWER_KINDS`), the model's orders (``chosen``), those that could
    not be given (``not_given``), those that ended at once (``ended_at_once``) and those
    carried out (``carried_out``), from a team's `decisions`."""
    kinds = {
        kind: {"chosen": 0, "not_given": 0, "ended_at_once": 0, "carried_out": 0}
        for kind in ANSWER_KINDS
    }
    tasks = default_tasks()
    for _, builder_kind, answer, status in decided:
        if status == "no_choice":
            continue
        counts = kinds[answer_kind(answer, builder_kind, tasks)]
        counts["chosen"] += 1
        if status == "drawn_again":
            counts["not_given"] += 1
        elif status != "pending":
            counts[status] += 1
    return kinds


#: What happened to the bot's own orders (ADR 0008), counted per minute and per builder unit:
#: given (its commands sent), carried out (it lasted a second or started what it builds),
#: refused (it could not be given: no place or target), redrawn (the choice drawn again after
#: that), ended at once (within a second, so not carried out), placed again (a build that
#: started nothing, at another place) and waits (the model chose nothing).
OWN_EVENTS = (
    "given",
    "carried_out",
    "refused",
    "redrawn",
    "ended_at_once",
    "placed_again",
    "waits",
)


def own_orders(counts: Mapping) -> dict | None:
    """The bot's own orders of a team's `count_line` counts: the totals of `OWN_EVENTS`, how
    the orders ended, and the same per game minute and per builder unit. None for a log of a
    library that gave its orders as BARb's tasks."""
    events = counts["own"]
    if not any(what == "given" for *_, what in events):
        return None

    def tally(selected: Iterable[str]) -> dict[str, int]:
        result = dict.fromkeys(OWN_EVENTS, 0)
        for what in selected:
            result[what] += 1
        return result

    minutes = max(frame // FRAMES_PER_MINUTE for frame, *_ in events) + 1
    return {
        **tally(what for *_, what in events),
        "ended": dict(sorted(counts["own_ends"].items(), key=lambda item: (-item[1], item[0]))),
        "by_minute": [
            tally(what for frame, _, what in events if frame // FRAMES_PER_MINUTE == minute)
            for minute in range(minutes)
        ],
        "by_builder": {
            builder: tally(what for _, unit, what in events if unit == builder)
            for builder in sorted({unit for _, unit, _ in events})
        },
    }


def summary(counts: Mapping) -> dict:
    """One team's counts with the shares a reader looks for: of the idle builders, how many
    got an order the model decided and that was carried out, how many orders ended at once,
    by kind of answer, and how many were left to BARb; and the same by kind of builder and by
    game minute. When the bot gives its orders' commands itself (``own_orders``), a decision
    without an order is not left to BARb but waits: those are counted as ``without_order``,
    and only the decisions the model had no answers for are ``left_to_barb``."""
    idle = counts["idle_builders"]
    decided = decisions(counts["events"], counts["carried"])
    left = _tally(status for *_, status in decided)["left_to_barb"]
    by_answer = at_once(decided)
    ended_at_once = sum(kind["ended_at_once"] for kind in by_answer.values())
    minutes = max((frame // FRAMES_PER_MINUTE for frame, *_ in decided), default=-1) + 1
    own = own_orders(counts)

    def share(part: int) -> float | None:
        return round(part / idle, 3) if idle else None

    def tally(statuses: Iterable[str]) -> dict[str, int]:
        counted = _tally(statuses)
        if own is not None:
            counted["without_order"] = counted.pop("left_to_barb")
        return counted

    policy = counts["policy"]
    if policy is not None:
        ranks = sorted(policy["places"]["cells_rank"])
        policy = {
            **policy,
            "places": {
                **{name: value for name, value in policy["places"].items() if name != "cells_rank"},
                "median_cell_rank": ranks[len(ranks) // 2] if ranks else None,
            },
            "queued_chosen": dict(
                sorted(policy["queued_chosen"].items(), key=lambda item: (-item[1], item[0]))
            ),
            "queued_by_position": dict(
                sorted(policy["queued_by_position"].items(), key=lambda item: int(item[0]))
            ),
        }
    to_barb = counts["outcomes"]["no answers"] if own is not None else left
    without_order = {"without_order": left - to_barb} if own is not None else {}
    return {
        **{
            name: value
            for name, value in counts.items()
            if name not in ("events", "carried", "own", "own_ends", "open_guards")
        },
        "policy": policy,
        "own_orders": own,
        "orders_chosen": dict(
            sorted(counts["orders_chosen"].items(), key=lambda item: (-item[1], item[0]))
        ),
        "decided_by_model": idle - left,
        "decided_by_model_share": share(idle - left),
        "left_to_barb": to_barb,
        "left_to_barb_share": share(to_barb),
        **without_order,
        "ended_at_once": ended_at_once,
        "ended_at_once_share": share(ended_at_once),
        "by_answer": {kind: counts for kind, counts in by_answer.items() if counts["chosen"]},
        "by_kind": {
            kind: tally(status for _, builder_kind, _, status in decided if builder_kind == kind)
            for kind in sorted({builder_kind for _, builder_kind, _, _ in decided})
        },
        "by_minute": [
            tally(status for frame, _, _, status in decided if frame // FRAMES_PER_MINUTE == minute)
            for minute in range(minutes)
        ],
    }
