"""Write the replay list of a batch from a sample, in parts for several machines.

Usage::

    uv run reason8 headless list --out data/workers/context.txt   # games not in data/state-v8
    uv run reason8 headless list --out data/workers/context.txt --parts 3
    uv run reason8 headless list --out data/workers/context.txt --weights 6,4,3
    uv run reason8 headless list --out data/state-v8-trial/trial.txt --first 100 \
        --state-dir data/state-v8-trial/state
    uv run reason8 headless batch --data-dir data/bar --out-dir data/state-v8 \\
        --jobs 6 --list data/workers/context.1.txt

The games are those of a sample (``--sample``, by default the context sample of
`reason8 context sample`), in its order, without the games that already have a state file in
``--state-dir``, the folder the batch writes to, and without those that the clean-games table
(``--clean-games``, `reason8.openings.clean`) does not call clean: no engine time goes to a
game that would be dropped. A game's replay is looked for in its date
partition of ``--replays``; a game whose replay is not there is left out and counted.

With ``--first N`` only the first N games of the sample are listed (those with a state file
among them are still left out): the sample is shuffled, so they are a sample too, spread
over the maps in the sample's proportions; a trial of a new state format uses them.

With ``--parts N`` the list is cut into N parts of consecutive games, ``<out stem>.1<suffix>``
to ``<out stem>.N<suffix>``; ``--weights 6,4,3`` cuts it in proportion to how many games each
machine plays in the same time. A batch decides which games to skip only when it starts, so
the parts do not overlap: each game is in exactly one, and no two machines play it.

Every file starts with ``#`` lines, which the batch skips: the sample it came from with the
SHA-256 of the file and the seed it was drawn with, the state folder, the part and the time.
Prints one JSON object with the counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from reason8.context.sample import description_path, sample_file
from reason8.context.table import STATE_AREA, state_dir
from reason8.headless.state import state_path
from reason8.openings import clean
from reason8.paths import data_dir, partitioned_path


def replays_to_play(
    sample: pl.DataFrame,
    replays: Path,
    states: Path,
    clean_match_ids: Collection[int] | None = None,
) -> tuple[list[Path], dict[str, int]]:
    """The replay paths of the sample's games, in its order, without those that have a state
    file in `states` and, when `clean_match_ids` are given, those not among them, and the
    counts of games left out."""
    paths = []
    counts = {"games": sample.height, "unclean": 0, "with_state": 0, "missing_replay": 0}
    for match_id, name in sample.select("match_id", "replay_file_name").iter_rows():
        path = partitioned_path(replays, name)
        if clean_match_ids is not None and match_id not in clean_match_ids:
            counts["unclean"] += 1
        elif state_path(states, path).exists():
            counts["with_state"] += 1
        elif not path.is_file():
            counts["missing_replay"] += 1
        else:
            paths.append(path)
    return paths, counts


def split(items: Sequence[Any], weights: Sequence[float]) -> list[list[Any]]:
    """`items` cut into consecutive parts with sizes in proportion to `weights`.

    Every item is in exactly one part; the sizes are rounded by the largest remainder.
    """
    if not weights or any(weight <= 0 for weight in weights):
        raise ValueError(f"weights must be positive, got {list(weights)}")
    total = sum(weights)
    exact = [len(items) * weight / total for weight in weights]
    sizes = [int(size) for size in exact]
    by_remainder = sorted(
        range(len(weights)), key=lambda index: exact[index] - sizes[index], reverse=True
    )
    for index in by_remainder[: len(items) - sum(sizes)]:
        sizes[index] += 1
    parts = []
    start = 0
    for size in sizes:
        parts.append(list(items[start : start + size]))
        start += size
    return parts


def part_path(out: Path, part: int, parts: int) -> Path:
    return out if parts == 1 else out.with_name(f"{out.stem}.{part}{out.suffix}")


def header(
    sample: Path,
    states: Path,
    part: int,
    parts: int,
    games: int,
    first: int | None = None,
    clean_games: Path | None = None,
) -> list[str]:
    description_file = description_path(sample)
    seed = None
    if description_file.exists():
        seed = json.loads(description_file.read_text()).get("seed")
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    drawn = f"seed {seed}" if seed is not None else "how it was drawn is not recorded"
    return [
        f"# replays of the sample {sample} (sha256 {digest}, {drawn})",
        *([f"# its first {first} games"] if first is not None else []),
        *([f"# without the games that {clean_games} does not call clean"] if clean_games else []),
        f"# without the games that have a state file in {states}",
        f"# part {part} of {parts}: {games} games; written "
        + datetime.now(UTC).isoformat(timespec="seconds"),
    ]


def parse_weights(text: str) -> list[float]:
    try:
        weights = [float(weight) for weight in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected numbers like 6,4,3, got {text!r}") from None
    if any(weight <= 0 for weight in weights):
        raise argparse.ArgumentTypeError(f"weights must be positive, got {text!r}")
    return weights


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sample", type=Path, default=sample_file(), help="the games")
    parser.add_argument(
        "--replays",
        type=Path,
        default=None,
        help="the replays, in date partitions (default: <data dir>/replays)",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="the batch's --out-dir: games with a state file there are left out "
        f"(default: <data dir>/{STATE_AREA})",
    )
    parser.add_argument("--out", type=Path, required=True, help="the list to write")
    parser.add_argument("--first", type=int, help="only the first N games of the sample")
    parser.add_argument(
        "--clean-games",
        type=Path,
        default=clean.dataset_dir(),
        help="the clean-games table: games it does not call clean are left out",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--parts", type=int, default=1, help="equal parts, one per machine")
    group.add_argument(
        "--weights", type=parse_weights, help="parts in these proportions, e.g. 6,4,3"
    )


def run(args: argparse.Namespace) -> int:
    replays = args.replays or data_dir() / "replays"
    states = args.state_dir or state_dir()
    if args.parts < 1:
        raise SystemExit("--parts must be at least 1")
    weights = args.weights or [1.0] * args.parts
    sample = pl.read_parquet(args.sample)
    if args.first is not None:
        sample = sample.head(args.first)
    clean_match_ids = clean.clean_match_ids(sample["match_id"], directory=args.clean_games)
    paths, counts = replays_to_play(sample, replays, states, clean_match_ids)
    parts = split(paths, weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for index, part in enumerate(parts, start=1):
        target = part_path(args.out, index, len(parts))
        lines = header(
            args.sample, states, index, len(parts), len(part), args.first, args.clean_games
        )
        target.write_text("\n".join([*lines, *(str(path) for path in part)]) + "\n")
        written.append({"file": str(target), "games": len(part)})
    print(json.dumps({**counts, "to_play": len(paths), "parts": written}, indent=2))
    return 0
