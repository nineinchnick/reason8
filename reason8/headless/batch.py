"""Play many replays in spring-headless, several engines at once, and keep their state.

    uv run reason8 headless batch --data-dir data/bar --out-dir data/state \\
        --jobs 4 --max-frame 21600 REPLAY.sdfz ...
    uv run reason8 headless batch --data-dir data/bar --out-dir data/state --list FILE

A list file holds one replay path per line; empty lines and lines starting with ``#`` are
skipped, so a list can say where it came from (`reason8 headless list` writes one).

For every replay it fetches what the replay needs (`reason8 headless setup`), plays it
with the state export widget (`reason8 headless run`) and writes the state to
<out-dir>/date=<date>/<replay name>.jsonl.gz, in the date partition of the replay
(`reason8.paths`), with its Parquet tables next to it (`reason8 headless tables`). A
replay whose state file is already there is not played again (only converted, when its
tables are missing), nor one whose tables are there without it (a trial deletes the state
files once their tables are checked), so the command can be repeated after a failure.
Content is fetched one replay at a time, because the downloads share one pool; the engines
run --jobs at once. An engine needs 5 to 6 GB of RAM (docs/research/state-extraction.md).

Prints one JSON object per replay as it finishes. A run that fails, times out or desyncs
writes no state file, and the exit code is then non-zero.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from queue import SimpleQueue

from reason8.headless import run as headless_run
from reason8.headless import setup, tables
from reason8.headless.state import STATE_SUFFIX, StateFormatError, state_path
from reason8.paths import require_partitioned
from reason8.replays import sdfz


def fetch_content(data_dir: Path, replay: Path) -> list[str]:
    """Fetch the engine, game version and map of a replay; the names that failed."""
    header = sdfz.read_header(replay)
    setup.install_engine(data_dir, header.engine_tag)
    index = setup.load_index(data_dir)
    failed = []
    for kind, name in (("game", header.game), ("map", header.map)):
        if not setup.fetch(data_dir, kind, name, index)["ok"]:
            failed.append(name)
    return failed


@dataclass(frozen=True, kw_only=True)
class PlayOptions:
    """How the replays of a batch are played; the same for every replay."""

    #: The content dir: engine/ pool/ packages/ maps/ (`reason8 headless setup`).
    data_dir: Path
    #: Stop at this frame (0: play the whole game).
    max_frame: int = 0
    snapshot_seconds: float = 5
    #: Kill the engine after this many seconds.
    timeout: float = 3600
    #: Engine settings in override order. The last value for a key wins.
    settings: tuple[tuple[str, str], ...] = ()


def play(replay: Path, target: Path, options: PlayOptions) -> dict:
    """Play one replay and write its state and tables to `target`; the result of
    `headless_run.play()`, with ``ok`` when the game was played to its end without a desync."""
    with tempfile.TemporaryDirectory(prefix="state-", dir=target.parent) as scratch:
        plain = Path(scratch) / "state.jsonl"
        request = headless_run.prepare(
            replay,
            data_dir=options.data_dir,
            threads=1,
            snapshots=True,
            snapshot_seconds=options.snapshot_seconds,
            max_frame=options.max_frame,
            timeout=options.timeout,
            out=plain,
            overrides=options.settings,
        )
        result = headless_run.play(request)
        result["ok"] = (
            result["exit_code"] == 0
            and not result["timed_out"]
            and not result["desyncs"]
            and not result.get("missing_state")
            and not result.get("export_errors")
            and plain.is_file()
        )
        if result["ok"]:
            partial = target.with_name(target.name + ".part")
            # no file name or time in the gzip header: the same state gives the same bytes
            with (
                plain.open("rb") as source,
                partial.open("wb") as raw,
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed,
            ):
                shutil.copyfileobj(source, packed)
            partial.rename(target)
            result["tables"] = tables.convert(target)["bytes"]
        result["state_file"] = str(target) if result["ok"] else None
    return result


def read_list(path: Path) -> list[Path]:
    """The replay paths of a list file: one per line, without empty lines and ``#`` comments."""
    lines = (line.strip() for line in path.read_text().splitlines())
    return [Path(line) for line in lines if line and not line.startswith("#")]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("replays", nargs="*", type=Path)
    parser.add_argument(
        "--list", type=Path, help="file with one replay path per line (# starts a comment)"
    )
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4, help="engines at once")
    parser.add_argument(
        "--max-frame", type=int, default=0, help="stop at this frame (0: play the whole game)"
    )
    parser.add_argument("--snapshot-seconds", type=float, default=5)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="engine setting"
    )
    parser.add_argument(
        "--no-fetch", action="store_true", help="do not download missing engines, games or maps"
    )


def run(args: argparse.Namespace) -> int:
    args.data_dir = args.data_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    require_partitioned(args.out_dir, "*" + STATE_SUFFIX)
    replays = list(args.replays)
    if args.list:
        replays += read_list(args.list)
    options = PlayOptions(
        data_dir=args.data_dir,
        max_frame=args.max_frame,
        snapshot_seconds=args.snapshot_seconds,
        timeout=args.timeout,
        settings=headless_run.parse_settings(args.set),
    )

    # Keep reporting completed games while the next download blocks.
    finished: SimpleQueue[tuple[Path, Future | dict] | None] = SimpleQueue()
    ok = True
    with ThreadPoolExecutor(max_workers=1) as producer:
        submission = producer.submit(_submit_replays, args, replays, options, finished)
        submission.add_done_callback(lambda _: finished.put(None))
        while (item := finished.get()) is not None:
            replay, outcome = item
            try:
                result = outcome.result() if isinstance(outcome, Future) else outcome
            except (Exception, SystemExit) as error:
                result = {
                    "target": replay.name,
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                }
            if not result["ok"]:
                ok = False
            print(json.dumps(result), flush=True)
        submission.result()
    return 0 if ok else 1


def _submit_replays(
    args: argparse.Namespace,
    replays: list[Path],
    options: PlayOptions,
    finished: SimpleQueue[tuple[Path, Future | dict] | None],
) -> None:
    def report(replay: Path, future: Future) -> None:
        finished.put((replay, future))

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for replay in replays:
            target = state_path(args.out_dir, replay)
            if target.exists() or tables.converted(target):
                needs_tables = target.exists() and not tables.converted(target)
                if needs_tables:
                    try:
                        tables.convert(target)
                    except StateFormatError as error:
                        finished.put(
                            (replay, {"target": replay.name, "ok": False, "error": str(error)})
                        )
                        continue
                finished.put(
                    (
                        replay,
                        {
                            "target": replay.name,
                            "ok": True,
                            "skipped": True,
                            "converted": needs_tables,
                        },
                    )
                )
                continue
            failed = [] if args.no_fetch else fetch_content(args.data_dir, replay)
            if failed:
                finished.put((replay, {"target": replay.name, "ok": False, "missing": failed}))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            future = pool.submit(play, replay.resolve(), target, options)
            future.add_done_callback(partial(report, replay))
