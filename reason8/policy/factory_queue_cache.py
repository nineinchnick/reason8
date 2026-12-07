"""Put the factory orders' targets into samples written without them.

Usage::

    uv run reason8 policy factory-queue      # policy_samples_v4 -> policy_samples_v6

`prepare` writes the targets of `reason8.policy.factory_queue` with every sample (format
``reason8.policy-samples/4``). Samples of format 3 hold every other array already; writing
them all again takes about an hour and 80 GB, where the two new arrays take a few hundred
megabytes. `add_targets` makes a new cache from one of format 3 instead: each chunk's
arrays are hard links to the old ones (the mask, which `prepare` writes again in place when
it resumes, a copy), and its ``orders_quantity`` and ``orders_repeat`` are made from the
policy table and the replay tables as `prepare` makes them. A sample is found again by its
game, player and step; its step's frame and answer must be those the samples hold, or the
chunk fails.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context.table import PLAYER
from reason8.models.ngram import UNKNOWN
from reason8.openings.dataset import _code_version
from reason8.policy import factory_queue, samples
from reason8.replays import tables as replay_tables

SOURCE_FORMAT = "reason8.policy-samples/3"
#: The samples it writes: those of format 4, with the factory orders' targets and without
#: the factory visits of format 5 (which need samples of moments without a step).
FORMAT = "reason8.policy-samples/4"
#: The folder it writes them to by default.
NAME = "policy_samples_v6"
#: The arrays a chunk gets: the ones `add_targets` makes.
MADE = ("orders_quantity", "orders_repeat")
#: Arrays copied, not linked: `samples.renumber_masks` writes the mask again in place.
COPIED = ("mask.npy",)
ORDER_COLUMNS = [
    *PLAYER,
    "decision_index",
    "frame",
    "kind",
    "answer",
    "unit",
    "count",
    "builder_id",
    "batch_index",
    "in_batch",
]


def chunk_arrays(
    chunk: Path, policy_dir: Path, answers: list[str], source: replay_tables.Source
) -> dict[str, np.ndarray]:
    """The arrays of `MADE` for the samples of the chunk folder `chunk` (of a split's
    folder) of a cache, from the policy table `policy_dir` and the replay tables
    `source`."""
    split = chunk.parent.name
    match_ids = np.load(chunk / "match_id.npy")
    slots = np.load(chunk / "player_slot.npy")
    steps = np.load(chunk / "step_idx.npy")
    frames = np.load(chunk / "frame.npy")
    what = np.load(chunk / "what.npy")
    orders_what = np.load(chunk / "orders_what.npy")
    games = np.unique(match_ids).tolist()
    orders = (
        pl.scan_parquet(policy_dir / f"{split}.parquet")
        .filter(pl.col("match_id").is_in(games), pl.col("builder_index") == 0)
        .select(ORDER_COLUMNS)
        .collect()
    )
    orders = factory_queue.chunk_targets(orders, policy_dir, split, source)
    starts = factory_queue.step_starts(orders)
    orders = orders.sort(*PLAYER, "decision_index")
    answer_index = {answer: position for position, answer in enumerate(answers)}
    unknown = answer_index[UNKNOWN]
    count = match_ids.shape[0]
    quantity = np.full((count, samples.SEQUENCE), factory_queue.NONE, np.int8)
    repeat = np.full((count, samples.SEQUENCE), factory_queue.NONE, np.int8)
    order_of = {
        (match_id, slot, step): decision
        for match_id, slot, decision, step in starts.select(
            *PLAYER, "decision_index", "step_idx"
        ).iter_rows()
    }
    by_game = {
        match_id[0]: game.to_dicts()
        for match_id, game in orders.group_by("match_id", maintain_order=True)
    }
    position: dict[int, dict[tuple[int, int], int]] = {
        match_id: {(row["player_slot"], row["decision_index"]): k for k, row in enumerate(rows)}
        for match_id, rows in by_game.items()
    }
    for sample in range(count):
        match_id, slot, step = int(match_ids[sample]), int(slots[sample]), int(steps[sample])
        decision = order_of.get((match_id, slot, step))
        start = None if decision is None else position[match_id].get((slot, decision))
        if start is None:
            raise RuntimeError(f"{chunk}: sample {sample} has no step in the policy table")
        rows = by_game[match_id]
        first = rows[start]
        if (
            first["frame"] != frames[sample]
            or answer_index.get(first["answer"], unknown) != (what[sample])
        ):
            raise RuntimeError(f"{chunk}: sample {sample} is not the step the table has there")
        for place, index in enumerate(samples.batch_rows(rows, start)):
            row = rows[index]
            if answer_index.get(row["answer"], unknown) != orders_what[sample, place]:
                raise RuntimeError(f"{chunk}: sample {sample} has other orders than the table")
            quantity[sample, place] = row["quantity"]
            repeat[sample, place] = row["repeat"]
    return {"orders_quantity": quantity, "orders_repeat": repeat}


def add_chunk(
    chunk: Path, out: Path, policy_dir: Path, answers: list[str], source: replay_tables.Source
) -> dict[str, Any]:
    """Write the chunk `chunk` of a cache to `out` with the arrays of `MADE`: the others
    linked (`COPIED` copied); the chunk's name, samples and seconds."""
    started = time.monotonic()
    made = chunk_arrays(chunk, policy_dir, answers, source)
    writing = out.with_name(out.name + samples.WRITING)
    shutil.rmtree(writing, ignore_errors=True)
    writing.mkdir(parents=True)
    for path in sorted(chunk.glob("*.npy")):
        if path.stem in MADE:
            continue
        if path.name in COPIED:
            shutil.copy2(path, writing / path.name)
        else:
            os.link(path, writing / path.name)
    for name, array in made.items():
        with open(writing / f"{name}.npy", "wb") as file:
            np.save(file, array)
            file.flush()
            os.fsync(file.fileno())
    samples._flush_folder(writing)
    shutil.rmtree(out, ignore_errors=True)
    writing.rename(out)
    samples._flush_folder(out.parent)
    return {
        "part": chunk.name,
        "samples": int(made["orders_quantity"].shape[0]),
        "seconds": time.monotonic() - started,
    }


def complete(directory: Path) -> bool:
    return samples.complete(directory) and all(
        (directory / f"{name}.npy").is_file() for name in MADE
    )


def add_targets(
    source_dir: Path,
    out: Path,
    policy_dir: Path,
    replay_dir: Path | None = None,
    workers: int = 3,
    splits: tuple[str, ...] = ("train", "validation", "test"),
    limit: int | None = None,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Write the cache `out`: the samples of `source_dir` (format 3) with the factory
    orders' targets, made from the policy table `policy_dir` (the one the samples were
    made from) and the replay tables in `replay_dir`, `workers` chunks at a time. Chunks
    already complete in `out` are kept, so a run that stopped is resumed by running it
    again. With `limit`, only the first `limit` chunks of each of `splits` (a test of the
    targets) and no manifest of the whole."""
    started = time.monotonic()
    manifest = json.loads((source_dir / "manifest.json").read_text())
    if manifest["format"] != SOURCE_FORMAT:
        raise SystemExit(f"{source_dir}: samples of {manifest['format']}, not {SOURCE_FORMAT}")
    if manifest["policy_table"] != policy_dir.name:
        raise SystemExit(f"{source_dir} was made from {manifest['policy_table']}")
    if out.resolve() == source_dir.resolve():
        raise SystemExit("the new cache must be another folder: its arrays link the old ones")
    answers = manifest["inputs"]["answers"]
    source = factory_queue.replay_source(policy_dir, replay_dir)
    chunks = [
        chunk
        for split in splits
        if (source_dir / split).is_dir()
        for chunk in sorted(path for path in (source_dir / split).iterdir() if path.is_dir())[
            :limit
        ]
        if samples.complete(chunk)
    ]
    todo = [chunk for chunk in chunks if not complete(out / chunk.parent.name / chunk.name)]
    log(f"{len(chunks)} chunks, {len(chunks) - len(todo)} already done")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [
            pool.submit(
                add_chunk,
                chunk,
                out / chunk.parent.name / chunk.name,
                policy_dir,
                answers,
                source,
            )
            for chunk in todo
        ]
        for future in futures:
            result = future.result()
            log(f"{result['part']}: {result['samples']} samples in {result['seconds']:.0f} s")
    written = {
        "format": FORMAT,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": _code_version(),
        **{
            key: manifest[key]
            for key in ("decision_table", "policy_table", "state", "inputs_and_answers", "trees")
            if key in manifest
        },
        "inputs": manifest["inputs"],
        "settings": {**manifest["settings"], "factory_queue": factory_queue.settings()},
        "samples": {
            split: sum(
                np.load(directory / "what.npy", mmap_mode="r").shape[0]
                for directory in sorted((out / split).iterdir())
                if complete(directory)
            )
            for split in splits
            if (out / split).is_dir()
        },
        "seconds": time.monotonic() - started,
        "source_cache": source_dir.name,
    }
    if limit is None:
        if written["samples"] != {
            split: count for split, count in manifest["samples"].items() if split in splits
        }:
            raise RuntimeError(f"{out}: not every sample of {source_dir} was written")
        (out / "manifest.json").write_text(json.dumps(written, indent=1) + "\n")
    return written
