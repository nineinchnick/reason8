"""What ``reason8 context rebuild`` would do with each of its steps, read without writing.

The rules are those of `reason8.context.rebuild_cache.complete` and the chunk checks of
`reason8.context.rebuild`, which create a step's work folder and record when they start
it; here the same records are only compared. A step the rebuild would stop at is refused:
its inputs changed while its output or unfinished work is still in the way.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from reason8.context.rebuild_cache import MARKER, check_chunk, fingerprint, read_record
from reason8.policy.samples import WRITING


class Action(enum.Enum):
    REUSE = "reuse"
    RUN = "run"
    RESUME = "resume"
    REFUSE = "refuse"
    NOT_TRACKED = "not tracked yet"
    LEFT_OUT = "left out"


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str

    @property
    def builds(self) -> bool:
        """Whether the step is built: now, or once what is in its way is moved aside."""
        return self.action in (Action.RUN, Action.RESUME, Action.REFUSE)


def decide(step: str, output: Path, inputs: dict[str, str]) -> Decision:
    """What the rebuild does with `step`, written to `output`, given the `inputs` it would
    record now."""
    table = _is_table(step)
    work = _work_dir(step, output)
    for path in (output, work):
        if path.exists() and not path.is_dir():
            return Decision(Action.REFUSE, f"{path} is a file, where a folder belongs")
    if not _has_files(output):
        if not _has_files(work):
            return Decision(Action.RUN, "not built")
        if problem := _inputs_problem(work, inputs):
            return Decision(Action.REFUSE, f"leftover {work.name}: {problem}")
        return _resume(step, work)
    if problem := _inputs_problem(output, inputs):
        return Decision(Action.REFUSE, problem)
    saved = read_record(output / MARKER)
    if "files" not in saved:
        if table or (output / "manifest.json").exists():
            return Decision(Action.REFUSE, "missing completion record")
        return _resume(step, output)
    if saved["files"] != output_files(output):
        return Decision(Action.REFUSE, "missing or changed output files")
    return Decision(Action.REUSE, "its record matches")


def after_rerun(step: str, output: Path, upstream: str) -> Decision:
    """A step whose input `upstream` is to be built again: its record names the earlier
    `upstream`, so whatever is left of it no longer matches."""
    for found in (output, _work_dir(step, output)):
        if found.exists() and not found.is_dir():
            return Decision(Action.REFUSE, f"{found} is a file, where a folder belongs")
        if _has_files(found):
            return Decision(
                Action.REFUSE,
                f"{found.name} was made from the earlier {upstream}: move it aside",
            )
    return Decision(Action.RUN, f"after the {upstream}")


def output_files(directory: Path) -> str:
    """The fingerprint the rebuild records of a finished step's files
    (`reason8.context.rebuild_cache.finish`): their names, sizes and times."""
    paths = (path for path in directory.rglob("*") if path.is_file() and path != directory / MARKER)
    return fingerprint(paths, base=directory)


def _is_table(step: str) -> bool:
    # Table builders rename their whole work folder; sample builders publish one chunk at a
    # time in the final folder.
    return not step.endswith("samples")


def _work_dir(step: str, output: Path) -> Path:
    return output.with_name(output.name + ".building") if _is_table(step) else output


def _resume(step: str, work: Path) -> Decision:
    if step == "decisions":
        # the decision table checks each part against its own record when it goes on
        parts = len(list(work.glob("parts/part-*.json")))
        return Decision(Action.RESUME, f"goes on from {parts} parts in {work.name}")
    chunks = _finished_chunks(step, work)
    for chunk in chunks:
        try:
            check_chunk(chunk)
        except ValueError:
            return Decision(Action.REFUSE, f"incomplete or changed chunk {chunk.name}")
        if step == "army" and (problem := _army_chunk_problem(chunk)):
            return Decision(Action.REFUSE, f"army chunk {chunk.name}: {problem}")
    return Decision(Action.RESUME, f"goes on from {len(chunks)} finished chunks in {work.name}")


def _finished_chunks(step: str, work: Path) -> list[Path]:
    match step:
        case "policy":
            found = work.glob("parts/part-*")
            return sorted(path for path in found if not path.name.endswith(".tmp"))
        case "army":
            return sorted(path for path in work.glob("parts/*") if not path.name.endswith(".tmp"))
        case "policy samples" | "army samples":
            return sorted(path for path in work.glob("*/part-*") if not path.name.endswith(WRITING))
    raise ValueError(f"no rebuild step {step!r} with chunks")


def _army_chunk_problem(chunk: Path) -> str | None:
    """What the rebuild finds wrong with a finished chunk of the army table: games that
    failed in it, or a file it cannot read the schema of."""
    try:
        failed = json.loads((chunk / "failed.json").read_text())
    except FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError:
        return "missing or invalid failed.json"
    if failed != []:
        return "games failed in it"
    for path in sorted(chunk.glob("*.parquet")):
        try:
            pl.read_parquet_schema(path)
        except (OSError, pl.exceptions.PolarsError) as error:
            return f"unreadable {path.name} ({type(error).__name__})"
    return None


def _inputs_problem(directory: Path, inputs: dict[str, str]) -> str | None:
    try:
        saved = read_record(directory / MARKER)
    except ValueError:
        return f"missing or invalid {MARKER}"
    previous = saved.get("inputs")
    if previous == inputs:
        return None
    if not isinstance(previous, dict):
        return "missing rebuild inputs"
    changed = sorted(
        name for name in inputs.keys() | previous.keys() if previous.get(name) != inputs.get(name)
    )
    return f"changed rebuild inputs ({', '.join(changed)})"


def _has_files(directory: Path) -> bool:
    return directory.is_dir() and any(directory.iterdir())
