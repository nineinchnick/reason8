"""What ``reason8 context rebuild`` would do with each of its steps, read without writing.

The rules are those of `reason8.context.rebuild_cache.complete` and the chunk checks of
`reason8.context.rebuild`, which create a step's work folder and record when they start
it; here the same records are only compared. A step the rebuild would stop at is refused:
its inputs changed while its output or unfinished work is still in the way.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from reason8.context.rebuild_cache import (
    MARKER,
    built_in,
    check_chunk,
    check_finished,
    fingerprint,
    read_record,
)

if TYPE_CHECKING:
    from reason8.workflow.steps import Step


class Action(enum.Enum):
    REUSE = "reuse"
    RUN = "run"
    RESUME = "resume"
    REFUSE = "refuse"
    #: only a change that counts as the same: the run writes the record anew, builds nothing
    RENEW = "renew"
    #: only its code changed: the run builds a few games with it, and renews the record
    #: when they come out as stored, or builds the step again (`reason8.workflow.comparison`)
    COMPARE = "compare"
    NOT_TRACKED = "not tracked yet"
    LEFT_OUT = "left out"


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str

    @property
    def builds(self) -> bool:
        """Whether the step is built: now, or once what is in its way is moved aside."""
        # a comparison may end in a build: the plan counts its time and disk
        return self.action in (Action.RUN, Action.RESUME, Action.REFUSE, Action.COMPARE)


def decide(step: Step, inputs: dict[str, str]) -> Decision:
    """What the rebuild does with `step` given the `inputs` it would record now."""
    output, work = step.output, step.work
    for path in (output, work, *step.staged_folders):
        if path.exists() and not path.is_dir():
            return Decision(Action.REFUSE, f"{path} is a file, where a folder belongs")
    if output.is_symlink() and not output.exists():
        return Decision(Action.REFUSE, f"a link to {output.readlink()}, which is missing")
    problem = _inputs_problem(output, inputs) if _has_files(output) else None
    if problem is not None:
        changed = _changed(output, inputs)
        if changed is None or set(changed) & set(step.arguments):
            return Decision(Action.REFUSE, problem)
    # the folder the rebuild with --replace builds in, chosen the same way
    target = built_in(output, inputs, replace=step.keeps_record)
    if target == output:
        return _judge(step, output, work, inputs)
    found = _judge(step, target, step.staged_folders[0], inputs)
    lead = f"{problem}: " if problem is not None else ""
    match found.action:
        case Action.REUSE:
            check = _finished_problem(target)
            if check is not None:
                return Decision(Action.REFUSE, f"{_staged_name(step)}: {check}")
            if problem is None:
                # a swap stopped between its renames
                return Decision(
                    Action.RESUME, f"puts the complete {_staged_name(step)} in its place"
                )
            return Decision(Action.RESUME, f"{lead}{replaces(step)}; it is built")
        case Action.RUN:
            return Decision(Action.RUN, f"{lead}{replaces(step)}" if lead else found.reason)
        case Action.RESUME:
            return Decision(Action.RESUME, f"{lead}{found.reason}, {replaces(step)}")
        case Action.REFUSE:
            return Decision(Action.REFUSE, f"{_staged_name(step)}: {found.reason}")
        case Action.RENEW | Action.COMPARE | Action.NOT_TRACKED | Action.LEFT_OUT:
            raise ValueError(f"{step.name}: no staged build is judged {found.action.value}")


def after_rerun(step: Step, upstream: str) -> Decision:
    """A step whose input `upstream` is to be built again: its record names the earlier
    `upstream`, so whatever is left of it no longer matches."""
    for found in (step.output, step.work, *step.staged_folders):
        if found.exists() and not found.is_dir():
            return Decision(Action.REFUSE, f"{found} is a file, where a folder belongs")
    if _has_files(step.output):
        if _changed(step.output, {}) is None:
            # the rebuild replaces only an output it knows the inputs of
            return Decision(Action.REFUSE, f"{step.output.name}: missing or invalid {MARKER}")
        used, reason = step.staged_folders, f"after the {upstream}: {replaces(step)}"
    elif any(path.exists() for path in step.staged_folders):
        used, reason = step.staged_folders, f"after the {upstream}"
    else:
        used, reason = (step.work,), f"after the {upstream}"
    for found in used:
        if found != step.output and _has_files(found):
            return Decision(
                Action.REFUSE,
                f"{found.name} was made from the earlier {upstream}: move it aside",
            )
    return Decision(Action.RUN, reason)


def replaces(step: Step) -> str:
    return (
        f"builds in {_staged_name(step)} and puts it in the place of the old "
        f"{step.output.name} once complete. Nothing may read the old folder then: the run "
        "cannot see a training that does"
    )


def _judge(step: Step, folder: Path, work: Path, inputs: dict[str, str]) -> Decision:
    """What the rebuild does with `folder` it builds in, and `work`, where a table is made
    before it is renamed to `folder` (`reason8.context.rebuild_cache.complete`)."""
    if not _has_files(folder):
        if not _has_files(work):
            return Decision(Action.RUN, "not built")
        if problem := _inputs_problem(work, inputs):
            return Decision(Action.REFUSE, f"leftover {work.name}: {problem}")
        return step.on_unfinished_work(work)
    if problem := _inputs_problem(folder, inputs):
        return Decision(Action.REFUSE, problem)
    saved = read_record(folder / MARKER)
    if "files" not in saved:
        # a step built in its output publishes it one chunk at a time
        if step.building_in is not None or (folder / "manifest.json").exists():
            return Decision(Action.REFUSE, "missing completion record")
        return step.on_unfinished_work(folder)
    if saved["files"] != output_files(folder):
        return Decision(Action.REFUSE, "missing or changed output files")
    return Decision(Action.REUSE, "its record matches")


def _finished_problem(folder: Path) -> str | None:
    try:
        check_finished(folder)
    except ValueError as error:
        return str(error)
    return None


def _staged_name(step: Step) -> str:
    # in full where a link of the output leads to another folder
    if step.staged.is_relative_to(step.output.parent):
        return step.staged.relative_to(step.output.parent).as_posix()
    return str(step.staged)


def output_files(directory: Path) -> str:
    """The fingerprint the rebuild records of a finished step's files
    (`reason8.context.rebuild_cache.finish`): their names, sizes and times."""
    paths = (path for path in directory.rglob("*") if path.is_file() and path != directory / MARKER)
    return fingerprint(paths, base=directory)


def chunks_go_on(
    work: Path, chunks: list[Path], problem: Callable[[Path], str | None] = lambda _chunk: None
) -> Decision:
    """A step that goes on from the finished `chunks` in `work`, unless one is incomplete,
    changed, or has the `problem`, in words, the rebuild finds in a chunk of the step."""
    for chunk in chunks:
        try:
            check_chunk(chunk)
        except ValueError:
            return Decision(Action.REFUSE, f"incomplete or changed chunk {chunk.name}")
        if found := problem(chunk):
            return Decision(Action.REFUSE, found)
    return Decision(Action.RESUME, f"goes on from {len(chunks)} finished chunks in {work.name}")


def _inputs_problem(directory: Path, inputs: dict[str, str]) -> str | None:
    try:
        saved = read_record(directory / MARKER)
    except ValueError:
        return f"missing or invalid {MARKER}"
    if saved.get("inputs") == inputs:
        return None
    if (changed := _changed(directory, inputs)) is None:
        return "missing rebuild inputs"
    return f"changed rebuild inputs ({', '.join(changed)})"


def _changed(directory: Path, inputs: dict[str, str]) -> list[str] | None:
    """The inputs whose fingerprints differ from those the record in `directory` holds;
    None when it holds none."""
    try:
        previous = read_record(directory / MARKER).get("inputs")
    except ValueError:
        return None
    if not isinstance(previous, dict):
        return None
    return sorted(
        name for name in inputs.keys() | previous.keys() if previous.get(name) != inputs.get(name)
    )


def _has_files(directory: Path) -> bool:
    return directory.is_dir() and any(directory.iterdir())
