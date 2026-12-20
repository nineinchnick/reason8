"""What a step of the workflow is, as the step declares it, so that the workflow can ask.

A step names its command, what it reads and writes, and the steps it comes after. A
tracked step is one whose record says what its output was made from: it writes one folder,
the record in it, and gives the fingerprints of its inputs by the names of what it reads,
and, when it has one, what keeps it from being built before its record is compared. The
plan shows the reads and compares the fingerprints with the record, so what it shows is
what it compares.

The steps of ``context rebuild`` write their records themselves (``rebuild.json``). For a
step whose command writes none, the workflow writes ``workflow.json`` in the same shape: it
removes the old record before the command starts and writes the new one only after the
command succeeded, so a step stopped halfway has no record and runs again.

To track a step, write its `Step` in the package that makes the step and list it in
`reason8.workflow.chain`; the workflow code stays as it is.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from reason8.context.rebuild_cache import MARKER, fingerprint, read_record, staged, write_record
from reason8.paths import data_dir
from reason8.workflow import records
from reason8.workflow.records import Action, Decision

if TYPE_CHECKING:
    from reason8.workflow.product import Product

#: The record the workflow writes for a step whose command writes none.
RECORD = "workflow.json"


class NotTheSame(Exception):
    """A changed input that does not count as the same, with what changed."""


class NotCompared(Exception):
    """A changed input that counts as the same only once a comparison says so, with what
    the run does to find out."""


@dataclass(frozen=True)
class PerGames:
    """An amount measured on a number of games."""

    amount: float
    games: int

    def scaled(self, games: int) -> float:
        return self.amount * games / self.games


@dataclass(frozen=True)
class Fixed:
    """An amount that does not grow with the number of games of the sample."""

    amount: float

    def scaled(self, _games: int) -> float:
        return self.amount


@dataclass(frozen=True, kw_only=True)
class Measured:
    """What a run of a step took: the reference its estimates are scaled from."""

    sources: tuple[str, ...]
    minutes: PerGames | Fixed | None = None
    # the processes the measured time had
    processes: int | None = None
    # what the step leaves on disk, and the most it holds at once while it writes
    size_gb: PerGames | Fixed | None = None
    peak_disk_gb: PerGames | Fixed | None = None
    # what the command's own process takes besides its workers
    main_process_gb: float | None = None
    # what it keeps in data/scratch until it is done
    scratch_gb: PerGames | None = None


def _nothing_in_the_way() -> Decision | None:
    return None


def _goes_on(work: Path) -> Decision:
    return Decision(Action.RESUME, f"goes on in {work.name}")


def _nothing_after_record(_decision: Decision, _decisions: Mapping[str, Decision]) -> None:
    return None


def _no_files(_played: pl.DataFrame) -> list[Path]:
    return []


@dataclass(frozen=True, kw_only=True)
class Step:
    name: str
    #: what the plan calls it, its name when left out
    title: str = ""
    #: the arguments of ``reason8`` that make what the step writes, or, for a step the
    #: workflow does not run yet, the commands that do in words
    command: tuple[str, ...] | str
    #: what each input reads, by the input's name
    reads: Mapping[str, tuple[Path | str, ...]]
    #: what the step writes; a tracked step writes one folder, its record in it
    writes: tuple[Path | str, ...]
    #: for each input that is the record of an earlier step, that step's name
    upstream: Mapping[str, str] = field(default_factory=dict)
    #: the steps it comes after without reading their records, such as the untracked
    #: steps, whose output has none
    after: tuple[str, ...] = ()
    #: the fingerprints of the inputs, by the names of `reads`; none while no record says
    #: what the step was made from
    fingerprints: Callable[[], dict[str, str]] | None = None
    #: a refusal or a reason to leave the step out before its record is compared
    in_the_way: Callable[[], Decision | None] = _nothing_in_the_way
    #: what a step that keeps its record does with the unfinished work its work folder
    #: holds, given that folder, once the work's record matches
    on_unfinished_work: Callable[[Path], Decision] = _goes_on
    #: a refusal, given the decision its records made and those of the steps before it,
    #: of a step to be reused, run or resumed
    in_the_way_after_record: Callable[[Decision, Mapping[str, Decision]], str | None] = (
        _nothing_after_record
    )
    #: the files it cannot be built without, given the games of the sample that were
    #: re-simulated; the plan checks them when the step builds
    required_files: Callable[[pl.DataFrame], list[Path]] = _no_files
    #: the folder it writes while it builds, when not its output: it renames it to the
    #: output at the end; the plan checks the disk there, else in the output
    building_in: Path | None = None
    #: a folder it fills while it runs and empties when done; the plan checks the disk
    #: there for `Measured.scratch_gb`
    scratch: Path | None = None
    #: whether the command writes the step's record itself, as ``context rebuild`` does;
    #: the workflow writes the record of any other tracked step around its command
    keeps_record: bool = False
    #: for an input whose fingerprint can change while what the step makes stays the same,
    #: given the recorded and the current fingerprint, why it counts as the same; it
    #: raises `NotTheSame` with what else changed
    still_the_same: Mapping[str, Callable[[str | None, str], str]] = field(default_factory=dict)
    #: the inputs that are the command's arguments, not what it reads: a step whose output
    #: was made with other ones is refused, not rebuilt
    arguments: tuple[str, ...] = ()
    #: what a run of it took, attached by the chain; a step not measured is "unknown"
    measured: Measured = Measured(sources=())
    product: Product | None = None
    reuse_across_code_changes: bool = False

    def __post_init__(self) -> None:
        if not self.title:
            object.__setattr__(self, "title", self.name)
        if self.tracked and isinstance(self.command, str):
            raise ValueError(f"{self.name} is tracked, but its command is words, not arguments")

    @property
    def tracked(self) -> bool:
        return self.fingerprints is not None

    @property
    def output(self) -> Path:
        """The folder a tracked step writes."""
        match self.writes:
            case (Path() as folder,):
                return folder
        raise ValueError(f"{self.name} writes {self.writes}, not one folder")

    @property
    def record(self) -> Path:
        """The record of what its output was made from."""
        return self.output / (MARKER if self.keeps_record else RECORD)

    def recorded_files(self) -> str:
        """The fingerprint of its files, as its record holds it."""
        if self.keeps_record:
            return records.output_files(self.output)
        return output_files(self.output)

    @property
    def work(self) -> Path:
        """The folder it writes while it builds."""
        return self.building_in or self.output

    @property
    def staged(self) -> Path:
        """Where the rebuild builds the output anew while an output of other inputs stays
        (`reason8.context.rebuild_cache.built_in`)."""
        return staged(self.output)

    @property
    def staged_folders(self) -> tuple[Path, ...]:
        """What a staged build writes: a table's work folder beside it, then the folder."""
        if self.building_in is None:
            return (self.staged,)
        return (self.staged.with_name(self.staged.name + ".building"), self.staged)

    @property
    def shown_command(self) -> str:
        if isinstance(self.command, str):
            return self.command
        return shlex.join(["reason8", *self.command])


def fingerprints_of(step: Step) -> dict[str, str]:
    """The fingerprints of `step`'s inputs, which must be the inputs it declares to read."""
    if step.fingerprints is None:
        raise ValueError(f"{step.name} records no inputs")
    found = step.fingerprints()
    if found.keys() != step.reads.keys():
        raise ValueError(
            f"the inputs of {step.name} are {sorted(found)}, "
            f"but it declares to read {sorted(step.reads)}"
        )
    return found


def shown(path: Path | str) -> str:
    """A path as the plan shows it: within the data directory, relative to it."""
    if isinstance(path, str):
        return path
    data = data_dir()
    return str(path.relative_to(data)) if path.is_relative_to(data) else str(path)


def reuse_or_run(step: Step, inputs: dict[str, str]) -> Decision:
    """Whether a step whose record the workflow writes is reused or runs again."""
    record = step.output / RECORD
    if not record.is_file():
        return Decision(Action.RUN, f"no {RECORD} yet")
    try:
        saved = read_record(record)
    except ValueError:
        return Decision(Action.RUN, f"unreadable {RECORD}")
    previous = saved.get("inputs")
    if not isinstance(previous, dict):
        return Decision(Action.RUN, f"no inputs in {RECORD}")
    changed = {
        name for name in inputs.keys() | previous.keys() if previous.get(name) != inputs.get(name)
    }
    reuse_code = changed == {"code"} and step.reuse_across_code_changes
    if changed and not reuse_code:
        return Decision(Action.RUN, f"changed inputs ({', '.join(sorted(changed))})")
    if saved.get("files") != output_files(step.output):
        return Decision(Action.RUN, "missing or changed output files")
    reason = "code changed, reuse explicitly allowed" if reuse_code else "its record matches"
    return Decision(Action.REUSE, reason)


def forget(output: Path) -> None:
    """Removes the record before the command starts, so a stop halfway leaves none."""
    (output / RECORD).unlink(missing_ok=True)


def remember(output: Path, inputs: dict[str, str]) -> None:
    """Writes the record after the command succeeded: the inputs taken before it started,
    and the files it left. The record is renamed into place, so it is never half written."""
    write_record(output / RECORD, {"inputs": inputs, "files": output_files(output)})


def output_files(directory: Path) -> str:
    """The names, sizes and times of a step's files, its record left out."""
    record = directory / RECORD
    paths = (path for path in directory.rglob("*") if path.is_file() and path != record)
    return fingerprint(paths, base=directory)
