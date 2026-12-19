"""What a step of the workflow is, as the step declares it, so that the workflow can ask.

A step names its command, what it reads and writes, and the steps it comes after. A
tracked step is one whose record says what its output was made from: it writes one folder,
the record in it, and gives the fingerprints of its inputs by the names of what it reads,
and, when it has one, what keeps it from being built before its record is compared. The
plan shows the reads and compares the fingerprints with the record, so what it shows is
what it compares.

To track a step, write its `Step` in the package that makes the step and list it in
`reason8.workflow.chain`; the workflow code stays as it is.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from reason8.paths import data_dir
from reason8.workflow.records import Decision


@dataclass(frozen=True)
class PerGames:
    """An amount measured on a number of games."""

    amount: float
    games: int

    def scaled(self, games: int) -> float:
        return self.amount * games / self.games


@dataclass(frozen=True, kw_only=True)
class Measured:
    """What a run of a step took: the reference its estimates are scaled from."""

    sources: tuple[str, ...]
    minutes: PerGames | None = None
    # the processes the measured time had
    processes: int | None = None
    # what the step leaves on disk, and the most it holds at once while it writes
    size_gb: PerGames | None = None
    peak_disk_gb: PerGames | None = None
    # what the command's own process takes besides its workers
    main_process_gb: float | None = None
    # what it keeps in data/scratch until it is done
    scratch_gb: PerGames | None = None


def _nothing_in_the_way() -> Decision | None:
    return None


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
    #: the steps whose output it reads, before it in the chain
    after: tuple[str, ...] = ()
    #: the fingerprints of the inputs, by the names of `reads`; none while no record says
    #: what the step was made from
    fingerprints: Callable[[], dict[str, str]] | None = None
    #: a refusal or a reason to leave the step out before its record is compared
    in_the_way: Callable[[], Decision | None] = _nothing_in_the_way
    #: whether the command writes the step's record itself, as ``context rebuild`` does
    keeps_record: bool = False
    #: what a run of it took, attached by the chain; a step not measured is "unknown"
    measured: Measured = Measured(sources=())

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
