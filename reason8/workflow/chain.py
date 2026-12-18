"""The chain from the clean, re-simulated games to the bot folder, as data.

Each step names the command that makes it, what it reads and writes, the steps it comes
after and what a measured run of it took. The first five are the steps of
``reason8 context rebuild``, whose ``rebuild.json`` records say what each was made from,
after clean games, whose record the workflow writes (`reason8.workflow.tracked`); nothing
records the inputs of the later steps yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reason8.paths import data_dir

#: The steps of `reason8.context.rebuild`, in the order it runs them.
REBUILD_STEPS = ("decisions", "policy", "policy samples", "army", "army samples")
#: The steps `context rebuild --only policy` runs.
POLICY_STEPS = ("decisions", "policy", "policy samples")

_FULL_REBUILD = "the rebuild of 2,986 games, docs/research/tables-of-format-8.md"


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


@dataclass(frozen=True, kw_only=True)
class Step:
    name: str
    title: str
    command: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    after: tuple[str, ...] = ()
    # whether a record says what the step was made from
    tracked: bool = False
    measured: Measured | None = None


MEASURED = {
    # It checks every game of its table, not only the sample's, and writes a new table
    # beside the old one before it replaces it.
    "clean games": Measured(
        sources=("disk: the clean games table of 42,904 games on 2026-12-18",),
        size_gb=Fixed(0.003),
    ),
    "decisions": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(26, 2986),
        processes=5,
        size_gb=PerGames(2.2, 2986),
    ),
    # The size and the peak come from the 5,520 games built on 2026-12-18: the table's parts
    # stay on disk while its split files are written.
    "policy": Measured(
        sources=(_FULL_REBUILD, "disk: the policy table of 5,520 games on 2026-12-18"),
        minutes=PerGames(15, 2986),
        processes=6,
        size_gb=PerGames(31, 5520),
        peak_disk_gb=PerGames(58, 5520),
    ),
    # Sample steps publish one chunk at a time in the final folder, so they hold no copy;
    # the policy samples keep their saved steps (0.5 GB) in data/scratch until they are done.
    "policy samples": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(44, 2986),
        processes=6,
        size_gb=PerGames(81, 2986),
        peak_disk_gb=PerGames(81, 2986),
        main_process_gb=4.7,
        scratch_gb=PerGames(0.5, 2986),
    ),
    "army": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(72, 2986),
        processes=6,
        size_gb=PerGames(5.7, 2986),
        main_process_gb=3.2,
    ),
    "army samples": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(146, 2986),
        processes=4,
        size_gb=PerGames(22, 2986),
        peak_disk_gb=PerGames(22, 2986),
    ),
}


def chain(outputs: dict[str, Path], *, sample: Path, states: Path, inputs: Path) -> list[Step]:
    """The steps in the order they run. `outputs` holds the folders of the rebuild's steps
    (`reason8.context.rebuild.names`), `sample` the games, `states` their state tables and
    `inputs` the definition of the inputs and answers."""
    data = data_dir()

    def shown(path: Path) -> str:
        return str(path.relative_to(data)) if path.is_relative_to(data) else str(path)

    clean = shown(data / "datasets" / "clean_games")
    models = shown(data / "models")
    tables = {name: shown(path) for name, path in outputs.items()}
    return [
        Step(
            name="clean games",
            title="clean games",
            command="reason8 clean-games --state-only",
            reads=(shown(states), "answering/unit_classes.parquet", clean),
            writes=(clean,),
            tracked=True,
            measured=MEASURED["clean games"],
        ),
        Step(
            name="decisions",
            title="decision table",
            command="reason8 context rebuild",
            reads=(shown(sample), shown(states), "tables", "datasets/openings_v2", shown(inputs)),
            writes=(tables["decisions"],),
            after=("clean games",),
            tracked=True,
            measured=MEASURED["decisions"],
        ),
        Step(
            name="policy",
            title="policy table",
            command="reason8 context rebuild",
            reads=(tables["decisions"], shown(states), "bar/maps"),
            writes=(tables["policy"],),
            after=("decisions",),
            tracked=True,
            measured=MEASURED["policy"],
        ),
        Step(
            name="policy samples",
            title="policy samples",
            command="reason8 context rebuild",
            reads=(tables["decisions"], tables["policy"], clean, shown(inputs)),
            writes=(tables["policy samples"],),
            after=("policy",),
            tracked=True,
            measured=MEASURED["policy samples"],
        ),
        Step(
            name="army",
            title="army table",
            command="reason8 context rebuild",
            reads=(tables["policy"], clean, shown(states), "answering/unit_classes.parquet"),
            writes=(tables["army"],),
            after=("policy",),
            tracked=True,
            measured=MEASURED["army"],
        ),
        Step(
            name="army samples",
            title="army samples",
            command="reason8 context rebuild",
            reads=(tables["army"], tables["decisions"], clean),
            writes=(tables["army samples"],),
            after=("army",),
            tracked=True,
            measured=MEASURED["army samples"],
        ),
        Step(
            name="builders' trainings",
            title="builders' trainings",
            command="reason8 policy train, then policy train --init-from (stage 2)",
            reads=(tables["policy samples"],),
            writes=(f"{models}/<name>.pt",),
            after=("policy samples",),
        ),
        Step(
            name="army trainings",
            title="army trainings",
            command="tools.army_general_data, tools.army_general_train pack and fit; "
            "tools.learned_retreat_data, tools.learned_retreat_train",
            reads=(tables["policy"], clean, shown(states)),
            writes=(f"{models}/army_general_<name>/",),
            after=("policy",),
        ),
        Step(
            name="health report",
            title="health report",
            command="no command yet",
            reads=(f"{models}/<name>.pt", f"{models}/army_general_<name>/"),
            writes=(),
            after=("builders' trainings", "army trainings"),
        ),
        Step(
            name="exports",
            title="exports and test vectors",
            command="reason8 policy export, policy vectors --model; tools.export_army_general; "
            "reason8 bot export-reactions, export-factory-counts, export-next-order",
            reads=(
                f"{models}/<name>.pt",
                tables["policy samples"],
                f"{models}/army_general_<name>/",
                tables["decisions"],
                "reactions/idle.parquet",
                "datasets/openings_v2",
            ),
            writes=(
                f"{models}/<name>.r8onnx",
                f"{models}/<name>.vectors.json",
                "tests/models/*_vectors.json",
                f"{models}/army_general_<name>/ (general.onnx, vectors.json)",
                "ai/Reason8/*.json",
            ),
            after=("builders' trainings", "army trainings"),
        ),
        Step(
            name="bot build",
            title="bot build",
            command="reason8 bot build",
            reads=(f"{models}/<name>.r8onnx", "ai/Reason8", "ai/native", "bar"),
            writes=("<engine copy>/AI/Skirmish/Reason8/",),
            after=("exports",),
        ),
    ]
