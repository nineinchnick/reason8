from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path

from reason8.workflow.steps import Measured


@unique
class Stage(StrEnum):
    """Candidate stages and the existing table steps they can read."""

    CLEAN_GAMES = "clean games"
    DECISIONS = "decisions"
    POLICY = "policy"
    SAMPLES = "policy samples"
    BUILDER_STAGE1 = "builder-stage1"
    BUILDER_STAGE2 = "builder-stage2"
    BUILDER_EXPORT = "builder-export"
    ARMY_DATA = "army-data"
    ARMY_PACK = "army-pack"
    ARMY_FIT = "army-fit"
    ARMY_EXPORT = "army-export"
    RETREAT_DATA = "retreat-data"
    ARMY_MODEL = "army-model"
    HEALTH = "health"
    BOT_EXPORTS = "bot-exports"
    BOT = "bot"


@dataclass(frozen=True, kw_only=True)
class Product:
    """One replaceable folder of a candidate build, produced by Python modules."""

    name: Stage
    commands: tuple[tuple[str, ...], ...]
    depends: tuple[Stage, ...]
    required: tuple[str, ...]
    inputs: tuple[Path, ...] = ()
    resume_from: str | None = None
    gpu: bool = False
    measured: Measured = Measured(sources=())

    def __post_init__(self) -> None:
        if not isinstance(self.name, Stage) or not all(
            isinstance(dep, Stage) for dep in self.depends
        ):
            raise TypeError("candidate steps and dependencies must be Stage members")
        if len(set(self.depends)) != len(self.depends):
            raise ValueError(f"{self.name} repeats a dependency")
