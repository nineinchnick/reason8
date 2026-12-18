"""The sample folders a training or a scoring reads as one set."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SampleSet:
    """Sample folders written by `reason8.policy.samples.prepare`, read in the order given."""

    folders: tuple[Path, ...]
    manifest: Mapping[str, Any]

    @property
    def name(self) -> str:
        return ", ".join(folder.name for folder in self.folders)

    def parts(self, split: str) -> list[Path]:
        return [part for folder in self.folders for part in parts_of(folder, split)]


def open_set(folders: Path | Sequence[Path]) -> SampleSet:
    folders = (folders,) if isinstance(folders, Path) else tuple(folders)
    if not folders:
        raise ValueError("no sample folders given")
    manifest = json.loads((folders[0] / "manifest.json").read_text())
    return SampleSet(folders=folders, manifest=manifest)


def parts_of(directory: Path, split: str) -> list[Path]:
    return sorted(path for path in (directory / split).iterdir() if path.is_dir())
