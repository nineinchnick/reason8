"""The sample folders a training or a scoring reads as one set.

Games re-simulated after a full rebuild are built as a folder of their own and read
alongside the earlier ones, numbered as they are with what is new appended
(`reason8.policy.samples.extend_numbering`). The looks at idle units are a folder of their
own too (`reason8.policy.samples.LOOK_ROWS`), read beside the folders of every step of the
same games. Several folders are read as one set only when they hold the same kind of
samples, every index of a sample means the same in the folder whose numbering the set
reads with, and each game is in one folder of each kind of rows, in the split its match
id gives it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reason8.openings.dataset import split_of
from reason8.policy import looks, network
from reason8.policy.samples import (
    ALL_ROWS,
    APPENDED_NUMBERINGS,
    CHUNK_SETTINGS,
    LOOK_LEFT,
    LOOK_ROWS,
    LOOK_SETTINGS,
    Inputs,
    check_sample_settings,
    numbering_difference,
)

#: What the folders of a set must agree on besides their numberings: the samples' format,
#: the definition of the inputs and answers, the state the samples were made from and how
#: they were sampled.
SAME_IN_EVERY_FOLDER = ("format", "inputs_and_answers", "state", "settings")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class SampleSet:
    """Sample folders written by `reason8.policy.samples.prepare`, read in the order given,
    with the numberings of the folder `numbered_by` and its `manifest`."""

    folders: tuple[Path, ...]
    numbered_by: Path
    manifest: Mapping[str, Any]

    @property
    def has_looks(self) -> bool:
        """Whether the set holds looks at idle units (`reason8.policy.looks`)."""
        return any(rows_of(folder) == LOOK_ROWS for folder in self.folders)

    @property
    def name(self) -> str:
        return ", ".join(folder.name for folder in self.folders)

    def identity(self) -> list[list[str]]:
        """Each folder with a hash of its manifest, for telling whether a training stopped
        on these samples."""
        return [[str(folder.resolve()), _manifest_hash(folder)] for folder in self.folders]

    def parts(self, split: str) -> list[Path]:
        # A folder of a few later games can lack a split.
        holding = [folder for folder in self.folders if (folder / split).is_dir()]
        if not holding:
            raise FileNotFoundError(f"no {split} samples in {self.name}")
        return [part for folder in holding for part in parts_of(folder, split)]


def open_set(folders: Path | Sequence[Path]) -> SampleSet:
    """The set of `folders`. One folder is read as it was written; several are checked to
    hold the same kind of samples and each game once, in its split."""
    folders = (folders,) if isinstance(folders, Path) else tuple(folders)
    if not folders:
        raise ValueError("no sample folders given")
    resolved = [folder.resolve() for folder in folders]
    repeated = sorted({folder for folder in resolved if resolved.count(folder) > 1})
    if repeated:
        raise ValueError(f"sample folders given more than once: {', '.join(map(str, repeated))}")
    manifests = [json.loads((folder / "manifest.json").read_text()) for folder in folders]
    if all(manifest.get("rows", ALL_ROWS) == LOOK_ROWS for manifest in manifests):
        raise ValueError(
            f"only looks at idle units in {', '.join(map(str, folders))}: "
            "they are read beside a folder of every step"
        )
    if len(folders) == 1:
        check_games(folders, manifests)
        return SampleSet(folders=folders, numbered_by=folders[0], manifest=manifests[0])
    # numbered by a folder of every step, whose manifest a training reads
    longest = max(
        range(len(folders)),
        key=lambda position: (
            _numbered(manifests[position]),
            manifests[position].get("rows", ALL_ROWS) == ALL_ROWS,
        ),
    )
    check_same_samples(folders, manifests, longest)
    check_games(folders, manifests)
    return SampleSet(folders=folders, numbered_by=folders[longest], manifest=manifests[longest])


def rows_of(folder: Path) -> str:
    """What a sample folder holds (`reason8.policy.samples.ROWS`)."""
    return json.loads((folder / "manifest.json").read_text()).get("rows", ALL_ROWS)


def parts_of(directory: Path, split: str) -> list[Path]:
    return sorted(path for path in (directory / split).iterdir() if path.is_dir())


def check_same_samples(
    folders: Sequence[Path], manifests: Sequence[Mapping[str, Any]], longest: int
) -> None:
    """Every folder like the one at `longest`, whose numbering numbers every other's."""
    numbered_by, expected = folders[longest], manifests[longest]
    numbering = Inputs.from_json(expected["inputs"])
    for folder, manifest in zip(folders, manifests, strict=True):
        if folder == numbered_by:
            continue
        for key in SAME_IN_EVERY_FOLDER:
            if manifest.get(key) == expected.get(key):
                continue
            raise ValueError(
                f"{folder}: its {key} differs from {numbered_by}'s"
                f" ({_difference(manifest.get(key), expected.get(key))})"
            )
        difference = numbering_difference(Inputs.from_json(manifest["inputs"]), numbering)
        if difference is not None:
            raise ValueError(f"{folder}: cannot be read numbered as {numbered_by}: {difference}")


def check_games(folders: Sequence[Path], manifests: Sequence[Mapping[str, Any]]) -> None:
    """Each game in one folder of each kind of rows only, and in the split its match id
    gives it, so that a later folder can neither repeat a game nor move one between
    training and the held-out games."""
    folder_of: dict[str, dict[int, Path]] = {}
    grid = None
    for folder, manifest in zip(folders, manifests, strict=True):
        kind = manifest.get("rows", ALL_ROWS)
        if kind not in (ALL_ROWS, LOOK_ROWS):
            raise ValueError(f"{folder}: unknown rows {kind!r}")
        of_rows = folder_of.setdefault(kind, {})
        if kind == LOOK_ROWS:
            try:
                current = looks.LookGrid.from_json(manifest["looks"])
                rate = manifest["looks"]["keep_one_in"]
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{folder}: invalid look settings") from error
            if type(rate) is not int or rate <= 0:
                raise ValueError(f"{folder}: invalid look rate {rate!r}")
            if grid is not None and current != grid:
                raise ValueError(f"{folder}: incompatible look grid")
            grid = current
        for split in SPLITS:
            if not (folder / split).is_dir():
                continue
            for part in parts_of(folder, split):
                if (part / f"{LOOK_LEFT}.npy").is_file() != (kind == LOOK_ROWS):
                    raise ValueError(f"{part}: rows differ from the manifest")
                saved = _chunk_settings(part, manifest)
                if len(folders) == 1:
                    continue
                games = _match_ids(part)
                if kind == LOOK_ROWS:
                    games.extend(saved.get("games_without_looks", []))
                for match_id in games:
                    _check_game(match_id, split, folder, part, of_rows)
    if LOOK_ROWS in folder_of and ALL_ROWS in folder_of:
        unpaired = folder_of[ALL_ROWS].keys() ^ folder_of[LOOK_ROWS].keys()
        if unpaired:
            game = min(unpaired)
            missing = "looks" if game in folder_of[ALL_ROWS] else "steps"
            raise ValueError(f"game {game} is missing {missing}")


def _chunk_settings(part: Path, manifest: Mapping[str, Any]) -> dict:
    path = part / CHUNK_SETTINGS
    if "factory_playback" in manifest.get("settings", {}):
        return check_sample_settings(path, manifest)
    if path.is_file():
        raise ValueError(f"{part}: factory playback differs from the legacy manifest")
    legacy = part / LOOK_SETTINGS
    if not legacy.is_file():
        return {}
    saved = json.loads(legacy.read_text())
    late_share = manifest.get("settings", {}).get("late_share")
    if (
        saved.get("looks") != manifest.get("looks")
        or saved.get("settings", {}).get("late_share", late_share) != late_share
    ):
        raise ValueError(f"{part}: look settings differ from the manifest")
    return saved


def _check_game(
    match_id: int, split: str, folder: Path, part: Path, folder_of: dict[int, Path]
) -> None:
    expected = split_of(match_id)
    if expected != split:
        raise ValueError(f"{part}: game {match_id} belongs to the {expected} split, not {split}")
    seen = folder_of.setdefault(match_id, folder)
    if seen != folder:
        raise ValueError(f"game {match_id} is in both {seen} and {folder}")


def _match_ids(part: Path) -> list[int]:
    return np.unique(np.load(part / "match_id.npy", mmap_mode="r")).tolist()


#: What every model reads by index (the answers' masks come with the samples)...
READ_BY_INDEX = ("answers", "numeric", "categorical")
#: ... what a model of the strategy reads besides ...
READ_WITH_STRATEGY = ("roles",)
#: ... and what one of the entities reads, with the extractors the bot's library tells
#: apart by name.
READ_WITH_ENTITIES = ("unit_types", "extractors")


def numbering_hash(inputs: Mapping[str, Any], shape: network.Shape) -> str:
    """A hash of the numberings a model of `shape` reads its inputs by."""
    names = [
        *READ_BY_INDEX,
        *(READ_WITH_STRATEGY if shape.use_strategy else ()),
        *(READ_WITH_ENTITIES if shape.use_entities else ()),
    ]
    read = [[name, _ordered(inputs[name])] for name in names]
    return hashlib.sha256(json.dumps(read).encode()).hexdigest()


def check_model_numbering(
    model_path: Path, document: Mapping[str, Any], inputs: Mapping[str, Any]
) -> None:
    """Refuse to read samples with the model of the checkpoint `document` when it was
    trained on samples numbered otherwise: it would take their indices for other unit
    types, roles or answers."""
    shape = network.Shape.from_json(document["shape"])
    recorded = (document.get("samples") or {}).get("numbering")
    if recorded is not None:
        if recorded != numbering_hash(inputs, shape):
            raise ValueError(
                f"{model_path} was trained on samples numbered otherwise than these: read it"
                " with the sample folders it was trained on"
            )
        return
    # A checkpoint from before trainings recorded their numbering: its size at least.
    if shape.use_entities and shape.unit_types != len(inputs["unit_types"]):
        raise ValueError(
            f"{model_path} reads {shape.unit_types} unit types where the samples number "
            f"{len(inputs['unit_types'])}: read it with the sample folders it was trained on"
        )


def _ordered(numbering: Any) -> Any:
    return list(numbering.items()) if isinstance(numbering, Mapping) else numbering


def _manifest_hash(folder: Path) -> str:
    return hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()


def _numbered(manifest: Mapping[str, Any]) -> int:
    inputs = manifest["inputs"]
    return sum(len(inputs[name]) for name in APPENDED_NUMBERINGS) + len(inputs["mask_index"])


def _difference(expected: Any, found: Any) -> str:
    if isinstance(expected, Mapping) and isinstance(found, Mapping):
        changed = sorted(
            name for name in expected.keys() | found.keys() if expected.get(name) != found.get(name)
        )
        return f"changed: {', '.join(changed)}"
    return f"{expected!r} against {found!r}"
