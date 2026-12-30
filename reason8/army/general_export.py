"""Export an army general bundle under the ``reason8`` CLI with retreat bundling and checks.

Delegates ONNX export and vector checks to ``tools.export_army_general`` so format and
exporter fixes stay in one place, while adding atomic staging, ``--retreat-from`` validation,
and full manifest SHA-256 verification. ``provenance.json`` records the training run and the
export for the release's notes. The manifest does not list it, so the bot never gets it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import secrets
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reason8.bot import provenance
from reason8.paths import data_dir

ARMY_GENERAL_FORMAT = "reason8.army-general/3"
ARMY_GENERAL_MANIFEST = "manifest.json"
#: Default firing probabilities for ``need_help``, ``enemy_weak``, and ``enemy_coming``.
DEFAULT_PING_THRESHOLDS = (0.5, 0.65, 0.9)
DEFAULT_THREADS = 4
RETREAT_KEYS = ("trees", "units")
RESERVED_GENERAL_FILES = frozenset(
    {ARMY_GENERAL_MANIFEST, "general.onnx", "unit_classes.json", "maps.json", "vectors.json"}
)
SHA256_LENGTH = 64


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "run_dir",
        metavar="run",
        type=Path,
        help="training run directory containing model.pt and history.json",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="output directory for the exported army general"
    )
    parser.add_argument(
        "--packed",
        type=Path,
        required=True,
        help="packed examples directory whose heldout split supplies test vectors",
    )
    parser.add_argument(
        "--policy-table",
        type=Path,
        default=None,
        help="policy table supplying metal spots (default: datasets/policy_v2)",
    )
    parser.add_argument(
        "--unit-classes",
        type=Path,
        default=None,
        help="GAMES/unit_kinds.parquet written when building training examples",
    )
    parser.add_argument(
        "--games",
        type=Path,
        default=None,
        help="training examples directory for a pack without a recorded start rule",
    )
    parser.add_argument(
        "--retreat-from",
        default=None,
        help="existing army general directory or model name in models/ whose learned retreat "
        "trees and units to bundle and verify",
    )
    parser.add_argument(
        "--ping-thresholds",
        type=float,
        nargs=len(DEFAULT_PING_THRESHOLDS),
        default=list(DEFAULT_PING_THRESHOLDS),
        metavar=("NEED_HELP", "ENEMY_WEAK", "ENEMY_COMING"),
        help="per-head firing probabilities in [0.5, 1.0) for ping heads",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output directory after export and verification succeed",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"CPU threads for PyTorch export (default: {DEFAULT_THREADS})",
    )


def run(args: argparse.Namespace) -> int:
    try:
        summary = export_general(
            args.out,
            args.run_dir,
            args.packed,
            policy=args.policy_table,
            unit_classes=args.unit_classes,
            games=args.games,
            retreat_from=args.retreat_from,
            ping_thresholds=tuple(args.ping_thresholds),
            overwrite=args.overwrite,
            threads=args.threads,
            command=args.argv,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(summary, indent=1))
    return 0


def export_general(
    out: Path,
    run: Path,
    packed: Path,
    *,
    policy: Path | None = None,
    unit_classes: Path | None = None,
    games: Path | None = None,
    retreat_from: Path | str | None = None,
    ping_thresholds: tuple[float, ...] = DEFAULT_PING_THRESHOLDS,
    overwrite: bool = False,
    threads: int = DEFAULT_THREADS,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export an army general to ``out``, optionally bundle retreat trees, and verify it."""
    if out.exists() and not overwrite:
        raise FileExistsError(
            f"output directory already exists: {out} (pass --overwrite to replace it)"
        )
    if out.exists() and not out.is_dir():
        raise ValueError(f"output path is not a directory: {out}")

    retreat_source: Path | None = None
    if retreat_from is not None:
        retreat_source = resolve_retreat_source(retreat_from)
        verify_retreat_bundle(retreat_source)

    import torch

    from tools import export_army_general

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        torch.set_num_threads(max(1, threads))
        with contextlib.redirect_stdout(sys.stderr):
            export_army_general.export(
                staging,
                run,
                packed,
                policy=policy,
                unit_classes=unit_classes,
                games=games,
                ping_thresholds=ping_thresholds,
            )
        if retreat_source is not None:
            bundle_retreat(staging, retreat_source)
        summary = verify_export(staging)
        record = _provenance(
            staging, run, packed, retreat_source=retreat_source, command=command
        ).to_bytes()
        (staging / provenance.FILE_NAME).write_bytes(record)
        summary["provenance"] = _sha256(record)
        _install_directory(staging, out, overwrite=overwrite)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    summary["out"] = str(out)
    if retreat_source is not None:
        summary["retreat_from"] = str(retreat_source)
    return summary


def resolve_retreat_source(retreat_from: Path | str) -> Path:
    """Resolve ``--retreat-from`` as a directory path or a model name under ``models/``."""
    candidate = Path(retreat_from)
    if candidate.is_dir():
        return candidate.resolve()
    if candidate.name == str(retreat_from):
        in_models = data_dir() / "models" / candidate.name
        if in_models.is_dir():
            return in_models.resolve()
    raise FileNotFoundError(f"retreat source folder not found: {retreat_from}")


def verify_retreat_bundle(folder: Path) -> dict[str, Any]:
    """Verify ``manifest.json``'s ``retreat`` section and the SHA-256 of its files."""
    manifest = _load_manifest(folder)
    retreat = manifest.get("retreat")
    if not isinstance(retreat, Mapping):
        raise ValueError(f"{folder / ARMY_GENERAL_MANIFEST}: missing 'retreat' section")
    documents = {}
    seen_files: set[str] = set()
    for key in RETREAT_KEYS:
        entry = retreat.get(key)
        if not isinstance(entry, Mapping):
            raise ValueError(f"{folder / ARMY_GENERAL_MANIFEST}: retreat missing '{key}' entry")
        name = _validate_entry_file(entry, folder, section=f"retreat.{key}")
        if name in RESERVED_GENERAL_FILES:
            raise ValueError(
                f"{folder / ARMY_GENERAL_MANIFEST}: retreat file {name!r} "
                "collides with general bundle"
            )
        if name in seen_files:
            raise ValueError(f"{folder / ARMY_GENERAL_MANIFEST}: duplicate retreat file {name!r}")
        seen_files.add(name)
        target = folder / name
        if not target.is_file():
            raise FileNotFoundError(f"{target}: missing retreat file referenced by manifest")
        content = target.read_bytes()
        expected = entry.get("sha256")
        if not _is_sha256(expected) or _sha256(content) != expected:
            raise ValueError(f"{target}: SHA-256 differs from manifest")
        try:
            documents[key] = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{target}: invalid JSON ({error})") from error
    if any("workers" in part for part in (retreat, *documents.values()) if isinstance(part, dict)):
        verify_workers(folder, retreat, documents["trees"], documents["units"])
    return dict(retreat)


def verify_workers(folder: Path, retreat: Mapping, trees: dict, units: dict) -> None:
    from reason8.army.retreat_trees import check_workers

    check_workers(retreat, trees, units, read_worker_classes(folder))


def read_worker_classes(folder: Path) -> dict:
    entry = _load_manifest(folder).get("unit_classes")
    if not isinstance(entry, Mapping):
        raise ValueError(f"{folder}: missing unit classes for worker retreat")
    path = folder / _validate_entry_file(entry, folder, section="unit_classes")
    content = path.read_bytes()
    if _sha256(content) != entry.get("sha256"):
        raise ValueError(f"{path}: SHA-256 differs from manifest")
    return json.loads(content)


def bundle_retreat(out: Path, retreat_from: Path) -> dict[str, Any]:
    """Copy verified retreat trees and units from ``retreat_from`` into ``out``."""
    from tools import export_army_general

    verify_retreat_bundle(retreat_from)
    export_army_general.carry_retreat(out, retreat_from)
    return verify_retreat_bundle(out)


def verify_export(directory: Path) -> dict[str, Any]:
    """Run ONNX reference vector checks and verify every SHA-256 in ``manifest.json``."""
    from tools import export_army_general

    manifest = _load_manifest(directory)
    if manifest.get("format") != ARMY_GENERAL_FORMAT:
        raise ValueError(f"{directory / ARMY_GENERAL_MANIFEST}: expected {ARMY_GENERAL_FORMAT}")
    checked = export_army_general.check(directory)
    file_hashes = _verify_all_manifest_files(directory, manifest)
    if "retreat" in manifest:
        verify_retreat_bundle(directory)
    manifest_bytes = (directory / ARMY_GENERAL_MANIFEST).read_bytes()
    return {
        "out": str(directory),
        "format": manifest["format"],
        "general_error": checked["general"],
        "has_retreat": "retreat" in manifest,
        "has_pings": "pings" in manifest,
        "files": {ARMY_GENERAL_MANIFEST: _sha256(manifest_bytes), **file_hashes},
    }


def _provenance(
    exported: Path,
    run: Path,
    packed: Path,
    *,
    retreat_source: Path | None,
    command: Sequence[str] | None,
) -> provenance.Provenance:
    """The training as far as its run folder tells, and the export."""
    from reason8.bot.build import model_files

    model = provenance.describe_file(run / "model.pt")
    history = run / "history.json"
    trained = json.loads(history.read_bytes()) if history.is_file() else {}
    settings = trained.get("settings", {})
    # older runs recorded neither their command nor their commit
    code = trained.get("code", {})
    pack_sha256 = settings.get("pack_sha256")
    training = provenance.Stage(
        stage="train",
        command=trained.get("command"),
        commit=code.get("commit"),
        dirty=code.get("dirty", False),
        inputs=(provenance.Artifact(name="pack.json", sha256=pack_sha256),) if pack_sha256 else (),
        outputs=(model,),
        summary=_training_summary(settings),
    )

    manifest = _load_manifest(exported)
    inputs = [model, provenance.describe_file(packed / "pack.json")]
    notes = []
    if retreat_source is not None:
        inputs.append(provenance.describe_file(retreat_source / ARMY_GENERAL_MANIFEST))
        notes.append(f"learned retreat of {retreat_source.name}")
    if "pings" in manifest:
        pings = manifest["pings"]
        thresholds = zip(pings["kinds"], pings["thresholds"], strict=True)
        notes.append("ping thresholds " + ", ".join(f"{kind} {at:g}" for kind, at in thresholds))
    files = [ARMY_GENERAL_MANIFEST, *(entry["file"] for entry in model_files(manifest))]
    export = provenance.Stage(
        stage="export",
        command=provenance.sanitize_command(command) if command else None,
        **provenance.code_version(),
        inputs=tuple(inputs),
        outputs=tuple(
            provenance.Artifact(name=name, sha256=_sha256((exported / name).read_bytes()))
            for name in files
        ),
        summary="; ".join(notes) or None,
    )
    return provenance.Provenance(stages=(training, export))


def _training_summary(settings: Mapping[str, Any]) -> str | None:
    """The settings, with those the command left at their defaults, and the examples' counts."""
    # the channels are in the general's manifest, a hundred names
    shown = {
        name: value for name, value in settings.items() if name != "channels" and value is not None
    }
    return ", ".join(f"{name} {json.dumps(value)}" for name, value in shown.items()) or None


def _verify_all_manifest_files(directory: Path, manifest: Mapping[str, Any]) -> dict[str, str]:
    from reason8.bot.build import model_files

    entries = list(model_files(manifest))
    vectors = manifest.get("vectors")
    if isinstance(vectors, Mapping) and "file" in vectors and "sha256" in vectors:
        entries.append(vectors)
    hashes: dict[str, str] = {}
    for entry in entries:
        name = _validate_entry_file(entry, directory, section="manifest")
        if name in hashes:
            raise ValueError(f"{directory / ARMY_GENERAL_MANIFEST}: duplicate file {name!r}")
        target = directory / name
        if not target.is_file():
            raise FileNotFoundError(f"{target}: missing file referenced by manifest")
        digest = _sha256(target.read_bytes())
        if not _is_sha256(entry.get("sha256")) or digest != entry["sha256"]:
            raise ValueError(f"{target}: SHA-256 differs from manifest")
        hashes[name] = digest
    return hashes


def _install_directory(staging: Path, destination: Path, *, overwrite: bool) -> None:
    if not destination.exists():
        staging.rename(destination)
        return
    if not overwrite:
        raise FileExistsError(f"output directory already exists: {destination}")
    backup = destination.parent / f".{destination.name}.old-{secrets.token_hex(4)}"
    destination.rename(backup)
    try:
        staging.rename(destination)
    except BaseException:
        if not destination.exists() and backup.exists():
            backup.rename(destination)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _load_manifest(folder: Path) -> dict[str, Any]:
    manifest_path = folder / ARMY_GENERAL_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {ARMY_GENERAL_MANIFEST} in {folder}")
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {manifest_path}: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"{manifest_path}: expected a JSON object")
    return parsed


def _validate_entry_file(entry: Mapping[str, Any], folder: Path, *, section: str) -> str:
    name = entry.get("file")
    if not isinstance(name, str) or not name or Path(name).name != name or name.startswith("."):
        raise ValueError(f"{folder / ARMY_GENERAL_MANIFEST}: invalid {section} file {name!r}")
    return name


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == SHA256_LENGTH
        and all(ch in "0123456789abcdef" for ch in value)
    )
