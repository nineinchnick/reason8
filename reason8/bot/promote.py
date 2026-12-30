"""Validate, install, ship, and optionally sync a candidate model for the bot.

Usage::

    uv run reason8 bot promote --policy candidate.r8onnx --name neural_policy_v5 --ship
    uv run reason8 bot promote --army-general ./exported_general --name army_general_v5 \\
        --ship --sync-dry-run
    uv run reason8 bot promote --policy candidate.r8onnx --benchmark scoreboard.json
    uv run reason8 bot promote --army-model ./army_v7.r8army --allow-no-vectors

Checks format headers, manifest SHA-256 digests, test vectors, and local filesystem path
hygiene before atomically installing the candidate under ``$REASON8_DATA_DIR/models/``.
Refuses to overwrite an existing released name unless ``--overwrite`` is passed.

A policy brings along the ``.pt`` checkpoint it was exported from, which ``policy gate``
compares the next candidate with: the one next to it, or the one of ``--checkpoint``.

The record of how the candidate was made (`reason8.bot.provenance`) goes along too, with the
result of ``--benchmark`` at its end. A release publishes it.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import pickle
import secrets
import shutil
import struct
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from reason8.bot import provenance, shipped_models
from reason8.bot.local_paths import check_no_local_paths
from reason8.bot.provenance import Artifact, Provenance, Stage
from reason8.paths import data_dir

ARMY_GENERAL_FORMAT = "reason8.army-general/3"
ARMY_GENERAL_MANIFEST = "manifest.json"
ARMY_GENERAL_VECTORS = "vectors"

POLICY_KIND = "policy"
ARMY_MODEL_KIND = "army_model"
ARMY_GENERAL_KIND = "army_general"
GENERAL_ROLES = frozenset({"general", "general_manifest"})
#: The roles `eval scoreboard` can say a benchmark's teams played.
ATTESTED_ROLES = GENERAL_ROLES | {"policy"}

POLICY_MAGIC = b"R8ONNX01"
POLICY_FORMAT = "reason8.neural-policy-onnx/1"
POLICY_SUBGRAPHS = frozenset({"encode", "order", "heads", "cell"})

CHECKPOINT_SUFFIX = ".pt"

ARMY_MODEL_MAGIC = b"R8ARMYMD"
ARMY_MODEL_FORMAT = "reason8.army-model/2"

ARMY_GENERAL_REQUIRED = ("general", "unit_classes", "maps")
RETREAT_KEYS = ("trees", "units")
SHA256_LENGTH = 64
SYNC_MODELS_COMMAND = "uv run reason8 sync push models"

COPIED = "copied"
OVERWRITTEN = "overwritten"
ALREADY_IN_PLACE = "already in place"
# how a dry run words the actions that write
PLANNED = {COPIED: "would be copied", OVERWRITTEN: "would be overwritten"}


@dataclass(frozen=True, kw_only=True)
class CandidateCheck:
    """Validated metadata and files of a candidate ready for installation."""

    kind: str
    format: str
    source: Path
    files: dict[str, tuple[int, str]]
    #: What the teams of a benchmark must have loaded to have played this model, as
    #: `eval scoreboard` names it.
    played_roles: dict[str, str]
    vectors: Path | None
    checkpoint: Path | None = None

    @property
    def identity(self) -> Artifact:
        """The file whose hash tells this model from any other: an army general's manifest
        lists the hashes of its files."""
        name = ARMY_GENERAL_MANIFEST if self.kind == ARMY_GENERAL_KIND else self.source.name
        return Artifact(name=name, sha256=self.files[name][1])


@dataclass(frozen=True, kw_only=True)
class PromoteResult:
    """Outcome of promoting a candidate model."""

    kind: str
    name: str
    format: str
    source: Path
    destination: Path
    action: str
    files: dict[str, tuple[int, str]]
    vectors: Path | None
    checkpoint: Path | None
    checkpoint_action: str | None
    provenance: Provenance | None
    provenance_action: str | None
    dry_run: bool
    shipped: bool
    toml_diff: str
    sync_mode: str | None
    sync_summary: dict[str, Any] | None
    sync_command: str


def add_arguments(parser: argparse.ArgumentParser) -> None:
    candidate = parser.add_mutually_exclusive_group(required=True)
    candidate.add_argument("--policy", type=Path, help="candidate .r8onnx policy file")
    candidate.add_argument("--army-model", type=Path, help="candidate .r8army army model file")
    candidate.add_argument(
        "--army-general", type=Path, help="candidate army general export directory"
    )
    parser.add_argument(
        "--name",
        default=None,
        help="model name under $REASON8_DATA_DIR/models/ without file suffix "
        "(default: stem of the file or name of the folder)",
    )
    parser.add_argument(
        "--vectors",
        type=Path,
        default=None,
        help="explicit test vectors JSON for --policy or --army-model",
    )
    parser.add_argument(
        "--allow-no-vectors",
        action="store_true",
        help="allow promoting a candidate without companion test vectors",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="trained .pt file that --policy was exported from, installed next to it for "
        "`policy gate` (default: the .pt of the same name in the policy's folder)",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        default=None,
        help="record of the commands that made the candidate, for a release's notes (default: "
        f"<stem>{provenance.SUFFIX} next to a file, {provenance.FILE_NAME} in an army general)",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="saved report of `eval scoreboard --json` on the candidate's games, added to its "
        "provenance",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing released model under $REASON8_DATA_DIR/models/",
    )
    parser.add_argument(
        "--ship",
        action="store_true",
        help="update reason8/bot/shipped_models.toml to select the promoted model",
    )
    sync_group = parser.add_mutually_exclusive_group()
    sync_group.add_argument(
        "--dry-run",
        action="store_true",
        help="check the candidate and print what would change, without writing anything",
    )
    sync_group.add_argument(
        "--sync-dry-run",
        action="store_true",
        help="preview `reason8 sync push models` against the configured S3 bucket",
    )
    sync_group.add_argument(
        "--sync",
        action="store_true",
        help="run `reason8 sync push models` against the configured S3 bucket",
    )
    parser.add_argument(
        "--s3-uri",
        metavar="URI",
        default=None,
        help="shared data in S3, e.g. s3://bucket/prefix (default: $REASON8_S3_URI)",
    )


def run(args: argparse.Namespace) -> int:
    kind, source = _selected_candidate(args)
    sync_mode = "sync" if args.sync else ("dry-run" if args.sync_dry_run else None)
    try:
        result = promote(
            kind=kind,
            source=source,
            name=args.name,
            vectors=args.vectors,
            checkpoint=args.checkpoint,
            provenance_file=args.provenance,
            benchmark=args.benchmark,
            allow_no_vectors=args.allow_no_vectors,
            overwrite=args.overwrite,
            ship=args.ship,
            dry_run=args.dry_run,
            sync_mode=sync_mode,
            s3_uri=args.s3_uri,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(format_result(result))
    return 0


def promote(
    *,
    kind: str,
    source: Path,
    name: str | None = None,
    vectors: Path | None = None,
    checkpoint: Path | None = None,
    provenance_file: Path | None = None,
    benchmark: Path | None = None,
    allow_no_vectors: bool = False,
    overwrite: bool = False,
    ship: bool = False,
    dry_run: bool = False,
    sync_mode: str | None = None,
    s3_uri: str | None = None,
    models_root: Path | None = None,
    manifest_path: Path | None = None,
) -> PromoteResult:
    """Validate, atomically install, optionally ship, and optionally sync a model."""
    if sync_mode not in (None, "dry-run", "sync"):
        raise ValueError(f"unsupported sync_mode {sync_mode!r}")
    if dry_run and sync_mode is not None:
        raise ValueError("a dry run installs nothing to sync")
    resolved_source = source.resolve()
    target_name = _resolve_name(kind, resolved_source, name)
    destination_root = (data_dir() / "models") if models_root is None else models_root
    destination = _destination_path(destination_root, kind, target_name)
    checked = validate_candidate(
        kind=kind,
        source=resolved_source,
        vectors=vectors,
        checkpoint=checkpoint or _find_checkpoint(kind, resolved_source, destination),
        allow_no_vectors=allow_no_vectors,
    )

    record = _find_provenance(checked, destination, given=provenance_file)
    if benchmark is not None:
        record = (record or Provenance()).with_stage(_benchmark_stage(benchmark, checked))
    # before anything is written: a record with a local path stops the promotion
    record_data = record.to_bytes() if record is not None else None

    action = _choose_action(checked.source, destination, overwrite=overwrite)
    installed_files = (
        dict(checked.files)  # what is added below is not among the candidate's files
        if kind == ARMY_GENERAL_KIND
        else {destination.name: next(iter(checked.files.values()))}
    )
    record_destination = provenance.companion(destination)
    record_action = None
    if record is not None:
        record_action = _choose_provenance_action(record, record_destination, overwrite=overwrite)
        installed_files[record_destination.name] = (len(record_data), _sha256(record_data))

    checkpoint_action = None
    if checked.checkpoint is not None:
        checkpoint_destination = destination.with_suffix(CHECKPOINT_SUFFIX)
        checkpoint_action = _choose_checkpoint_action(
            checked.checkpoint, checkpoint_destination, overwrite=overwrite
        )
        checkpoint_data = checked.checkpoint.read_bytes()
        installed_files[checkpoint_destination.name] = (
            len(checkpoint_data),
            _sha256(checkpoint_data),
        )
        # before the policy: a promotion that stops in between can then simply be repeated,
        # since the same checkpoint may already be there and the same policy may not
        if checkpoint_action != ALREADY_IN_PLACE and not dry_run:
            checkpoint_destination.parent.mkdir(parents=True, exist_ok=True)
            _install_file(checked.checkpoint, checkpoint_destination, overwrite=overwrite)
    if not dry_run:
        if kind != ARMY_GENERAL_KIND:
            _install_provenance(record_data, record_destination)
        if action != ALREADY_IN_PLACE:
            _install_candidate(checked, destination, record_data, overwrite=overwrite)
        elif kind == ARMY_GENERAL_KIND:
            _install_provenance(record_data, record_destination)

    toml_diff = ""
    if ship:
        toml_diff = _update_shipped_manifest(
            kind, target_name, manifest_path=manifest_path, dry_run=dry_run
        )

    sync_summary: dict[str, Any] | None = None
    if sync_mode is not None:
        sync_summary = _run_models_sync(
            dry_run=sync_mode == "dry-run",
            s3_uri=s3_uri,
            data_directory=destination_root.parent if models_root is not None else data_dir(),
        )

    return PromoteResult(
        kind=kind,
        name=target_name,
        format=checked.format,
        source=resolved_source,
        destination=destination,
        action=action,
        files=installed_files,
        vectors=checked.vectors,
        checkpoint=checked.checkpoint,
        checkpoint_action=checkpoint_action,
        provenance=record,
        provenance_action=record_action,
        dry_run=dry_run,
        shipped=ship,
        toml_diff=toml_diff,
        sync_mode=sync_mode,
        sync_summary=sync_summary,
        sync_command=SYNC_MODELS_COMMAND,
    )


def validate_candidate(
    *,
    kind: str,
    source: Path,
    vectors: Path | None = None,
    checkpoint: Path | None = None,
    allow_no_vectors: bool = False,
) -> CandidateCheck:
    """Validate format, internal SHA-256 hashes, test vectors, and local-path hygiene."""
    if kind == POLICY_KIND:
        return _validate_policy(
            source, vectors=vectors, checkpoint=checkpoint, allow_no_vectors=allow_no_vectors
        )
    if checkpoint is not None:
        raise ValueError("--checkpoint is only used with --policy")
    if kind == ARMY_MODEL_KIND:
        return _validate_army_model(source, vectors=vectors, allow_no_vectors=allow_no_vectors)
    if kind == ARMY_GENERAL_KIND:
        if vectors is not None:
            raise ValueError("--vectors is not used with --army-general (vectors live in manifest)")
        return _validate_army_general(source, allow_no_vectors=allow_no_vectors)
    raise ValueError(f"unknown model kind {kind!r}")


def format_result(result: PromoteResult) -> str:
    """Render a human-readable summary with SHA-256 digests, TOML diff, and sync info."""
    actions = PLANNED if result.dry_run else {}
    action = actions.get(result.action, result.action)
    lines = [
        f"{'Would promote' if result.dry_run else 'Promoted'} {result.kind} '{result.name}' "
        f"-> {result.destination} ({action})",
        f"Format: {result.format}",
        "SHA-256:",
    ]
    for filename, (size, digest) in result.files.items():
        lines.append(f"  {filename}: {digest} ({size} bytes)")
    if result.vectors is not None:
        lines.append(f"Vectors: {result.vectors}")
    else:
        lines.append("Vectors: skipped (--allow-no-vectors)")
    if result.checkpoint is not None:
        action = actions.get(result.checkpoint_action, result.checkpoint_action)
        lines.append(f"Checkpoint: {result.checkpoint} ({action})")
    elif result.kind == POLICY_KIND:
        lines.append(
            f"Checkpoint: no {CHECKPOINT_SUFFIX} file next to {result.source}; `policy gate` "
            "needs it to compare the next candidate with this policy (add it with --checkpoint)"
        )
    if result.provenance is not None:
        action = actions.get(result.provenance_action, result.provenance_action)
        lines.append(f"Provenance: {len(result.provenance.stages)} stages ({action})")
        lines += [
            f"  {stage.stage}: {stage.command or 'command not recorded'}"
            for stage in result.provenance.stages
        ]
    else:
        lines.append("Provenance: not recorded")
    if result.shipped:
        if result.toml_diff:
            verb = "Would update" if result.dry_run else "Updated"
            lines.append(f"{verb} reason8/bot/shipped_models.toml:")
            lines.append(result.toml_diff.rstrip("\n"))
        else:
            lines.append("reason8/bot/shipped_models.toml: unchanged")
    if result.sync_summary is not None:
        verb = "to copy" if result.sync_mode == "dry-run" else "copied"
        lines.append(
            f"Sync (models): {result.sync_summary['files']} files, "
            f"{result.sync_summary['already_there']} already there, "
            f"{result.sync_summary['copied']} {verb} "
            f"({result.sync_summary['bytes']} bytes)"
        )
    elif result.dry_run:
        lines.append("Dry run: nothing was written")
    else:
        lines.append(f"Sync command: {result.sync_command}")
    return "\n".join(lines)


def _selected_candidate(args: argparse.Namespace) -> tuple[str, Path]:
    if args.policy is not None:
        return POLICY_KIND, args.policy
    if args.army_model is not None:
        return ARMY_MODEL_KIND, args.army_model
    return ARMY_GENERAL_KIND, args.army_general


def _resolve_name(kind: str, source: Path, name: str | None) -> str:
    if name is None:
        if kind == ARMY_GENERAL_KIND:
            derived = source.name
        else:
            derived = source.stem
    else:
        derived = name
    return shipped_models.validate_model_name(derived, key=kind, allow_none=False)


def _destination_path(models_root: Path, kind: str, name: str) -> Path:
    if kind == POLICY_KIND:
        return models_root / f"{name}{shipped_models.POLICY_SUFFIX}"
    if kind == ARMY_MODEL_KIND:
        return models_root / f"{name}{shipped_models.ARMY_MODEL_SUFFIX}"
    return models_root / name


def _find_checkpoint(kind: str, source: Path, destination: Path) -> Path | None:
    """The checkpoint beside the candidate, else one already installed under its name."""
    if kind != POLICY_KIND:
        return None
    candidates = (path.with_suffix(CHECKPOINT_SUFFIX) for path in (source, destination))
    return next((path for path in candidates if path.is_file()), None)


def _find_provenance(
    checked: CandidateCheck, destination: Path, *, given: Path | None
) -> Provenance | None:
    """The record given or beside the candidate, else one already installed for this model."""
    if given is not None and not given.is_file():
        raise FileNotFoundError(f"provenance not found: {given}")
    path = given or provenance.companion(checked.source)
    if path.is_file():
        record = provenance.load(path)
        if not record.names(checked.identity.sha256):
            raise ValueError(
                f"{path}: is not of {checked.source.name}, whose {checked.identity.name} has "
                f"SHA-256 {checked.identity.sha256}"
            )
        return record
    installed = provenance.companion(destination)
    if installed.is_file():
        record = provenance.load(installed)
        if record.names(checked.identity.sha256):
            return record
    return None


def _benchmark_stage(report: Path, checked: CandidateCheck) -> Stage:
    """What `eval scoreboard --json` says about the games of this very model."""
    try:
        document = json.loads(report.read_bytes())
        scores = document["candidate"]
        hashes = scores["sha256"]
        installed = {role: hashes[role] for role in ("engine", "library")}
        overall = scores["results"]["Overall"]
        low, high = overall["wilson95"]
        checks = scores["checks"]
        seeds = ", ".join(map(str, scores["seeds"]))
        opponent = scores["opponent"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{report}: not a report of `eval scoreboard --json`") from error
    played = _played_digests(report, scores.get("played"), hashes)
    if checked.kind == ARMY_MODEL_KIND:
        raise ValueError(f"{report}: a benchmark does not show that an army model played")
    if any(played.get(role) != digest for role, digest in checked.played_roles.items()):
        raise ValueError(f"{report}: its games did not play this {checked.kind}")
    games = checks["games"]
    code = document.get("code") or {}
    return Stage(
        stage="benchmark",
        # a report saved by an earlier version has neither
        command=document.get("command"),
        commit=code.get("commit"),
        dirty=bool(code.get("dirty")),
        # by role, not by file name: the same games can be added again to the renamed policy
        inputs=tuple(
            Artifact(name=role, sha256=digest) for role, digest in (installed | played).items()
        ),
        outputs=(provenance.describe_file(report),),
        summary=(
            f"{overall['wins']}-{overall['losses']}-{overall['draws']} (W-L-D) in {games} games "
            f"against {opponent}, seeds {seeds}; wins {overall['wins'] / games:.1%} "
            f"(95% interval {low:.1%} to {high:.1%}); "
            f"replay checks passed: {checks['passed']} of {games}"
        ),
    )


def _played_digests(report: Path, played: object, installed: Mapping) -> dict[str, str]:
    """The report's `played` files, when the report agrees with itself about them."""
    if not isinstance(played, dict):
        raise ValueError(f"{report}: does not say what its games played, score them again")
    if unsupported := sorted(played.keys() - ATTESTED_ROLES):
        raise ValueError(f"{report}: names unsupported played roles {unsupported}")
    if differing := sorted(role for role in played if played[role] != installed.get(role)):
        raise ValueError(f"{report}: its games played {differing} other than they installed")
    if len(GENERAL_ROLES & played.keys()) == 1:
        raise ValueError(f"{report}: names only half of an army general as played")
    return played


def _validate_policy(
    source: Path, *, vectors: Path | None, checkpoint: Path | None, allow_no_vectors: bool
) -> CandidateCheck:
    if not source.is_file():
        raise FileNotFoundError(f"policy file not found: {source}")
    if source.suffix != shipped_models.POLICY_SUFFIX:
        raise ValueError(f"{source}: expected a {shipped_models.POLICY_SUFFIX} file for --policy")
    data = source.read_bytes()
    header, payload = _parse_binary_bundle(source, data, POLICY_MAGIC, "ONNX policy")
    if header.get("format") != POLICY_FORMAT:
        raise ValueError(f"{source}: expected format {POLICY_FORMAT}, got {header.get('format')!r}")
    for key in ("shape", "inputs", "settings", "models", "model_bytes"):
        if key not in header:
            raise ValueError(f"{source}: policy header missing '{key}'")
    model_bytes = header["model_bytes"]
    if not isinstance(model_bytes, int) or len(payload) != model_bytes:
        raise ValueError(
            f"{source}: payload length {len(payload)} does not match model_bytes {model_bytes!r}"
        )
    models_meta = header["models"]
    if not isinstance(models_meta, Mapping) or set(models_meta) != POLICY_SUBGRAPHS:
        raise ValueError(f"{source}: policy header models must contain {sorted(POLICY_SUBGRAPHS)}")
    for subgraph, meta in models_meta.items():
        if (
            not isinstance(meta, Mapping)
            or not isinstance(meta.get("offset"), int)
            or not isinstance(meta.get("size"), int)
            or meta["offset"] < 0
            or meta["size"] <= 0
            or meta["offset"] + meta["size"] > model_bytes
        ):
            raise ValueError(f"{source}: invalid subgraph bounds for {subgraph!r}")

    check_no_local_paths(source, data)
    vectors_path = _validate_companion_vectors(
        source, vectors=vectors, allow_no_vectors=allow_no_vectors
    )
    checkpoint_path = None
    if checkpoint is not None:
        checkpoint_path = checkpoint.resolve()
        _check_exported_from(checkpoint_path, source, header)
    return CandidateCheck(
        kind=POLICY_KIND,
        format=POLICY_FORMAT,
        source=source,
        files={source.name: (len(data), _sha256(data))},
        played_roles={"policy": _sha256(data)},
        vectors=vectors_path,
        checkpoint=checkpoint_path,
    )


def _check_exported_from(checkpoint: Path, policy: Path, header: Mapping[str, Any]) -> None:
    """Raise unless `policy`, with this `header`, was exported from `checkpoint`.

    Local paths are allowed in a checkpoint: a fine-tuned one records the file it started
    from, and a release packs only the policy.
    """
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    import torch

    try:
        # the trainer saves torch.__version__, a TorchVersion
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            document = torch.load(checkpoint, weights_only=True, map_location="meta")
        trained = (document["name"], document["training"]["trained_at"])
    except (EOFError, KeyError, RuntimeError, TypeError, pickle.UnpicklingError) as error:
        raise ValueError(f"{checkpoint}: not the checkpoint of a finished training") from error
    exported = (header.get("name"), header.get("training", {}).get("trained_at"))
    if trained != exported:
        raise ValueError(
            f"{checkpoint}: {policy.name} was not exported from it "
            f"(checkpoint: {trained[0]}, trained at {trained[1]}; "
            f"policy: {exported[0]}, trained at {exported[1]})"
        )


def _validate_army_model(
    source: Path, *, vectors: Path | None, allow_no_vectors: bool
) -> CandidateCheck:
    if not source.is_file():
        raise FileNotFoundError(f"army model file not found: {source}")
    if source.suffix != shipped_models.ARMY_MODEL_SUFFIX:
        raise ValueError(
            f"{source}: expected a {shipped_models.ARMY_MODEL_SUFFIX} file for --army-model"
        )
    data = source.read_bytes()
    header, payload = _parse_binary_bundle(source, data, ARMY_MODEL_MAGIC, "army model")
    if header.get("format") != ARMY_MODEL_FORMAT:
        raise ValueError(
            f"{source}: expected format {ARMY_MODEL_FORMAT}, got {header.get('format')!r}"
        )
    for key in ("shape", "inputs", "settings", "tensors", "floats"):
        if key not in header:
            raise ValueError(f"{source}: army model header missing '{key}'")
    floats = header["floats"]
    if not isinstance(floats, int) or floats < 0 or len(payload) != 4 * floats:
        raise ValueError(
            f"{source}: payload length {len(payload)} does not match 4 * floats ({floats!r})"
        )
    header_length = struct.unpack_from("<I", data, len(ARMY_MODEL_MAGIC))[0]
    header_bytes = data[len(ARMY_MODEL_MAGIC) + 4 : len(ARMY_MODEL_MAGIC) + 4 + header_length]
    check_no_local_paths(source, header_bytes)

    vectors_path = _validate_companion_vectors(
        source, vectors=vectors, allow_no_vectors=allow_no_vectors
    )
    return CandidateCheck(
        kind=ARMY_MODEL_KIND,
        format=ARMY_MODEL_FORMAT,
        source=source,
        files={source.name: (len(data), _sha256(data))},
        # `eval scoreboard` attests no army model, so no report can name one
        played_roles={},
        vectors=vectors_path,
    )


def _validate_army_general(source: Path, *, allow_no_vectors: bool) -> CandidateCheck:
    if not source.exists():
        raise FileNotFoundError(f"army general directory not found: {source}")
    if not source.is_dir():
        raise ValueError(f"army general must be a directory: {source}")
    manifest_path = source / ARMY_GENERAL_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{source}: missing {ARMY_GENERAL_MANIFEST}")
    manifest_bytes = manifest_path.read_bytes()
    check_no_local_paths(manifest_path, manifest_bytes)
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{manifest_path}: invalid JSON ({error})") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: expected a JSON object")
    if manifest.get("format") != ARMY_GENERAL_FORMAT:
        raise ValueError(
            f"{manifest_path}: expected format {ARMY_GENERAL_FORMAT}, "
            f"got {manifest.get('format')!r}"
        )
    for section in ARMY_GENERAL_REQUIRED:
        entry = manifest.get(section)
        if not isinstance(entry, Mapping) or "file" not in entry or "sha256" not in entry:
            raise ValueError(f"{manifest_path}: missing required section '{section}'")
    if "retreat" in manifest:
        retreat = manifest["retreat"]
        if not isinstance(retreat, Mapping):
            raise ValueError(f"{manifest_path}: 'retreat' section must be an object")
        for key in RETREAT_KEYS:
            entry = retreat.get(key)
            if not isinstance(entry, Mapping) or "file" not in entry or "sha256" not in entry:
                raise ValueError(f"{manifest_path}: retreat missing required '{key}' entry")

    verified: dict[str, tuple[int, str]] = {
        ARMY_GENERAL_MANIFEST: (len(manifest_bytes), _sha256(manifest_bytes))
    }
    for entry in _manifest_model_files(manifest):
        name, size, digest = _verify_manifest_file(source, manifest_path, entry, seen=verified)
        verified[name] = (size, digest)
    if "retreat" in manifest:
        from reason8.army.general_export import verify_retreat_bundle

        verify_retreat_bundle(source)
    if "push" in manifest:
        from reason8.army import general_push

        general_push.check_bundle(source)

    vectors_path = _validate_general_vectors(
        source, manifest_path, manifest, verified=verified, allow_no_vectors=allow_no_vectors
    )
    return CandidateCheck(
        kind=ARMY_GENERAL_KIND,
        format=ARMY_GENERAL_FORMAT,
        source=source,
        files=verified,
        played_roles={
            "general": manifest["general"]["sha256"],
            "general_manifest": _sha256(manifest_bytes),
        },
        vectors=vectors_path,
    )


def _validate_general_vectors(
    source: Path,
    manifest_path: Path,
    manifest: Mapping[str, Any],
    *,
    verified: dict[str, tuple[int, str]],
    allow_no_vectors: bool,
) -> Path | None:
    vectors_entry = manifest.get(ARMY_GENERAL_VECTORS)
    if vectors_entry is None:
        if allow_no_vectors:
            return None
        raise ValueError(
            f"{manifest_path}: missing '{ARMY_GENERAL_VECTORS}' section "
            "(pass --allow-no-vectors to skip)"
        )
    if (
        not isinstance(vectors_entry, Mapping)
        or "file" not in vectors_entry
        or "sha256" not in vectors_entry
    ):
        raise ValueError(f"{manifest_path}: invalid '{ARMY_GENERAL_VECTORS}' section")
    name = vectors_entry["file"]
    if not isinstance(name, str) or not name or Path(name).name != name or name.startswith("."):
        raise ValueError(f"{manifest_path}: invalid vectors file {name!r}")
    target = source / name
    if not target.is_file():
        if allow_no_vectors:
            return None
        raise FileNotFoundError(f"{target}: missing test vectors (pass --allow-no-vectors to skip)")
    name, size, digest = _verify_manifest_file(source, manifest_path, vectors_entry, seen=verified)
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{target}: invalid test vectors JSON ({error})") from error
    if (
        not isinstance(document, dict)
        or not isinstance(document.get("general"), list)
        or not document["general"]
    ):
        raise ValueError(f"{target}: test vectors must contain a non-empty 'general' list")
    verified[name] = (size, digest)
    return target


def _verify_manifest_file(
    source: Path,
    manifest_path: Path,
    entry: Mapping[str, Any],
    *,
    seen: Mapping[str, object],
) -> tuple[str, int, str]:
    name = entry.get("file")
    if (
        not isinstance(name, str)
        or not name
        or Path(name).name != name
        or name.startswith(".")
        or name in seen
    ):
        raise ValueError(f"{manifest_path}: invalid or duplicate model file {name!r}")
    target = source / name
    if not target.is_file():
        raise FileNotFoundError(f"{manifest_path}: missing model file {name}")
    content = target.read_bytes()
    digest = _sha256(content)
    expected = entry.get("sha256")
    if not _is_sha256(expected) or digest != expected:
        raise ValueError(f"{target}: SHA-256 differs from manifest")
    check_no_local_paths(target, content)
    return name, len(content), digest


def _validate_companion_vectors(
    source: Path, *, vectors: Path | None, allow_no_vectors: bool
) -> Path | None:
    if vectors is not None:
        resolved = vectors.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"test vectors file not found: {vectors}")
        _check_companion_vectors_file(resolved, expected_model_file=source.name)
        return resolved

    candidates = [source.with_suffix(".vectors.json"), source.with_suffix(".json")]
    for candidate in candidates:
        if candidate.is_file():
            _check_companion_vectors_file(candidate, expected_model_file=source.name)
            return candidate
    if allow_no_vectors:
        return None
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"no test vectors found for {source} (checked {searched}; "
        "pass --vectors or --allow-no-vectors)"
    )


def _check_companion_vectors_file(path: Path, *, expected_model_file: str) -> None:
    content = path.read_bytes()
    check_no_local_paths(path, content)
    try:
        document = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: invalid test vectors JSON ({error})") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path}: expected a JSON object")
    decisions = document.get("decisions")
    if not isinstance(decisions, list) or not decisions:
        raise ValueError(f"{path}: test vectors must contain a non-empty 'decisions' list")
    model_file = document.get("model_file")
    if model_file is not None and model_file != expected_model_file:
        raise ValueError(f"{path}: vectors target {model_file!r}, expected {expected_model_file!r}")


def _parse_binary_bundle(
    source: Path, data: bytes, magic: bytes, label: str
) -> tuple[dict[str, Any], bytes]:
    prefix_length = len(magic) + 4
    if len(data) < prefix_length or data[: len(magic)] != magic:
        raise ValueError(f"{source}: not a {label} file (bad magic)")
    (header_length,) = struct.unpack_from("<I", data, len(magic))
    header_end = prefix_length + header_length
    if header_end > len(data):
        raise ValueError(f"{source}: truncated {label} header")
    try:
        header = json.loads(data[prefix_length:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{source}: invalid {label} JSON header ({error})") from error
    if not isinstance(header, dict):
        raise ValueError(f"{source}: {label} header must be a JSON object")
    return header, data[header_end:]


def _choose_action(source: Path, destination: Path, *, overwrite: bool) -> str:
    """What installing `source` as `destination` does, or an error when it must not."""
    if source == destination.resolve():
        return ALREADY_IN_PLACE
    if not destination.exists():
        return COPIED
    if not overwrite:
        raise FileExistsError(
            f"model already exists at {destination}: released names are immutable "
            "(choose a new --name or pass --overwrite)"
        )
    if source.is_dir() and not destination.is_dir():
        raise ValueError(f"destination exists and is not a directory: {destination}")
    if not source.is_dir() and destination.is_dir():
        raise ValueError(f"destination exists and is a directory: {destination}")
    return OVERWRITTEN


def _choose_checkpoint_action(source: Path, destination: Path, *, overwrite: bool) -> str:
    if destination.is_file() and destination.read_bytes() == source.read_bytes():
        return ALREADY_IN_PLACE
    return _choose_action(source, destination, overwrite=overwrite)


def _choose_provenance_action(record: Provenance, destination: Path, *, overwrite: bool) -> str:
    if not destination.is_file():
        return COPIED
    if destination.read_bytes() == record.to_bytes():
        return ALREADY_IN_PLACE
    if not overwrite and not record.continues(provenance.load(destination)):
        raise FileExistsError(
            f"another provenance exists at {destination} (pass --overwrite to replace it)"
        )
    return OVERWRITTEN


def _install_provenance(content: bytes | None, destination: Path) -> None:
    """Put the record next to the model, or remove the one of the model replaced."""
    if content is None:
        destination.unlink(missing_ok=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.tmp-", dir=destination.parent
    ) as staging:
        written = Path(staging) / destination.name
        written.write_bytes(content)
        os.replace(written, destination)


def _install_candidate(
    checked: CandidateCheck, destination: Path, record: bytes | None, *, overwrite: bool
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if checked.kind == ARMY_GENERAL_KIND:
        _install_directory(
            checked.source, destination, list(checked.files), record, overwrite=overwrite
        )
    else:
        _install_file(checked.source, destination, overwrite=overwrite)


def _install_file(source: Path, destination: Path, *, overwrite: bool) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.tmp-",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            with source.open("rb") as reader:
                shutil.copyfileobj(reader, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary_path, destination)
            temporary_path = None
        else:
            os.link(temporary_path, destination)
            temporary_path.unlink()
            temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _install_directory(
    source: Path,
    destination: Path,
    filenames: list[str],
    record: bytes | None,
    *,
    overwrite: bool,
) -> None:
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        for name in filenames:
            shutil.copyfile(source / name, staging / name)
        if record is not None:
            (staging / provenance.FILE_NAME).write_bytes(record)
        if not destination.exists():
            staging.rename(destination)
            return
        if not overwrite:
            raise FileExistsError(f"model already exists at {destination}")
        backup = destination.parent / f".{destination.name}.old-{secrets.token_hex(4)}"
        destination.rename(backup)
        try:
            staging.rename(destination)
        except BaseException:
            if not destination.exists() and backup.exists():
                backup.rename(destination)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _update_shipped_manifest(
    kind: str, name: str, *, manifest_path: Path | None, dry_run: bool
) -> str:
    target = shipped_models.MANIFEST if manifest_path is None else manifest_path
    current = shipped_models.load_shipped_models(target)
    before = target.read_text(encoding="utf-8")
    updated = replace(current, **{kind: name})
    after = (
        shipped_models.format_shipped_models(updated)
        if dry_run
        else shipped_models.write_shipped_models(updated, manifest=target)
    )
    if before == after:
        return ""
    diff_lines = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile="a/reason8/bot/shipped_models.toml",
        tofile="b/reason8/bot/shipped_models.toml",
    )
    return "".join(diff_lines)


def _run_models_sync(*, dry_run: bool, s3_uri: str | None, data_directory: Path) -> dict[str, Any]:
    from reason8.data import storage, sync

    bucket = storage.configured_bucket(s3_uri)
    if bucket is None:
        raise ValueError(f"no S3 location: pass --s3-uri or set {storage.S3_URI_VARIABLE}")
    summary = sync.sync_area(
        bucket,
        "models",
        sync.PUSH,
        data_directory=data_directory,
        dry_run=dry_run,
        log=lambda line: print(line, file=sys.stderr),
    )
    return {
        "files": summary.files,
        "already_there": summary.already_there,
        "copied": summary.copied,
        "bytes": summary.bytes,
    }


def _manifest_model_files(manifest: Mapping[str, Any], key: str = "") -> list[Mapping[str, Any]]:
    """Every manifest entry that names a file and its SHA-256, excluding test vectors."""
    if key == ARMY_GENERAL_VECTORS:
        return []
    found: list[Mapping[str, Any]] = (
        [manifest] if "file" in manifest and "sha256" in manifest else []
    )
    for name, value in manifest.items():
        if isinstance(value, Mapping):
            found.extend(_manifest_model_files(value, name))
    return found


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == SHA256_LENGTH
        and all(ch in "0123456789abcdef" for ch in value)
    )
