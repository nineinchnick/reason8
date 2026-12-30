"""Tests for ``reason8 bot promote`` and ``shipped_models.toml`` write helpers."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import boto3
import pytest
import torch
from moto import mock_aws

from reason8 import cli
from reason8.bot import promote, provenance, shipped_models
from reason8.bot.build import ARMY_GENERAL_FORMAT, army_general_files
from reason8.bot.provenance import Artifact, Provenance, Stage

BUCKET_NAME = "reason8-promote-test"
REGION = "eu-central-1"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(path: Path, *, policy: str = "release_policy") -> Path:
    path.write_text(
        f'format = "{shipped_models.FORMAT}"\n'
        f'policy = "{policy}"\n'
        'army_model = "none"\n'
        'army_general = "none"\n',
        encoding="utf-8",
    )
    return path


def _make_policy_file(
    path: Path,
    *,
    format_name: str = promote.POLICY_FORMAT,
    extra_payload: bytes = b"",
    trained_at: str = "2026-12-09T02:13:14+00:00",
    with_vectors: bool = True,
    vectors_suffix: str = ".vectors.json",
) -> Path:
    subgraphs = {
        "encode": b"encode-bytes" + extra_payload,
        "order": b"order-bytes",
        "heads": b"heads-bytes",
        "cell": b"cell-bytes",
    }
    models_meta = {}
    payload = bytearray()
    for name, raw in subgraphs.items():
        models_meta[name] = {"offset": len(payload), "size": len(raw)}
        payload.extend(raw)
    header = {
        "format": format_name,
        "shape": {"answers": 7},
        "inputs": {"answers": ["armmex"]},
        "settings": {"state_format": 8},
        "name": "trained_policy",
        "training": {"trained_at": trained_at},
        "models": models_meta,
        "model_bytes": len(payload),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        promote.POLICY_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + bytes(payload)
    )
    if with_vectors:
        vectors_path = path.with_suffix(vectors_suffix)
        vectors_path.write_text(
            json.dumps({"model_file": path.name, "decisions": [{"inputs": {}, "orders": []}]}),
            encoding="utf-8",
        )
    return path


def _make_checkpoint(path: Path, *, trained_at: str = "2026-12-09T02:13:14+00:00") -> Path:
    torch.save(
        {
            "format": "reason8.neural-policy/2",
            "name": "trained_policy",
            "state": {"weight": torch.ones(2)},
            "config": {"init_from": "/home/alice/data/models/stage1.pt"},
            "training": {"trained_at": trained_at, "torch": torch.__version__},
        },
        path,
    )
    return path


def _make_army_model_file(
    path: Path,
    *,
    format_name: str = promote.ARMY_MODEL_FORMAT,
    header_extra: dict | None = None,
    with_vectors: bool = True,
) -> Path:
    floats = 4
    header = {
        "format": format_name,
        "shape": {"torso": 12},
        "inputs": {"answers": ["hold", "send"]},
        "settings": {"state_format": 8},
        "tensors": [{"name": "w", "shape": [4], "offset": 0}],
        "floats": floats,
        **(header_extra or {}),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        promote.ARMY_MODEL_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + payload
    )
    if with_vectors:
        path.with_suffix(".json").write_text(
            json.dumps({"model_file": path.name, "decisions": [{"inputs": {}, "what": [0.1]}]}),
            encoding="utf-8",
        )
    return path


def _make_army_general_dir(
    directory: Path,
    *,
    onnx_bytes: bytes = b"clean-onnx-payload",
    with_retreat: bool = True,
    with_vectors: bool = True,
    format_name: str = ARMY_GENERAL_FORMAT,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    unit_classes = b'{"armpw":{"class":"raider","metal":54.0}}\n'
    maps_bytes = b'{"metal_spots":{"Test":[[100.0,200.0]]}}\n'
    (directory / "general.onnx").write_bytes(onnx_bytes)
    (directory / "unit_classes.json").write_bytes(unit_classes)
    (directory / "maps.json").write_bytes(maps_bytes)

    manifest: dict = {
        "format": format_name,
        "settings": {"last_frame": None},
        "general": {"file": "general.onnx", "sha256": _sha256(onnx_bytes)},
        "unit_classes": {"file": "unit_classes.json", "sha256": _sha256(unit_classes)},
        "maps": {"file": "maps.json", "sha256": _sha256(maps_bytes)},
    }
    if with_vectors:
        vectors_bytes = b'{"general":[{"inputs":{},"on_map":{},"log_shares":{}}]}\n'
        (directory / "vectors.json").write_bytes(vectors_bytes)
        manifest["vectors"] = {
            "file": "vectors.json",
            "sha256": _sha256(vectors_bytes),
            "tolerance": 1e-4,
        }
    if with_retreat:
        trees_bytes = b'{"format":"reason8.army-trees/1","trees":[]}\n'
        units_bytes = b'{"classes":["raider"],"units":{}}\n'
        (directory / "retreat_trees.json").write_bytes(trees_bytes)
        (directory / "retreat_units.json").write_bytes(units_bytes)
        manifest["retreat"] = {
            "cut": 0.8,
            "trees": {"file": "retreat_trees.json", "sha256": _sha256(trees_bytes)},
            "units": {"file": "retreat_units.json", "sha256": _sha256(units_bytes)},
        }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    return directory


def _write_provenance(model: Path, *, command: str = "reason8 policy export v5.pt") -> Provenance:
    """The record that an export leaves next to `model`."""
    described = model / "manifest.json" if model.is_dir() else model
    export = Stage(stage="export", command=command, outputs=(provenance.describe_file(described),))
    record = Provenance(stages=(export,))
    provenance.companion(model).write_bytes(record.to_bytes())
    return record


def _write_benchmark(path: Path, *, installed: dict | None = None, **played: str) -> Path:
    """A report of `eval scoreboard --json`, as far as promotion reads it: games that loaded
    `played`, from an installation that also held `installed`."""
    candidate = {
        "sha256": {"engine": "e" * 64, "library": "b" * 64, **(installed or {}), **played},
        "played": played,
        "opponent": "BARbLimited",
        "seeds": [105, 106],
        "checks": {"games": 48, "passed": 47, "failed": ["/home/alice/eval/raw/03"]},
        "results": {"Overall": {"wins": 33, "losses": 0, "draws": 15, "wilson95": [0.547, 0.801]}},
    }
    report = {
        "command": "reason8 eval scoreboard $DATA_DIR/eval/v5 --json",
        "code": {"commit": "c" * 40, "dirty": False},
        "candidate": candidate,
    }
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_shipped_models_write_and_round_trip(tmp_path):
    manifest = tmp_path / "shipped_models.toml"
    models = shipped_models.ShippedModels(
        policy="policy_v5",
        army_model="army_v6",
        army_general="army_general_v5",
    )
    written = shipped_models.write_shipped_models(models, manifest=manifest)
    assert written == (
        'format = "reason8.shipped-models/1"\n'
        'policy = "policy_v5"\n'
        'army_model = "army_v6"\n'
        'army_general = "army_general_v5"\n'
    )
    assert shipped_models.load_shipped_models(manifest) == models


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"policy": "none", "army_model": "none", "army_general": "none"}, "policy is required"),
        (
            {"policy": "p.r8onnx", "army_model": "none", "army_general": "none"},
            "without the suffix",
        ),
        (
            {"policy": "p", "army_model": "../bad", "army_general": "none"},
            "model name for army_model",
        ),
    ],
)
def test_shipped_models_write_rejects_invalid_values(tmp_path, kwargs, message):
    manifest = tmp_path / "shipped_models.toml"
    with pytest.raises(ValueError, match=message):
        shipped_models.write_shipped_models(
            shipped_models.ShippedModels(**kwargs), manifest=manifest
        )
    assert not manifest.exists()


def test_promote_cli_help_does_not_import_heavy_dependencies():
    code = (
        "import sys\n"
        "from reason8 import cli\n"
        "try:\n"
        "    cli.main(['bot', 'promote', '--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "heavy = [\n"
        "    name for name in ('torch', 'duckdb', 'xgboost', 'boto3') if name in sys.modules\n"
        "]\n"
        "assert not heavy, f'unexpectedly imported: {heavy}'\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_promote_policy_valid_installs_and_ships_with_diff(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    manifest = _write_manifest(tmp_path / "shipped_models.toml")
    monkeypatch.setattr(shipped_models, "MANIFEST", manifest)

    candidate = _make_policy_file(tmp_path / "scratch" / "candidate_policy.r8onnx")
    exit_code = cli.main(
        [
            "bot",
            "promote",
            "--policy",
            str(candidate),
            "--name",
            "neural_policy_v5",
            "--ship",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    installed = tmp_path / "data" / "models" / "neural_policy_v5.r8onnx"
    assert installed.read_bytes() == candidate.read_bytes()
    assert _sha256(candidate.read_bytes()) in output
    assert '-policy = "release_policy"' in output
    assert '+policy = "neural_policy_v5"' in output
    assert "uv run reason8 sync push models" in output
    assert shipped_models.load_shipped_models(manifest).policy == "neural_policy_v5"


def test_promote_policy_installs_the_checkpoint_next_to_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    candidate = _make_policy_file(tmp_path / "run" / "model.r8onnx")
    checkpoint = _make_checkpoint(tmp_path / "run" / "model.pt")

    command = ["bot", "promote", "--policy", str(candidate), "--name", "policy_v6"]
    assert cli.main(command) == 0

    models = tmp_path / "data" / "models"
    assert sorted(path.name for path in models.iterdir()) == ["policy_v6.pt", "policy_v6.r8onnx"]
    assert (models / "policy_v6.pt").read_bytes() == checkpoint.read_bytes()
    output = capsys.readouterr().out
    assert f"Checkpoint: {checkpoint} (copied)" in output
    assert f"policy_v6.pt: {_sha256(checkpoint.read_bytes())}" in output


def test_promote_dry_run_reports_the_same_choices_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    manifest = _write_manifest(tmp_path / "shipped_models.toml")
    monkeypatch.setattr(shipped_models, "MANIFEST", manifest)
    before = manifest.read_text(encoding="utf-8")
    models = tmp_path / "data" / "models"
    released = _make_policy_file(models / "policy_v5.r8onnx", extra_payload=b"-released")
    released_bytes = released.read_bytes()
    files = sorted(models.iterdir())
    candidate = _make_policy_file(tmp_path / "run" / "model.r8onnx")
    _make_checkpoint(tmp_path / "run" / "model.pt")
    command = ["bot", "promote", "--dry-run", "--ship", "--policy", str(candidate)]

    assert cli.main([*command, "--name", "policy_v6"]) == 0
    output = capsys.readouterr().out
    assert f"Would promote policy 'policy_v6' -> {models / 'policy_v6.r8onnx'}" in output
    assert "model.pt (would be copied)" in output
    assert '+policy = "policy_v6"' in output
    assert "Dry run: nothing was written" in output

    with pytest.raises(SystemExit, match="released names are immutable"):
        cli.main([*command, "--name", "policy_v5"])
    assert cli.main([*command, "--name", "policy_v5", "--overwrite"]) == 0
    assert "policy_v5.r8onnx (would be overwritten)" in capsys.readouterr().out

    assert sorted(models.iterdir()) == files
    assert released.read_bytes() == released_bytes
    assert manifest.read_text(encoding="utf-8") == before


def test_promote_policy_takes_a_checkpoint_from_another_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    candidate = _make_policy_file(tmp_path / "export" / "policy_v6.r8onnx")
    (tmp_path / "training").mkdir()
    checkpoint = _make_checkpoint(tmp_path / "training" / "model.pt")

    without = promote.promote(kind=promote.POLICY_KIND, source=candidate)
    assert without.checkpoint is None
    assert "no .pt file next to" in promote.format_result(without)

    # the installed policy stays as it is; only its missing checkpoint is added
    result = promote.promote(
        kind=promote.POLICY_KIND,
        source=without.destination,
        checkpoint=checkpoint,
        allow_no_vectors=True,
    )
    assert (result.action, result.checkpoint_action) == ("already in place", "copied")
    installed = tmp_path / "data" / "models" / "policy_v6.pt"
    assert installed.read_bytes() == checkpoint.read_bytes()


def test_promote_policy_accepts_the_same_checkpoint_already_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    models = tmp_path / "data" / "models"
    models.mkdir(parents=True)
    installed = _make_checkpoint(models / "policy_v6.pt")
    candidate = _make_policy_file(tmp_path / "run" / "policy_v6.r8onnx")
    (tmp_path / "run" / "policy_v6.pt").write_bytes(installed.read_bytes())

    result = promote.promote(kind=promote.POLICY_KIND, source=candidate)
    assert (result.action, result.checkpoint_action) == ("copied", "already in place")


def test_promote_policy_replaces_another_checkpoint_only_with_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    models = tmp_path / "data" / "models"
    models.mkdir(parents=True)
    installed = _make_checkpoint(models / "policy_v6.pt", trained_at="2026-12-01T00:00:00+00:00")
    before = installed.read_bytes()
    candidate = _make_policy_file(tmp_path / "run" / "policy_v6.r8onnx")
    checkpoint = _make_checkpoint(tmp_path / "run" / "policy_v6.pt")

    with pytest.raises(FileExistsError, match=r"policy_v6\.pt: released names are immutable"):
        promote.promote(kind=promote.POLICY_KIND, source=candidate)
    assert installed.read_bytes() == before
    assert not (models / "policy_v6.r8onnx").exists()

    result = promote.promote(kind=promote.POLICY_KIND, source=candidate, overwrite=True)
    assert (result.action, result.checkpoint_action) == ("copied", "overwritten")
    assert installed.read_bytes() == checkpoint.read_bytes()


def test_promote_policy_leaves_the_checkpoint_when_the_policy_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    models = tmp_path / "data" / "models"
    _make_policy_file(models / "policy_v6.r8onnx", extra_payload=b"-released")
    candidate = _make_policy_file(tmp_path / "run" / "policy_v6.r8onnx")
    _make_checkpoint(tmp_path / "run" / "policy_v6.pt")

    with pytest.raises(FileExistsError, match="released names are immutable"):
        promote.promote(kind=promote.POLICY_KIND, source=candidate)
    assert not (models / "policy_v6.pt").exists()


def test_promote_policy_rejects_a_checkpoint_of_another_training(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    candidate = _make_policy_file(tmp_path / "run" / "policy_v6.r8onnx")
    sibling = _make_checkpoint(
        tmp_path / "run" / "policy_v6.pt", trained_at="2026-12-01T00:00:00+00:00"
    )
    with pytest.raises(ValueError, match="was not exported from it"):
        promote.promote(kind=promote.POLICY_KIND, source=candidate)

    sibling.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="not the checkpoint of a finished training"):
        promote.promote(kind=promote.POLICY_KIND, source=candidate)

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        promote.promote(
            kind=promote.POLICY_KIND, source=candidate, checkpoint=tmp_path / "missing.pt"
        )
    assert not (tmp_path / "data" / "models").exists()


def test_promote_uses_a_checkpoint_only_for_a_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    army = _make_army_model_file(tmp_path / "army_v7.r8army")
    checkpoint = _make_checkpoint(tmp_path / "army_v7.pt")
    with pytest.raises(ValueError, match="--checkpoint is only used with --policy"):
        promote.promote(kind=promote.ARMY_MODEL_KIND, source=army, checkpoint=checkpoint)
    promote.promote(kind=promote.ARMY_MODEL_KIND, source=army)
    installed = tmp_path / "data" / "models"
    assert [path.name for path in installed.iterdir()] == ["army_v7.r8army"]


def test_promote_installs_the_record_with_the_benchmark_at_its_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "runs" / "candidate.r8onnx")
    exported = _write_provenance(policy)
    report = _write_benchmark(tmp_path / "scores.json", policy=_sha256(policy.read_bytes()))
    command = ["bot", "promote", "--policy", str(policy), "--name=v5", f"--benchmark={report}"]

    assert cli.main([*command, "--dry-run"]) == 0
    planned = capsys.readouterr().out
    assert "Provenance: 2 stages (would be copied)" in planned
    assert "  export: reason8 policy export v5.pt" in planned
    assert "  benchmark: reason8 eval scoreboard $DATA_DIR/eval/v5 --json" in planned
    assert not (tmp_path / "data").exists()

    assert cli.main(command) == 0
    installed = tmp_path / "data" / "models" / "v5.provenance.json"
    assert f"v5.provenance.json: {_sha256(installed.read_bytes())}" in capsys.readouterr().out
    export, benchmark = provenance.load(installed).stages
    assert (export,) == exported.stages
    assert benchmark.commit == "c" * 40
    assert benchmark.summary == (
        "33-0-15 (W-L-D) in 48 games against BARbLimited, seeds 105, 106; "
        "wins 68.8% (95% interval 54.7% to 80.1%); replay checks passed: 47 of 48"
    )
    assert benchmark.outputs == (
        Artifact(name="<scores.json>", sha256=_sha256(report.read_bytes())),
    )

    # again, as after a failed upload
    assert (
        cli.main(
            [
                "bot",
                "promote",
                "--policy",
                str(installed.with_name("v5.r8onnx")),
                "--allow-no-vectors",
                f"--benchmark={report}",
            ]
        )
        == 0
    )
    assert "Provenance: 2 stages (already in place)" in capsys.readouterr().out


def _general_roles(general: Path) -> dict[str, str]:
    return {
        "general": _sha256((general / "general.onnx").read_bytes()),
        "general_manifest": _sha256((general / "manifest.json").read_bytes()),
    }


def test_promote_refuses_the_games_of_another_bundle_with_the_same_network(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    played = _make_army_general_dir(tmp_path / "played")
    other = _make_army_general_dir(tmp_path / "other", with_retreat=False)
    report = _write_benchmark(tmp_path / "scores.json", **_general_roles(played))
    with pytest.raises(ValueError, match="games did not play this army_general"):
        promote.promote(kind=promote.ARMY_GENERAL_KIND, source=other, benchmark=report)
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("role", ["general", "general_manifest"])
def test_promote_asks_for_both_the_network_and_the_manifest_of_a_general(
    tmp_path, monkeypatch, role
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    general = _make_army_general_dir(tmp_path / "v5")
    played = _general_roles(general) | {role: "0" * 64}
    report = _write_benchmark(tmp_path / "scores.json", **played)
    with pytest.raises(ValueError, match="games did not play this army_general"):
        promote.promote(kind=promote.ARMY_GENERAL_KIND, source=general, benchmark=report)


@pytest.mark.parametrize(
    ("played", "problem"),
    [
        ({"policy": "0" * 64}, r"played \['policy'\] other than they installed"),
        ({"engine": "0" * 64}, r"unsupported played roles \['engine'\]"),
        ({"library": "b" * 64}, r"unsupported played roles \['library'\]"),
        ({"army_model": "0" * 64}, r"unsupported played roles \['army_model'\]"),
        ({"general": "1" * 64}, "only half of an army general"),
        ({"general_manifest": "1" * 64}, "only half of an army general"),
    ],
)
def test_promote_refuses_a_report_that_contradicts_itself(tmp_path, monkeypatch, played, problem):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "v5.r8onnx")
    report = _write_benchmark(tmp_path / "scores.json", policy=_sha256(policy.read_bytes()))
    scores = json.loads(report.read_text())
    scores["candidate"]["played"] |= played
    if played.keys() & {"general", "general_manifest"}:
        scores["candidate"]["sha256"] |= played
    report.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match=problem):
        promote.promote(kind=promote.POLICY_KIND, source=policy, benchmark=report)
    assert not (tmp_path / "data").exists()


def test_promote_takes_no_benchmark_for_an_army_model(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    army = _make_army_model_file(tmp_path / "army_v7.r8army")
    report = _write_benchmark(tmp_path / "scores.json", policy="1" * 64)
    with pytest.raises(ValueError, match="does not show that an army model played"):
        promote.promote(kind=promote.ARMY_MODEL_KIND, source=army, benchmark=report)
    assert not (tmp_path / "data").exists()


def test_promote_refuses_an_installed_general_that_no_game_played(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    general = _make_army_general_dir(tmp_path / "v5")
    report = _write_benchmark(
        tmp_path / "scores.json", installed=_general_roles(general), policy="1" * 64
    )
    with pytest.raises(ValueError, match="games did not play this army_general"):
        promote.promote(kind=promote.ARMY_GENERAL_KIND, source=general, benchmark=report)


def test_promote_refuses_a_report_that_does_not_say_what_was_played(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "v5.r8onnx")
    report = _write_benchmark(tmp_path / "scores.json", policy=_sha256(policy.read_bytes()))
    scores = json.loads(report.read_text())
    del scores["candidate"]["played"]
    report.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="score them again"):
        promote.promote(kind=promote.POLICY_KIND, source=policy, benchmark=report)


def test_promote_adds_a_benchmark_to_an_installed_model(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    general = _make_army_general_dir(tmp_path / "data" / "models" / "v5")
    report = _write_benchmark(tmp_path / "scores.json", **_general_roles(general))
    result = promote.promote(kind=promote.ARMY_GENERAL_KIND, source=general, benchmark=report)
    assert (result.action, result.provenance_action) == ("already in place", "copied")
    installed = provenance.load(general / "provenance.json")
    assert [stage.stage for stage in installed.stages] == ["benchmark"]
    assert installed.names(_sha256((general / "manifest.json").read_bytes()))


def test_promote_installs_a_general_whose_only_record_is_its_benchmark(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    general = _make_army_general_dir(tmp_path / "army_general_v5")
    report = _write_benchmark(tmp_path / "scores.json", **_general_roles(general))
    result = promote.promote(kind=promote.ARMY_GENERAL_KIND, source=general, benchmark=report)
    installed = provenance.load(result.destination / "provenance.json")
    assert [stage.stage for stage in installed.stages] == ["benchmark"]
    assert not (general / "provenance.json").exists()


def test_promote_army_general_carries_its_record(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    general = _make_army_general_dir(tmp_path / "army_general_v5")
    record = _write_provenance(general, command="reason8 army export-general run")
    result = promote.promote(kind=promote.ARMY_GENERAL_KIND, source=general)
    assert provenance.load(result.destination / "provenance.json") == record
    assert "provenance.json" in result.files
    # the bot reads only what the manifest lists
    assert not any("provenance" in name for name in army_general_files(result.destination)[0])


def test_promote_retreat_export_does_not_inherit_the_base_manifest_record(tmp_path, monkeypatch):
    from tools.learned_retreat_train import write_export

    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    base = _make_army_general_dir(tmp_path / "base", with_retreat=False)
    record = _write_provenance(base, command="reason8 army export-general run")
    out = tmp_path / "candidate"
    write_export(Namespace(general=base, out=out), {"cut": 0.8}, {"trees": []}, {"units": {}})

    assert provenance.load(base / provenance.FILE_NAME) == record
    assert not (out / provenance.FILE_NAME).exists()
    result = promote.promote(kind=promote.ARMY_GENERAL_KIND, source=out)
    assert result.action == "copied"
    assert result.provenance is None


def test_promote_takes_a_record_from_another_file(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "v5.r8onnx")
    _write_provenance(policy)
    given = provenance.companion(policy).rename(tmp_path / "made.json")
    result = promote.promote(kind=promote.POLICY_KIND, source=policy, provenance_file=given)
    assert provenance.load(result.destination.with_name("v5.provenance.json")).stages
    with pytest.raises(FileNotFoundError, match="provenance not found"):
        promote.promote(
            kind=promote.POLICY_KIND, source=policy, provenance_file=tmp_path / "missing.json"
        )


def test_promote_without_a_record_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "v5.r8onnx")
    assert cli.main(["bot", "promote", "--policy", str(policy)]) == 0
    assert "Provenance: not recorded" in capsys.readouterr().out
    assert [path.name for path in (tmp_path / "data" / "models").iterdir()] == ["v5.r8onnx"]


@pytest.mark.parametrize("leak", ["/home/alice/v5.pt", r"C:\Users\alice\v5.pt", "/srv/alice/v5.pt"])
def test_promote_refuses_a_record_with_local_paths(tmp_path, monkeypatch, leak):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "v5.r8onnx")
    _write_provenance(policy)
    path = provenance.companion(policy)
    document = json.loads(path.read_text())
    document["stages"][0]["command"] = f"reason8 policy export {leak}"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="local filesystem path"):
        promote.promote(kind=promote.POLICY_KIND, source=policy)
    path.unlink()
    report = _write_benchmark(tmp_path / "scores.json", policy=_sha256(policy.read_bytes()))
    scores = json.loads(report.read_text()) | {"command": f"reason8 eval scoreboard {leak}"}
    report.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="local filesystem path"):
        promote.promote(kind=promote.POLICY_KIND, source=policy, benchmark=report)
    assert not (tmp_path / "data").exists()


def test_promote_refuses_a_record_or_a_benchmark_of_another_model(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "v5.r8onnx")
    report = _write_benchmark(tmp_path / "scores.json", policy="0" * 64)
    with pytest.raises(ValueError, match="games did not play this policy"):
        promote.promote(kind=promote.POLICY_KIND, source=policy, benchmark=report)
    report.write_text('{"baseline": {}}')
    with pytest.raises(ValueError, match="not a report of `eval scoreboard --json`"):
        promote.promote(kind=promote.POLICY_KIND, source=policy, benchmark=report)
    _write_provenance(policy)
    _make_policy_file(policy, extra_payload=b"exported again")
    with pytest.raises(ValueError, match="is not of v5.r8onnx"):
        promote.promote(kind=promote.POLICY_KIND, source=policy)
    assert not (tmp_path / "data").exists()


def test_promote_replaces_another_record_only_with_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "v5.r8onnx")
    _write_provenance(policy)
    installed = promote.promote(kind=promote.POLICY_KIND, source=policy).destination
    other = _write_provenance(policy, command="reason8 policy export other.pt")
    given = provenance.companion(policy)
    options = {"kind": promote.POLICY_KIND, "source": installed, "allow_no_vectors": True}
    with pytest.raises(FileExistsError, match="another provenance"):
        promote.promote(**options, provenance_file=given)
    promote.promote(**options, provenance_file=given, overwrite=True)
    assert provenance.load(provenance.companion(installed)) == other

    # the record of a replaced model does not stay with the new one
    given.unlink()
    _make_policy_file(policy, extra_payload=b"trained again")
    promote.promote(kind=promote.POLICY_KIND, source=policy, overwrite=True)
    assert not provenance.companion(installed).exists()


def test_promote_army_model_valid_installs_and_ships(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    manifest = _write_manifest(tmp_path / "shipped_models.toml")
    candidate = _make_army_model_file(tmp_path / "scratch" / "army_v7.r8army")

    result = promote.promote(
        kind=promote.ARMY_MODEL_KIND,
        source=candidate,
        ship=True,
        manifest_path=manifest,
    )
    assert result.name == "army_v7"
    assert result.action == "copied"
    assert result.destination == tmp_path / "data" / "models" / "army_v7.r8army"
    assert result.destination.read_bytes() == candidate.read_bytes()
    assert shipped_models.load_shipped_models(manifest).army_model == "army_v7"
    assert '+army_model = "army_v7"' in result.toml_diff


def test_promote_army_general_valid_skips_untracked_files_and_ships(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    manifest = _write_manifest(tmp_path / "shipped_models.toml")
    candidate = _make_army_general_dir(tmp_path / "scratch" / "gen_candidate")
    (candidate / "stray_debug.tmp").write_text("do not copy", encoding="utf-8")

    result = promote.promote(
        kind=promote.ARMY_GENERAL_KIND,
        source=candidate,
        name="army_general_v5",
        ship=True,
        manifest_path=manifest,
    )
    assert result.action == "copied"
    assert result.destination == tmp_path / "data" / "models" / "army_general_v5"
    assert not (result.destination / "stray_debug.tmp").exists()
    assert (result.destination / "retreat_trees.json").is_file()
    assert (result.destination / "retreat_units.json").is_file()
    assert (result.destination / "vectors.json").is_file()
    # Installed folder must pass bot build's own army_general_files check.
    files, facts = army_general_files(result.destination)
    assert facts["name"] == "army_general_v5"
    assert "reason8/army_general/retreat_trees.json" in files
    assert shipped_models.load_shipped_models(manifest).army_general == "army_general_v5"


def test_promote_already_in_place_validates_and_ships(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    manifest = _write_manifest(tmp_path / "shipped_models.toml")
    in_place = _make_army_general_dir(tmp_path / "data" / "models" / "army_general_v5")

    result = promote.promote(
        kind=promote.ARMY_GENERAL_KIND,
        source=in_place,
        ship=True,
        manifest_path=manifest,
    )
    assert result.action == "already in place"
    assert (in_place / "general.onnx").is_file()
    assert shipped_models.load_shipped_models(manifest).army_general == "army_general_v5"


@pytest.mark.parametrize(
    "tampered_file",
    ["general.onnx", "unit_classes.json", "retreat_trees.json", "vectors.json"],
)
def test_promote_army_general_rejects_hash_mismatch(tmp_path, monkeypatch, tampered_file):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    manifest = _write_manifest(tmp_path / "shipped_models.toml")
    before = manifest.read_text(encoding="utf-8")
    candidate = _make_army_general_dir(tmp_path / "scratch" / "bad_hash")
    (candidate / tampered_file).write_bytes(b'{"tampered": true}\n')

    with pytest.raises(ValueError, match="SHA-256 differs from manifest"):
        promote.promote(
            kind=promote.ARMY_GENERAL_KIND,
            source=candidate,
            name="army_general_bad",
            ship=True,
            manifest_path=manifest,
        )
    assert not (tmp_path / "data" / "models" / "army_general_bad").exists()
    assert manifest.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "leak",
    [
        b"/home/alice/reason8/model.py",
        b"/Users/alice/reason8/model.py",
        rb"C:\Users\alice\reason8\model.py",
        rb"C:\\Users\\alice\\reason8\\model.py",
    ],
)
def test_promote_rejects_local_path_leaks(tmp_path, monkeypatch, leak):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))

    general_dir = _make_army_general_dir(tmp_path / "leaky_general", onnx_bytes=b"onnx" + leak)
    with pytest.raises(ValueError, match="contains local filesystem path"):
        promote.promote(kind=promote.ARMY_GENERAL_KIND, source=general_dir)

    policy_file = _make_policy_file(tmp_path / "leaky_policy.r8onnx", extra_payload=leak)
    with pytest.raises(ValueError, match="contains local filesystem path"):
        promote.promote(kind=promote.POLICY_KIND, source=policy_file)

    army_file = _make_army_model_file(
        tmp_path / "leaky_army.r8army",
        header_extra={"source": leak.decode("latin-1")},
    )
    with pytest.raises(ValueError, match="contains local filesystem path"):
        promote.promote(kind=promote.ARMY_MODEL_KIND, source=army_file)

    assert not (tmp_path / "data" / "models").exists()


def test_promote_rejects_bad_formats_and_corrupt_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))

    bad_policy = _make_policy_file(
        tmp_path / "bad_fmt.r8onnx", format_name="reason8.neural-policy-onnx/99"
    )
    with pytest.raises(ValueError, match="expected format"):
        promote.promote(kind=promote.POLICY_KIND, source=bad_policy)

    bad_magic = tmp_path / "bad_magic.r8onnx"
    bad_magic.write_bytes(b"NOTMAGIC0000")
    with pytest.raises(ValueError, match="bad magic"):
        promote.promote(kind=promote.POLICY_KIND, source=bad_magic, allow_no_vectors=True)

    bad_general = _make_army_general_dir(
        tmp_path / "bad_general", format_name="reason8.army-general/2"
    )
    with pytest.raises(ValueError, match="expected format"):
        promote.promote(kind=promote.ARMY_GENERAL_KIND, source=bad_general)

    bad_army = _make_army_model_file(
        tmp_path / "bad_army.r8army", format_name="reason8.army-model/1"
    )
    with pytest.raises(ValueError, match="expected format"):
        promote.promote(kind=promote.ARMY_MODEL_KIND, source=bad_army)


def test_promote_requires_test_vectors_unless_allowed(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))

    policy = _make_policy_file(tmp_path / "no_vec.r8onnx", with_vectors=False)
    with pytest.raises(FileNotFoundError, match="no test vectors found"):
        promote.promote(kind=promote.POLICY_KIND, source=policy)
    result = promote.promote(kind=promote.POLICY_KIND, source=policy, allow_no_vectors=True)
    assert result.vectors is None

    general_dir = _make_army_general_dir(tmp_path / "no_vec_gen", with_vectors=False)
    with pytest.raises(ValueError, match="missing 'vectors' section"):
        promote.promote(kind=promote.ARMY_GENERAL_KIND, source=general_dir)
    gen_result = promote.promote(
        kind=promote.ARMY_GENERAL_KIND, source=general_dir, allow_no_vectors=True
    )
    assert gen_result.vectors is None


def test_promote_refuses_overwrite_unless_flag_passed(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    manifest = _write_manifest(tmp_path / "shipped_models.toml")

    first = _make_policy_file(tmp_path / "v1" / "shared_name.r8onnx")
    second = _make_policy_file(
        tmp_path / "v2" / "shared_name.r8onnx", extra_payload=b"-newer-weights"
    )
    promote.promote(kind=promote.POLICY_KIND, source=first)
    installed = tmp_path / "data" / "models" / "shared_name.r8onnx"
    assert installed.read_bytes() == first.read_bytes()

    with pytest.raises(FileExistsError, match="released names are immutable"):
        promote.promote(kind=promote.POLICY_KIND, source=second, ship=True, manifest_path=manifest)
    assert installed.read_bytes() == first.read_bytes()
    assert shipped_models.load_shipped_models(manifest).policy == "release_policy"

    overwritten = promote.promote(
        kind=promote.POLICY_KIND,
        source=second,
        overwrite=True,
        ship=True,
        manifest_path=manifest,
    )
    assert overwritten.action == "overwritten"
    assert installed.read_bytes() == second.read_bytes()
    assert shipped_models.load_shipped_models(manifest).policy == "shared_name"


def test_promote_rejects_invalid_target_names(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    policy = _make_policy_file(tmp_path / "valid.r8onnx")
    for bad_name in ("none", "valid.r8onnx", "../escape"):
        with pytest.raises(ValueError, match="policy|suffix|model name"):
            promote.promote(kind=promote.POLICY_KIND, source=policy, name=bad_name)


def test_promote_sync_dry_run_and_sync_models(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("REASON8_S3_URI", raising=False)

    candidate = _make_army_general_dir(tmp_path / "scratch" / "army_general_v5")
    _write_provenance(candidate)

    with mock_aws():
        client = boto3.client("s3", region_name=REGION)
        client.create_bucket(
            Bucket=BUCKET_NAME, CreateBucketConfiguration={"LocationConstraint": REGION}
        )
        uri = f"s3://{BUCKET_NAME}/shared"

        assert (
            cli.main(
                [
                    "bot",
                    "promote",
                    "--army-general",
                    str(candidate),
                    "--sync-dry-run",
                    "--s3-uri",
                    uri,
                ]
            )
            == 0
        )
        dry_out = capsys.readouterr().out
        assert "to copy" in dry_out
        assert client.list_objects_v2(Bucket=BUCKET_NAME).get("Contents", []) == []

        assert (
            cli.main(
                [
                    "bot",
                    "promote",
                    "--army-general",
                    str(tmp_path / "data" / "models" / "army_general_v5"),
                    "--sync",
                    "--s3-uri",
                    uri,
                ]
            )
            == 0
        )
        sync_out = capsys.readouterr().out
        assert "copied" in sync_out
        keys = sorted(
            item["Key"] for item in client.list_objects_v2(Bucket=BUCKET_NAME).get("Contents", [])
        )
        assert keys == [
            "shared/models/army_general_v5/general.onnx",
            "shared/models/army_general_v5/manifest.json",
            "shared/models/army_general_v5/maps.json",
            "shared/models/army_general_v5/provenance.json",
            "shared/models/army_general_v5/retreat_trees.json",
            "shared/models/army_general_v5/retreat_units.json",
            "shared/models/army_general_v5/unit_classes.json",
            "shared/models/army_general_v5/vectors.json",
        ]


def test_promote_sync_requires_configured_s3_uri(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("REASON8_S3_URI", raising=False)
    policy = _make_policy_file(tmp_path / "ok.r8onnx")
    with pytest.raises(ValueError, match="REASON8_S3_URI"):
        promote.promote(kind=promote.POLICY_KIND, source=policy, sync_mode="dry-run")


def test_promotion_rejects_worker_metadata_without_worker_trees(tmp_path):
    source = _make_army_general_dir(tmp_path / "general")
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["retreat"]["workers"] = {}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="worker retreat format"):
        promote.validate_candidate(kind=promote.ARMY_GENERAL_KIND, source=source)
