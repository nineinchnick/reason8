"""Tests for ``reason8 army export-general`` and retreat-tree bundling."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from reason8 import cli
from reason8.army import general, general_export
from reason8.bot import provenance
from tools import export_army_general


def _make_retreat_source(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    trees = b'{"format":"reason8.army-trees/1","trees":[]}\n'
    units = b'{"classes":["raider"],"units":{"armpw":{"class":"raider"}}}\n'
    (directory / "retreat_trees.json").write_bytes(trees)
    (directory / "retreat_units.json").write_bytes(units)
    retreat = {
        "cut": 0.8,
        "inputs": ["metal"],
        "trees": {
            "file": "retreat_trees.json",
            "sha256": hashlib.sha256(trees).hexdigest(),
        },
        "units": {
            "file": "retreat_units.json",
            "sha256": hashlib.sha256(units).hexdigest(),
        },
    }
    (directory / "manifest.json").write_text(
        json.dumps({"format": export_army_general.FORMAT, "retreat": retreat}, indent=1) + "\n",
        encoding="utf-8",
    )
    return retreat


def _fake_export(
    out: Path,
    run: Path,
    packed: Path,
    *,
    policy: Path | None = None,
    unit_classes: Path | None = None,
    games: Path | None = None,
    ping_thresholds: tuple[float, ...] = export_army_general.DEFAULT_PING_THRESHOLDS,
) -> None:
    export_army_general.write_synthetic(out, seed=19, pings=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["pings"]["thresholds"] = [float(value) for value in ping_thresholds]
    manifest["test_args"] = {
        "run": str(run),
        "packed": str(packed),
        "policy": str(policy) if policy else None,
        "unit_classes": str(unit_classes) if unit_classes else None,
        "games": str(games) if games else None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


def test_defaults_match_tools_export_army_general():
    assert general_export.DEFAULT_PING_THRESHOLDS == export_army_general.DEFAULT_PING_THRESHOLDS
    assert len(general_export.DEFAULT_PING_THRESHOLDS) == len(general.PING_KINDS)


def test_general_export_module_does_not_import_heavy_dependencies():
    code = (
        "import sys\n"
        "from reason8.army import general_export\n"
        "heavy = [\n"
        "    name for name in ('torch', 'duckdb', 'xgboost', 'boto3') if name in sys.modules\n"
        "]\n"
        "assert not heavy, f'unexpectedly imported: {heavy}'\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_export_general_delegates_bundles_retreat_and_verifies(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export_army_general, "export", _fake_export)

    retreat_dir = tmp_path / "models" / "army_general_v4"
    expected_retreat = _make_retreat_source(retreat_dir)

    out = tmp_path / "exported" / "army_general_v5"
    run_dir = tmp_path / "run"
    packed_dir = tmp_path / "packed"
    unit_classes = tmp_path / "unit_kinds.parquet"
    policy_table = tmp_path / "policy_v2"

    exit_code = cli.main(
        [
            "army",
            "export-general",
            str(run_dir),
            "--packed",
            str(packed_dir),
            "--out",
            str(out),
            "--policy-table",
            str(policy_table),
            "--unit-classes",
            str(unit_classes),
            "--retreat-from",
            "army_general_v4",
            "--ping-thresholds",
            "0.55",
            "0.7",
            "0.85",
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["out"] == str(out)
    assert summary["format"] == export_army_general.FORMAT
    assert summary["has_retreat"] is True
    assert summary["has_pings"] is True
    assert summary["general_error"] <= export_army_general.TOLERANCE
    assert summary["retreat_from"] == str(retreat_dir.resolve())
    assert set(summary["files"]) == {
        "manifest.json",
        "general.onnx",
        "unit_classes.json",
        "maps.json",
        "vectors.json",
        "retreat_trees.json",
        "retreat_units.json",
    }

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["retreat"] == expected_retreat
    assert manifest["pings"]["thresholds"] == [0.55, 0.7, 0.85]
    assert manifest["test_args"] == {
        "run": str(run_dir),
        "packed": str(packed_dir),
        "policy": str(policy_table),
        "unit_classes": str(unit_classes),
        "games": None,
    }
    assert (out / "retreat_trees.json").read_bytes() == (
        retreat_dir / "retreat_trees.json"
    ).read_bytes()
    assert (out / "retreat_units.json").read_bytes() == (
        retreat_dir / "retreat_units.json"
    ).read_bytes()


TRAINING = {
    "command": "python -m tools.army_general_train fit $DATA_DIR/packed $DATA_DIR/runs/v5",
    "code": {"commit": "2" * 40, "dirty": True},
}


@pytest.mark.parametrize("recorded", [TRAINING, {}], ids=["recorded", "older run"])
def test_export_general_records_the_training_and_the_export(
    tmp_path, monkeypatch, capsys, recorded
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(export_army_general, "export", _fake_export)
    retreat_dir = tmp_path / "data" / "models" / "army_general_v4"
    _make_retreat_source(retreat_dir)
    run = tmp_path / "data" / "runs" / "v5"
    run.mkdir(parents=True)
    (run / "model.pt").write_bytes(b"weights")
    settings = {"seed": 3, "without": ["heading"], "channels": ["own_army"], "train_games": None}
    settings["pack_sha256"] = "1" * 64
    (run / "history.json").write_text(json.dumps(recorded | {"settings": settings, "history": []}))
    packed = tmp_path / "packed"
    packed.mkdir()
    (packed / "pack.json").write_text("{}")
    out = tmp_path / "army_general_v5"
    command = ["army", "export-general", str(run), f"--packed={packed}", f"--out={out}"]
    assert cli.main([*command, "--retreat-from=army_general_v4"]) == 0

    content = (out / "provenance.json").read_bytes()
    summary = json.loads(capsys.readouterr().out)
    assert summary["provenance"] == hashlib.sha256(content).hexdigest()
    assert str(tmp_path) not in content.decode()
    training, export = provenance.load(out / "provenance.json").stages
    model = provenance.describe_file(run / "model.pt")
    assert model.name == "$DATA_DIR/runs/v5/model.pt"
    assert (training.stage, training.outputs) == ("train", (model,))
    assert training.command == recorded.get("command")
    code = recorded.get("code", {"commit": None, "dirty": False})
    assert {"commit": training.commit, "dirty": training.dirty} == code
    assert training.summary == f'seed 3, without ["heading"], pack_sha256 "{"1" * 64}"'
    assert training.inputs[0].sha256 == "1" * 64

    assert export.command == (
        "reason8 army export-general $DATA_DIR/runs/v5 --packed=<packed> "
        "--out=<army_general_v5> --retreat-from=army_general_v4"
    )
    assert export.commit == provenance.code_version()["commit"]
    assert export.inputs == (
        model,
        provenance.describe_file(packed / "pack.json"),
        provenance.describe_file(retreat_dir / "manifest.json"),
    )
    hashes = {file.name: file.sha256 for file in export.outputs}
    hashes["vectors.json"] = summary["files"]["vectors.json"]
    assert hashes == summary["files"]
    assert export.summary == (
        "learned retreat of army_general_v4; "
        "ping thresholds need_help 0.5, enemy_weak 0.65, enemy_coming 0.9"
    )
    assert "provenance" not in (out / "manifest.json").read_text()


def test_export_general_fails_fast_on_invalid_retreat_without_running_export(tmp_path, monkeypatch):
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("export should not run when retreat source is invalid")

    monkeypatch.setattr(export_army_general, "export", fail_if_called)

    # Missing folder
    with pytest.raises(FileNotFoundError, match="retreat source folder not found"):
        general_export.export_general(
            tmp_path / "out_missing",
            tmp_path / "run",
            tmp_path / "packed",
            retreat_from=tmp_path / "does_not_exist",
        )
    assert not called
    assert not (tmp_path / "out_missing").exists()

    # Corrupt retreat hash
    retreat_dir = tmp_path / "corrupt_retreat"
    _make_retreat_source(retreat_dir)
    (retreat_dir / "retreat_trees.json").write_bytes(b'{"tampered": true}\n')
    with pytest.raises(ValueError, match="SHA-256 differs from manifest"):
        general_export.export_general(
            tmp_path / "out_corrupt",
            tmp_path / "run",
            tmp_path / "packed",
            retreat_from=retreat_dir,
        )
    assert not called
    assert not (tmp_path / "out_corrupt").exists()

    # Missing retreat section
    no_retreat = tmp_path / "no_retreat"
    no_retreat.mkdir()
    (no_retreat / "manifest.json").write_text(json.dumps({"format": export_army_general.FORMAT}))
    with pytest.raises(ValueError, match="missing 'retreat' section"):
        general_export.export_general(
            tmp_path / "out_no_retreat",
            tmp_path / "run",
            tmp_path / "packed",
            retreat_from=no_retreat,
        )
    assert not called

    # Colliding filename in retreat manifest
    colliding = tmp_path / "colliding_retreat"
    _make_retreat_source(colliding)
    manifest = json.loads((colliding / "manifest.json").read_text(encoding="utf-8"))
    manifest["retreat"]["trees"]["file"] = "general.onnx"
    (colliding / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="collides with general bundle"):
        general_export.verify_retreat_bundle(colliding)


def test_export_general_refuses_overwrite_unless_requested(tmp_path, monkeypatch):
    monkeypatch.setattr(export_army_general, "export", _fake_export)
    out = tmp_path / "army_general_v5"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        general_export.export_general(out, tmp_path / "run", tmp_path / "packed")
    assert sentinel.read_text(encoding="utf-8") == "original"

    summary = general_export.export_general(
        out, tmp_path / "run", tmp_path / "packed", overwrite=True
    )
    assert summary["has_pings"] is True
    assert not sentinel.exists()
    assert (out / "manifest.json").is_file()


def test_export_general_cleans_staging_on_error(tmp_path, monkeypatch):
    def explode(out: Path, *args, **kwargs):
        (out / "partial.bin").write_bytes(b"half")
        raise RuntimeError("boom")

    monkeypatch.setattr(export_army_general, "export", explode)
    parent = tmp_path / "exports"
    out = parent / "candidate"
    with pytest.raises(RuntimeError, match="boom"):
        general_export.export_general(out, tmp_path / "run", tmp_path / "packed")
    assert not out.exists()
    assert list(parent.iterdir()) == []


def test_verify_export_catches_tampered_retreat_file(tmp_path):
    exported = tmp_path / "general"
    export_army_general.write_synthetic(exported, seed=7, pings=False)
    retreat_dir = tmp_path / "older"
    _make_retreat_source(retreat_dir)
    general_export.bundle_retreat(exported, retreat_dir)

    verified = general_export.verify_export(exported)
    assert verified["has_retreat"] is True

    (exported / "retreat_units.json").write_bytes(b'{"tampered": true}\n')
    with pytest.raises(ValueError, match="SHA-256 differs from manifest"):
        general_export.verify_export(exported)


def test_worker_table_without_manifest_extension_cannot_be_carried(tmp_path):
    source = tmp_path / "general"
    _make_retreat_source(source)
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    classes = b"{}"
    (source / "unit_classes.json").write_bytes(classes)
    manifest["unit_classes"] = {
        "file": "unit_classes.json",
        "sha256": hashlib.sha256(classes).hexdigest(),
    }
    units = b'{"units": {}, "workers": {}}'
    (source / "retreat_units.json").write_bytes(units)
    manifest["retreat"]["units"]["sha256"] = hashlib.sha256(units).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Missing or unknown worker retreat format"):
        general_export.verify_retreat_bundle(source)
