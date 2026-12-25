from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from reason8 import cli
from reason8.policy import export, network, samples
from tests.portable import assert_no_local_paths


def _write_checkpoint(
    path: Path,
    model: network.Policy,
    samples_directory: str | None = "policy_samples_v4-v5",
    built_at: str | None = None,
) -> Path:
    document: dict[str, Any] = {
        "format": "reason8.neural-policy/2",
        "name": "test_policy",
        "shape": model.shape.to_json(),
        "state": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "config": {"name": "test_policy"},
        "training": {
            "trained_at": "2026-12-09T00:00:00+00:00",
            "code": "test",
            "weights": network.weights(model),
            "multiply_adds": network.multiply_adds(model.shape),
        },
    }
    if samples_directory is not None:
        document["samples"] = {"directory": samples_directory}
        if built_at is not None:
            document["samples"]["built_at"] = built_at
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(document, path)
    return path


def _write_samples_manifest(
    directory: Path,
    inputs: dict[str, Any],
    policy_table: str = "policy_v2",
    **extra: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": samples.FORMAT,
        "policy_table": policy_table,
        "inputs": inputs,
        **extra,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def _write_policy_table(data_root: Path, table_name: str = "policy_v2") -> None:
    table_dir = data_root / "datasets" / table_name
    table_dir.mkdir(parents=True, exist_ok=True)
    (table_dir / "manifest.json").write_text("{}")


def test_validate_inputs_rejects_mismatched_unit_types() -> None:
    model, inputs = export.synthetic_model()
    shape = network.Shape(
        answers=len(inputs["answers"]),
        unit_types=674,
        roles=len(inputs["roles"]),
        numeric=len(inputs["numeric"]),
        categories=model.shape.categories,
    )
    mismatched = copy.deepcopy(inputs)
    mismatched["unit_types"] = [f"unit_{index}" for index in range(617)]
    with pytest.raises(ValueError, match=r"unit_types: model expects 674, samples have 617"):
        export.validate_inputs(shape, mismatched)


def test_validate_inputs_rejects_mismatched_answers() -> None:
    model, inputs = export.synthetic_model()
    mismatched = copy.deepcopy(inputs)
    mismatched["answers"] = inputs["answers"][:-1]
    with pytest.raises(ValueError, match=r"answers: model expects 7, samples have 6"):
        export.validate_inputs(model.shape, mismatched)


def test_validate_inputs_rejects_mismatched_roles() -> None:
    model, inputs = export.synthetic_model()
    mismatched = copy.deepcopy(inputs)
    mismatched["roles"] = ["economy", "combat"]
    with pytest.raises(ValueError, match=r"roles: model expects 3, samples have 2"):
        export.validate_inputs(model.shape, mismatched)


def test_validate_inputs_requires_roles_when_strategy_enabled() -> None:
    model, inputs = export.synthetic_model()
    strategy_shape = network.Shape(
        answers=model.shape.answers,
        unit_types=model.shape.unit_types,
        roles=model.shape.roles,
        numeric=model.shape.numeric,
        categories=model.shape.categories,
        use_strategy=True,
    )
    without_roles = copy.deepcopy(inputs)
    del without_roles["roles"]
    export.validate_inputs(model.shape, without_roles)
    with pytest.raises(ValueError, match=r"roles: model expects 3, samples have none"):
        export.validate_inputs(strategy_shape, without_roles)


def test_validate_inputs_rejects_mismatched_numeric() -> None:
    model, inputs = export.synthetic_model()
    mismatched = copy.deepcopy(inputs)
    mismatched["numeric"] = [*inputs["numeric"], "extra_feature"]
    with pytest.raises(ValueError, match=r"numeric: model expects 5, samples have 6"):
        export.validate_inputs(model.shape, mismatched)


def test_validate_inputs_rejects_mismatched_categorical_cardinality() -> None:
    model, inputs = export.synthetic_model()
    mismatched = copy.deepcopy(inputs)
    mismatched["categorical"]["faction"] = ["Armada", "Cortex", "Legion"]
    with pytest.raises(
        ValueError,
        match=r"categorical: faction \(model expects 3, samples have 4\)",
    ):
        export.validate_inputs(model.shape, mismatched)


def test_validate_inputs_rejects_mismatched_categorical_column_count() -> None:
    model, inputs = export.synthetic_model()
    mismatched = copy.deepcopy(inputs)
    mismatched["categorical"]["map_kind"] = ["land", "sea"]
    with pytest.raises(
        ValueError, match=r"categorical: model expects \(3, 3\), samples have \(3, 3, 3\)"
    ):
        export.validate_inputs(model.shape, mismatched)


def test_write_file_rejects_mismatched_inputs_without_creating_output(tmp_path: Path) -> None:
    model, inputs = export.synthetic_model()
    mismatched = copy.deepcopy(inputs)
    mismatched["unit_types"] = inputs["unit_types"][:-1]
    out = tmp_path / "should_not_exist.r8onnx"
    with pytest.raises(ValueError, match="--samples"):
        export.write_file(out, model, mismatched, {"name": "test", "skill_quantiles": {}})
    assert not out.exists()


def test_an_interrupted_export_leaves_the_earlier_file_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, inputs = export.synthetic_model()
    monkeypatch.setattr(export, "_onnx_subgraphs", lambda _model: {})
    out = tmp_path / "policy.r8onnx"
    export.write_file(out, model, inputs, {"name": "first", "skill_quantiles": {}})
    whole = out.read_bytes()

    def disk_full(*_args: Any) -> bytes:
        raise OSError("No space left on device")

    # only the export's name for it: pytest-xdist's workers talk through struct.pack
    monkeypatch.setattr(export, "struct", SimpleNamespace(pack=disk_full))
    with pytest.raises(OSError, match="No space left"):
        export.write_file(out, model, inputs, {"name": "second", "skill_quantiles": {}})
    assert out.read_bytes() == whole


def test_policy_export_defaults_samples_from_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export, "skill_quantiles", lambda _path=None: {"0.9": 40.0})
    monkeypatch.setattr(export, "_onnx_subgraphs", lambda _model: {})
    _write_policy_table(tmp_path)

    model, v5_inputs = export.synthetic_model()
    v4_inputs = copy.deepcopy(v5_inputs)
    v4_inputs["unit_types"] = v5_inputs["unit_types"][:-1]

    # Both default v4 and checkpoint's recorded v4-v5 exist; export must pick v4-v5.
    _write_samples_manifest(tmp_path / "cache" / samples.NAME, v4_inputs)
    _write_samples_manifest(tmp_path / "cache" / "policy_samples_v4-v5", v5_inputs)

    checkpoint = _write_checkpoint(tmp_path / "models" / "v5.pt", model, "policy_samples_v4-v5")
    out = tmp_path / "out" / "v5.r8onnx"

    assert cli.main(["policy", "export", str(checkpoint), "--out", str(out)]) == 0
    header = export.read_header(out)
    assert header["inputs"]["unit_types"] == v5_inputs["unit_types"]
    assert header["training"]["samples"] == "policy_samples_v4-v5"


def test_policy_export_falls_back_to_default_when_checkpoint_has_no_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export, "skill_quantiles", lambda _path=None: {})
    monkeypatch.setattr(export, "_onnx_subgraphs", lambda _model: {})
    _write_policy_table(tmp_path)

    model, inputs = export.synthetic_model()
    _write_samples_manifest(tmp_path / "cache" / samples.NAME, inputs)

    checkpoint = _write_checkpoint(tmp_path / "models" / "legacy.pt", model, samples_directory=None)
    out = tmp_path / "out" / "legacy.r8onnx"

    assert cli.main(["policy", "export", str(checkpoint), "--out", str(out)]) == 0
    header = export.read_header(out)
    assert header["inputs"]["unit_types"] == inputs["unit_types"]


def test_policy_export_explicit_samples_overrides_checkpoint_and_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export, "skill_quantiles", lambda _path=None: {})
    _write_policy_table(tmp_path)

    model, matching_inputs = export.synthetic_model()
    override_inputs = copy.deepcopy(matching_inputs)
    override_inputs["unit_types"] = [f"custom_{index}" for index in range(model.shape.unit_types)]
    mismatched_inputs = copy.deepcopy(matching_inputs)
    mismatched_inputs["unit_types"] = matching_inputs["unit_types"][:-1]

    override_dir = _write_samples_manifest(tmp_path / "custom_samples", override_inputs)
    mismatched_dir = _write_samples_manifest(tmp_path / "bad_samples", mismatched_inputs)
    checkpoint = _write_checkpoint(
        tmp_path / "models" / "v5.pt", model, samples_directory="missing_samples"
    )

    out = tmp_path / "out" / "override.r8onnx"
    assert (
        cli.main(
            [
                "policy",
                "export",
                str(checkpoint),
                "--samples",
                str(override_dir),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert export.read_header(out)["inputs"]["unit_types"] == override_inputs["unit_types"]

    bad_out = tmp_path / "out" / "bad.r8onnx"
    with pytest.raises(ValueError, match="unit_types"):
        cli.main(
            [
                "policy",
                "export",
                str(checkpoint),
                "--samples",
                str(mismatched_dir),
                "--out",
                str(bad_out),
            ]
        )
    assert not bad_out.exists()


def test_policy_export_raises_when_recorded_samples_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export, "skill_quantiles", lambda _path=None: {})
    _write_policy_table(tmp_path)

    model, inputs = export.synthetic_model()
    # Even when default policy_samples_v4 exists, a missing recorded directory must error.
    _write_samples_manifest(tmp_path / "cache" / samples.NAME, inputs)
    checkpoint = _write_checkpoint(
        tmp_path / "models" / "v5.pt", model, samples_directory="policy_samples_v4-v5"
    )
    out = tmp_path / "out" / "v5.r8onnx"

    with pytest.raises(FileNotFoundError, match=r"policy_samples_v4-v5.*--samples"):
        cli.main(["policy", "export", str(checkpoint), "--out", str(out)])
    assert not out.exists()


def test_policy_export_refuses_samples_rebuilt_under_the_recorded_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export, "skill_quantiles", lambda _path=None: {})
    monkeypatch.setattr(export, "_onnx_subgraphs", lambda _model: {})
    _write_policy_table(tmp_path)
    model, inputs = export.synthetic_model()
    first, second = "2026-12-01T00:00:00+00:00", "2026-12-20T00:00:00+00:00"
    checkpoint = _write_checkpoint(tmp_path / "old.pt", model, "rebuilt", built_at=first)
    out = tmp_path / "old.r8onnx"

    directory = tmp_path / "cache" / "rebuilt"
    # as many unit types as before, in another order
    reordered = inputs | {"unit_types": inputs["unit_types"][::-1]}
    _write_samples_manifest(directory, reordered, built_at=second)
    with pytest.raises(FileNotFoundError, match=rf"{second.replace('+', '.')}.*--samples"):
        cli.main(["policy", "export", str(checkpoint), "--out", str(out)])
    assert not out.exists()

    _write_samples_manifest(directory, inputs, built_at=first)
    assert cli.main(["policy", "export", str(checkpoint), "--out", str(out)]) == 0


def test_exported_bundle_names_nothing_of_the_exporting_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export, "skill_quantiles", lambda _path=None: {})
    _write_policy_table(tmp_path)
    model, inputs = export.synthetic_model()
    samples_dir = _write_samples_manifest(tmp_path / "cache" / "my_samples", inputs)

    checkpoint = _write_checkpoint(tmp_path / "models" / "v5.pt", model, str(samples_dir))
    out = tmp_path / "out" / "v5.r8onnx"
    export.export(checkpoint, None, out)

    assert_no_local_paths(out)
    assert export.read_header(out)["training"]["samples"] == "my_samples"


@pytest.mark.parametrize(
    "vectors", [export.VECTORS, export.ATTENTION_VECTORS, export.FACTORY_VECTORS]
)
def test_committed_bundles_name_nothing_of_the_exporting_machine(vectors: Path) -> None:
    assert_no_local_paths(vectors.with_suffix(export.SUFFIX))
