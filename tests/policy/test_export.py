from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from reason8 import cli
from reason8.policy import export, network, samples


def _write_checkpoint(
    path: Path,
    model: network.Policy,
    samples_directory: str | None = "policy_samples_v4-v5",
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
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(document, path)
    return path


def _write_samples_manifest(
    directory: Path,
    inputs: dict[str, Any],
    policy_table: str = "policy_v2",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": samples.FORMAT,
        "policy_table": policy_table,
        "inputs": inputs,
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


def test_policy_export_defaults_samples_from_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(export, "skill_quantiles", lambda _path=None: {"0.9": 40.0})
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


def test_onnx_export_optional_cancel_head(tmp_path: Path) -> None:
    import numpy as np

    torch.manual_seed(7)
    base_model, inputs = export.synthetic_model()
    base_out = tmp_path / "no_cancel.r8onnx"
    export.write_file(base_out, base_model, inputs, {"name": "no_cancel", "skill_quantiles": {}})
    base_onnx = export.OnnxPolicy.load(base_out)

    empty = samples._empty(1)
    sample = {
        "numeric": np.zeros((1, base_model.shape.numeric), dtype=np.float32),
        "categorical": np.zeros((1, len(base_model.shape.categories)), dtype=np.int32),
        **{
            name: empty[name].astype(np.float32) if empty[name].dtype == np.float16 else empty[name]
            for name in export.SAMPLE_ARRAYS
            if name not in ("numeric", "categorical")
        },
    }
    base_encoded = base_onnx.encode(sample)
    assert "cancel" not in base_encoded

    cancel_shape = network.Shape(
        answers=base_model.shape.answers,
        unit_types=base_model.shape.unit_types,
        roles=base_model.shape.roles,
        numeric=base_model.shape.numeric,
        categories=base_model.shape.categories,
        use_strategy=False,
        cancel_head=True,
    )
    cancel_model = network.Policy(cancel_shape).eval()
    cancel_out = tmp_path / "with_cancel.r8onnx"
    export.write_file(
        cancel_out, cancel_model, inputs, {"name": "with_cancel", "skill_quantiles": {}}
    )
    cancel_onnx = export.OnnxPolicy.load(cancel_out)
    cancel_encoded = cancel_onnx.encode(sample)
    assert "cancel" in cancel_encoded
    with torch.no_grad():
        torch_batch = {name: torch.from_numpy(arr) for name, arr in sample.items()}
        torso, _ = cancel_model.encode(torch_batch)
        expected = cancel_model.cancel(torso).squeeze(-1).numpy()
    np.testing.assert_allclose(cancel_encoded["cancel"], expected, atol=1e-4)


@pytest.mark.parametrize(
    ("kept_step", "learning_rate", "enabled"), [(1, 1e-3, False), (2, 1e-3, True), (2, 0, False)]
)
def test_export_legacy_cancel_requires_training_before_kept_step(
    tmp_path, monkeypatch, kept_step, learning_rate, enabled
):
    monkeypatch.setattr(export, "skill_quantiles", lambda _: {})
    monkeypatch.setattr(export, "table_state_format", lambda _: 8)
    base, inputs = export.synthetic_model()
    model = network.Policy(replace(base.shape, cancel_head=True))
    directory = _write_samples_manifest(tmp_path / "samples", inputs)
    path = _write_checkpoint(tmp_path / "legacy.pt", model)
    document = torch.load(path, weights_only=False)
    document["config"]["learning_rate"] = learning_rate
    document["training"]["kept_step"] = kept_step
    document["training"]["history"] = [
        {"step": 1, "train": {"cancel": 0.0}, "validation": {"cancel": 0.7}},
        {"step": 2, "train": {"cancel": 0.6}, "validation": {"cancel": 0.5}},
    ]
    torch.save(document, path)

    bundle = tmp_path / "legacy.r8onnx"
    export.export(path, directory, bundle)
    policy = export.OnnxPolicy.load(bundle)
    assert ("cancel" in policy.encode(export.synthetic_batch(inputs, 1))) is enabled
