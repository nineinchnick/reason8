import json

import pytest

from reason8 import cli
from reason8.context import inputs_and_answers, rebuild
from reason8.policy import command
from reason8.workflow import builder_products, checks


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    root = tmp_path / "candidate build"
    tables = rebuild.names("-trial")
    products = builder_products.declared(root=root, tables=tables)
    return root, tables, products


def test_training_uses_the_shipped_settings_on_the_selected_samples(candidate, tmp_path):
    root, tables, products = candidate
    first, second, export = products
    assert [product.name for product in products] == [
        "builder-stage1",
        "builder-stage2",
        "builder-export",
    ]
    assert first.depends == ("policy samples",)
    assert second.depends == (first.name, "policy samples")
    assert export.depends == (second.name, "policy samples", "policy")
    assert not first.inputs
    initial = _training_args(first)
    tuned = _training_args(second)
    for stage, args in ((first, initial), (second, tuned)):
        assert stage.gpu
        assert stage.required == ("model.pt", "runs.jsonl")
        assert args.samples == tables["policy samples"]
        assert args.out == root / f"{stage.name}.building"
        assert args.name == "model"
        assert args.no_strategy and not args.no_entities
        assert args.batch == 1024
        assert args.entity_size == 64
        assert (args.attention_layers, args.attention_heads) == (2, 4)
        assert (args.attention_nearest, args.attention_spots) == (96, 24)

    assert initial.loss_weighting == "uniform"
    assert (initial.epochs, initial.seed, initial.learning_rate) == (10, 1, 0.001)
    assert initial.init_from is None
    assert not initial.outcome_weights and not initial.action_weights

    assert tuned.init_from == root / "builder-stage1/model.pt"
    assert (tuned.epochs, tuned.seed, tuned.learning_rate) == (2, 0, 0.0003)
    assert tuned.loss_weighting == "sqrt"
    assert tuned.kl_weight == 0.05
    assert tuned.outcome_weights and tuned.action_weights
    assert tuned.objectives_dir == tmp_path / "player-objectives"
    assert second.inputs == (
        tuned.objectives_dir / "players.parquet",
        tuned.objectives_dir / "minutes.parquet",
        tuned.objectives_dir / "unit_types.parquet",
    )


def test_training_reserves_both_checkpoints_even_on_small_samples(candidate):
    _, _, (first, second, _) = candidate
    for stage, model_bytes, ledger_bytes in (
        (first, 2_785_824, 1_673),
        (second, 2_781_448, 2_021),
    ):
        cost = stage.measured
        assert not _training_args(stage).compile
        assert cost.processes == 2
        assert cost.main_process_gb >= 18
        assert cost.size_gb.scaled(60) == cost.size_gb.scaled(5520)
        assert cost.peak_disk_gb.scaled(60) == cost.peak_disk_gb.scaled(5520)
        assert cost.size_gb.scaled(60) * checks.GB >= model_bytes + ledger_bytes
        assert cost.peak_disk_gb.scaled(60) * checks.GB >= 2 * 5 * model_bytes


@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize("custom_inputs", [False, True])
def test_vectors_export_beside_a_private_checkpoint_and_report_the_check(
    candidate, monkeypatch, exit_code, custom_inputs
):
    root, tables, products = candidate
    inputs = inputs_and_answers.default_path()
    if custom_inputs:
        inputs = root / "selected inputs.json"
        selected = builder_products.declared(root=root, tables=tables, inputs=inputs)
        assert selected[:2] == products[:2]
        products = selected
    export = products[-1]
    assert not export.gpu
    assert export.inputs == (inputs,)
    assert export.required == ("model.r8onnx", "model.vectors.json")
    samples = tables["policy samples"]
    samples.mkdir(parents=True)
    (samples / "manifest.json").write_text(json.dumps({"policy_table": tables["policy"].name}))
    model = root / "builder-stage2/model.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"trained")
    building = root / "builder-export.building"
    building.mkdir()

    def check_vectors(args):
        assert args.action == "vectors"
        assert args.model == building / "model.pt"
        assert args.model.read_bytes() == b"trained"
        assert args.samples == samples
        assert args.inputs == inputs
        assert args.out == building / "model.vectors.json"
        args.model.with_suffix(".r8onnx").touch()
        args.out.touch()
        return exit_code

    monkeypatch.setattr(command, "run", check_vectors)
    ((module, *arguments),) = export.commands
    assert module == "reason8.workflow.builder_products"
    assert builder_products.main(arguments) == exit_code
    assert sorted(path.name for path in building.iterdir()) == sorted(export.required)
    assert list(model.parent.iterdir()) == [model]


def test_export_refuses_samples_that_would_read_the_production_table(candidate, capsys):
    _, tables, (_, _, export) = candidate
    samples = tables["policy samples"]
    samples.mkdir(parents=True)
    production = rebuild.names("")["policy"]
    (samples / "manifest.json").write_text(json.dumps({"policy_table": production.name}))
    ((_, *arguments),) = export.commands
    with pytest.raises(SystemExit) as refused:
        builder_products.main(arguments)
    assert refused.value.code == 2
    assert f"names {production}, expected {tables['policy']}" in capsys.readouterr().err


def _training_args(stage):
    ((module, *arguments),) = stage.commands
    assert module == "reason8.cli"
    args = cli.make_parser().parse_args(arguments)
    assert (args.command, args.action) == ("policy", "train")
    return args
