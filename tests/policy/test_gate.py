"""Tests for the offline gate, on samples and policies whose probabilities are set by hand."""

import copy
import dataclasses
import itertools
import json
import math

import numpy as np
import pytest
import torch

from reason8 import cli
from reason8.policy import export, gate, samples, training

MINUTE = 60 * 30
WEIGHTS = {
    "armmex": 2.0,
    "armwin": 2.0,
    "armsolar": 1.0,
    "armgeo": 1.0,
    "armlab": 2.0,
    "armmoho": 4.0,
    "armfus": 1.0,
    "armafus": 1.0,
    "armageo": 1.0,
    "armshltx": 1.0,
    "armpw": 3.0,
    "stay_idle": 1.0,
    "armllt": 2.0,
    "armdoom": 2.0,
}
ANSWERS = list(WEIGHTS)
T1_ANSWERS = ["armmex", "armwin", "armsolar", "armgeo", "armlab", "armllt"]  # weigh 10
T2_ANSWERS = ["armmoho", "armfus", "armafus", "armageo", "armshltx", "armdoom"]  # weigh 10
FACTORY_ANSWERS = ["armpw", "stay_idle"]  # weigh 4
T1, T2, FACTORY = 1, 2, 3
ARMADA, CORTEX = 0, 1
#: The mask row, frame, faction and player's answer of every step of the split.
STEPS = [
    (builder, minute * MINUTE, faction, answer)
    for minute in (5, 15, 25)
    for faction in (ARMADA, CORTEX)
    for builder, answer in (
        (T1, "armwin"),
        (T1, "armmex"),
        (T1, "armlab"),
        (T2, "armmoho"),
        (T2, "armshltx"),
        (FACTORY, "armpw"),
        (FACTORY, "stay_idle"),
    )
]


def inputs(answers=ANSWERS):
    index = {answer: position for position, answer in enumerate(answers)}
    allowed = (ANSWERS, T1_ANSWERS, T2_ANSWERS, FACTORY_ANSWERS)
    return samples.Inputs(
        answers=list(answers),
        numeric=["time_s", "metal"],
        categorical={"faction": ["Armada", "Cortex"]},
        roles=["mex"],
        unit_types=["armck", "corak", "<radar>"],
        masks=[[index[answer] for answer in row if answer in index] for row in allowed],
        mask_index={"game|armck": T1, "game|armack": T2, "game|armlab": FACTORY},
        extractors=["armmex", "armmoho"],
        maps=["Map"],
    ).to_json()


def write_part(directory, steps):
    generator = np.random.default_rng(0)
    arrays = samples._empty(len(steps))
    builder, frame, faction, answer = zip(*steps, strict=True)
    arrays["mask"] = np.array(builder, np.int16)
    arrays["frame"] = np.array(frame, np.int32)
    arrays["categorical"] = np.array(faction, np.int16)[:, None]
    arrays["orders_what"][:, 0] = [ANSWERS.index(name) for name in answer]
    arrays["numeric"] = generator.random((len(steps), 2)).astype(np.float16)
    arrays["units_type"][:, :4] = generator.integers(0, 3, (len(steps), 4))
    arrays["units_dx"][:, :4] = generator.integers(-500, 500, (len(steps), 4))
    arrays["units_flags"][:, :4] = samples.UNIT_PRESENT | samples.UNIT_FINISHED
    factory = samples.BUILDER_KINDS.index("factory")
    other = samples.BUILDER_KINDS.index("construction")
    arrays["builder_kind"] = np.where(arrays["mask"] == FACTORY, factory, other).astype(np.int8)
    arrays["strategy_known"] = np.ones((len(steps), 2), np.uint8)
    directory.mkdir(parents=True)
    for name, array in arrays.items():
        np.save(directory / f"{name}.npy", array)


@pytest.fixture
def directory(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "samples"
    write_part(folder / "validation" / "part-validation-000000", STEPS)
    write_part(folder / "validation" / "part-validation-000001", STEPS)
    manifest = {"built_at": "2026-12-20T00:00:00+00:00", "inputs": inputs()}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def policy(path, *, built_at="2026-12-20T00:00:00+00:00", own=None, **weights):
    """A policy that weighs the answers a builder can give as `WEIGHTS`, but for `weights`."""
    own = own or inputs()
    config = training.Config(use_strategy=False, use_entities=False)
    model = training.make_model({"inputs": own}, config)
    chosen = WEIGHTS | weights
    with torch.no_grad():
        model.what.weight.zero_()
        model.what.bias.copy_(torch.tensor([math.log(chosen[name]) for name in own["answers"]]))
    save(path, model, built_at)
    return path


def save(path, model, built_at):
    document = {
        "shape": model.shape.to_json(),
        "state": model.state_dict(),
        "samples": {"directory": "other", "built_at": built_at},
        "training": {"trained_at": "2026-12-21T00:00:00+00:00"},
    }
    torch.save(document, path)


def failures(document):
    return {
        (check["measure"], check["faction"]) for check in document["checks"] if not check["passed"]
    }


def test_measures_are_those_worked_out_by_hand(directory, tmp_path):
    shipped = policy(tmp_path / "shipped.pt")
    document = gate.run([shipped], shipped, None, directory)
    assert document["parts"] == 2
    found = document["measures"]["shipped"]
    early = found["0-10m"]["all"]["rates"]
    assert early["early_extractors"] == pytest.approx(0.2)
    assert early["wind"] == pytest.approx(0.2)
    assert early["solar"] == pytest.approx(0.1)
    assert early["geothermal"] == pytest.approx(0.1)
    assert early["early_energy"] == pytest.approx(0.4)
    late = found[">20m"]["Armada"]
    assert late["rates"]["t2_extractors"] == pytest.approx(0.4)
    assert late["rates"]["t2_energy"] == pytest.approx(0.3)
    assert late["rates"]["gantries"] == pytest.approx(0.1)
    assert late["rates"]["t1_factories"] == pytest.approx(0.2)
    assert late["rates"]["stay_idle"] == pytest.approx(0.25)
    # wind, mex, lab, moho, gantry, pawn and idling of one faction
    chances = (0.2, 0.2, 0.2, 0.4, 0.1, 0.75, 0.25)
    assert late["log_loss"] == pytest.approx(-np.mean(np.log(chances)), rel=1e-5)
    assert (late["gantries_built"], late["gantry_top1"]) == (2, 0)  # it picks the extractor
    players = document["measures"]["players"][">20m"]["Armada"]["rates"]
    assert players["gantries"] == pytest.approx(0.5)
    assert players["stay_idle"] == pytest.approx(0.5)


def test_training_precision_does_not_reach_the_measures(directory, tmp_path, monkeypatch):
    """A GPU trains in bfloat16 with faster, coarser products; here the CPU does the same."""
    torch.manual_seed(3)
    model = training.make_model({"inputs": inputs()}, training.Config(use_strategy=False))
    save(tmp_path / "model.pt", model, "2026-12-20T00:00:00+00:00")
    expected = gate.run([tmp_path / "model.pt"], tmp_path / "model.pt", None, directory)

    used = []
    answer_logits = gate._answer_logits

    def recorded(*arguments):
        used.append((torch.is_autocast_enabled("cpu"), torch.get_float32_matmul_precision()))
        return answer_logits(*arguments)

    monkeypatch.setattr(
        training, "autocast", lambda _device: torch.autocast("cpu", dtype=torch.bfloat16)
    )
    monkeypatch.setattr(gate, "_answer_logits", recorded)
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        found = gate.run([tmp_path / "model.pt"], tmp_path / "model.pt", None, directory)
        restored = torch.get_float32_matmul_precision()
    finally:
        torch.set_float32_matmul_precision(before)
    assert set(used) == {(False, "highest")}
    assert found["measures"] == expected["measures"]
    assert restored == "high"


def test_windows_include_their_last_frame_and_overlap_to_20_minutes(directory, tmp_path):
    folder = tmp_path / "edges"
    frames = (10 * MINUTE, 10 * MINUTE + 1, 20 * MINUTE, 20 * MINUTE + 1)
    write_part(
        folder / "test" / "part-test-000000", [(T1, frame, ARMADA, "armwin") for frame in frames]
    )
    (folder / "manifest.json").write_text((directory / "manifest.json").read_text())
    shipped = policy(tmp_path / "shipped.pt")
    document = gate.run([shipped], shipped, None, folder, split="test")
    steps = {
        window: found["all"]["steps"] for window, found in document["measures"]["shipped"].items()
    }
    assert steps == {"0-10m": 1, "0-20m": 3, ">20m": 1}


def test_the_first_choice_of_a_built_gantry_is_counted(directory, tmp_path):
    shipped = policy(tmp_path / "shipped.pt")
    keen = policy(tmp_path / "keen.pt", armshltx=5.0)
    document = gate.run([keen], shipped, None, directory)
    assert document["measures"]["keen"][">20m"]["all"]["gantry_top1"] == 1


@pytest.mark.parametrize(
    ("weights", "measures"),
    [
        ({}, set()),
        ({"armwin": 2.02, "armllt": 1.98}, set()),
        # wind for solar: the energy as a whole stays
        ({"armwin": 1.9, "armsolar": 1.1}, {"wind"}),
        ({"armsolar": 1.1, "armgeo": 1.1, "armllt": 1.8}, {"early_energy"}),
        ({"armmex": 2.1, "armllt": 1.9}, {"early_extractors"}),
        ({"armmoho": 3.5, "armdoom": 2.5}, {"t2_extractors"}),
        ({"armafus": 0.5, "armdoom": 2.5}, {"t2_energy"}),
        ({"armshltx": 0.88, "armdoom": 2.12}, {"gantries"}),
        ({"armlab": 2.3, "armllt": 1.7}, {"t1_factories"}),
        ({"armpw": 12.0}, {"log_loss"}),
    ],
)
def test_each_limit_catches_its_own_change(directory, tmp_path, weights, measures):
    shipped = policy(tmp_path / "shipped.pt")
    candidate = policy(tmp_path / "candidate.pt", **weights)
    document = gate.run([candidate], shipped, None, directory)
    assert {name for name, _ in failures(document)} == measures
    assert document["passed"] == (not measures)


def measured(values):
    """The same measures for every model, but for `values`."""
    entry = {"log_loss": 1.0, "rates": dict.fromkeys(gate.RATES, 0.1)}
    found = {name: {} for name in ("candidate", "baseline", "anchor")}
    for name, (window, faction) in itertools.product(found, gate.SLICES):
        found[name].setdefault(window, {})[faction] = copy.deepcopy(entry)
    for (name, window, faction, measure), value in values.items():
        place = found[name][window][faction]
        (place if measure == "log_loss" else place["rates"])[measure] = value
    return found


def judged(values):
    checks = gate.judge(measured(values), "candidate", "baseline", "anchor", gate.Limits())
    return {(check.measure, check.faction): check for check in checks if not check.passed}


def test_one_faction_past_a_limit_fails_the_whole():
    assert not judged({})
    values = {("candidate", "0-10m", "Cortex", "wind"): 0.104}
    assert set(judged(values)) == {("wind", "Cortex")}


def test_the_loss_is_held_to_the_anchor_and_the_rates_to_the_baseline():
    values = {
        ("anchor", "0-20m", "all", "log_loss"): 0.96,
        ("baseline", "0-20m", "Armada", "log_loss"): 0.5,
        ("anchor", "0-10m", "all", "wind"): 0.5,
    }
    found = judged(values)
    assert set(found) == {("log_loss", "all")}
    assert found["log_loss", "all"].reference == "anchor"
    assert found["log_loss", "all"].change == pytest.approx(0.04)


def test_a_slice_without_steps_fails_instead_of_passing_unseen():
    values = {("candidate", ">20m", "Cortex", "gantries"): None}
    found = judged(values)
    assert set(found) == {("gantries", "Cortex")}
    assert found["gantries", "Cortex"].change is None


def test_limits_can_be_set_and_turned_off(directory, tmp_path, capsys):
    shipped = policy(tmp_path / "shipped.pt")
    candidate = policy(tmp_path / "candidate.pt", armwin=1.9, armsolar=1.1)
    command = [
        "policy",
        "gate",
        str(candidate),
        f"--baseline={shipped}",
        f"--samples={directory}",
        f"--json={tmp_path / 'out' / 'gate.json'}",
        f"--out={tmp_path / 'out' / 'gate.md'}",
    ]
    assert cli.main(command) == 1
    report = (tmp_path / "out" / "gate.md").read_text()
    assert report == capsys.readouterr().out
    assert "**FAIL**, 3 checks" in report
    assert "| wind | 0-10m | Cortex | 19.00% | 20.00% | -1.00 | within 0.3 points |" in report
    assert cli.main([*command, "--max-early-wind-drift=inf"]) == 0
    document = json.loads((tmp_path / "out" / "gate.json").read_text())
    assert document["passed"]
    assert document["limits"]["max_early_wind_drift"] is None
    assert "**PASS**" in capsys.readouterr().out


def test_limits_survive_the_command_line():
    limits = gate.Limits(max_loss_increase=0.5, min_late_gantry_ratio=0.0)
    command = ["policy", "gate", "model.pt", *limits.options()]
    assert gate.limits_from(cli.make_parser().parse_args(command)) == limits
    assert len(limits.options()) == len(dataclasses.fields(gate.Limits))


@pytest.mark.parametrize("value", ["-1", "nan"])
def test_a_limit_below_zero_is_refused(value):
    with pytest.raises(SystemExit):
        cli.make_parser().parse_args(["policy", "gate", "a.pt", f"--max-loss-increase={value}"])


def test_a_quick_look_reads_the_first_chunks_only(directory, tmp_path):
    shipped = policy(tmp_path / "shipped.pt")
    document = gate.run([shipped], shipped, None, directory, limit_parts=1)
    assert document["parts"] == 1
    counted = document["measures"]["shipped"]
    assert counted["0-20m"]["all"]["steps"] + counted[">20m"]["all"]["steps"] == len(STEPS)


def test_files_of_the_same_name_are_told_apart(directory, tmp_path):
    for folder in ("old", "new"):
        (tmp_path / folder).mkdir()
    old, new = policy(tmp_path / "old/model.pt"), policy(tmp_path / "new/model.pt", armwin=9.0)
    document = gate.run([new], old, None, directory)
    assert document["candidates"] == ["new/model"]
    assert document["baseline"] == "old/model"
    assert not document["passed"]


# --- models trained on other samples


OTHER = "2026-11-01T00:00:00+00:00"


def write_other_samples(tmp_path, own):
    folder = tmp_path / "data" / "cache" / "other"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"built_at": OTHER, "inputs": own}))


def test_a_model_of_other_samples_reads_these_by_name(directory, tmp_path):
    """The same network with its inputs, types and answers in another order gives the same."""
    own = inputs(ANSWERS[::-1])
    own["numeric"] = own["numeric"][::-1]
    own["categorical"] = {"faction": ["Cortex", "Armada"]}
    own["unit_types"] = ["<radar>", "armck", "corak"]
    write_other_samples(tmp_path, own)
    torch.manual_seed(3)
    model = training.make_model({"inputs": inputs()}, training.Config(use_strategy=False))
    save(tmp_path / "same.pt", model, "2026-12-20T00:00:00+00:00")
    moved = copy.deepcopy(model)
    with torch.no_grad():
        moved.what.weight.copy_(model.what.weight.flip(0))
        moved.what.bias.copy_(model.what.bias.flip(0))
        moved.answer.weight[:-1] = model.answer.weight[:-1].flip(0)
        moved.vector.weight.copy_(model.vector.weight.flip(1))
        faction = model.categorical[0].weight
        moved.categorical[0].weight.copy_(faction[[1, 0, *range(2, len(faction))]])
        moved.entities.unit_type.weight.copy_(model.entities.unit_type.weight[[2, 0, 1, 3]])
    save(tmp_path / "moved.pt", moved, OTHER)
    document = gate.run([tmp_path / "moved.pt"], tmp_path / "same.pt", None, directory)
    same, found = document["measures"]["same"], document["measures"]["moved"]
    for window, faction in gate.SLICES:
        expected = same[window][faction]
        assert found[window][faction]["rates"] == pytest.approx(expected["rates"])
        assert found[window][faction]["log_loss"] == pytest.approx(expected["log_loss"])
    # the test has to notice types that are not looked up
    with torch.no_grad():
        moved.entities.unit_type.weight.copy_(model.entities.unit_type.weight)
    save(tmp_path / "moved.pt", moved, OTHER)
    wrong = gate.run([tmp_path / "moved.pt"], tmp_path / "same.pt", None, directory)
    assert wrong["measures"]["moved"]["0-10m"]["all"]["log_loss"] != pytest.approx(
        same["0-10m"]["all"]["log_loss"]
    )


def test_an_answer_one_model_lacks_does_not_count_against_the_other(directory, tmp_path):
    own = inputs([name for name in ANSWERS if name != "stay_idle"])
    write_other_samples(tmp_path, own)
    shipped = policy(tmp_path / "shipped.pt", built_at=OTHER, own=own)
    candidate = policy(tmp_path / "candidate.pt")
    document = gate.run([candidate], shipped, None, directory)
    found = {name: document["measures"][name][">20m"]["all"] for name in ("candidate", "shipped")}
    assert found["shipped"]["rates"]["stay_idle"] is None
    assert found["candidate"]["rates"]["stay_idle"] == pytest.approx(0.25)
    for entry in found.values():
        assert entry["steps"] - entry["scored_steps"] == 4  # the factories left idle
    assert found["candidate"]["log_loss"] == pytest.approx(found["shipped"]["log_loss"])
    assert document["passed"]


@pytest.mark.parametrize("size", [0, 100, 2000])
def test_a_damaged_checkpoint_is_not_a_failed_candidate(directory, tmp_path, capsys, size):
    """Exit code 1 says that the candidate plays differently, which nobody measured."""
    shipped, candidate = policy(tmp_path / "shipped.pt"), policy(tmp_path / "candidate.pt")
    shipped.write_bytes(shipped.read_bytes()[:size])
    command = ["policy", "gate", str(candidate), f"--baseline={shipped}", f"--samples={directory}"]
    assert cli.main(command) == 2
    assert f"{shipped} is damaged or not a trained policy" in capsys.readouterr().err


@pytest.mark.parametrize("size", [len(export.MAGIC) + 2, len(export.MAGIC) + 100])
def test_a_damaged_export_is_not_a_failed_candidate(directory, tmp_path, capsys, size):
    shipped = policy(tmp_path / "shipped.pt", built_at=OTHER)
    whole = export.VECTORS.with_suffix(export.SUFFIX).read_bytes()
    shipped.with_suffix(export.SUFFIX).write_bytes(whole[:size])
    command = ["policy", "gate", str(shipped), f"--baseline={shipped}", f"--samples={directory}"]
    assert cli.main(command) == 2
    assert f"{shipped.with_suffix(export.SUFFIX)}: the ONNX" in capsys.readouterr().err


def test_models_the_samples_cannot_judge_are_refused(directory, tmp_path, capsys):
    shipped = policy(tmp_path / "shipped.pt")
    own = inputs()
    own["numeric"] = ["time_s", "metal", "wreck_metal"]
    newer = policy(tmp_path / "newer.pt", built_at=OTHER, own=own)
    command = ["policy", "gate", str(newer), f"--baseline={shipped}", f"--samples={directory}"]
    assert cli.main(command) == 2
    assert "cannot tell the inputs of newer" in capsys.readouterr().err
    write_other_samples(tmp_path, own)
    assert cli.main(command) == 2
    assert "lack inputs newer was trained with: wreck_metal" in capsys.readouterr().err
    assert cli.main([*command, "--split=test"]) == 2
    assert "no finished chunk of the test split" in capsys.readouterr().err
