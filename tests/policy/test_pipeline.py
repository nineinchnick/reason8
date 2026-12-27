"""Tests for the retraining run, with a runner that writes what each step would leave."""

import dataclasses
import json
import os
import shlex
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from reason8 import cli
from reason8.bot import provenance
from reason8.context import inputs_and_answers, rebuild, rebuild_cache
from reason8.context import policy as policy_table
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import MARKER, staged
from reason8.data import storage
from reason8.policy import command as policy_command
from reason8.policy import gate, pipeline, samples
from reason8.workflow import builder_products, checks
from tests.policy.test_training import LEGACY, inputs, stop_training, synthetic_part

BUILT_AT = "2026-12-20T00:00:00+00:00"
STEPS = ["samples", "train", "export", "vectors", "gate"]


@pytest.fixture
def data(tmp_path, monkeypatch):
    return write_data(tmp_path / "data", monkeypatch)


def write_data(root, monkeypatch):
    """A data directory with finished samples and all that a run reads besides them."""
    monkeypatch.setenv("REASON8_DATA_DIR", str(root))
    monkeypatch.setattr(gate, "check_models", lambda paths, directory: None)
    for directory in (decision_table.dataset_dir(), policy_table.dataset_dir()):
        write_json(directory / "manifest.json", {"built_at": "2026-12-01T00:00:00+00:00"})
    write_json(inputs_and_answers.default_path(), {})
    decision_table.state_dir().mkdir(parents=True)
    pipeline.clean.dataset_dir().mkdir(parents=True)
    for name in ("players", "minutes", "unit_types"):
        touch(root / "player-objectives" / f"{name}.parquet")
    touch(gate.shipped_policy())
    write_samples(samples.cache_dir())
    return root


def touch(path, content="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def write_json(path, document):
    return touch(path, json.dumps(document))


def write_samples(directory, **manifest):
    for split in ("train", "validation"):
        touch(directory / split / f"part-{split}-000000" / "strategy_known.npy")
    described = {
        "format": samples.FORMAT,
        "built_at": BUILT_AT,
        "decision_table": decision_table.dataset_dir().name,
        "policy_table": policy_table.dataset_dir().name,
    }
    write_json(directory / "manifest.json", described | manifest)


class Steps:
    """Runs no step, but leaves its files: `codes` gives the exit codes of those that fail."""

    def __init__(self, **codes):
        self.codes = codes
        self.commands = []

    @property
    def names(self):
        actions = {"prepare": "samples"}
        return [actions.get(command[1], command[1]) for command in self.commands]

    def __call__(self, command):
        self.commands.append(tuple(command))
        args = cli.make_parser().parse_args(command)
        code = self.codes.get(self.names[-1], 0)
        match args.action:
            case "prepare" if not code:
                write_samples(args.out, built_at="2026-12-22T00:00:00+00:00")
            case "train" if code:
                touch(args.out / f"{args.name}.checkpoint.pt")
            case "train":
                (args.out / f"{args.name}.checkpoint.pt").unlink(missing_ok=True)
                touch(args.out / f"{args.name}.pt", "trained")
            case "export" | "vectors" if not code:
                touch(args.out)
            case "gate" if code in (0, 1):
                check = {"measure": "wind", "window": "0-10m", "faction": "all"}
                document = {"passed": not code, "checks": [check | {"passed": not code}]}
                write_json(args.json, document)
                touch(args.out)
        return code


def plan(data, *options):
    command = ["policy", "retrain", f"--out={data / 'run'}", "--name=candidate", *options]
    return pipeline.plan_from(cli.make_parser().parse_args(command))


def retrain(data, *options, steps=None, **settings):
    """The exit code, the steps that ran and what was printed."""
    steps = steps or Steps()
    said = []
    code = pipeline.retrain(plan(data, *options), runner=steps, log=said.append, **settings)
    return code, steps.names, "\n".join(said)


def manifest(data):
    return json.loads((data / "run" / "retrain.json").read_text())


def tree(directory):
    return {path: path.stat().st_mtime_ns for path in directory.rglob("*")}


# --- the steps and their commands


@pytest.mark.parametrize("stage", [1, 2])
def test_trainings_use_the_settings_of_the_shipped_policy(data, stage):
    """The workflow's trainings are the reference: only the files differ."""
    first = touch(data / "first.pt")
    options = [f"--init-from={first}"] if stage == 2 else []
    train = next(step for step in pipeline.declared(plan(data, *options)) if step.name == "train")
    products = builder_products.declared(root=data / "root", tables=rebuild.names("-trial"))
    ((_, *shipped),) = products[stage - 1].commands
    found, expected = (
        vars(cli.make_parser().parse_args(command)) for command in (train.command, shipped)
    )
    files = {"samples", "out", "name", "init_from"}
    assert {name for name in found if found[name] != expected[name]} <= files
    assert found["init_from"] == (first if stage == 2 else None)


def test_a_run_trains_exports_checks_and_gates_the_same_model(data):
    steps = Steps()
    code, names, _ = retrain(data, "--limit-parts=2", "--max-loss-increase=0.5", steps=steps)
    assert (code, names) == (0, STEPS[1:])
    parsed = {command[1]: cli.make_parser().parse_args(command) for command in steps.commands}
    model = data / "run" / "candidate.pt"
    assert parsed["train"].samples == samples.cache_dir()
    assert parsed["export"].model == model
    assert parsed["export"].out == model.with_suffix(".r8onnx")
    assert parsed["vectors"].model == model
    assert parsed["vectors"].decisions == 64
    assert parsed["gate"].candidates == [model]
    assert parsed["gate"].baseline == gate.shipped_policy()
    assert parsed["gate"].limit_parts == 2
    assert gate.limits_from(parsed["gate"]) == gate.Limits(max_loss_increase=0.5)


def test_stage_2_is_held_to_the_policy_it_starts_from(data):
    first, other = touch(data / "first.pt"), touch(data / "other.pt")
    assert plan(data, f"--init-from={first}").anchor == first
    assert plan(data, f"--init-from={first}", f"--anchor={other}").anchor == other
    assert plan(data).anchor is None


def test_more_training_options_win_over_the_shipped_ones(data):
    steps = Steps()
    retrain(data, "--train-options=--epochs 1 --seed 3", steps=steps)
    args = cli.make_parser().parse_args(steps.commands[0])
    assert (args.epochs, args.seed, args.batch) == (1, 3, 1024)


def test_the_manifest_tells_what_ran_and_how_it_ended(data):
    code, _, _ = retrain(data, steps=Steps(gate=1))
    assert code == 1
    record = manifest(data)
    assert record["format"] == pipeline.FORMAT
    assert list(record["steps"]) == STEPS[1:]
    assert [entry["status"] for entry in record["steps"].values()] == ["done"] * 3 + ["failed"]
    assert record["steps"]["gate"]["exit_code"] == 1
    assert record["gate"] == {"passed": False, "failed": ["wind 0-10m all"]}


def test_a_step_that_leaves_no_file_stops_the_run(data):
    def nothing(command):
        return 0

    said = []
    assert pipeline.retrain(plan(data), runner=nothing, log=said.append) == 1
    assert "train failed: it left no" in said[-1]
    assert list(manifest(data)["steps"]) == ["train"]


# --- the record for a release


def record(data, name="candidate", folder="run"):
    return provenance.load(data / folder / f"{name}.provenance.json")


def names(record):
    return [stage.stage for stage in record.stages]


def test_the_record_has_every_step_without_this_machines_paths(data):
    outside = touch(data.parent / "elsewhere" / "samples-link").parent
    assert retrain(data, "--rebuild-samples", f"--anchor={outside / 'samples-link'}")[0] == 0
    found = record(data)
    assert names(found) == STEPS
    prepare, train, export, vectors, gated = found.stages
    assert prepare.command.startswith("reason8 policy prepare --table=$DATA_DIR/datasets/")
    assert "--out=$DATA_DIR/run --name=candidate" in train.command
    assert export.command.startswith("reason8 policy export $DATA_DIR/run/candidate.pt")
    assert "--anchor=<samples-link>" in gated.command
    assert gated.summary == "passed"
    assert str(data.parent) not in (data / "run" / "candidate.provenance.json").read_text()
    bundle = provenance.describe_file(data / "run" / "candidate.r8onnx")
    assert bundle.name == "$DATA_DIR/run/candidate.r8onnx"
    assert bundle in export.outputs
    assert bundle in vectors.outputs
    commit = provenance.code_version()["commit"]
    assert {stage.commit for stage in found.stages} == {commit}


def test_the_record_tells_which_samples_were_reused(data):
    retrain(data)
    prepare = record(data).stages[0]
    assert (prepare.stage, prepare.command, prepare.commit) == ("samples", None, None)
    assert prepare.summary == (
        f"{samples.cache_dir().name}: format {samples.FORMAT}, built at {BUILT_AT}"
    )
    manifest = provenance.describe_file(samples.cache_dir() / "manifest.json")
    assert prepare.outputs == (manifest,)
    assert manifest in record(data).stages[1].inputs


def test_the_record_grows_with_the_steps_and_keeps_a_failed_verdict(data):
    retrain(data, steps=Steps(export=3))
    assert not (data / "run" / "candidate.provenance.json").exists()
    retrain(data, steps=Steps(vectors=3), resume=True)
    assert names(record(data)) == ["samples", "train", "export"]
    retrain(data, steps=Steps(gate=1), resume=True)
    assert names(record(data)) == STEPS
    assert record(data).stages[-1].summary == "failed: wind 0-10m all"


def test_a_new_export_drops_the_steps_done_with_the_earlier_one(data):
    retrain(data)
    touch(data / "run" / "candidate.pt", "trained further")
    retrain(data, steps=Steps(vectors=3), resume=True)
    assert names(record(data)) == ["samples", "train", "export"]


def test_the_record_of_a_fine_tuning_begins_with_its_parents_training(data):
    retrain(data)
    parent = data / "run" / "candidate.pt"
    options = [f"--out={data / 'tuned'}", f"--init-from={parent}"]
    assert retrain(data, *options)[0] == 0
    tuned = record(data, folder="tuned")
    assert names(tuned) == ["samples", "train", *STEPS]
    assert tuned.stages[:2] == record(data).stages[:2]
    assert provenance.describe_file(parent) in tuned.stages[3].inputs
    assert "--init-from=$DATA_DIR/run/candidate.pt" in tuned.stages[3].command

    # the record next to the parent is of another file
    touch(parent, "another training")
    options[0] = f"--out={data / 'other'}"
    assert retrain(data, *options)[0] == 0
    assert names(record(data, folder="other")) == STEPS


def test_a_parents_unreadable_record_stops_the_run_before_the_training(data):
    parent = touch(data / "first.pt")
    write_json(data / "first.provenance.json", {"format": "another"})
    code, ran, said = retrain(data, f"--init-from={parent}")
    assert (code, ran) == (2, [])
    assert "FAIL provenance" in said


# --- a dry run


@pytest.mark.parametrize("options", [[], ["--rebuild-samples"]])
def test_a_dry_run_prints_the_commands_and_changes_nothing(data, options):
    before = tree(data)
    code, names, said = retrain(data, *options, dry_run=True)
    assert (code, names) == (0, [])
    assert tree(data) == before
    steps = Steps()
    assert retrain(data, *options, steps=steps)[0] == 0
    for command in steps.commands:
        assert shlex.join(["reason8", *command]) in said


def test_a_dry_run_from_the_command_line_fails_when_a_check_does(data, capsys):
    command = ["policy", "retrain", f"--out={data / 'run'}", "--name=candidate", "--dry-run"]
    assert cli.main(command) == 0
    assert "ok   run folder" in capsys.readouterr().out
    gate.shipped_policy().unlink()
    assert cli.main(command) == 2
    assert f"FAIL gate input: {gate.shipped_policy()} is missing" in capsys.readouterr().out
    assert not (data / "run").exists()


# --- the samples


def test_missing_samples_are_built_in_place(data):
    shutil.rmtree(samples.cache_dir())
    steps = Steps()
    code, names, _ = retrain(data, steps=steps)
    assert (code, names) == (0, STEPS)
    assert f"--out={samples.cache_dir()}" in steps.commands[0]


def test_rebuilt_samples_replace_the_old_ones_only_when_whole(data):
    old = touch(samples.cache_dir() / "old")
    code, names, _ = retrain(data, "--rebuild-samples", steps=Steps(samples=3))
    assert (code, names) == (3, ["samples"])
    assert old.exists()
    code, names, _ = retrain(data, "--rebuild-samples", resume=True)
    assert (code, names) == (0, STEPS)
    assert not old.exists()
    assert not staged(samples.cache_dir()).exists()
    found = json.loads((samples.cache_dir() / "manifest.json").read_text())
    assert found["built_at"] == "2026-12-22T00:00:00+00:00"


def test_a_resumed_run_does_not_build_finished_samples_again(data):
    retrain(data, "--rebuild-samples", steps=Steps(train=9))
    for options in ([], ["--rebuild-samples"]):
        code, names, _ = retrain(data, *options, steps=Steps(train=9), resume=True)
        assert (code, names) == (9, ["train"])


@pytest.mark.parametrize("swapped", [False, True])
def test_a_run_stopped_while_it_replaced_the_samples_does_not_build_them_again(
    data, monkeypatch, swapped
):
    old = touch(samples.cache_dir() / "old")

    def stopped(path, *args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if swapped:
            patch.setattr(rebuild_cache.shutil, "rmtree", stopped)
        else:
            patch.setattr(pipeline, "_publish", stopped)
        with pytest.raises(KeyboardInterrupt):
            retrain(data, "--rebuild-samples")
    assert old.exists() != swapped
    assert retrain(data, "--rebuild-samples", resume=True)[:2] == (0, STEPS[1:])
    assert not old.exists()
    assert not staged(samples.cache_dir()).parent.exists()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"format": "reason8.policy-samples/1"}, "format reason8.policy-samples/1"),
        ({"built_at": "2026-11-01T00:00:00+00:00"}, "was built again since"),
    ],
)
def test_outdated_samples_are_used_only_when_asked(data, change, reason):
    write_samples(samples.cache_dir(), **change)
    code, names, said = retrain(data)
    assert (code, names) == (2, [])
    assert reason in said
    assert retrain(data, "--keep-samples")[0] == 0


def test_samples_of_another_table_are_refused(data):
    other = data / "datasets" / "policy_other"
    write_json(other / "manifest.json", {"built_at": BUILT_AT})
    code, names, said = retrain(data, f"--policy-table={other}")
    assert (code, names) == (2, [])
    assert "not policy_other" in said


# --- what stops a run before its first step


def refused(data, *options, **settings):
    code, names, said = retrain(data, *options, **settings)
    assert (code, names) == (2, [])
    return [line for line in said.splitlines() if line.startswith("  FAIL")]


def test_an_unmounted_samples_disk_stops_the_run(data, tmp_path, monkeypatch):
    disk = tmp_path / "disk"
    monkeypatch.setattr(checks, "SEPARATE_DISKS", (disk,))
    (failed,) = refused(data, f"--out={disk / 'run'}")
    assert f"mount {disk}: not mounted" in failed
    assert not disk.exists()


def test_a_disk_that_comes_loose_stops_the_run_before_the_next_step(data, monkeypatch):
    mounted = [True]
    monkeypatch.setattr(checks, "SEPARATE_DISKS", (data / "run",))
    monkeypatch.setattr(os.path, "ismount", lambda path: mounted[0])
    steps = Steps()

    def run(command):
        mounted[0] = steps.names != []
        code = steps(command)
        mounted[0] = False
        return code

    assert pipeline.retrain(plan(data), runner=run, log=lambda _: None) == 2
    assert steps.names == ["train"]


@pytest.mark.parametrize(
    ("missing", "options"),
    [
        ("models/whole_game/inputs_and_answers_v2.json", []),
        ("anchor.pt", ["--anchor={data}/anchor.pt"]),
        ("first.pt", ["--init-from={data}/first.pt"]),
        ("player-objectives/minutes.parquet", ["--init-from={data}/start.pt"]),
    ],
)
def test_a_missing_file_stops_the_run(data, missing, options):
    touch(data / "start.pt")
    (data / missing).unlink(missing_ok=True)
    failed = refused(data, *(option.format(data=data) for option in options))
    assert failed
    assert all(f"{data / missing} is missing" in line for line in failed)


def test_samples_without_the_gated_split_stop_the_run(data):
    (failed,) = refused(data, "--split=test")
    assert "no finished chunk of test" in failed


@pytest.mark.parametrize("options", ["--epoch-count 3", "--name other", "--out elsewhere"])
def test_training_options_the_run_cannot_follow_are_refused(data, options):
    (failed,) = refused(data, f"--train-options={options}")
    assert "train command" in failed


@pytest.mark.parametrize(
    ("stage", "option", "problem"),
    [
        (1, "--scale-floor=-1", "scale_floor must be"),
        (1, "--scale-floor=inf", "scale_floor must be"),
        (1, "--numeric-clip=-6", "numeric_clip must be"),
        (1, "--numeric-clip=nan", "numeric_clip must be"),
        (2, "--scale-floor=0.2", "a fine-tuned policy keeps that of init_from"),
        (2, "--numeric-clip=6", "a fine-tuned policy keeps that of init_from"),
        (2, "--numeric-clip=none", "a fine-tuned policy keeps that of init_from"),
    ],
)
def test_a_scaling_the_training_would_refuse_stops_the_run(data, stage, option, problem):
    options = [f"--init-from={touch(data / 'first.pt')}"] if stage == 2 else []
    (failed,) = refused(
        data, *options, "--rebuild-samples", f"--train-options={option}", dry_run=True
    )
    assert "train command" in failed
    assert problem in failed


def test_a_reference_that_cannot_read_the_samples_stops_the_run(data, monkeypatch):
    def cannot(paths, directory):
        raise ValueError("cannot tell the inputs")

    monkeypatch.setattr(gate, "check_models", cannot)
    (failed,) = refused(data)
    assert "gate references: cannot tell the inputs" in failed


def test_samples_that_context_rebuild_keeps_are_not_replaced(data):
    write_json(samples.cache_dir() / MARKER, {})
    (failed,) = refused(data, "--rebuild-samples")
    assert "reason8 context rebuild" in failed


def test_s3_is_checked_only_when_asked(data, monkeypatch, capsys):
    monkeypatch.delenv(storage.S3_URI_VARIABLE, raising=False)
    command = ["policy", "retrain", f"--out={data / 'run'}", "--name=candidate", "--dry-run"]
    assert cli.main(command) == 0
    assert "S3" not in capsys.readouterr().out
    assert cli.main([*command, "--check-s3"]) == 2
    assert f"FAIL S3: no location: set {storage.S3_URI_VARIABLE}" in capsys.readouterr().out


# --- going on with a run


def test_a_resumed_run_skips_what_is_done(data):
    assert retrain(data, steps=Steps(vectors=1))[:2] == (1, ["train", "export", "vectors"])
    assert retrain(data, resume=True)[:2] == (0, ["vectors", "gate"])
    assert retrain(data, resume=True)[:2] == (0, [])


def test_a_training_stopped_before_the_scaling_had_settings_goes_on(data):
    options = ["--train-options=--epochs 1 --batch 16 --no-entities"]
    write_training_samples(samples.cache_dir())

    class Stopping(Steps):
        def __call__(self, command):
            args = cli.make_parser().parse_args(command)
            config, _ = policy_command.training_config(args)
            stop_training(args.samples, args.out, dataclasses.replace(config, **LEGACY))
            self.commands.append(tuple(command))
            return 1

    class Training(Steps):
        def __call__(self, command):
            if command[1] == "train":
                self.commands.append(tuple(command))
                return cli.main(list(command))
            return super().__call__(command)

    assert retrain(data, *options, steps=Stopping())[:2] == (1, ["train"])
    assert retrain(data, *options, steps=Training(), resume=True)[:2] == (0, STEPS[1:])
    trained = torch.load(data / "run" / "candidate.pt", weights_only=False)
    assert not set(LEGACY) & set(trained["config"])
    assert len(trained["training"]["history"]) == 2


def write_training_samples(directory):
    """Samples small enough to train on, in place of the empty ones."""
    generator = np.random.default_rng(0)
    for split in ("train", "validation"):
        for name, array in synthetic_part(64, 100, generator).items():
            np.save(directory / split / f"part-{split}-000000" / f"{name}.npy", array)
    manifest = json.loads((directory / "manifest.json").read_text())
    write_json(directory / "manifest.json", manifest | {"inputs": inputs().to_json()})


def test_a_failed_gate_is_judged_again_with_other_limits(data):
    retrain(data, steps=Steps(gate=1))
    assert retrain(data, steps=Steps(gate=1), resume=True)[:2] == (1, ["gate"])
    assert retrain(data, "--max-early-wind-drift=9", resume=True)[:2] == (0, ["gate"])
    assert manifest(data)["gate"] == {"passed": True, "failed": []}


def test_a_gate_that_cannot_judge_leaves_no_earlier_verdict(data):
    assert retrain(data)[0] == 0
    options = ["--max-early-wind-drift=0.1"]
    assert retrain(data, *options, steps=Steps(gate=2), resume=True)[:2] == (2, ["gate"])
    assert "gate" not in manifest(data)
    assert not (data / "run" / "gate.json").exists()
    assert not (data / "run" / "gate.md").exists()


def test_a_changed_model_is_exported_again(data):
    retrain(data)
    touch(data / "run" / "candidate.r8onnx").unlink()
    assert retrain(data, resume=True)[1] == ["export", "vectors", "gate"]


def test_a_stopped_training_goes_on_only_with_the_same_options(data):
    assert retrain(data, steps=Steps(train=137))[:2] == (137, ["train"])
    (failed,) = refused(data, "--train-options=--seed 5", resume=True)
    assert "other options or files" in failed
    assert retrain(data, resume=True)[:2] == (0, STEPS[1:])


def test_a_training_that_crashed_after_writing_its_model_is_not_done_again(data):
    trained = Steps()

    def crash(command):
        return trained(command) or 134

    assert pipeline.retrain(plan(data), runner=crash, log=lambda _: None) == 134
    assert retrain(data, resume=True)[:2] == (0, ["export", "vectors", "gate"])


def test_a_run_is_not_overwritten_or_resumed_from_nothing(data):
    (failed,) = refused(data, resume=True)
    assert "no retrain.json to resume from" in failed
    retrain(data)
    (failed,) = refused(data)
    assert "pass --resume, or another --out" in failed


def test_steps_run_in_a_process_of_their_own(monkeypatch):
    ran = []

    class Finished:
        returncode = 4

    def run(command, *, check):
        ran.append(command)
        return Finished

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    assert pipeline._run_command(("policy", "gate")) == 4
    assert ran == [[pipeline.sys.executable, "-m", "reason8.cli", "policy", "gate"]]
    assert Path(ran[0][0]).exists()
