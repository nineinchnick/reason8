import pytest

from reason8.workflow import candidate, checkout, plan, run
from reason8.workflow.product import Product, Stage
from reason8.workflow.records import Action
from reason8.workflow.steps import Fixed, Measured


@pytest.fixture
def build(built, tmp_path, monkeypatch):
    return setup_candidate(built, tmp_path, monkeypatch)


def setup_candidate(inputs, tmp_path, monkeypatch):
    args, _, calls = inputs
    args.candidate = "trial"
    args.train = True
    args.in_place = True
    args.seed = "1"
    (tmp_path / "fake_model.py").write_text(
        """from pathlib import Path
import sys
_, name, destination, setting = sys.argv
folder = Path(destination)
with (folder.parent / "calls").open("a") as log:
    print(name, file=log)
if (folder.parent / "fail").exists() and name == "builder-export":
    sys.exit(1)
(folder / "model").write_text(setting)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    def recipes(args, *, root, clean):
        def product(name, *depends, setting="default"):
            return Product(
                name=name,
                commands=(("fake_model", name, str(root / f"{name}.building"), setting),),
                depends=depends,
                required=("model",),
                measured=Measured(sources=("fixture",), size_gb=Fixed(0.001)),
                gpu=name == "builder-stage1",
            )

        return [
            product(Stage.BUILDER_STAGE1, Stage.SAMPLES, setting=getattr(args, "seed", "1")),
            product(Stage.ARMY_FIT, Stage.POLICY, Stage.CLEAN_GAMES),
            product(Stage.BUILDER_EXPORT, Stage.BUILDER_STAGE1),
            product(Stage.BOT, Stage.BUILDER_EXPORT, Stage.ARMY_FIT),
        ]

    monkeypatch.setattr(candidate, "recipes", recipes)
    return args, tmp_path / "candidates" / args.candidate, calls


@pytest.mark.parametrize("operation", ["plan", "run"])
def test_training_requires_a_named_output_folder(operation, data):
    from reason8 import cli

    with pytest.raises(SystemExit, match="--train requires --candidate NAME"):
        cli.main(["workflow", operation, "--train"])


def test_candidate_name_alone_does_not_authorize_training(build, monkeypatch, capsys):
    from reason8 import cli

    args, root, calls = build
    products = [
        Product(
            name=stage,
            commands=(),
            depends=(Stage.SAMPLES,),
            required=(),
            measured=Measured(sources=("fixture",), size_gb=Fixed(0.001)),
        )
        for stage in (Stage.BUILDER_STAGE1, Stage.BUILDER_STAGE2, Stage.ARMY_FIT, Stage.ARMY_MODEL)
    ]
    monkeypatch.setattr(candidate, "recipes", lambda *args, **kwargs: products)
    options = [f"--suffix={args.suffix}", "--candidate", args.candidate]
    assert cli.main(["workflow", "plan", *options]) == 1
    message = capsys.readouterr().out
    assert "cannot reuse builder-stage1, builder-stage2, army-fit, army-model" in message
    assert "--train" in message
    assert "reason8 bot build" in message
    assert cli.main(["workflow", "plan", *options, "--train"]) == 0
    assert not calls
    assert not root.exists()


def test_run_step_requires_explicit_permission_to_run_a_training_command(build):
    from reason8 import cli

    args, root, _ = build
    with pytest.raises(SystemExit, match="builder-stage1 requires --train"):
        cli.main(
            [
                "workflow",
                "run-step",
                "builder-stage1",
                "--candidate",
                args.candidate,
                "--expected",
                "unused",
            ]
        )
    assert not root.exists()


def test_changed_training_input_stops_packaging_before_any_work(build):
    args, root, calls = build
    assert run.run(args) == 0
    files = {path: path.stat().st_mtime_ns for path in root.rglob("*")}
    args.seed = "2"
    args.train = False
    made = plan.make_plan(args)
    assert made.failed
    assert "cannot reuse builder-stage1" in plan.render(made, seconds=0)
    assert run.run(args) == 1
    assert not calls
    assert files == {path: path.stat().st_mtime_ns for path in root.rglob("*")}


def test_packaging_across_commits_requires_explicit_code_override(build, monkeypatch):
    args, root, calls = build
    monkeypatch.setattr(checkout, "identity", lambda: "git:old")
    assert run.run(args) == 0
    original = (root / "calls").read_text()

    monkeypatch.setattr(checkout, "identity", lambda: "git:new")
    args.train = False
    assert plan.make_plan(args).failed
    args.reuse_across_code_changes = True
    made = plan.make_plan(args)
    assert made.nothing_to_do
    assert all("--reuse-across-code-changes" in step.command for step in made.steps if step.product)
    assert run.run(args) == 0
    assert not calls
    assert (root / "calls").read_text() == original


def test_changed_builder_reuses_army_training_and_both_sample_folders(build):
    args, root, calls = build
    assert run.run(args) == 0
    assert not calls
    assert (root / "calls").read_text().splitlines() == [
        "builder-stage1",
        "army-fit",
        "builder-export",
        "bot",
    ]
    files = {f: f.stat().st_mtime_ns for f in root.rglob("*")}
    assert run.run(args) == 0
    assert files == {f: f.stat().st_mtime_ns for f in root.rglob("*")}

    args.seed = "2"
    decisions = plan.make_plan(args).decisions
    assert decisions["army-fit"].action is Action.REUSE
    assert decisions["bot"].action is Action.RUN
    assert run.run(args) == 0
    assert (root / "calls").read_text().splitlines()[4:] == [
        "builder-stage1",
        "builder-export",
        "bot",
    ]
    assert not calls


def test_restart_after_failed_export_does_not_repeat_training(build):
    args, root, _ = build
    root.mkdir(parents=True)
    (root / "fail").touch()
    assert run.run(args) == 1
    assert not (root / "builder-export").exists()
    assert not (root / "bot").exists()
    (root / "fail").unlink()
    args.train = False
    made = plan.make_plan(args)
    assert not made.failed
    assert made.decisions[Stage.BUILDER_STAGE1].action is Action.REUSE
    assert made.decisions[Stage.ARMY_FIT].action is Action.REUSE
    assert made.decisions[Stage.BUILDER_EXPORT].action is Action.RUN
    assert made.decisions[Stage.BOT].action is Action.RUN
    assert run.run(args) == 0
    assert (root / "calls").read_text().splitlines() == [
        "builder-stage1",
        "army-fit",
        "builder-export",
        "builder-export",
        "bot",
    ]


def test_candidate_must_not_escape_its_directory():
    import argparse

    parser = argparse.ArgumentParser()
    plan.add_arguments(parser)
    for name in ("..", ".", "/tmp", "../models", ""):
        with pytest.raises(SystemExit):
            parser.parse_args(["--candidate", name])


def test_queued_steps_run_the_pinned_command_and_only_training_requests_a_gpu(build, monkeypatch):
    import shlex

    from reason8 import cli
    from reason8.jobs.queue import default_root

    args, root, _ = build
    args.in_place = False
    args.host = "here"
    hosts = default_root() / "hosts.toml"
    hosts.parent.mkdir(parents=True, exist_ok=True)
    hosts.write_text("[hosts.here]\ngpu = true\n")
    monkeypatch.setattr(run, "uncommitted", lambda: [])
    monkeypatch.setattr(run, "commit", lambda: "a" * 40)
    seen = []

    def finish(queue, job_id):
        job = queue.claim(job_id)
        seen.append((job.name, job.gpu))
        if job.name == "workflow-product-builder-stage1":
            from reason8.context import rebuild

            assert job.reads == [str(rebuild.names(args.suffix)["policy samples"])]
        if job.name == "workflow-product-bot":
            assert set(job.reads) == {str(root / name) for name in ("builder-export", "army-fit")}
        command = shlex.split(job.command)
        assert ("--train" in command) == args.train
        assert cli.main(command[3:]) == 0
        job.exit_code = 0
        queue.move(job, "running", "done", "ended")
        return run.waiting.Ended(job, "done")

    monkeypatch.setattr(run.waiting, "wait", finish)
    assert run.run(args) == 0
    assert (root / "bot" / "model").is_file()
    assert seen == [
        ("workflow-product-builder-stage1", True),
        ("workflow-product-army-fit", False),
        ("workflow-product-builder-export", False),
        ("workflow-product-bot", False),
    ]
    args.train = False
    (root / "bot" / "model").unlink()
    seen.clear()
    assert run.run(args) == 0
    assert seen == [("workflow-product-bot", False)]


def test_changed_policy_cannot_hide_stale_unit_classes(build, tmp_path):
    import polars as pl

    from reason8.context import rebuild, rebuild_cache

    args, root, calls = build
    policy = rebuild.names(args.suffix)["policy"]
    record = policy / rebuild_cache.MARKER
    saved = rebuild_cache.read_record(record)
    saved["inputs"]["state"] = "earlier"
    rebuild_cache.write_record(record, saved)
    classes = tmp_path / "answering" / "unit_classes.parquet"
    pl.read_parquet(classes).write_parquet(classes, metadata={"reason8.classes": "earlier"})
    made = plan.make_plan(args)
    assert made.decisions["policy"].builds
    assert made.failed
    assert "classification rules changed" in plan.render(made, seconds=0)
    assert run.run(args) == 1
    assert not calls
    assert not root.exists()


@pytest.mark.parametrize("redirect", ["root", "parent", "marker"])
def test_candidate_does_not_follow_links_into_shared_folders(build, tmp_path, redirect):
    args, root, _ = build
    shared = tmp_path / "shared"
    shared.mkdir()
    link = {"root": root, "parent": root.parent, "marker": root / "builder-stage1.started"}[
        redirect
    ]
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(shared)
    assert run.run(args) == 1
    assert not list(shared.iterdir())


def test_first_build_prepares_classes_without_legacy_army_samples(data, tmp_path, monkeypatch):
    from reason8 import cli
    from tests.workflow.test_run import check_clean_games_again

    args, root, calls = setup_candidate(data, tmp_path, monkeypatch)
    commands = []

    def execute(command):
        commands.append(command[3:])
        if command[3] == "clean-games":
            return check_clean_games_again()
        return cli.main(command[3:])

    monkeypatch.setattr(run, "execute", execute)
    args.train = False
    assert run.run(args) == 1
    assert not commands
    assert not calls
    assert not root.exists()
    args.train = True
    assert run.run(args) == 0
    assert "--only=policy" in commands[0]
    assert (tmp_path / "answering/unit_classes.parquet").is_file()
    assert (root / "bot/model").is_file()
    _, paths, _ = data
    assert not paths["army"].exists()
    assert not paths["army samples"].exists()
    assert plan.make_plan(args).nothing_to_do


def test_equivalent_sample_record_renews_all_dependents_without_training(build):
    from reason8.workflow import renewals, steps

    args, root, _ = build
    assert run.run(args) == 0
    before = (root / "calls").read_text()
    made = plan.make_plan(args)
    samples = next(step for step in made.steps if step.name == "policy samples")
    renewals.renew(samples, steps.fingerprints_of(samples))
    args.train = False
    updated = plan.make_plan(args)
    for name in ("builder-stage1", "builder-export", "bot"):
        assert updated.decisions[name].action is Action.RENEW
        assert name not in updated.estimates
    assert run.run(args) == 0
    assert plan.make_plan(args).nothing_to_do
    assert (root / "calls").read_text() == before


def test_candidate_plan_refuses_unavailable_gpu_even_in_place(build):
    from reason8.jobs.queue import default_root

    args, root, _ = build
    args.host = "here"
    hosts = default_root() / "hosts.toml"
    hosts.parent.mkdir(parents=True, exist_ok=True)
    hosts.write_text("[hosts.here]\ngpu = false\n")
    made = plan.make_plan(args)
    assert made.failed
    assert "needs a GPU on here" in plan.render(made, seconds=0)
    assert run.run(args) == 1
    assert not root.exists()


def test_retry_cleans_up_after_the_last_rename_without_rerunning(build):
    import shutil

    args, root, _ = build
    assert run.run(args) == 0
    before = (root / "calls").read_text()
    backup = root / "bot.previous"
    shutil.copytree(root / "bot", backup)
    assert run.run(args) == 0
    assert not backup.exists()
    assert (root / "calls").read_text() == before
