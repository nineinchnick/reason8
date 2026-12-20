from dataclasses import replace
from pathlib import Path

import pytest

from reason8.workflow import checkout, publication, steps
from reason8.workflow.product import Product, Stage
from reason8.workflow.records import Action


def candidate(
    root: Path,
    *,
    source: str = "first",
    depends=(),
    name=Stage.BUILDER_STAGE1,
    resume_from=None,
    inputs=(),
    reuse_across_code_changes=False,
):
    recipe = Product(
        name=name,
        resume_from=resume_from,
        commands=(("candidate_fixture", source, str(root / f"{name}.building")),),
        required=("model",),
        depends=tuple(step.name for step in depends),
        inputs=inputs,
    )
    return publication.declared(
        recipe,
        root=root,
        previous={step.name: step for step in depends},
        options=(),
        reuse_across_code_changes=reuse_across_code_changes,
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    (tmp_path / "candidate_fixture.py").write_text(
        """import sys
from pathlib import Path

value, output = sys.argv[1:]
if value == "pause":
    checkpoint = Path(output) / "checkpoint"
    if not checkpoint.exists():
        checkpoint.write_text("first part")
        sys.exit(1)
    value = checkpoint.read_text() + " and second part"
if value != "empty":
    (Path(output) / "model").write_text(value)
if value == "fail":
    sys.exit(1)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return tmp_path


def execute(step):
    return publication.build_and_publish(step, publication.digest(steps.fingerprints_of(step)))


def decide(step):
    return steps.reuse_or_run(step, steps.fingerprints_of(step)).action


def test_a_second_build_changes_no_files_and_only_readers_see_a_new_model(workspace):
    builder = candidate(workspace)
    export = candidate(workspace, name=Stage.BUILDER_EXPORT, depends=(builder,))
    army = candidate(workspace, name=Stage.ARMY_FIT)
    for step in (builder, export, army):
        assert execute(step)
        assert decide(step) is Action.REUSE
    stamps = [path.stat().st_mtime_ns for path in (builder.record, builder.output / "model")]
    assert execute(builder)
    assert stamps == [
        path.stat().st_mtime_ns for path in (builder.record, builder.output / "model")
    ]

    changed = candidate(workspace, source="second")
    assert decide(changed) is Action.RUN
    assert execute(changed)
    assert decide(export) is Action.RUN
    assert decide(army) is Action.REUSE


def test_an_interrupted_or_incomplete_step_keeps_the_last_success(workspace):
    first = candidate(workspace)
    assert execute(first)
    assert not execute(candidate(workspace, source="fail"))
    assert (first.output / "model").read_text() == "first"
    with pytest.raises(ValueError, match="did not write"):
        execute(candidate(workspace, source="empty"))
    assert decide(first) is Action.REUSE
    assert execute(candidate(workspace, source="second"))
    assert (first.output / "model").read_text() == "second"


def test_an_unrelated_folder_is_never_replaced(workspace):
    step = candidate(workspace)
    step.work.mkdir()
    original = step.work / "model"
    original.write_text("someone else's file")
    with pytest.raises(ValueError, match="unrecognized work folder"):
        execute(step)
    assert original.read_text() == "someone else's file"


def test_a_queued_command_refuses_different_inputs(workspace):
    step = candidate(workspace)
    expected = publication.digest(steps.fingerprints_of(step))
    with pytest.raises(ValueError, match="inputs changed"):
        publication.build_and_publish(candidate(workspace, source="new"), expected)
    assert not step.work.exists()


def test_different_code_invalidates_independent_stages(workspace, monkeypatch):
    monkeypatch.setattr(checkout, "identity", lambda: "git:old")
    builder = candidate(workspace)
    army = candidate(workspace, name=Stage.ARMY_FIT)
    assert execute(builder) and execute(army)

    monkeypatch.setattr(checkout, "identity", lambda: "git:new")
    assert decide(builder) is Action.RUN
    assert decide(army) is Action.RUN


def test_code_override_keeps_original_provenance_and_checks_other_inputs(workspace, monkeypatch):
    monkeypatch.setattr(checkout, "identity", lambda: "git:old")
    sample = workspace / "sample"
    sample.write_text("data")
    original = candidate(workspace, inputs=(sample,))
    assert execute(original)
    record = original.record.read_bytes()
    expected = publication.digest(steps.fingerprints_of(original))

    monkeypatch.setattr(checkout, "identity", lambda: "git:new")
    override = candidate(workspace, inputs=(sample,), reuse_across_code_changes=True)
    assert decide(override) is Action.REUSE
    with pytest.raises(ValueError, match="inputs changed"):
        publication.build_and_publish(override, expected)
    assert execute(override)
    assert original.record.read_bytes() == record
    assert decide(original) is Action.RUN

    changed = candidate(workspace, source="other", inputs=(sample,), reuse_across_code_changes=True)
    assert decide(changed) is Action.RUN
    sample.write_text("other data")
    assert decide(override) is Action.RUN


def test_a_stop_between_renames_restores_the_original_even_if_the_retry_fails(workspace):
    step = candidate(workspace)
    assert execute(step)
    step.output.rename(workspace / "builder-stage1.previous")
    assert not execute(candidate(workspace, source="fail"))
    assert decide(step) is Action.REUSE


def test_resume_requires_the_same_inputs_as_the_checkpoint(workspace):
    step = candidate(workspace, source="pause", resume_from="checkpoint")
    assert not execute(step)
    assert execute(step)
    assert (step.output / "model").read_text() == "first part and second part"

    other = candidate(
        workspace, name=Stage.BUILDER_STAGE2, source="pause", resume_from="checkpoint"
    )
    assert not execute(other)
    changed = candidate(
        workspace, name=Stage.BUILDER_STAGE2, source="different", resume_from="checkpoint"
    )
    assert execute(changed)
    assert not (changed.output / "checkpoint").exists()
    assert (changed.output / "model").read_text() == "different"


def test_interrupted_backup_deletion_recovers_only_a_matching_publication(workspace, monkeypatch):
    import shutil

    assert execute(candidate(workspace))
    replacement = candidate(workspace, source="replacement")
    backup = workspace / "builder-stage1.previous"

    def interrupt_cleanup(folder):
        assert folder == backup
        (folder / steps.RECORD).unlink()
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", interrupt_cleanup)
        with pytest.raises(InterruptedError):
            execute(replacement)
    assert backup.exists()
    assert execute(replacement)
    assert not backup.exists()
    assert (replacement.output / "model").read_text() == "replacement"
    backup.mkdir()
    with pytest.raises(ValueError, match="missing or invalid workflow.json"):
        execute(replacement)
    assert backup.exists()


def test_dependencies_must_be_named_stages_already_in_the_plan(workspace):

    builder = candidate(workspace)
    export = candidate(workspace, name=Stage.BUILDER_EXPORT, depends=(builder,))
    with pytest.raises(TypeError, match="Stage members"):
        replace(export.product, depends=("builder-stage1",))
    with pytest.raises(ValueError, match="repeats a dependency"):
        replace(export.product, depends=(Stage.BUILDER_STAGE1, Stage.BUILDER_STAGE1))
    with pytest.raises(ValueError, match="builder-export requires builder-stage1 earlier"):
        publication.declared(export.product, root=workspace, previous={}, options=())
