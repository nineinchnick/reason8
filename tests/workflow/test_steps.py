"""Tests for what a step declares about itself (`reason8.workflow.steps`)."""

import pytest

from reason8.context.rebuild_cache import MARKER, read_record
from reason8.workflow import plan, rebuild_steps, steps


def test_inputs_other_than_the_declared_reads_are_refused(tmp_path):
    declared = steps.Step(
        name="made",
        command=("make",),
        reads={"code": ("its code",), "table": (tmp_path / "table",)},
        writes=(tmp_path / "made",),
        fingerprints=lambda: {"code": "1", "games": "2"},
    )
    with pytest.raises(ValueError, match=r"made are \['code', 'games'\].*read \['code', 'table'\]"):
        steps.fingerprints_of(declared)


def test_a_tracked_step_runs_arguments_not_words(tmp_path):
    with pytest.raises(ValueError, match="made is tracked, but its command is words"):
        steps.Step(
            name="made",
            command="make it",
            reads={"code": ("its code",)},
            writes=(tmp_path / "made",),
            fingerprints=lambda: {"code": "1"},
        )


def test_each_rebuild_step_declares_the_inputs_its_record_holds(built, capsys):
    args, _, _ = built
    made = plan.make_plan(args)
    rebuilt = [step for step in made.steps if step.keeps_record]
    assert [step.name for step in rebuilt] == list(rebuild_steps.REBUILD_STEPS)
    assert all(step.tracked for step in rebuilt)
    for step in rebuilt:
        recorded = read_record(step.output / MARKER)["inputs"]
        assert list(step.reads) == list(recorded), step.name
    print(plan.render(made, seconds=0))
    shown = [line.strip() for line in capsys.readouterr().out.splitlines()]
    samples = next(index for index, line in enumerate(shown) if line.startswith("policy samples"))
    assert shown[samples + 1] == (
        "reads code its code in reason8/; table datasets/policy_v2-t; "
        "selection datasets/clean_games/games.parquet, datasets/clean_games/players.parquet; "
        "state state-v8"
    )
