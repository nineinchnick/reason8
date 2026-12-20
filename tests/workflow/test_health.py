"""Read the three trainers' files without training or loading a model for play."""

import json
import math
from pathlib import Path

import pytest
import torch

from reason8.workflow import health


def test_builder_stages_distinguish_the_kept_step_from_the_end(tmp_path):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    history = [
        {"step": 10, "validation": {"what": 0.4, "leave": 0.2}},
        {
            "step": 20,
            "train": {"what": 0.3, "leave": 0.12},
            "validation": {"what": 0.5, "leave": 0.1, "total": 7.0},
        },
    ]
    write_policy(first, history, kept_step=10)
    write_policy(second, history, kept_step=20, config={"outcome_weights": True})
    report = read_report(tmp_path, "--policy", first, "--policy", second)
    initial, weighted = report.split("## Builder orders - `second`")
    assert "Kept step 10. Training ended at step 20" in initial
    assert "100 training examples and 25 parameters" in initial
    assert "4 examples per parameter" in initial
    assert "Which order to give**. Held-out error rose by 0.1" in initial
    assert "held-out error 0.5. Gap +0.2" in initial
    assert "When to leave a unit alone**. Held-out error fell by 0.1" in initial
    assert "Gap -0.02" in initial
    assert "Kept step 20" in weighted
    assert "not comparable" in weighted
    assert "Gap +" not in weighted


@pytest.mark.parametrize(("version", "kept"), [(1, "20"), (2, "unknown")])
def test_only_the_first_policy_format_implies_the_last_step_when_unspecified(
    tmp_path, version, kept
):
    path = tmp_path / "policy.pt"
    first = {"step": 10, "validation": {"what": 0.3}}
    final = {"step": 20, "train": {"what": 0.2}, "validation": {"what": 0.4}}
    torch.save(
        {
            "format": f"reason8.neural-policy/{version}",
            "training": {
                "steps": 20,
                "history": [first, final],
                "lowest_validation_loss": first,
            },
        },
        path,
    )
    report = read_report(tmp_path, "--policy", path)
    assert f"Kept step {kept}. Training ended at step 20" in report
    assert "held-out error 0.4. Gap +0.2" in report


def test_old_policy_with_short_final_interval_omits_the_misleading_average(tmp_path):
    path = tmp_path / "policy.pt"
    history = [
        {"step": 10, "validation": {"what": 0.5}},
        {"step": 11, "train": {"what": 0.02}, "validation": {"what": 0.4}},
    ]
    torch.save({"format": "reason8.neural-policy/1", "training": {"history": history}}, path)
    report = read_report(tmp_path, "--policy", path)
    assert "short final interval" in report
    assert "fell by 0.1" in report
    assert "training error unknown, held-out error 0.4" in report
    assert "gap is unknown" in report


@pytest.mark.parametrize("filename", ["history.json", "training_history.json"])
def test_army_compares_like_views_and_counts_the_late_pool(tmp_path, filename):
    run = tmp_path / "army-fit"
    run.mkdir()
    history = [
        {"steps": 10, "heldout_visible": 5.1, "heldout_hidden": 7.2},
        {
            "steps": 20,
            "train": 1.0,
            "train_visible": 5.0,
            "train_hidden": 6.7,
            "heldout_visible": 5.1,
            "heldout_hidden": 7.1,
        },
    ]
    settings = {"steps": 20, "parameters": 1000, "train_moments": 800, "late_moments": 400}
    (run / filename).write_text(json.dumps({"settings": settings, "history": history}))
    report = read_report(tmp_path, "--army", run)
    assert run.name not in report
    assert "Kept step 20. Training ended at step 20" in report
    assert "1,200 training examples and 1,000 parameters" in report
    assert "1.2 examples per parameter" in report
    assert "positions shown**. Held-out error stayed level" in report
    assert "held-out error 5.1. Gap +0.1" in report
    assert "positions hidden**. Held-out error fell by 0.1" in report
    assert "held-out error 7.1. Gap +0.4" in report


def test_retreat_uses_chosen_depth_and_last_validation_round_not_test(tmp_path):
    path = tmp_path / "retreat_report.json"
    path.write_text(
        json.dumps(
            {
                "rows": {"train_moments": 100, "train_stayed": 80},
                "chosen_depth": 3,
                "depth 3": {
                    "rounds": 600,
                    "best_round": 510,
                    "held_out_gain_last_100_rounds": -0.001,
                    "held_out_loss_end": 0.41,
                    "train_loss_end": 0.38,
                    "held_out_logloss": 0.51,
                    "nodes": 40,
                },
                "depth 6": {"held_out_loss_end": 0.4099},
            }
        )
    )
    report = read_report(tmp_path, "--retreat", path)
    assert tmp_path.name not in report
    assert "chose depth 3 and kept all 600 rounds" in report
    assert "Lowest held-out error at round 510" in report
    assert "2 examples per tree node" in report
    assert "rose by 0.001 over the last 100 rounds" in report
    assert "held-out error 0.41. Gap +0.03" in report


def test_one_check_and_no_matching_training_measure_leave_unknowns(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"settings": {}, "history": [{"train": 1, "heldout_visible": 2}]}))
    report = read_report(tmp_path, "--army", path)
    assert "change in held-out error is unknown" in report
    assert "training error unknown, held-out error 2" in report
    assert "gap is unknown" in report
    assert "unknown parameters" in report


def test_unfinished_builder_checkpoint_is_not_a_saved_policy(tmp_path, capsys):
    path = tmp_path / "stage2.checkpoint.pt"
    torch.save({"history": [], "step": 10}, path)
    assert health.main(["--policy", str(path), "--out", str(tmp_path / "report.md")]) == 1
    assert "expected a finished builder policy" in capsys.readouterr().err


def test_invalid_army_history_cannot_pass_as_a_final_check(tmp_path, capsys):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"settings": {"steps": 9}, "history": [{"steps": 8}]}))
    assert health.main(["--army", str(path), "--out", str(tmp_path / "report.md")]) == 1
    assert "does not match the final training step" in capsys.readouterr().err


@pytest.mark.parametrize("error", [math.nan, math.inf, -math.inf])
def test_bad_earlier_error_in_any_builder_answer_fails_before_writing(tmp_path, capsys, error):
    path = tmp_path / "bad.pt"
    write_policy(path, [{"validation": {"stop": error}}, {}, {}], kept_step=20)
    out = tmp_path / "report.md"
    out.write_text("previous report")
    assert health.main(["--policy", str(path), "--out", str(out)]) == 1
    assert out.read_text() == "previous report"
    message = capsys.readouterr().err
    assert str(path) in message
    assert "nonfinite value in training.history[0].validation.stop" in message


def test_bad_retreat_gain_fails_even_when_the_ending_error_is_finite(tmp_path, capsys):
    path = tmp_path / "retreat_report.json"
    path.write_text(
        json.dumps(
            {
                "chosen_depth": 6,
                "depth 6": {"held_out_loss_end": 0.4, "held_out_gain_last_100_rounds": math.nan},
            }
        )
    )
    assert health.main(["--retreat", str(path), "--out", str(tmp_path / "report.md")]) == 1
    assert "nonfinite value" in capsys.readouterr().err


def test_cannot_overwrite_an_input(tmp_path, capsys):
    path = tmp_path / "history.json"
    path.write_text('{"settings": {}, "history": []}')
    assert health.main(["--army", str(tmp_path), "--out", str(path)]) == 1
    assert "overwrite" in capsys.readouterr().err


def test_empty_selection_fails(tmp_path, capsys):
    assert health.main(["--out", str(tmp_path / "empty.md")]) == 1
    assert "at least one" in capsys.readouterr().err


def write_policy(path, history, *, kept_step, config=None):
    torch.save(
        {
            "format": "reason8.neural-policy/2",
            "name": path.stem,
            "state": {"example": torch.zeros(1)},
            "config": config or {},
            "samples": {"train_samples": 100},
            "training": {
                "torch": torch.__version__,
                "weights": 25,
                "steps": 20,
                "kept_step": kept_step,
                "history": history,
            },
        },
        path,
    )


def read_report(tmp_path: Path, *args: str | Path) -> str:
    out = tmp_path / "reports" / "health.md"
    assert health.main([*map(str, args), "--out", str(out)]) == 0
    return out.read_text()
