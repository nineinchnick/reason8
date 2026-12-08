"""Tests for the rebuild of the tables (`reason8.context.rebuild`)."""

from reason8.context import rebuild


def test_workers_fit_in_the_memory_and_at_least_one_runs():
    peak = rebuild.PEAK_GB["army"]
    assert rebuild.workers_for("army", 10 * peak + 0.1, 8) == 8
    assert rebuild.workers_for("army", 3 * peak, 8) == 3
    assert rebuild.workers_for("army", 0.5 * peak, 8) == 1


def test_the_policy_table_leaves_room_for_its_heaviest_chunk():
    peak, largest = rebuild.PEAK_GB["policy"], rebuild.LARGEST_GB["policy"]
    assert largest > 2 * peak
    # one process with the heaviest chunk and the others with a usual one
    assert rebuild.workers_for("policy", largest + 2 * peak, 8) == 3
    assert rebuild.workers_for("policy", largest + 2 * peak - 0.1, 8) == 2
    assert rebuild.workers_for("policy", largest, 8) == 1
    assert rebuild.workers_for("policy", 1, 8) == 1
    # under the documented 19 GB the processes fit with the heaviest chunk among them
    workers = rebuild.workers_for("policy", 19, 6)
    assert largest + (workers - 1) * peak <= 19


def test_the_decision_table_gets_the_processes_that_fit(monkeypatch, tmp_path):
    asked = {}

    def build_table(out_dir, sample, **settings):
        asked.update(settings)

    monkeypatch.setattr(rebuild.decision_table, "build_table", build_table)
    definition = rebuild.inputs_and_answers.InputsAndAnswers("t", [], "?", [], {}, {})
    monkeypatch.setattr(rebuild.inputs_and_answers, "load", lambda path: definition)
    monkeypatch.setattr(rebuild.pl, "read_parquet", lambda path: None)
    monkeypatch.setattr(rebuild, "complete", lambda directory: directory.name != "context_v5-t")
    parser = rebuild.argparse.ArgumentParser()
    rebuild.add_arguments(parser)
    peak = rebuild.PEAK_GB["decisions"]
    arguments = ["--suffix=-t", "--inputs", str(tmp_path / "inputs.json"), "--workers", "6"]
    rebuild.rebuild_policy(parser.parse_args([*arguments, "--memory", str(3 * peak)]), print)
    assert asked["workers"] == 3
    rebuild.rebuild_policy(parser.parse_args([*arguments, "--memory", "1"]), print)
    assert asked["workers"] == 1
