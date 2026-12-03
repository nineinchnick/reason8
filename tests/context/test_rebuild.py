"""Tests for the rebuild of the tables (`reason8.context.rebuild`)."""

from reason8.context import rebuild


def test_workers_fit_in_the_memory_and_at_least_one_runs():
    peak = rebuild.PEAK_GB["army"]
    assert rebuild.workers_for("army", 10 * peak + 0.1, 8) == 8
    assert rebuild.workers_for("army", 3 * peak, 8) == 3
    assert rebuild.workers_for("army", 0.5 * peak, 8) == 1


def test_the_decision_table_gets_the_processes_that_fit(monkeypatch, tmp_path):
    asked = {}

    def build_table(out_dir, sample, **settings):
        asked.update(settings)

    monkeypatch.setattr(rebuild.decision_table, "build_table", build_table)
    monkeypatch.setattr(rebuild.decision_table, "roles_of_trees", lambda trees: [])
    monkeypatch.setattr(rebuild.pl, "read_parquet", lambda path: None)
    monkeypatch.setattr(rebuild, "complete", lambda directory: directory.name != "context_v4-t")
    parser = rebuild.argparse.ArgumentParser()
    rebuild.add_arguments(parser)
    peak = rebuild.PEAK_GB["decisions"]
    arguments = ["--suffix=-t", "--trees", str(tmp_path / "trees.json"), "--workers", "6"]
    rebuild.rebuild_policy(parser.parse_args([*arguments, "--memory", str(3 * peak)]), print)
    assert asked["workers"] == 3
    rebuild.rebuild_policy(parser.parse_args([*arguments, "--memory", "1"]), print)
    assert asked["workers"] == 1
