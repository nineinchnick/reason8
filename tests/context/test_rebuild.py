"""Tests for the rebuild of the tables (`reason8.context.rebuild`)."""

from reason8.context import rebuild


def test_workers_fit_in_the_memory_and_at_least_one_runs():
    peak = rebuild.PEAK_GB["army"]
    assert rebuild.workers_for("army", 10 * peak + 0.1, 8) == 8
    assert rebuild.workers_for("army", 3 * peak, 8) == 3
    assert rebuild.workers_for("army", 0.5 * peak, 8) == 1
