from pathlib import Path

import pytest

from tools import unit_middles


def infolog(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "infolog.txt"
    path.write_text("\n".join(["[t=00:00:01] unrelated line", *lines]) + "\n")
    return path


@pytest.mark.parametrize(("printed", "gap"), [("3.000", 3.01), ("3.000000", 3.01), ("0.000", 0.01)])
def test_a_printed_gap_is_taken_as_up_to_half_its_last_digit_larger(tmp_path, printed, gap):
    lines = [f"[R8MID] 1800 armcom 40 {printed} 1.000 {printed} 0"]
    assert unit_middles.read_gaps(infolog(tmp_path, lines)) == {"armcom": gap}


def test_the_latest_report_of_a_type_counts_whatever_the_line_order(tmp_path):
    lines = [
        "[R8MID] 3600 armcom 80 1.000 2.500 2.500 0",
        "[R8MID] 1800 armcom 40 1.000 1.000 1.000 0",
    ]
    assert unit_middles.read_gaps(infolog(tmp_path, lines)) == {"armcom": 2.51}


def test_the_gap_is_the_larger_axis(tmp_path):
    lines = ["[R8MID] 1800 corcom 40 0.500 1.150 1.150 0"]
    assert unit_middles.read_gaps(infolog(tmp_path, lines)) == {"corcom": 1.16}


def test_a_log_without_reports_has_no_gaps(tmp_path):
    assert unit_middles.read_gaps(infolog(tmp_path, [])) == {}
