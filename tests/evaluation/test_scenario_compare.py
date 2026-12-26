"""Tests for `reason8 eval scenario-compare` (no engine needed)."""

import json

import pytest

from reason8.evaluation import scenario_compare
from reason8.evaluation.scenario import MEASURES, RESULT_NAME
from reason8.evaluation.scenario_compare import compare, games_table, scenario_folders


def result(lost, send=None, ok=True, name="raid"):
    measures = dict.fromkeys(MEASURES, 0) | {"extractors_lost": lost, "first_send_s": send}
    return {"scenario": name, "ok": ok, "measures": measures, "army_problems": []}


def write_games(folder, results):
    for index, game in enumerate(results):
        game_dir = folder / f"{index + 1:03d}-1"
        game_dir.mkdir(parents=True)
        (game_dir / RESULT_NAME).write_text(json.dumps(game), encoding="utf-8")
    return folder


def test_games_table_keeps_the_games_that_went_through():
    games = games_table([result(4, 30.0), result(2), result(0, ok=False)])
    assert games.columns == list(MEASURES)
    assert games["extractors_lost"].to_list() == [4.0, 2.0]
    assert games["first_send_s"].to_list() == [30.0, None]


def row(lines, name):
    return [cell.strip() for cell in next(line for line in lines if name in line).split("|")]


def test_compare_finds_a_difference_larger_than_the_spread():
    first = games_table([result(lost, 30.0 + lost) for lost in (4, 4, 3, 4, 4, 3, 4, 4)])
    second = games_table([result(lost) for lost in (1, 0, 1, 2, 1, 1, 0, 1)])
    lines = compare(first, second, ("before", "after"))
    assert lines[0].startswith("before: 8 games; after: 8 games.")
    cells = row(lines, "extractors_lost")
    assert cells[2:4] == ["3.75 (8)", "0.875 (8)"]
    assert cells[4].startswith("-2.88 (") and cells[5] == "differ"
    # 2.8 standard deviations of the difference of two means of 10 games
    assert float(cells[6]) == pytest.approx(0.70, abs=0.005)
    # a time only one folder has is shown and not compared
    assert row(lines, "first_send_s")[2:6] == ["33.8 (8)", "", "", ""]
    assert lines[-1] == "The folders differ in: extractors_lost."


def test_compare_of_alike_folders_finds_nothing():
    games = games_table([result(lost) for lost in (4, 3, 4, 2, 3)])
    lines = compare(games, games, ("one", "other"), games=20)
    assert "smallest found with 20 games" in lines[2]
    assert row(lines, "extractors_lost")[5] == ""
    assert lines[-1] == "The folders do not differ in any measure."


def test_scenario_folders(tmp_path):
    single = write_games(tmp_path / "single", [result(1)])
    assert scenario_folders(single) == {"": single}
    write_games(tmp_path / "all" / "raid", [result(1)])
    write_games(tmp_path / "all" / "push", [result(1, name="push")])
    (tmp_path / "all" / "notes").mkdir()
    assert scenario_folders(tmp_path / "all") == {
        "push": tmp_path / "all" / "push",
        "raid": tmp_path / "all" / "raid",
    }


def arguments(first, second):
    return type("Arguments", (), {"first": first, "second": second, "games": 10})()


def test_run_compares_every_scenario_both_folders_played(tmp_path, capsys):
    for build, lost in (("before", 4), ("after", 1)):
        write_games(tmp_path / build / "raid", [result(lost), result(lost - 1), result(lost)])
    write_games(tmp_path / "after" / "push", [result(1, name="push")])
    assert scenario_compare.run(arguments(tmp_path / "before", tmp_path / "after")) == 0
    printed = capsys.readouterr().out
    assert "## raid" in printed and "## push" not in printed
    assert "The folders differ in: extractors_lost." in printed
    assert "In one folder only: push" in printed


def test_a_game_that_cannot_show_who_had_the_army_is_left_out_with_the_reason(tmp_path, capsys):
    unchecked = result(4) | {"game": "003-1", "ai": "Reason8", "options": {}}
    del unchecked["army_problems"]
    first = write_games(tmp_path / "before", [result(4), result(3), unchecked])
    second = write_games(tmp_path / "after", [result(1), result(2)])
    assert scenario_compare.run(arguments(first, second)) == 0
    printed = capsys.readouterr().out
    assert "Left out before 003-1: nothing shows that the controller asked for" in printed
    assert "before: 2 games; after: 2 games" in printed


def test_run_refuses_folders_of_different_scenarios(tmp_path):
    first = write_games(tmp_path / "raid", [result(1)])
    second = write_games(tmp_path / "push", [result(1, name="push")])
    with pytest.raises(SystemExit, match="different scenarios: push, raid"):
        scenario_compare.run(arguments(first, second))
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no games of the same scenario"):
        scenario_compare.run(arguments(first, tmp_path / "empty"))
    with pytest.raises(SystemExit, match="is not a folder"):
        scenario_compare.run(arguments(first, tmp_path / "missing"))
