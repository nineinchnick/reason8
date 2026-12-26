"""Tests for the comparison of a few games built with changed code
(`reason8.workflow.comparison`): which games it chooses, what of a stored output it compares
with their build, and how a run renews or rebuilds a step by its verdict."""

import json
import random

import polars as pl
import pytest

from reason8.context import rebuild
from reason8.context.rebuild_cache import MARKER, staged
from reason8.openings import clean
from reason8.workflow import comparison, plan
from reason8.workflow.records import Action
from tests import synthetic
from tests.workflow.test_run import commands, running  # noqa: F401  (a fixture)


def write(folder, name, frame):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


@pytest.fixture
def outputs(tmp_path):
    """A stored decision table of games 1 to 3 and a build of games 1 and 2 that holds the
    same rows of them."""
    stored, built = tmp_path / "stored", tmp_path / "built"
    for folder, games in ((stored, [1, 2, 3]), (built, [1, 2])):
        rows = pl.DataFrame({"match_id": [game for game in games for _ in range(2)]})
        write(folder, "train.parquet", rows.with_columns(step=pl.int_range(pl.len())))
        versions = ["a", "b", "c"][: len(games)]
        write(folder, "games.parquet", pl.DataFrame({"match_id": games, "game": versions}))
        write(folder, "builder_types.parquet", pl.DataFrame({"game": versions}))
        (folder / "splits").mkdir()
        (folder / "splits" / "train.txt").write_text("".join(f"{game}\n" for game in games))
        (folder / "manifest.json").write_text(json.dumps({"games": len(games)}))
    return built, stored


def test_a_build_of_some_games_compares_equal_with_the_output_of_more(outputs):
    built, stored = outputs
    assert comparison.compare("decisions", built, stored, [1, 2]) == []


def test_a_changed_row_of_a_compared_game_is_a_difference(outputs):
    built, stored = outputs
    rows = pl.read_parquet(built / "train.parquet")
    rows.with_columns(step=pl.col("step") + (pl.col("match_id") == 2)).write_parquet(
        built / "train.parquet"
    )
    [difference] = comparison.compare("decisions", built, stored, [1, 2])
    assert difference.startswith("train.parquet: ")


def test_a_game_missing_from_a_list_is_a_difference(outputs):
    built, stored = outputs
    (built / "splits" / "train.txt").write_text("1\n")
    assert comparison.compare("decisions", built, stored, [1, 2]) == [
        "splits/train.txt: lists other games"
    ]


def test_files_in_one_output_only_or_without_a_rule_are_differences(outputs):
    built, stored = outputs
    (stored / "splits" / "test.txt").write_text("3\n")
    (built / "notes.txt").write_text("new")
    assert comparison.compare("decisions", built, stored, [1, 2]) == [
        "notes.txt: no rule compares it",
        "splits/test.txt: only in the stored output",
    ]


def test_a_vocabulary_is_compared_without_its_numbering(tmp_path):
    built, stored = tmp_path / "built", tmp_path / "stored"
    units = pl.DataFrame({"match_id": [1, 1, 2], "unit_def": ["a", "c", "b"]})
    write(stored, "timelines/units/train.parquet", units)
    write(built, "timelines/units/train.parquet", units.filter(pl.col("match_id") == 1))
    stored_types = pl.DataFrame({"unit_def": ["a", "b", "c"], "type": [0, 1, 2]})
    write(stored, "unit_types.parquet", stored_types)
    write(built, "unit_types.parquet", pl.DataFrame({"unit_def": ["c", "a"], "type": [0, 1]}))
    assert comparison.compare("policy", built, stored, [1]) == []


def test_timeline_rows_are_compared_whatever_their_order_within_a_game(tmp_path):
    built, stored = tmp_path / "built", tmp_path / "stored"
    rows = pl.DataFrame({"match_id": [1, 1, 2], "frame": [30, 60, 30]})
    name = "timelines/sight/train.parquet"
    write(stored, name, rows)
    write(built, name, rows.filter(pl.col("match_id") == 1).reverse())
    assert comparison.compare("policy", built, stored, [1]) == []
    write(built, name, pl.DataFrame({"match_id": [1, 1], "frame": [30, 90]}))
    assert comparison.compare("policy", built, stored, [1])


def test_the_rows_of_a_split_keep_their_order(outputs):
    built, stored = outputs
    rows = pl.read_parquet(built / "train.parquet")
    rows.reverse().write_parquet(built / "train.parquet")
    assert comparison.compare("decisions", built, stored, [1, 2])


def test_a_unit_the_games_need_that_the_build_lost_is_a_difference(tmp_path):
    built, stored = tmp_path / "built", tmp_path / "stored"
    units = pl.DataFrame({"match_id": [1, 1], "unit_def": ["a", "c"]})
    for folder in (built, stored):
        write(folder, "timelines/units/train.parquet", units)
    write(stored, "unit_types.parquet", pl.DataFrame({"unit_def": ["a", "c"], "type": [0, 1]}))
    write(built, "unit_types.parquet", pl.DataFrame({"unit_def": ["a"], "type": [0]}))
    [difference] = comparison.compare("policy", built, stored, [1])
    assert difference.startswith("unit_types.parquet: ")


@pytest.fixture
def maps(tmp_path, monkeypatch):
    """Three maps of 13 games, rows growing with the game's place in its map, and on the
    first map one last game of a thousand times the rows."""
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    games = pl.DataFrame(
        {
            "match_id": range(1, 40),
            "map": [name for name in ("A", "B", "C") for _ in range(13)],
            "replay_file_name": [f"{game}.sdfz" for game in range(1, 40)],
            "split": "train",
        }
    )
    rows_of = {game: (game - 1) % 13 + 1 for game in games["match_id"]}
    rows_of[13] = 13_000
    table = tmp_path / "decisions"
    rows = pl.DataFrame(
        {"match_id": [game for game, count in rows_of.items() for _ in range(count)]}
    )
    for split in ("train", "validation", "test"):
        write(table, f"{split}.parquet", rows if split == "train" else rows.clear())
    return games, table


def test_the_comparison_games_are_the_middle_of_each_map(maps):
    games, table = maps
    synthetic.write_clean_games(clean.dataset_dir(), games)
    chosen = comparison.choose(table, games)
    by_map = games.filter(pl.col("match_id").is_in(chosen)).group_by("map").len()
    assert dict(by_map.iter_rows()) == {"A": 7, "B": 7, "C": 6}
    # each map's places 4 to 10 of 13 by its rows: the largest game is never among them
    assert all(4 <= (game - 1) % 13 + 1 <= 10 for game in chosen)
    assert 13 not in chosen


def test_a_map_without_enough_games_in_its_middle_stops_the_choice(maps):
    games, table = maps
    synthetic.write_clean_games(clean.dataset_dir(), games, unclean=[27, 28])
    with pytest.raises(ValueError, match="19 of the 20 comparison games"):
        comparison.choose(table, games)


def test_the_comparison_games_are_fixed_and_clean(maps):
    games, table = maps
    synthetic.write_clean_games(clean.dataset_dir(), games)
    # one the rule took on the map that needs one game fewer, which then still has enough
    taken = min(game for game in comparison.choose(table, games) if game > 26)
    synthetic.write_clean_games(clean.dataset_dir(), games, unclean=[taken])
    chosen = comparison.choose(table, games)
    shuffled = games.sample(fraction=1, shuffle=True, seed=random.Random(3).randrange(100))
    assert comparison.choose(table, shuffled) == chosen == sorted(chosen)
    assert taken not in chosen


@pytest.fixture
def changed_code(built, monkeypatch):
    """The tiny built data directory after an edit of the decision table's code; every game
    is a comparison game, since one game has no middle."""
    args, paths, calls = built
    fingerprint = rebuild.code_fingerprint
    monkeypatch.setattr(
        rebuild,
        "code_fingerprint",
        lambda step: "edited" if step == "decisions" else fingerprint(step),
    )
    monkeypatch.setattr(
        comparison, "choose", lambda decisions, sample: sample["match_id"].to_list()
    )
    return args, paths, calls


def test_changed_code_is_compared_before_anything_is_built(changed_code):
    args, _, _ = changed_code
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.COMPARE
    assert "unless the decision table's comparison matches" in made.decisions["policy"].reason


def test_equal_rows_renew_the_records_without_a_rebuild(changed_code, commands):  # noqa: F811
    args, paths, calls = changed_code
    assert running(args) == 0
    assert [command[:2] for command in commands] == [["workflow", "compare"]]
    assert set(calls) == {
        comparison.data_dir() / comparison.BUILDS / f"suffix{args.suffix}" / paths[name].name
        for name in ("decisions",)
    }
    record = json.loads((paths["decisions"] / MARKER).read_text())
    assert record["inputs"]["code"] == "edited"
    assert {decision.action for decision in plan.make_plan(args).decisions.values()} <= {
        Action.REUSE,
        Action.LEFT_OUT,
        Action.NOT_TRACKED,
    }


def test_other_rows_rebuild_the_step_beside_the_old(changed_code, commands, monkeypatch):  # noqa: F811
    args, paths, calls = changed_code
    builder = rebuild.decision_table.build_table

    def edited(out, *arguments, **settings):
        builder(out, *arguments, **settings)
        rows = pl.read_parquet(out / "train.parquet")
        rows.with_columns(value=pl.lit(2)).write_parquet(out / "train.parquet")

    monkeypatch.setattr(rebuild.decision_table, "build_table", edited)
    assert running(args) == 0
    assert [command[:2] for command in commands] == [
        ["workflow", "compare"],
        ["context", "rebuild"],
    ]
    assert staged(paths["decisions"]) in calls
    verdict = json.loads(comparison.verdict_path(paths["decisions"]).read_text())
    assert not verdict["equal"]
    assert pl.read_parquet(paths["decisions"] / "train.parquet")["value"].to_list() == [2]


def test_a_verdict_of_other_comparison_code_or_shape_is_no_verdict(changed_code, commands):  # noqa: F811
    args, paths, _ = changed_code
    assert comparison.run(args) == 0
    path = comparison.verdict_path(paths["decisions"])
    verdict = json.loads(path.read_text())
    assert plan.make_plan(args).decisions["decisions"].action is Action.RENEW
    for written in (
        {**verdict, "comparison": "other"},
        {**verdict, "equal": False},
        {key: value for key, value in verdict.items() if key != "games"},
    ):
        path.write_text(json.dumps(written))
        assert plan.make_plan(args).decisions["decisions"].action is Action.COMPARE


def test_a_comparison_of_another_sample_is_refused(changed_code, capsys):
    args, paths, _ = changed_code
    other = args.sample.with_name("other.parquet")
    pl.read_parquet(args.sample).write_parquet(other)
    other.with_suffix(".json").write_text("{}")
    args.sample = other
    assert comparison.run(args) == 1
    assert "built from another sample" in capsys.readouterr().err
    assert not comparison.verdict_path(paths["decisions"]).exists()


def test_the_decision_table_is_built_with_the_stored_tables_columns(
    changed_code,
    commands,  # noqa: F811
    monkeypatch,
):
    """Its own 20 games would choose other unit roles, and so other columns, than the
    training games of the whole table did."""
    args, paths, _ = changed_code
    given = []
    builder = rebuild.build_decisions

    def recorded(*arguments, roles=None, **settings):
        given.append(roles)
        builder(*arguments, roles=roles, **settings)

    monkeypatch.setattr(rebuild, "build_decisions", recorded)
    assert comparison.run(args) == 0
    stored = json.loads((paths["decisions"] / "manifest.json").read_text())
    assert given == [stored["unit_roles"]["roles"]]


def test_the_comparison_code_counts_by_content_wherever_it_runs(tmp_path, monkeypatch):
    """A queued comparison runs a tree unpacked in a folder of the job."""
    here = comparison.comparison_fingerprint()
    package = tmp_path / "reason8" / "workflow"
    package.mkdir(parents=True)
    for path in comparison.COMPARISON_CODE:
        (package / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(comparison, "__file__", str(package / "comparison.py"))
    monkeypatch.setattr(
        comparison,
        "COMPARISON_CODE",
        tuple(package / path.name for path in comparison.COMPARISON_CODE),
    )
    assert comparison.comparison_fingerprint() == here
