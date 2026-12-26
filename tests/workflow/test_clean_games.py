"""Tests for the record the workflow writes for clean games
(`reason8.openings.clean_games_step`, `reason8.workflow.steps`):
the plan reuses the table only while its code, settings, unit classes, the games' events
and its own files are as recorded."""

import polars as pl
import pytest

from reason8.context import table as decision_table
from reason8.context.rebuild_cache import read_record
from reason8.openings import clean, clean_games_step
from reason8.workflow import plan, steps
from reason8.workflow.records import Action, Decision
from tests.workflow.conftest import write_state


def rewrite_classes(_args):
    """The same classes signature, one class fewer: the rebuild's check passes, the content
    differs."""
    path = clean.default_unit_classes()
    classes = pl.read_parquet(path)
    classes.head(len(classes) - 1).write_parquet(path, metadata=pl.read_parquet_metadata(path))


def clean_games(args):
    return plan.make_plan(args).decisions["clean games"]


def declared(args):
    return clean_games_step.declared(args.state_dir, decision_table.state_dir())


def test_a_recorded_table_is_reused(built):
    args, _, _ = built
    assert clean.default_unit_classes().is_file()
    assert clean_games(args).action is Action.REUSE


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda args: write_state(args.state_dir, "game", game="Selected", tables=("events",)),
            "changed inputs (state)",
        ),
        (
            lambda args: write_state(args.state_dir, "other", game="Selected", tables=("events",)),
            "changed inputs (state)",
        ),
        (rewrite_classes, "changed inputs (classes)"),
        (
            lambda args: (clean.dataset_dir() / clean.PLAYERS_FILE).write_bytes(b"x"),
            "missing or changed output files",
        ),
        (
            lambda args: (clean.dataset_dir() / "extra.parquet").write_bytes(b"x"),
            "missing or changed output files",
        ),
        (
            lambda args: (clean.dataset_dir() / steps.RECORD).unlink(),
            f"no {steps.RECORD} yet",
        ),
        (
            lambda args: (clean.dataset_dir() / steps.RECORD).write_text("{"),
            f"unreadable {steps.RECORD}",
        ),
    ],
    ids=[
        "events rewritten",
        "a new game",
        "classes",
        "players",
        "a new file",
        "no record",
        "a broken record",
    ],
)
def test_a_changed_input_or_output_runs_it_again(built, change, reason):
    args, _, _ = built
    change(args)
    assert clean_games(args) == Decision(Action.RUN, reason)


def test_another_state_folder_changes_its_settings(built, tmp_path):
    args, _, _ = built
    other = tmp_path / "other-state"
    write_state(other, "game", game="Selected")
    args.state_dir = other
    assert clean_games(args) == Decision(Action.RUN, "changed inputs (settings, state)")
    assert declared(args).reads["state"] == (other, tmp_path / "state-v8")
    assert declared(args).command == (
        "clean-games",
        "--state-only",
        "--state",
        str(other),
        "--state",
        str(tmp_path / "state-v8"),
    )


def test_without_its_table_it_is_refused(built):
    args, _, _ = built
    (clean.dataset_dir() / clean.GAMES_FILE).unlink()
    decision = clean_games(args)
    assert decision.action is Action.REFUSE
    assert "reason8 clean-games" in decision.reason


def test_without_unit_classes_it_waits_for_the_rebuild(data):
    args, _, _ = data
    assert not clean.default_unit_classes().is_file()
    decision = clean_games(args)
    assert decision.action is Action.LEFT_OUT
    assert "unit_classes.parquet" in decision.reason


def test_the_record_holds_the_inputs_and_the_files_but_not_itself(built):
    args, _, _ = built
    output = clean.dataset_dir()
    inputs = steps.fingerprints_of(declared(args))
    before = steps.output_files(output)
    steps.forget(output)
    assert not (output / steps.RECORD).exists()
    assert steps.output_files(output) == before
    steps.remember(output, inputs)
    saved = read_record(output / steps.RECORD)
    assert saved == {"inputs": inputs, "files": before}
    assert steps.RECORD in {path.name for path in output.iterdir()}
    assert not any(path.name.endswith(".tmp") for path in output.iterdir())


@pytest.mark.parametrize("only", [None, "policy", "army"])
def test_games_that_only_the_classes_could_check_stop_the_plan(data, only):
    args, _, _ = data
    args.only = only
    path = clean.dataset_dir() / clean.GAMES_FILE
    pl.read_parquet(path).with_columns(state_checked=pl.lit(False)).write_parquet(path)
    made = plan.make_plan(args)
    assert made.failed
    (check,) = [check for check in made.checks if check.subject == "clean games"]
    assert check.problem.startswith("games of the sample without a state check: 1, e.g. match 7;")


def test_checked_games_do_not_wait_for_the_classes(data):
    args, _, _ = data
    made = plan.make_plan(args)
    assert made.decisions["clean games"].action is Action.LEFT_OUT
    assert not made.failed


def test_a_game_without_players_needs_no_check(data):
    args, _, _ = data
    games, players = (
        clean.dataset_dir() / clean.GAMES_FILE,
        clean.dataset_dir() / clean.PLAYERS_FILE,
    )
    # its replay's header fails, so it has no players and is not clean
    unchecked = pl.read_parquet(games).with_columns(
        state_checked=pl.lit(False), clean=pl.lit(False)
    )
    unchecked.write_parquet(games)
    pl.read_parquet(players).clear().write_parquet(players)
    assert not [check for check in plan.make_plan(args).checks if check.subject == "clean games"]


@pytest.mark.parametrize(("only", "stops"), [(None, True), ("policy", True), ("army", False)])
def test_only_the_policy_samples_wait_for_the_check_of_a_flagged_game(data, only, stops):
    """The policy samples take the clean players of flagged games. The army's steps take clean
    games only, and all of those are checked here."""
    args, _, _ = data
    args.only = only
    sample = pl.read_parquet(args.sample)
    pl.concat(
        [sample, sample.with_columns(match_id=pl.lit(8, sample.schema["match_id"]))]
    ).write_parquet(args.sample)
    path = clean.dataset_dir() / clean.GAMES_FILE
    games = pl.read_parquet(path)
    flagged = games.with_columns(
        match_id=pl.lit(8, games.schema["match_id"]),
        clean=pl.lit(False),
        state_checked=pl.lit(False),
    )
    pl.concat([games, flagged]).write_parquet(path)
    path = clean.dataset_dir() / clean.PLAYERS_FILE
    players = pl.read_parquet(path)
    more = players.with_columns(match_id=pl.lit(8, players.schema["match_id"]))
    pl.concat([players, more]).write_parquet(path)

    found = [
        check.problem for check in plan.make_plan(args).checks if check.subject == "clean games"
    ]

    assert bool(found) is stops
    if stops:
        assert found[0].startswith("games of the sample without a state check: 1, e.g. match 8;")


def test_without_a_sample_the_plan_refuses_and_does_not_fail(data):
    args, _, _ = data
    args.sample.unlink()
    made = plan.make_plan(args)
    assert made.failed
    assert [check.subject for check in made.checks if check.failed] == ["sample"]


def test_players_are_checked_after_clean_games_runs_not_before(built):
    args, paths, _ = built
    args.only = "policy"  # the army table reads the verdicts too, and is refused for them
    samples = paths["policy samples"]
    samples.rename(samples.with_name(samples.name + ".old"))
    games = clean.dataset_dir() / clean.GAMES_FILE
    pl.read_parquet(games).with_columns(state_checked=pl.lit(False)).write_parquet(games)
    made = plan.make_plan(args)
    assert made.decisions["clean games"].action is Action.RUN
    assert made.decisions["policy samples"].action is Action.RUN
    assert not made.failed
