"""Tests for the checks and report of Screen 0 (`tools/own_games_screen0.py`)."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import polars as pl
import pytest

from reason8.army.own_games import outcomes
from tests.models.own_games_inputs import NO_WEAPONS
from tests.models.test_own_games_chains import DEATHS, run_chains
from tests.models.test_own_games_outcomes import (
    EXPECTED_ROWS,
    KINDS,
    make_game,
    make_missions,
    write_state,
)
from tools import own_games_screen0 as screen0


@pytest.fixture
def labelled(tmp_path):
    stem = tmp_path / "state"
    write_state(stem)
    game = make_game(stem)
    with outcomes.connect(tmp_path) as connection:
        outcomes.load(connection, game, KINDS, NO_WEAPONS)
        counted = outcomes.counted_deaths(connection)
        outcomes.score_missions(connection, make_missions())
        queried = outcomes.mission_deaths(connection)
    return game, counted, queried


def test_the_plain_loops_count_the_deaths_labelled_by_hand(labelled):
    game, counted, _ = labelled
    reference = screen0.reference_rows(game, counted, make_missions(), KINDS)
    found = {
        key: [
            (row["frame"], row["unit_id"], "killed" if row["killed"] else "lost")
            for row in group.sort("frame").iter_rows(named=True)
        ]
        for key, group in reference.group_by("team", "mission")
    }
    assert found == {key: [row[:3] for row in rows] for key, rows in EXPECTED_ROWS.items()}


def test_the_queries_and_the_plain_loops_agree_and_a_difference_shows(labelled):
    game, counted, queried = labelled
    reference = screen0.reference_rows(game, counted, make_missions(), KINDS)
    assert screen0.compare_rows(queried, reference) == {
        "query_rows": 21,
        "reference_rows": 21,
        "only_query": 0,
        "only_reference": 0,
        "metal_differs": 0,
        "query_duplicates": 0,
        "reference_duplicates": 0,
    }
    changed = reference.with_columns(
        pl.when(pl.col("frame") == 3100)
        .then(pl.col("scored_metal") + 1)
        .otherwise(pl.col("scored_metal"))
        .alias("scored_metal")
    ).filter(pl.col("frame") != 300)
    found = screen0.compare_rows(queried, changed)
    assert (found["only_query"], found["only_reference"], found["metal_differs"]) == (2, 0, 1)


def test_a_death_counted_twice_shows_though_the_row_counts_agree(labelled):
    game, counted, queried = labelled
    reference = screen0.reference_rows(game, counted, make_missions(), KINDS)
    found = screen0.compare_rows(
        pl.concat([queried, queried.slice(0, 1)]), pl.concat([reference, reference.slice(5, 1)])
    )
    assert found["query_rows"] == found["reference_rows"] == 22
    assert (found["only_query"], found["only_reference"], found["metal_differs"]) == (0, 0, 0)
    assert (found["query_duplicates"], found["reference_duplicates"]) == (1, 1)


def quiet_missions(count: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "game": ["a"] * count,
            "trade": [0.0] * count,
            "killed_metal": [0.0] * count,
            "lost_metal": [0.0] * count,
            "plain_trade": [0.0] * count,
            "seconds": [30.0] * count,
            "to_contact": [None] * count,
            "to_first_hit": [None] * count,
            "distance_at_send": [None] * count,
        },
        schema_overrides={
            "to_contact": pl.Float64,
            "to_first_hit": pl.Float64,
            "distance_at_send": pl.Float64,
        },
    )


def test_a_quiet_screen_reports_without_contact_or_totals():
    lines = screen0._lengths(quiet_missions(1)) + screen0._spread(quiet_missions(1))
    assert any("0 of 1 (0.00%)" in line for line in lines)
    assert any("too few for a spread" in line for line in lines)
    sources = [screen0.EVAL_FIGHTS, screen0.SAME_DEATHS, screen0.SCORING, screen0.DEATHS_OF]
    threats = pl.DataFrame(
        {
            "game": ["a"] * 4,
            "team": [0] * 4,
            "threat": [1] * 4,
            "source": sources,
            "evaluated": [True] * 4,
            **{name: [0.0] * 4 for name in ("lost_value", "killed_value")},
            **{name: [0.0] * 4 for name in ("lost_metal", "killed_metal")},
        }
    )
    report = "\n".join(screen0._threat_sums(threats))
    assert "cannot be judged" in report and "(-)" in report


def started(out, names):
    games = [out.parent / name / "stock" / "seed" for name in names]
    screen0._start(out, games, NO_WEAPONS, pl.DataFrame({"weapon_def": [], "deaths": []}))
    return json.loads((out / screen0.MANIFEST).read_text())["games"]


def test_resuming_skips_a_game_only_when_every_result_is_present(tmp_path, monkeypatch):
    out = tmp_path / "run"
    game = tmp_path / "a" / "stock" / "seed"
    folders = (
        "steps",
        "missions",
        "deaths",
        "state",
        "reference",
        "death_rules",
        "chains",
        "threats",
    )
    results = screen0.GameResults(
        **{folder: pl.DataFrame({"source": [folder]}) for folder in folders}
    )
    score = Mock(return_value=results)
    monkeypatch.setattr(screen0, "_score_game", score)

    def resume():
        screen0._write_game(out, game, KINDS, None, NO_WEAPONS, tmp_path)

    resume()
    resume()
    score.assert_called_once()
    assert {path.name for path in out.iterdir()} == set(folders)
    for folder in folders:
        path = out / folder / "a-seed.parquet"
        assert pl.read_parquet(path).to_dicts() == [{"source": folder, "game": "a-seed"}]
        path.unlink()
        score.reset_mock()
        resume()
        score.assert_called_once()
        assert path.is_file()


def test_a_run_with_other_games_keeps_the_files_and_reports_only_its_games(tmp_path):
    out = tmp_path / "run"
    assert started(out, ["a", "b"]) == ["a-seed", "b-seed"]
    made = out / "missions" / "a-seed.parquet"
    made.parent.mkdir()
    made.write_bytes(b"made")
    assert started(out, ["b"]) == ["b-seed"]
    assert made.read_bytes() == b"made"


def test_a_change_to_the_code_that_made_the_files_removes_them(tmp_path, monkeypatch):
    helper = tmp_path / "helper.py"
    helper.write_text("RULE = 1\n")
    monkeypatch.setattr(screen0, "CODE", (*screen0.CODE, SimpleNamespace(__file__=helper)))
    out = tmp_path / "run"
    started(out, ["a"])
    made = out / "death_rules" / "a-seed.parquet"
    made.parent.mkdir()
    made.write_bytes(b"made")
    started(out, ["a"])
    assert made.is_file()
    helper.write_text("RULE = 2\n")
    started(out, ["a"])
    assert not made.exists()


def test_a_death_only_the_scoring_counts_shows_in_the_split_not_in_the_check(tmp_path):
    stem = tmp_path / "state"
    write_state(stem)
    game = make_game(stem)
    deaths = game.deaths_of.select(list(outcomes.DEATH_SCHEMA))
    # a threat of team 1 at its shared target and at home
    threat = pl.DataFrame(
        {"team": [1, 1], "threat": [1, 1], "frame": [300, 500], "x": [5000.0, 700.0]}
    ).with_columns(pl.Series("z", [5000.0, 500.0]), pl.col("team").cast(pl.Int32))
    # eval fights does not count team 1's unit 20, lost at 350
    theirs = deaths.filter(pl.col("unit_id") != 20)
    only_ours = deaths.filter(pl.col("unit_id") == 20)
    with outcomes.connect(tmp_path) as connection:
        outcomes.load(connection, game, KINDS, NO_WEAPONS)
        sums = {
            source: outcomes.deaths_at_threats(connection, threat, found)
            for source, found in (
                (screen0.EVAL_FIGHTS, theirs),
                (screen0.SAME_DEATHS, theirs),
                (screen0.SCORING, deaths),
                (screen0.DEATHS_OF, deaths),
                (screen0.ONLY_NAMED_CHAIN, only_ours),
            )
        }
    totals = {
        source: found.select("lost_metal", "killed_metal").row(0) for source, found in sums.items()
    }
    # lost: units 31 and 11 near home under both, unit 20 under the scoring alone;
    # killed: units 101, 103 and 113 under both
    assert totals[screen0.EVAL_FIGHTS] == (150.0, 200.0)
    assert totals[screen0.SCORING] == (200.0, 200.0)
    threats = pl.concat(
        found.with_columns(pl.lit(source).alias("source")) for source, found in sums.items()
    ).with_columns(pl.lit("a").alias("game"), pl.lit(True).alias("evaluated"))
    report = "\n".join(screen0._threat_sums(threats))
    assert "The check **passes**" in report
    assert f"{screen0.SCORING}, lost: metal 200 against eval fights' 150 (+33.33%)" in report
    split = next(
        line for line in report.splitlines() if line.startswith(f"| {screen0.ONLY_NAMED_CHAIN}")
    )
    assert [cell.strip() for cell in split.split("|")[2:6]] == ["+50", "+33.33%", "+0", "+0.00%"]
    taken = next(
        line for line in report.splitlines() if line.startswith(f"| {screen0.ONLY_RECLAIMED}")
    )
    assert [cell.strip() for cell in taken.split("|")[2:6]] == ["+0", "+0.00%", "+0", "+0.00%"]


def test_the_check_fails_when_the_queries_miss_eval_fights_sums_of_the_same_deaths():
    def threat(source, lost):
        return {
            "game": "a",
            "team": 1,
            "threat": 1,
            "evaluated": True,
            "source": source,
            "lost_value": lost,
            "killed_value": 100.0,
            "lost_metal": lost,
            "killed_metal": 100.0,
        }

    # the scoring agrees with the queries' sums, which are not eval fights'
    threats = pl.DataFrame(
        [
            threat(screen0.EVAL_FIGHTS, 100.0),
            threat(screen0.SAME_DEATHS, 150.0),
            threat(screen0.SCORING, 150.0),
            threat(screen0.DEATHS_OF, 150.0),
        ]
    )
    report = "\n".join(screen0._threat_sums(threats))
    assert "The check **fails**: the queries do not give eval fights' sums" in report


def test_a_measured_mission_is_cut_by_the_next_mission_measured_or_not():
    tail = screen0.missions.TAIL_SECONDS * screen0.GAME_SPEED
    found = pl.DataFrame(
        {
            "game": ["a", "a", "a"],
            "team": [0, 0, 0],
            "mission": [0, 1, 2],
            "start_frame": [0, 1000, 1000 + 5 * tail],
            "end_frame": [1000, 1000 + 5 * tail, 20000],
        }
    )
    # mission 1 is not measured, but its start cuts mission 0's window
    chosen = found.filter(pl.col("mission") != 1).select("game", "team", "mission")
    summary = "\n".join(screen0._tails(found, chosen))
    assert "of the 3 missions, 2 have their window cut" in summary
    assert "Of the 2 measured, 1" in summary


def test_an_explosion_chains_deaths_are_split_by_whether_deaths_of_counted_them():
    # two victims of one chain credited to a named destroyer: one an enemy hurt before, which
    # `Deaths.of` gave to the enemy too, one nobody hurt; and a unit chain's victim
    deaths = pl.DataFrame(
        {
            "mine": [True, True, True],
            "theirs": [False, False, False],
            "decided": [True, False, False],
            "spent": [False, False, False],
            "cause": ["explosion"] * 3,
            "credit_kind": ["action", "action", "unit"],
            "credit_cause": ["named", "named", "crash"],
            "reclaimed": [False] * 3,
            "weapon_def": [5] * 3,
            "frame": [100, 101, 102],
            "last_hit": [90, None, None],
            "root_ally": [1, 1, 0],
        }
    )
    found = deaths.select(screen0._death_class().alias("class"))["class"].to_list()
    assert found == [screen0.ONLY_NAMED_CHAIN_HURT, screen0.ONLY_NAMED_CHAIN, screen0.ONLY_CRASH]


def test_the_report_leaves_a_cycle_to_no_root_and_counts_what_a_friendly_kill_set_off(tmp_path):
    chained = run_chains(tmp_path)
    tables = chained.tables
    game = SimpleNamespace(destroyed=tables["destroyed"], death_costs=tables["death_costs"])
    pool = screen0._death_pool(game, chained.frame)
    unit = {death["unit_id"]: name for name, death in DEATHS.items()}
    found = {
        unit[row["unit_id"]]: (row["uncounted"], row["newly"]) for row in pool.iter_rows(named=True)
    }
    assert found["turbine being built"] == (screen0.UNCOUNTED_UNTRACED, None)
    assert found["factory it blew up"] == (screen0.UNCOUNTED_UNTRACED, None)
    assert found["enemy in its blast"] == (None, None)
    assert found["ours in that blast"] == (screen0.UNCOUNTED_OWN_CHAIN, None)
    assert found["own fire"] == (None, None)  # named: neither table
    assert found["no source"] == (screen0.UNCOUNTED_UNTRACED, None)
    assert found["crash nobody hit"] == (screen0.UNCOUNTED_CRASH, None)
    assert found["field under the bomber"] == (None, screen0.NEW_CRASH)
    assert found["ours in its blast"] == (None, screen0.NEW_KILLED_UNIT)
