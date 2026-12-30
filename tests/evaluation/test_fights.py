"""Tests for `reason8 eval fights` (no engine, game files or data needed)."""

import math

import numpy as np
import polars as pl
import pytest

from reason8.bot import army_answers
from reason8.evaluation import fights


def test_settings_load_from_the_tables(tmp_path):
    from reason8.analysis import army as analysis
    from reason8.analysis import unit_classes as classes

    policy = tmp_path / "datasets" / analysis.POLICY_TABLE
    policy.mkdir(parents=True)
    (tmp_path / analysis.OUT).mkdir()
    pl.DataFrame(
        {"type": [0, 1], "unit_def": ["armmex", "armck"], "extractor": [True, False]}
    ).write_parquet(policy / "unit_types.parquet")
    pl.DataFrame({"map": ["m"], "spot": [0], "x": [1.0], "z": [2.0], "metal": [2.0]}).write_parquet(
        policy / "metal_spots.parquet"
    )
    pl.DataFrame({"builder_unit": ["armck"], "builder_kind": ["builder"]}).write_parquet(
        policy / "builder_types.parquet"
    )
    pl.DataFrame(
        {
            "unit_def": ["armmex", "armck"],
            "class": ["economy", "other"],
            "metal": [50.0, 110.0],
            "moves": [False, True],
            "extractor": [True, False],
        }
    ).write_parquet(tmp_path / analysis.OUT / "unit_classes.parquet")

    settings = fights.Settings(tmp_path, pl.DataFrame(), {})

    assert settings.extractors == ["armmex"]
    assert settings.unit_class["armck"][0] == classes.BUILDER


def test_built_metal_counts_finished_units_until_lost_or_given():
    events = pl.DataFrame(
        {
            "frame": [0, 100, 0, 200, 1900, 0, 300, 2000],
            "kind": [
                "created",
                "finished",
                "created",
                "finished",
                "destroyed",
                "created",
                "finished",
                "given",
            ],
            "unit_id": [1, 1, 2, 2, 2, 3, 3, 3],
            "unit_def": ["mex", "mex", "tank", "tank", "tank", "tank", "tank", "tank"],
            "team": [0, 0, 0, 0, 0, 0, 0, 1],
            "from_team": [None, None, None, None, None, None, None, 0],
        },
        schema_overrides={"from_team": pl.Int32},
    )
    found = fights.built_metal(events, {"mex": 50.0, "tank": 100.0}, (1, 2))
    by = {(row["team"], row["minute"]): row["built_metal"] for row in found.iter_rows(named=True)}
    # minute 1 (frame 1800): the extractor and both tanks
    assert by[(0, 1)] == 250.0
    # minute 2 (frame 3600): one tank destroyed, the other given to team 1
    assert by[(0, 2)] == 50.0
    assert by[(1, 2)] == 100.0


def test_with_answers_matches_the_librarys_threat_of_the_same_kind():
    counts: dict[int, dict] = {}
    lines = [
        "model army_v2 (the army model) from reason8/army.r8army: 1 weights",
        "frame 3600: threat 4 front begins at frame 3590 at 2350 4120; reaction 0 s",
        "frame 3741: threat 4 front: sends 6 units (101,102,103,104,105,106) to 2400 4100 "
        "by move, decided at frame 3600, 151 frames after the threat began",
        "frame 5000: threat 5 economy begins at frame 5000 at 100 100; reaction 0 s",
    ]
    for line in lines:
        army_answers.count_line(counts, 2, line)
    threats = pl.DataFrame(
        {"team": [2, 2, 2, 3], "kind": ["front", "economy", "front", "front"]},
        schema={"team": pl.Int32, "kind": pl.String},
    ).with_columns(pl.Series("first", [3560, 5010, 9000, 3600], pl.Int64))
    found = fights.with_answers(threats, counts)
    assert found["answered"].to_list() == [True, False, False, None]
    assert found["first_send_s"][0] == pytest.approx((3741 - 3560) / 30)
    assert found["first_send_s"][1:].to_list() == [None, None, None]


def _threats(run: str, values: dict[tuple[int, str], list[float]]) -> pl.DataFrame:
    rows = []
    for (seed, side), lost in values.items():
        for index, value in enumerate(lost):
            rows.append(
                {
                    "run": run,
                    "seed": seed,
                    "side": side,
                    "team": index % 2,
                    "evaluated": index % 2 == 0,
                    "lost_value": value,
                    "ally_lost_value": 3 * value,
                    "killed_value": 2 * value,
                    "extractors_lost": 1,
                    "structures_lost": 2,
                    "enemy_value": 10.0,
                    "enemy_died_value": 2.0,
                    "enemy_left_value": 3.0,
                    "army_before": 5.0,
                    "army_after": 15.0,
                    "answered": index == 0,
                    "first_send_s": 4.0 if index == 0 else None,
                }
            )
    return pl.DataFrame(rows)


def _teams(run: str, seeds: list[int]) -> pl.DataFrame:
    rows = []
    for seed in seeds:
        for side in ("a", "b"):
            for team, evaluated in ((0, True), (1, False)):
                rows.append(
                    {
                        "run": run,
                        "seed": seed,
                        "side": side,
                        "team": team,
                        "evaluated": evaluated,
                        **{
                            f"built_metal_{minute}": 50.0 if evaluated else 100.0
                            for minute in fights.ECONOMY_MINUTES
                        },
                        "fighters_10": 30.0 if evaluated else 10.0,
                        "lost_at_home_10": 7.0,
                        "extractors_10": 4,
                        "extractors_mean": 3.5,
                        "_army_enemy": 1.0,
                        "_army": 4.0,
                        "units_taken": 6 if evaluated else None,
                    }
                )
    return pl.DataFrame(rows)


def test_game_measures_take_the_evaluated_teams_of_each_game():
    threats = _threats("r", {(1, "a"): [10.0, 99.0, 30.0, 99.0], (1, "b"): [4.0, 99.0]})
    games = fights.game_measures(threats, _teams("r", [1]))
    first = games.filter(pl.col("side") == "a").row(0, named=True)
    assert first["lost_per_threat"] == 20.0
    assert first["killed_per_threat"] == 40.0
    assert first["exchange"] == pytest.approx(2 / 5)
    assert first["enemy_gone"] == 0.5
    assert first["enemy_died"] == 0.2
    assert first["army_came_per_threat"] == 10.0
    assert first["threats_per_team"] == 2.0
    assert first["sent"] == 0.5
    assert first["first_send_s"] == 4.0
    assert first["units_taken_per_team"] == 6.0
    assert first["built_metal_20"] == pytest.approx(math.log(0.5))
    assert first["fighters_10"] == pytest.approx(math.log(3))
    assert first["enemy_side"] == 0.25
    assert games.filter(pl.col("side") == "b")["threats_per_team"][0] == 1.0


@pytest.mark.parametrize(
    ("first_kills", "second_kills", "first_share"), [(1, 1, 0.5), (3, 1, 0.75), (0, 2, 0.0)]
)
def test_the_exchanges_of_the_two_sides_of_a_fight_add_up_to_one(
    first_kills, second_kills, first_share
):
    """Eight teams a side at one place, each with a threat there and each destroying some
    enemy units worth 100, spread over the enemy's teams."""
    from reason8.analysis import army as analysis
    from reason8.analysis import threat_outcomes
    from reason8.context.entities import TIMELINES
    from reason8.headless.tables import TABLE_SCHEMAS

    ally_of = {team: team // 8 for team in range(16)}
    game = analysis.Game(
        {name: pl.DataFrame(schema=schema) for name, schema in TIMELINES.items()},
        ally_of,
        {},
        [],
        [],
        pl.DataFrame(
            schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
        ),
        state={name: pl.DataFrame(schema=TABLE_SCHEMAS[name]) for name in ("events", "visibility")},
    )
    place = {"x": 0.0, "z": 0.0}
    events = pl.DataFrame(
        [{"team": team, "kind": "front", "run": 0, "frame": 300, **place} for team in ally_of]
    )
    deaths = pl.DataFrame(
        [
            {"frame": 330, "team": (killer + 8) % 16, "kind": "raider", "static": False}
            | {"lost_value": 100.0, "killer": killer, **place}
            for killer, side in ally_of.items()
            for _ in range((first_kills, second_kills)[side])
        ]
    )
    threats = threat_outcomes.threat_rows(game, events, deaths, 3000).with_columns(
        pl.lit(None, pl.Boolean).alias("answered"), pl.lit(None, pl.Float64).alias("first_send_s")
    )

    def exchange(ally: int) -> float:
        """The exchange with the teams of `ally` as the evaluated ones."""
        own = pl.col("team").is_in([team for team, side in ally_of.items() if side == ally])
        rows = threats.with_columns(
            own.alias("evaluated"), run=pl.lit("r"), seed=pl.lit(1), side=pl.lit("a")
        )
        teams = _teams("r", [1]).filter(pl.col("side") == "a")
        return fights.game_measures(rows, teams)["exchange"].item()

    assert exchange(0) == pytest.approx(first_share)
    assert exchange(0) + exchange(1) == pytest.approx(1.0)


def _games(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "x": values,
            "side": ["a", "b"] * (len(values) // 2),
        }
    )


def test_interval_is_students():
    mean, low, high = fights.interval(_games([1.0, 3.0]), "x")
    assert (mean, low, high) == pytest.approx((2.0, 2.0 - 12.71, 2.0 + 12.71))


def test_difference_finds_a_shift_and_not_noise():
    generator = np.random.default_rng(1)
    first = _games(list(generator.normal(0, 1, 40)))
    same = _games(list(generator.normal(0, 1, 40)))
    shifted = _games(list(generator.normal(2, 1, 40)))
    change, low, high = fights.difference(first, shifted, "x")
    assert low > 0 and low < change < high
    _, low, high = fights.difference(first, same, "x")
    assert low < 0 < high


def test_spread_and_detectable():
    one, two = _games([1.0, 3.0]), _games([10.0, 12.0])  # pooled within each run
    assert fights.spread([one, two], "x") == pytest.approx(math.sqrt(2))
    assert fights.detectable(1.0, 2) == pytest.approx(fights.Z_POWER)


def test_compare_says_whether_runs_differ():
    first = fights.game_measures(
        _threats("one", {(1, "a"): [10.0, 0.0], (1, "b"): [12.0, 0.0], (2, "a"): [11.0, 0.0]}),
        _teams("one", [1, 2]),
    )
    lines = fights.compare(first, first, ("one", "again"))
    assert lines[-2] == "The runs do not differ in any measure."


def test_a_game_without_kills_or_losses_is_left_out_of_the_exchange():
    quiet = (2, "a")
    lost = {(1, "a"): [10.0], (1, "b"): [30.0], quiet: [0.0]}
    # game 1-b kills three times as much for what it loses as game 1-a
    threats = _threats("r", lost).with_columns(
        pl.col("killed_value") * pl.when(pl.col("side") == "b").then(3).otherwise(1)
    )
    is_quiet = (pl.col("seed") == quiet[0]) & (pl.col("side") == quiet[1])
    games = fights.game_measures(threats, _teams("r", [1, 2])).filter(
        is_quiet | (pl.col("seed") == 1)
    )
    fought = games.filter(~is_quiet)

    assert math.isnan(games.filter(is_quiet)["exchange"].item())
    assert fights.interval(games, "exchange")[0] == pytest.approx((2 / 5 + 2 / 3) / 2)
    assert fights.interval(games, "exchange") == fights.interval(fought, "exchange")
    assert fights.difference(fought, games, "exchange") == fights.difference(
        fought, fought, "exchange"
    )
    assert fights.spread([games], "exchange") == fights.spread([fought], "exchange")


def test_runs_without_kills_or_losses_have_no_exchange_to_compare():
    games = fights.game_measures(
        _threats("r", {(1, "a"): [0.0], (1, "b"): [0.0]}), _teams("r", [1])
    )
    text = next(measure.text for measure in fights.MEASURES if measure.name == "exchange")
    row = next(line for line in fights.compare(games, games, ("r", "again")) if text in line)
    assert [cell.strip() for cell in row.strip("|").split("|")] == [text, "", "", "", "", ""]


def test_game_measures_keep_the_same_seed_on_different_maps_separate():
    threats = _threats("r", {(1, "a"): [10.0], (1, "b"): [4.0]})
    teams = _teams("r", [1])
    maps = pl.DataFrame({"map": ["Glitters", "Rosetta"]})
    games = fights.game_measures(threats.join(maps, how="cross"), teams.join(maps, how="cross"))
    assert games.height == 4
    assert games["map"].n_unique() == 2


def test_model_answers_raises_on_unreadable_events(tmp_path):
    from reason8.bot import events

    run_dir = tmp_path / "run"
    event_dir = run_dir / events.DIRECTORY
    event_dir.mkdir(parents=True)
    infolog = run_dir / "infolog.txt"
    infolog.write_text("", encoding="utf-8")
    (event_dir / "2026-12-01_12-00-00_1_Reason8.jsonl").write_text(
        '{"v":1,"frame":-1,"team":-1,"ai":-1,"kind":"file","short_name":"Reason8"}\n'
        '{"v":1,"frame":10,"team":0,"ai":0,"kind":"order","unknown_col":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unreadable events.*order.unknown_col"):
        fights.model_answers(infolog)


def test_run_tables_skips_only_failed_games_and_raises_on_broken_ok_game(tmp_path):
    import json

    run_dir = tmp_path / "eval-run"
    failed_game = run_dir / "001-a"
    failed_game.mkdir(parents=True)
    (failed_game / "result.json").write_text(json.dumps({"ok": False, "game": "001-a"}))

    with pytest.raises(ValueError, match="no games to measure"):
        fights.run_tables(run_dir, settings=None)  # type: ignore[arg-type]

    ok_game = run_dir / "002-a"
    ok_game.mkdir(parents=True)
    (ok_game / "result.json").write_text(json.dumps({"ok": True, "game": "002-a"}))

    with pytest.raises(FileNotFoundError, match="game.parquet"):
        fights.run_tables(run_dir, settings=None)  # type: ignore[arg-type]
