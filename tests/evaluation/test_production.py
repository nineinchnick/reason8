import json

import polars as pl
import pytest

from reason8.bot.game import FRAMES_PER_MINUTE
from reason8.evaluation import production
from reason8.evaluation.production import (
    AIS,
    METRICS,
    MINUTES,
    fighter_production,
    game_start_rows,
    match_starts,
    summarize,
)


def _production(rows):
    events = pl.DataFrame(
        rows,
        schema=["frame", "kind", "unit_id", "unit_def", "team", "builder", "resurrected_from"],
        orient="row",
    )
    kinds = pl.DataFrame(
        {
            "unit_def": ["plant", "tank", "scout", "builder"],
            "kind": ["factory", "fighter", "scout", "builder"],
            "metal": [200.0, 50.0, 5.0, 25.0],
        }
    )
    return fighter_production(events, kinds)


def test_fighter_completions_track_reused_ids_and_factory_at_creation():
    production = _production(
        [
            (0, "created", 1, "plant", 0, None, None),
            (1, "created", 2, "tank", 0, 1, None),
            (2, "finished", 2, "tank", 0, None, None),
            (3, "finished", 2, "tank", 0, None, None),  # duplicate finish
            (4, "destroyed", 2, "tank", 0, None, None),
            (5, "created", 2, "tank", 0, 1, 154),  # resurrection
            (6, "finished", 2, "tank", 0, None, None),
            (7, "destroyed", 2, "tank", 0, None, None),
            (8, "created", 2, "tank", 0, 1, None),
            (9, "created", 3, "tank", 0, 1, None),  # unfinished
            (10, "created", 4, "scout", 0, 1, None),
            (11, "destroyed", 1, "plant", 0, None, None),
            (12, "finished", 2, "tank", 1, None, None),  # attributed at completion
            (13, "created", 1, "builder", 0, None, None),
            (14, "created", 5, "tank", 0, 1, None),  # former factory ID
            (15, "finished", 5, "tank", 0, None, None),
            (16, "finished", 4, "scout", 0, None, None),
        ]
    )
    assert production == {(team, minute): 50 for team in (0, 1) for minute in MINUTES}


def test_same_frame_factory_lifetime_and_transfers_use_export_order():
    production = _production(
        [
            (0, "created", 2, "tank", 0, 1, None),  # before the factory
            (0, "created", 1, "plant", 0, None, None),
            (0, "finished", 2, "tank", 0, None, None),
            (0, "created", 3, "tank", 0, 1, None),
            (0, "destroyed", 1, "plant", 0, None, None),
            (0, "given", 3, "tank", 1, None, None),
            (0, "finished", 3, "tank", 1, None, None),
            (0, "given", 3, "tank", 0, None, None),
            (0, "finished", 3, "tank", 0, None, None),  # already finished
            (0, "created", 4, "tank", 0, 1, None),  # after the factory
            (0, "created", 1, "plant", 0, None, None),
            (0, "finished", 4, "tank", 0, None, None),
            (0, "created", 5, "tank", 0, 1, None),
            (0, "destroyed", 5, "tank", 0, None, None),
            (0, "created", 5, "tank", 0, 1, 123),  # revived before any finish
            (0, "finished", 5, "tank", 0, None, None),
        ]
    )
    assert production == {(1, minute): 50 for minute in MINUTES}


def test_production_includes_finishes_through_each_checkpoint():
    first = 5 * FRAMES_PER_MINUTE
    last = 20 * FRAMES_PER_MINUTE
    production = _production(
        [
            (0, "created", 1, "plant", 0, None, None),
            (1, "created", 2, "tank", 0, 1, None),
            (first, "finished", 2, "tank", 0, None, None),
            (first, "created", 3, "tank", 0, 1, None),
            (first + 1, "finished", 3, "tank", 0, None, None),
            (last, "created", 4, "tank", 0, 1, None),
            (last, "finished", 4, "tank", 0, None, None),
            (last, "created", 5, "tank", 0, 1, None),
            (last + 1, "finished", 5, "tank", 0, None, None),
        ]
    )
    assert production == {(0, 5): 50, (0, 10): 100, (0, 15): 100, (0, 20): 150}


def test_report_sums_matched_starts_and_preserves_a_zero_denominator():
    rows = [
        {
            "map": map_name,
            "seed": 1,
            "position": "P1",
            "faction": faction,
            "ai": ai,
            "coordinates": (100, 200),
            **dict.fromkeys(METRICS, metal),
        }
        for map_name, faction, metals in [
            ("First", "Armada", (5, 0)),
            ("Second", "Cortex", (15, 40)),
        ]
        for ai, metal in zip(AIS, metals, strict=True)
    ]
    report = summarize(match_starts(rows))
    assert report["overall"]["starts"] == 2
    assert report["overall"]["produced_20"] == {"Reason8": 20, "BARb": 40, "ratio": 0.5}
    assert report["map"]["First"]["standing_10"]["ratio"] is None
    assert report["faction"]["Cortex"]["standing_10"]["ratio"] == 0.375
    with pytest.raises(ValueError, match="missing matching start"):
        match_starts(rows[:-1])
    with pytest.raises(ValueError, match="duplicate start"):
        match_starts([*rows, rows[0]])
    rows[-1]["coordinates"] = (200, 200)
    with pytest.raises(ValueError, match="missing matching start"):
        match_starts(rows)


def _save_game(game_dir, *, game_name, replay):
    game_dir.mkdir(parents=True)
    result = {
        "game": game_name,
        "map": "Map",
        "seed": 1,
        "identity": {"game": "BAR", "map": "Map", "seed": 1, "side": "a", "ais": list(AIS)},
        "teams": [
            {
                "game": "a",
                "team": 0,
                "ally_team": 0,
                "map": "Map",
                "seed": 1,
                "ai": "Reason8",
                "faction": "Armada",
                "position": "P1",
            }
        ],
    }
    game = pl.DataFrame(
        {
            "replay": [replay],
            "map": ["Map"],
            "game": ["BAR"],
            "last_frame": [20 * FRAMES_PER_MINUTE],
            "version": [8],
            "complete": [True],
            "teams": [[{"team": 0, "ai": True, "ally_team": 0, "side": "armada", "gaia": False}]],
        }
    )
    game.write_parquet(game_dir / "state.game.parquet")
    resources = pl.DataFrame({"team": [0, 0], "frame": [10, 20]}).with_columns(
        pl.col("frame") * FRAMES_PER_MINUTE
    )
    resources.write_parquet(game_dir / "state.resources.parquet")
    events = pl.DataFrame(
        [
            (0, "created", 1, "commander", None),
            (0, "finished", 1, "commander", None),
            (1, "created", 2, "plant", 1),
            (2, "finished", 2, "plant", None),
            (3, "created", 3, "tank", 2),
            (6 * FRAMES_PER_MINUTE, "finished", 3, "tank", None),
            (7 * FRAMES_PER_MINUTE, "destroyed", 3, "tank", None),
        ],
        schema=["frame", "kind", "unit_id", "unit_def", "builder"],
        orient="row",
    ).with_columns(
        pl.lit(0).alias("team"),
        pl.lit(100).alias("x"),
        pl.lit(200).alias("z"),
        pl.lit(None, pl.Int64).alias("from_team"),
        pl.lit(None, pl.Int64).alias("resurrected_from"),
    )
    events.write_parquet(game_dir / "state.events.parquet")
    kinds = pl.DataFrame(
        {
            "unit_def": ["commander", "plant", "tank"],
            "metal": [100.0, 200.0, 50.0],
            "kind": ["commander", "factory", "fighter"],
            "commander": [True, False, False],
        }
    )
    return result, game, resources, kinds


@pytest.mark.parametrize(
    ("game_name", "replay"),
    [("map/001-a", "map/001-a"), ("001-a", "main/001-a"), ("001-a", "candidate/001-a")],
)
def test_standing_metal_counts_finished_buildings_from_life_events(tmp_path, game_name, replay):
    game_dir = tmp_path / replay
    result_path = game_dir / "result.json"
    result, game, resources, kinds = _save_game(game_dir, game_name=game_name, replay=replay)
    (row,) = game_start_rows(result_path, result, kinds)
    assert row["standing_10"] == 300
    assert row["produced_5"] == 0
    assert row["produced_20"] == 50

    resources.head(1).write_parquet(game_dir / "state.resources.parquet")
    with pytest.raises(ValueError, match="missing team measurements at 20:00"):
        game_start_rows(result_path, result, kinds)
    game.with_columns(pl.lit(10 * FRAMES_PER_MINUTE).alias("last_frame")).write_parquet(
        game_dir / "state.game.parquet"
    )
    with pytest.raises(ValueError, match="state ends before 20:00"):
        game_start_rows(result_path, result, kinds)


@pytest.mark.parametrize(
    ("replay", "game", "side", "map_name"),
    [
        ("candidate/001-a", "001-a", "a", "Map"),
        ("candidate/001-a", "candidate/001-a", "a", "Map"),
        ("other/main/001-a", "001-a", "a", "Map"),
        ("main/002-a", "001-a", "a", "Map"),
        ("main/001-b", "001-a", "a", "Map"),
        ("main/001-a", "002-a", "a", "Map"),
        ("main/001-a", "001-a", "b", "Map"),
        ("main/001-a", "001-a", "a", "Other"),
    ],
)
def test_production_rejects_mismatched_game_identity(tmp_path, replay, game, side, map_name):
    game_dir = tmp_path / "main" / "001-a"
    result, _, _, kinds = _save_game(game_dir, game_name=game, replay=replay)
    result["identity"]["side"] = side
    result["identity"]["map"] = map_name
    with pytest.raises(ValueError, match="state and result identify different games"):
        game_start_rows(game_dir / "result.json", result, kinds)


@pytest.mark.parametrize(
    ("directory", "prefix", "saved_arm"),
    [("main", "", "main"), ("map", "map/", "map"), ("main", "", "candidate")],
)
def test_score_selected_map_or_link_to_paired_run(
    tmp_path, monkeypatch, directory, prefix, saved_arm
):
    run = tmp_path / directory
    package = tmp_path / "package"
    package.write_bytes(b"fixture")
    monkeypatch.setattr(production, "find_game_package", lambda *_: package)
    monkeypatch.setattr(production, "game_unit_defs", lambda *_: {})
    for side in ("a", "b"):
        name = f"001-{side}"
        folder = run / name
        result, _, _, kinds = _save_game(
            folder, game_name=prefix + name, replay=f"{saved_arm}/{name}"
        )
        result["ok"] = True
        result["identity"].update(
            settings={"Reason8Events": True},
            options=[{}, {}],
            side=side,
            game_package_sha256=production.file_sha256(package),
            engine_sha256="engine",
            map_sha256="map",
            widget_sha256="widget",
            deathmode="com",
            bots={},
        )
        if side == "b":
            result["identity"]["ais"].reverse()
            result["teams"][0].update(game=side, ai="BARb")
        (folder / "result.json").write_text(json.dumps(result))
    monkeypatch.setattr(production, "kinds_table", lambda _: kinds)
    latest = tmp_path / "latest"
    latest.symlink_to(run, target_is_directory=True)
    if saved_arm != directory:
        with pytest.raises(ValueError, match="state and result identify different games"):
            production.load_report([latest], tmp_path)
        return
    for target in (run, latest):
        report = production.load_report([target], tmp_path)
        assert report["combined"]["overall"]["standing_10"]["ratio"] == 1
