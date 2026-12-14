"""What each block gave each player of a tiny game, in its lane."""

import json

import polars as pl
import pytest

from tools import army_lane_outcomes

MINUTE = 1800
KINDS = pl.DataFrame(
    {
        "unit_def": ["com", "mex", "tank"],
        "class": ["commander", "structure", "assault"],
        "metal": [1000.0, 50.0, 500.0],
        "extractor": [False, True, False],
        "is_army": [False, False, True],
        "static": [False, True, False],
    }
)


def _event(frame, kind, unit_id, unit_def, team, x, z, **rest):
    return {
        "frame": frame,
        "kind": kind,
        "unit_id": unit_id,
        "unit_def": unit_def,
        "team": team,
        "x": x,
        "z": z,
        "from_team": rest.get("from_team"),
        "by_team": rest.get("by_team"),
        "reclaimed": rest.get("reclaimed"),
    }


def _game(directory):
    """A 4 x 2 cell map: teams 0 and 1 share the west (team 0 the north row, team 1 the
    south one), team 2 the east. In the first block team 0 finishes an extractor in its
    lane and an enemy extractor there is destroyed; team 1's army stands in a cell of
    team 0's part, near the enemy, where an enemy tank dies."""
    directory.mkdir()
    starts = {0: (512, 512), 1: (512, 1536), 2: (3584, 1024)}
    events = [
        _event(0, kind, team, "com", team, *starts[team])
        for team in starts
        for kind in ("created", "finished")
    ]
    events += [
        _event(100, "created", 10, "mex", 2, 2560, 512),
        _event(200, "finished", 10, "mex", 2, 2560, 512),
        _event(3000, "created", 11, "mex", 0, 1536, 512),
        _event(3500, "finished", 11, "mex", 0, 1536, 512),
        _event(4000, "destroyed", 10, "mex", 2, 2560, 512, by_team=0, reclaimed=False),
        _event(4000, "created", 12, "tank", 2, 3584, 512),
        _event(4100, "finished", 12, "tank", 2, 3584, 512),
        _event(5000, "destroyed", 12, "tank", 2, 3584, 512, by_team=1, reclaimed=False),
        _event(4000, "created", 13, "tank", 1, 600, 1536),
        _event(4200, "finished", 13, "tank", 1, 600, 1536),
    ]
    pl.DataFrame(events).sort("frame", maintain_order=True).write_parquet(
        directory / "state.events.parquet"
    )
    units = [
        {
            "frame": frame,
            "unit_id": team,
            "unit_def": "com",
            "team": team,
            "x": starts[team][0],
            "z": starts[team][1],
            "build_pct": 100,
        }
        for frame in range(0, 18001, 150)
        for team in starts
    ]
    units += [
        {
            "frame": frame,
            "unit_id": 13,
            "unit_def": "tank",
            "team": 1,
            "x": 3500,
            "z": 500,
            "build_pct": 100,
        }
        for frame in range(4200, 18001, 150)
    ]
    pl.DataFrame(units).write_parquet(directory / "state.units.parquet")
    pl.DataFrame(
        {"map": ["Tiny"], "map_x": [4096], "map_z": [2048], "last_frame": [18000], "winners": [[0]]}
    ).write_parquet(directory / "state.game.parquet")
    teams = [
        {"team": team, "ally_team": 0 if team < 2 else 1, "ai": "Reason8" if team < 2 else "BARb"}
        for team in starts
    ]
    (directory / "result.json").write_text(json.dumps({"teams": teams}))


def test_lane_outcomes_of_a_tiny_game(tmp_path):
    _game(tmp_path / "game")

    found = army_lane_outcomes.game_outcomes(tmp_path / "game", "tiny", KINDS, threads=1)

    blocks = found["player_blocks"].sort("team", "block")
    assert blocks["block"].to_list() == [0, 1, 0, 1, 0, 1]
    first = {row["team"]: row for row in blocks.filter(pl.col("block") == 0).iter_rows(named=True)}
    # its own extractor finished and the enemy's destroyed in its lane
    assert first[0]["extractors_change"] == 2
    assert first[0]["held_change"] == 2
    assert first[0]["destroyed_metal"] == 550
    assert first[0]["lost_metal"] == 0
    # the cell its army stood in joins team 1's lane, with the tank that died there,
    # but not team 0's extractors
    assert first[1]["destroyed_metal"] == 500
    assert first[1]["forward_share"] == pytest.approx(1.0)
    assert first[1]["extractors_change"] == 0
    assert first[2]["extractors_change"] == -2
    assert first[0]["built_change"] == 50
    later = blocks.filter(pl.col("block") == 1, pl.col("team") == 0).row(0, named=True)
    assert later["extractors_change"] == 0
    assert later["extractors_lead"] == 1

    games = found["player_games"].sort("team")
    assert games["built_metal_10"].to_list() == [1050.0, 1500.0, 1000.0]
    assert games["result"].to_list() == [1, 1, -1]
    assert games["neighbours"].to_list() == [[1], [0], None]
