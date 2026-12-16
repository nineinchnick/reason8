from argparse import Namespace

import duckdb
import polars as pl

from tools import learned_retreat_data as data


def test_reused_ids_and_transfers_start_new_histories_in_each_result_folder(tmp_path):
    with duckdb.connect() as connection:
        for index in range(2):
            folder = tmp_path / str(index) / "games" / "map" / "001-a"
            folder.mkdir(parents=True)
            pl.DataFrame(
                {
                    "map": ["Map", "Other"],
                    "seed": [1, 1],
                    "game": ["a", "a"],
                    "team": [1, 1],
                    "ai": ["Reason8", "Other"],
                }
            ).write_parquet(folder.parents[1] / "teams.parquet")
            write_game(connection, folder, 10 + index)
    args = Namespace(results=str(tmp_path / "*"), threads=1, memory="512MB")
    games, teams = data.bot_games(args)
    assert teams.filter(pl.col("team") == 1)["role"].to_list() == ["Reason8", "Reason8"]
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "tower", "com"],
            "class": ["assault", "defence", "commander"],
            "health": [100, 100, 100],
            "metal": [30, 40, 50],
            "speed": [1, 0, 1],
            "range": [10, 10, 10],
        }
    )
    rows = data.run_batch(games, teams, kinds, args).sort("game", "frame")
    assert rows["frame"].to_list() == [30, 90, 180] * 2
    assert rows["team"].to_list() == [1, 2, 1] * 2
    assert rows["frames_into_episode"].to_list() == [0] * 6
    assert rows["health_pct_5s_before"].null_count() == 6
    assert rows["death_frame"].to_list() == [None, 100, None] * 2
    assert rows["damage_5s_share"].to_list() == [0.1] * 3 + [0.11] * 3
    assert rows["enemy_defence_metal"].to_list() == [40, 40, 0] * 2
    assert rows["away_10s"].to_list() == [None, None, 100.0] * 2


def test_transfer_into_observing_alliance_closes_visibility(tmp_path):
    folder = tmp_path / "games" / "map" / "001-a"
    folder.mkdir(parents=True)
    with duckdb.connect() as connection:
        pl.DataFrame(
            {"map": ["Map"], "seed": [1], "game": ["a"], "team": [1], "ai": ["Reason8"]}
        ).write_parquet(folder.parents[1] / "teams.parquet")
        write_game(connection, folder, 10, capture_into_ally=True)
    args = Namespace(results=str(tmp_path), threads=1, memory="512MB")
    games, teams = data.bot_games(args)
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "tower", "com"],
            "class": ["assault", "defence", "commander"],
            "health": [100, 100, 100],
            "metal": [30, 40, 50],
            "speed": [1, 0, 1],
            "range": [10, 10, 10],
        }
    )
    rows = data.run_batch(games, teams, kinds, args).sort("frame")
    assert rows["frame"].to_list() == [30, 90, 180]
    assert rows["enemy_defence_metal"].to_list() == [40, 0, 0]


def test_missing_attacker_position_does_not_invert_away_10s(tmp_path):
    folder = tmp_path / "games" / "map" / "001-a"
    folder.mkdir(parents=True)
    with duckdb.connect() as connection:
        pl.DataFrame(
            {"map": ["Map"], "seed": [1], "game": ["a"], "team": [1], "ai": ["Reason8"]}
        ).write_parquet(folder.parents[1] / "teams.parquet")
        write_game(connection, folder, 10, attacker=-1)
    args = Namespace(results=str(tmp_path), threads=1, memory="512MB")
    games, teams = data.bot_games(args)
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "tower", "com"],
            "class": ["assault", "defence", "commander"],
            "health": [100, 100, 100],
            "metal": [30, 40, 50],
            "speed": [1, 0, 1],
            "range": [10, 10, 10],
        }
    )
    rows = data.run_batch(games, teams, kinds, args).filter(pl.col("frame") == 180).to_dicts()
    assert len(rows) == 1
    assert rows[0]["away_10s"] == 100.0
    assert rows[0]["home_10s"] == 100.0


def write_game(connection, folder, damage, *, capture_into_ally=False, attacker=2):
    def write(table, query):
        connection.execute(f"copy ({query}) to '{folder}/state.{table}.parquet' (format parquet)")

    tower_transfers = (
        "(40,'given',2,'tower',2,500,0), (50,'given',2,'tower',4,500,0),"
        if capture_into_ally
        else "(40,'given',2,'tower',4,500,0),"
    )
    write(
        "game",
        """select 'map/001-a' replay, 'Map' as map,
        [struct_pack(team := 1, ally_team := 1, gaia := false),
         struct_pack(team := 2, ally_team := 1, gaia := false),
         struct_pack(team := 3, ally_team := 2, gaia := false),
         struct_pack(team := 4, ally_team := 2, gaia := false)] as teams""",
    )
    write(
        "events",
        f"""select * from (values
        (0,'finished',1,'tank',1,0,0), (60,'given',1,'tank',2,0,0),
        (100,'destroyed',1,'tank',2,0,0), (110,'created',1,'tank',1,0,0),
        (120,'finished',1,'tank',1,0,0), (0,'finished',2,'tower',3,500,0),
        {tower_transfers}
        (100,'destroyed',2,'tower',4,500,0), (110,'finished',2,'tower',3,0,0)
        ) t(frame,kind,unit_id,unit_def,team,x,z)""",
    )
    write(
        "units",
        """select 0 as frame, 3 as unit_id, 'com' as unit_def, 1 as team,
        500 as x, 0 as z, 100 as health_pct, 100 as build_pct""",
    )
    write(
        "positions",
        """select frame, 1 as unit_id, x, 0 as z, 80 as health_pct
        from (values (30,100),(90,100),(180,100),(330,200),(390,200),(480,200)) t(frame,x)""",
    )
    write(
        "unit_damage",
        f"""select frame, 1 as unit_id, 'tank' as unit_def, team, {attacker} as attacker,
        if(frame = 90, 4, 3) as attacker_team, {damage} as damage
        from (values (30,1),(90,2),(180,1)) t(frame,team)""",
    )
    write(
        "army_queues",
        """select 0 as frame, 1 as unit_id, 1 as team, 'head' as change,
        [struct_pack(command := 10, params := [1,2,3])] as orders where false""",
    )
    write(
        "visibility",
        """select frame, 2 as unit_id, 1 as ally_team, 'los' as sense,
        true as entered from (values (0)) t(frame)""",
    )


def test_unhit_exposure_requires_sight_and_preserves_the_last_hit_episode(tmp_path):
    folder = tmp_path / "games" / "map" / "001-a"
    folder.mkdir(parents=True)
    with duckdb.connect() as connection:
        pl.DataFrame(
            {"map": ["Map"], "seed": [1], "game": ["a"], "team": [1], "ai": ["Reason8"]}
        ).write_parquet(folder.parents[1] / "teams.parquet")
        write_game(connection, folder, 10)
    path = folder / "state.positions.parquet"
    positions = pl.read_parquet(path)
    positions.vstack(
        pl.DataFrame(
            {
                "frame": [15, 45, 75, 150],
                "unit_id": [1] * 4,
                "x": [1221, 1220, 100, 100],
                "z": [0] * 4,
                "health_pct": [100] * 4,
            },
            schema=positions.schema,
        )
    ).write_parquet(path)
    args = Namespace(results=str(tmp_path), threads=1, memory="512MB")
    games, teams = data.bot_games(args)
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "tower", "com"],
            "class": ["assault", "defence", "commander"],
            "health": [100] * 3,
            "metal": [30, 40, 50],
            "speed": [1, 0, 1],
            "range": [300, 600, 0],
        }
    )
    rows = data.run_batch(games, teams, kinds, args).sort("frame")
    exposed = rows.filter(pl.col("damage_1s_share") == 0)
    assert exposed["frame"].to_list() == [45, 75]
    assert exposed["frames_into_episode"].to_list() == [15, 0]
    assert exposed["enemy_in_range_metal"].to_list() == [0, 40]
    assert exposed["enemy_near_range_metal"].to_list() == [40, 40]
    assert exposed["outranged_enemy_metal"].to_list() == [0, 40]
    assert exposed["nearest_enemy_clearance"].to_list() == [600, -240]
    assert exposed["own_commander_distance"].to_list() == [9999, 9999]
    assert rows["nearest_enemy_clearance"][-1] == 600
