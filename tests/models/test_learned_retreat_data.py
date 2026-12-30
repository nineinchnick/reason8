import json
from argparse import Namespace

import duckdb
import polars as pl
import pytest

from reason8.army import general_data
from tools import learned_retreat_data as data


@pytest.mark.parametrize("prefix", ["", "map/"])
def test_shorter_rerun_uses_only_selected_games_in_evaluation_order(tmp_path, prefix):
    root = tmp_path / "games"
    with duckdb.connect() as connection:
        for seed in (1, 2, 3):
            folder = root / f"{prefix}{seed:03d}-a"
            folder.mkdir(parents=True)
            write_game(connection, folder, 10)
    chosen = [f"{prefix}003-a", f"{prefix}001-a"]
    failed = f"{prefix}004-a"
    (root / failed).mkdir()
    (root / failed / "result.json").write_text(json.dumps({"ok": False}))
    (root / "games.json").write_text(json.dumps([*chosen, failed]))
    pl.DataFrame(
        {
            "map": ["Map", "Map"],
            "seed": [1, 3],
            "game": ["a", "a"],
            "team": [1, 1],
            "ai": ["Other", "Reason8"],
        }
    ).write_parquet(root / "teams.parquet")

    games, teams = data.bot_games(Namespace(results=str(tmp_path)))

    assert games["prefix"].to_list() == [str(root / name / "state.") for name in chosen]
    assert teams.filter(pl.col("team") == 1).select("game", "role").rows() == [
        (0, "Reason8"),
        (1, "Other"),
    ]

    (root / "games.json").write_text(json.dumps([failed]))
    with pytest.raises(ValueError, match="no successful evaluation games"):
        data.bot_games(Namespace(results=str(tmp_path)))

    (root / failed / "result.json").write_text(json.dumps({"ok": True}))
    with pytest.raises(FileNotFoundError, match="004-a/state.positions.parquet"):
        data.bot_games(Namespace(results=str(tmp_path)))


@pytest.mark.parametrize("ids", [[1, 1], [9], []])
def test_retreat_rejects_ambiguous_or_unmatched_team_roles(tmp_path, ids):
    folder = tmp_path / "games" / "001-a"
    folder.mkdir(parents=True)
    with duckdb.connect() as connection:
        write_game(connection, folder, 10)
    pl.DataFrame(
        {"map": "Map", "seed": 1, "game": "a", "team": ids, "ai": "Reason8"},
        schema_overrides={"team": pl.Int32},
    ).write_parquet(folder.parent / "teams.parquet")
    with pytest.raises(ValueError, match="001-a.*team roles"):
        data.bot_games(Namespace(results=str(tmp_path)))


@pytest.fixture
def two_games(tmp_path):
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
    args = Namespace(
        results=str(tmp_path / "*"), threads=1, memory="512MB", spill=tmp_path / "spill"
    )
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
            "shown_as": pl.Series([None] * 3, dtype=pl.String),
        }
    )
    return games, teams, kinds, args


def test_reused_ids_and_transfers_start_new_histories_in_each_result_folder(two_games):
    games, teams, kinds, args = two_games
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
    args = Namespace(results=str(tmp_path), threads=1, memory="512MB", spill=tmp_path / "spill")
    games, teams = data.bot_games(args)
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "tower", "com"],
            "class": ["assault", "defence", "commander"],
            "health": [100, 100, 100],
            "metal": [30, 40, 50],
            "speed": [1, 0, 1],
            "range": [10, 10, 10],
            "shown_as": pl.Series([None] * 3, dtype=pl.String),
        }
    )
    rows = data.run_batch(games, teams, kinds, args).sort("frame")
    assert rows["frame"].to_list() == [30, 90, 180]
    assert rows["enemy_defence_metal"].to_list() == [40, 0, 0]


def test_an_enemy_tower_shown_as_a_wall_is_no_defence(tmp_path):
    folder = tmp_path / "games" / "map" / "001-a"
    folder.mkdir(parents=True)
    with duckdb.connect() as connection:
        pl.DataFrame(
            {"map": ["Map"], "seed": [1], "game": ["a"], "team": [1], "ai": ["Reason8"]}
        ).write_parquet(folder.parents[1] / "teams.parquet")
        write_game(connection, folder, 10)
    args = Namespace(results=str(tmp_path), threads=1, memory="512MB", spill=tmp_path / "spill")
    games, teams = data.bot_games(args)
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "tower", "com", "wall"],
            "class": ["assault", "defence", "commander", "structure"],
            "health": [100, 100, 100, 100],
            "metal": [30, 40, 50, 8],
            "speed": [1, 0, 1, 0],
            "range": [10, 10, 10, 0],
            "shown_as": [None, "wall", None, None],
        }
    )
    rows = data.run_batch(games, teams, kinds, args).sort("frame")
    assert rows["frame"].to_list() == [30, 90, 180]
    assert rows["enemy_defence_metal"].to_list() == [0, 0, 0]

    without_wall = kinds.filter(pl.col("unit_def") != "wall")
    with pytest.raises(ValueError, match=r"No unit kinds for \['wall'\]"):
        data.run_batch(games, teams, without_wall, args)
    unused = pl.DataFrame({"unit_def": "scavenger tower", "shown_as": "scavenger wall"})
    with_unused = pl.concat([kinds, unused], how="diagonal")
    assert data.run_batch(games, teams, with_unused, args).sort("frame").equals(rows)


def test_missing_attacker_position_does_not_invert_away_10s(tmp_path):
    folder = tmp_path / "games" / "map" / "001-a"
    folder.mkdir(parents=True)
    with duckdb.connect() as connection:
        pl.DataFrame(
            {"map": ["Map"], "seed": [1], "game": ["a"], "team": [1], "ai": ["Reason8"]}
        ).write_parquet(folder.parents[1] / "teams.parquet")
        write_game(connection, folder, 10, attacker=-1)
    args = Namespace(results=str(tmp_path), threads=1, memory="512MB", spill=tmp_path / "spill")
    games, teams = data.bot_games(args)
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "tower", "com"],
            "class": ["assault", "defence", "commander"],
            "health": [100, 100, 100],
            "metal": [30, 40, 50],
            "speed": [1, 0, 1],
            "range": [10, 10, 10],
            "shown_as": pl.Series([None] * 3, dtype=pl.String),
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


def test_training_requires_complete_batches_and_unchanged_sources(tmp_path, monkeypatch):
    prefix = str(tmp_path / "game.")
    games = pl.DataFrame({"game": [1, 2], "prefix": [prefix, prefix]})
    teams = pl.DataFrame({"game": [1, 2], "team": [0, 0]})
    for name in data.TABLES:
        (tmp_path / f"game.{name}.parquet").touch()
    monkeypatch.setattr(data, "player_games", lambda args: (games, teams))
    extracted = []

    def run_batch(batch, *args):
        extracted.extend(batch["game"])
        return batch

    monkeypatch.setattr(data, "run_batch", run_batch)
    kinds = pl.DataFrame({"unit_def": ["armamd"], "range": [0]})
    monkeypatch.setattr(data, "kinds_table", lambda policy: kinds)
    folder = tmp_path / "players"
    command = ["players", str(folder), "--batch", "1"]
    data.main(command)
    data.main(command)
    assert extracted == [1, 2]
    (folder / "seconds-0001.parquet").unlink()
    with pytest.raises(ValueError, match="incomplete retreat batches"):
        data.training_kinds(folder)
    data.main(command)
    assert extracted == [1, 2, 2]
    assert data.training_kinds(folder).equals(kinds)
    (tmp_path / "game.events.parquet").write_bytes(b"other events")
    with pytest.raises(ValueError, match="inputs changed"):
        data.main(command)
    with pytest.raises(ValueError, match="inputs changed"):
        data.training_kinds(folder)


def test_player_games_use_the_selected_policy_and_state(tmp_path, monkeypatch):
    replay = "2026-05-23_Player's map"
    state = tmp_path / "candidate states"
    folder = state / "date=2026-05-23"
    folder.mkdir(parents=True)
    with duckdb.connect() as connection:
        write_game(connection, folder, 10)
    for path in folder.glob("state.*"):
        path.rename(folder / path.name.replace("state", replay))

    policy = tmp_path / "policy-sample"
    policy.mkdir()
    pl.DataFrame(
        {
            "match_id": [1, 2, 3, 5, 6],
            "map": "Map",
            "split": ["train", "train", "train", "validation", "train"],
            "replay": [replay, replay, replay, replay, "other"],
            "game": "a game",
        }
    ).write_parquet(policy / "games.parquet")
    clean = tmp_path / "clean.parquet"
    pl.DataFrame(
        {
            "match_id": [1, 2, 3, 4, 5, 6],
            "map": "Map",
            "split": "train",
            "replay_file_name": f"{replay}.sdfz",
            "clean": [True, False, True, True, True, True],
            "state_checked": [True, True, False, True, True, True],
        }
    ).write_parquet(clean)

    def classes(data_dir, selected):
        assert selected == policy
        return pl.DataFrame(
            {
                "unit_def": ["tank"],
                "class": "assault",
                "health": 100,
                "metal": 30,
                "speed": 1,
                "range": 10,
            }
        )

    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    answering = tmp_path / "data" / data.army.OUT
    answering.mkdir(parents=True)
    pl.DataFrame({"unit_def": ["tank"]}).write_parquet(
        answering / "unit_classes.parquet", metadata={"reason8.classes": "signature"}
    )
    searched = []
    monkeypatch.setattr(data.army, "army_classes", classes)
    monkeypatch.setattr(
        general_data, "game_unit_defs", lambda content, game: searched.append(game) or {}
    )
    out = tmp_path / "extract"
    data.main(
        [
            "players",
            str(out),
            "--policy",
            str(policy),
            "--policy-games",
            "--state",
            str(state),
            "--clean-games",
            str(clean),
            "--spill",
            str(tmp_path / "candidate's spill"),
            "--threads",
            "1",
        ]
    )
    games = pl.read_parquet(out / "games.parquet")
    assert games.select("match_id", "prefix").rows() == [(1, str(folder / f"{replay}."))]
    assert data.training_kinds(out, policy=policy)["unit_def"].to_list() == ["tank"]
    assert searched == ["a game"]
