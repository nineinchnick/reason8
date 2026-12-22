import polars as pl

from reason8.analysis import pings
from reason8.context import views_sql

S = pings.GAME_SPEED


def write_replay(tmp_path, rows):
    day = "2026-07-28"
    replay = f"{day}_16-05-18-162"
    folder = tmp_path / f"date={day}"
    folder.mkdir()
    pl.DataFrame(
        {
            "replay": [replay] * 3,
            "slot": [0, 1, 2],
            "player_id": [3, 5, 6],
            "role": ["player", "player", "spectator"],
            "team_id": [7, 9, None],
            "ally_team_id": [1, 0, None],
        }
    ).write_parquet(folder / f"{day}.players.parquet")
    pl.DataFrame(
        rows, schema=["frame", "player", "action", "x", "label", "from_lua"], orient="row"
    ).with_row_index("seq").with_columns(replay=pl.lit(replay), z=8380).reverse().write_parquet(
        folder / f"{day}.drawings.parquet"
    )
    return replay


def test_player_clicks_keep_replay_order_and_skip_widget_echoes(tmp_path):
    rows = [
        (-1, 3, "point", 11, "", True),
        (0, 3, "point", 3405, "", True),
        (0, 3, "point", 7001, "need help", True),
        (6, 3, "point", 3405, "Enemy Grunt", True),
        (7, 5, "point", 3405, "help", True),
        (8, 3, "line", 401, None, True),
        (9, 3, "erase", 501, None, False),
        (10, 6, "point", 22, "help", True),
        (100, 3, "point", 3405, "Enemy incoming", True),
        (200, 3, "point", 521, None, False),
        (35999, 3, "point", 723, "help", None),
        (36000, 3, "point", 9191, "", True),
    ]
    replay = write_replay(tmp_path, rows)
    with views_sql.temporary_database() as connection:
        pings.load_pings(connection, tmp_path, [replay])
        found = connection.sql(
            "select frame, ally_team_id, x, z, list_contains(matched_words, 'help') "
            "from player_pings order by player, frame, seq"
        ).fetchall()
    assert found == [
        (0, 1, 3405, 8380, False),
        (0, 1, 7001, 8380, True),
        (100, 1, 3405, 8380, False),
        (200, 1, 521, 8380, False),
        (35999, 1, 723, 8380, True),
        (7, 0, 3405, 8380, True),
    ]


def test_points_join_into_pings_with_label_lengths(tmp_path):
    # a point and its double click, one 3 s later, one far away at once
    replay = write_replay(
        tmp_path,
        [
            (100, 3, "point", 0, "\tNEED help here ", False),
            (103, 3, "point", 10, None, False),
            (100 + 4 * S, 3, "point", 0, "", False),
            (101 + 4 * S, 3, "point", 5000, "édef", False),
        ],
    )
    with views_sql.temporary_database() as connection:
        pings.load_pings(connection, tmp_path, [replay])
        found = connection.sql("select * from player_pings order by frame").pl()
    assert found.height == 3
    assert found["chars"].to_list() == [14, 0, 4]
    assert found["words"].to_list() == [3, 0, 1]
    assert found["matched_words"].to_list() == [["need", "help"], [], []]
    assert "label" not in found.columns


def test_threats_pinged_near_and_at_the_control_moment(tmp_path):
    replay = write_replay(
        tmp_path,
        [
            (60 * S, 3, "point", 5000, "", False),
            (60 * S, 5, "point", 1000, "", False),
            ((60 + pings.CONTROL_SECONDS) * S, 5, "point", 1100, "", False),
        ],
    )
    threats = tmp_path / "threats.parquet"
    pl.DataFrame(
        {
            "match_id": [1, 1],
            "player_slot": [1, 1],
            "threat_index": [0, 1],
            "frame": [55 * S, 19 * 60 * S],
            "last_frame": [70 * S, 19 * 60 * S],
            "event_x": [[0.0, 2400.0], [0.0]],
            "event_z": [[8380.0, 8380.0], [8380.0]],
        }
    ).write_parquet(threats)
    with views_sql.temporary_database() as connection:
        connection.execute(
            "create temp table ping_games as select 1 as match_id, ? as replay", [replay]
        )
        pings.load_pings(connection, tmp_path, [replay])
        found_threats = pings.threat_pings(connection, [threats])
    # the ally team's ping lies 1,400 from the second event; the other team's does not count
    assert found_threats["pinged"].to_list() == [True, False]
    # the same place 5 minutes later had one too; for the last threat that is past 20 minutes
    assert found_threats["control"].to_list() == [True, None]


def test_threats_join_into_fights():
    threats = pl.DataFrame(
        {
            "match_id": [1, 1, 1],
            "player_slot": [0, 0, 0],
            "frame": [100 * S, 120 * S, 400 * S],
            "last_frame": [130 * S, 125 * S, 410 * S],
            "event_x": [[0.0], [900.0], [0.0]],
            "event_z": [[0.0], [0.0], [0.0]],
            "metal_lost": [1000.0, 500.0, 0.0],
            "enemy_metal": [2000.0, 3000.0, 100.0],
        }
    )
    found = pings.fights(threats)
    assert found["involved"].to_list() == [1500.0 + 3000.0, 100.0]


def test_size_bands():
    frame = pl.DataFrame({"value": [0.0, 1.0, 199.0, 8000.0, 9e9]})
    bands = frame.select(band=pings.size_band(pl.col("value")))["band"].to_list()
    assert bands == [0, 1, 1, 7, 7]
    assert pings.band_name(0) == "below 1" and pings.band_name(7) == "8,000 and more"
    assert pings.band_name(2) == "200 to 500"
