from types import SimpleNamespace

import polars as pl

from reason8.analysis import pings
from reason8.context import views_sql
from tools import army_general_data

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
        pings.load_pings(connection, tmp_path, [replay], max_frame=pings.REPORT_FRAMES - 1)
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


def test_general_keeps_teammate_pings_through_the_requested_frame(tmp_path):
    last_moment = army_general_data.SETTINGS["last_frame"]
    game_end = 37000
    replay = write_replay(
        tmp_path,
        [
            (last_moment, 3, "point", 400, "", False),
            (last_moment + 1, 3, "point", 800, "help", True),
            (35999, 3, "point", 900, "", True),
            (36000, 3, "point", 900, "Enemy Grunt", True),
            (36000, 5, "point", 1000, "need", True),
            (game_end, 3, "point", 1500, "", True),
            (game_end + 1, 5, "point", 2000, "", True),
        ],
    )
    sources = SimpleNamespace(tables=tmp_path)
    with views_sql.temporary_database() as connection:
        query = "select team, frame, x, help from pings order by frame"
        army_general_data.team_pings(connection, sources, replay, max_frame=last_moment)
        assert connection.sql(query).fetchall() == [(7, last_moment, 400, False)]
        army_general_data.team_pings(connection, sources, replay, max_frame=game_end)
        assert connection.sql(query).fetchall() == [
            (7, last_moment, 400, False),
            (7, last_moment + 1, 800, True),
            (7, 35999, 900, False),
            (9, 36000, 1000, True),
            (7, game_end, 1500, False),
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
        pings.load_pings(connection, tmp_path, [replay], max_frame=pings.REPORT_FRAMES - 1)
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
        pings.load_pings(connection, tmp_path, [replay], max_frame=pings.REPORT_FRAMES - 1)
        found_threats = pings.threat_pings(connection, [threats])
    # the ally team's ping lies 1,400 from the second event; the other team's does not count
    assert found_threats["pinged"].to_list() == [True, False]
    # the same place 5 minutes later had one too; for the last threat that is past 20 minutes
    assert found_threats["control"].to_list() == [True, None]


def test_threat_window_excludes_threats_at_or_after_report_limit(tmp_path):
    limit = pings.REPORT_FRAMES
    control_edge = limit - (pings.CONTROL_SECONDS + pings.AFTER_SECONDS) * S
    replay = write_replay(
        tmp_path,
        [
            (limit - 5 * S, 5, "point", 1000, "", False),
            (limit - 1, 5, "point", 4000, "", False),
            (limit, 5, "point", 4000, "", False),
        ],
    )
    threats = tmp_path / "threats.parquet"
    pl.DataFrame(
        {
            "match_id": [1] * 5,
            "player_slot": [1] * 5,
            "threat_index": [0, 1, 2, 3, 4],
            "frame": [control_edge - 10, control_edge - 5, limit - 1, limit, limit + 60 * S],
            "last_frame": [
                control_edge - 1,
                control_edge,
                limit + 10 * S,
                limit + 10 * S,
                limit + 70 * S,
            ],
            "event_x": [[4000.0], [4000.0], [1000.0], [1000.0], [1000.0]],
            "event_z": [[8380.0], [8380.0], [8380.0], [8380.0], [8380.0]],
            "metal_lost": [100.0, 100.0, 2000.0, 5000.0, 9000.0],
            "enemy_metal": [0.0, 0.0, 1000.0, 5000.0, 9000.0],
        }
    ).write_parquet(threats)
    with views_sql.temporary_database() as connection:
        connection.execute(
            "create temp table ping_games as select 1 as match_id, ? as replay", [replay]
        )
        pings.load_pings(connection, tmp_path, [replay], max_frame=limit - 1)
        found_pings = connection.sql(
            "select * exclude (team_id, seq) from player_pings order by replay, player, frame, seq"
        ).pl()
        found_threats = pings.threat_pings(connection, [threats])
    assert found_threats["threat_index"].to_list() == [0, 1, 2]
    assert found_threats["pinged"].to_list() == [False, False, True]
    assert found_threats["control"].to_list() == [True, None, None]
    joined = pings.fights(found_threats)
    assert joined["start"].to_list() == [control_edge - 10, limit - 1]
    assert joined["involved"].to_list() == [200.0, 3000.0]
    output = "\n".join(pings.report(found_pings, found_threats, player_games=2))
    assert "Fights per player: 1.00 (1.5 threats a fight)." in output
    assert "| 8,000 and more |" not in output


def test_empty_threats_when_all_start_after_report_limit(tmp_path):
    limit = pings.REPORT_FRAMES
    replay = write_replay(tmp_path, [(60 * S, 5, "point", 1000, "", False)])
    threats = tmp_path / "threats.parquet"
    pl.DataFrame(
        {
            "match_id": [1],
            "player_slot": [1],
            "threat_index": [0],
            "frame": [limit],
            "last_frame": [limit + 10 * S],
            "event_x": [[1000.0]],
            "event_z": [[8380.0]],
            "metal_lost": [500.0],
            "enemy_metal": [500.0],
        }
    ).write_parquet(threats)
    with views_sql.temporary_database() as connection:
        connection.execute(
            "create temp table ping_games as select 1 as match_id, ? as replay", [replay]
        )
        pings.load_pings(connection, tmp_path, [replay], max_frame=limit - 1)
        found_pings = connection.sql(
            "select * exclude (team_id, seq) from player_pings order by replay, player, frame, seq"
        ).pl()
        found_threats = pings.threat_pings(connection, [threats])
    assert found_threats.height == 0
    assert pings.fights(found_threats).height == 0
    output = "\n".join(pings.report(found_pings, found_threats, player_games=2))
    assert "Fights per player: 0.00 (0.0 threats a fight)." in output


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
