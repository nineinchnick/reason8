import polars as pl

from reason8.analysis import pings

S = pings.GAME_SPEED


def test_player_clicks_keep_replay_order_and_skip_widget_echoes(tmp_path):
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
    pl.DataFrame(
        rows, schema=["frame", "player", "action", "x", "label", "from_lua"], orient="row"
    ).with_row_index("seq").with_columns(replay=pl.lit(replay), z=8380).reverse().write_parquet(
        folder / f"{day}.drawings.parquet"
    )

    points, players = pings.drawings(tmp_path, [replay])
    found = pings.pings(points, players)
    help_word = f"word_{list(pings.WORDS).index('help')}"
    assert found.select("frame", "ally_team_id", "x", "z", help_word).rows() == [
        (0, 1, 3405, 8380, False),
        (0, 1, 7001, 8380, True),
        (100, 1, 3405, 8380, False),
        (200, 1, 521, 8380, False),
        (35999, 1, 723, 8380, True),
        (7, 0, 3405, 8380, True),
    ]


def test_points_join_into_pings_with_label_lengths():
    points = pl.DataFrame(
        {
            "replay": ["r"] * 4,
            # a point and its double click, one 3 s later, one far away at once
            "frame": [100, 103, 100 + 4 * S, 100 + 4 * S + 1],
            "player": [1, 1, 1, 1],
            "x": [0, 10, 0, 5000],
            "z": [0, 0, 0, 0],
            "label": ["need help here", None, "", "x"],
        }
    )
    players = pl.DataFrame({"replay": ["r"], "player": [1], "ally_team_id": [0]})
    found = pings.pings(points, players)
    assert found.height == 3
    assert found["chars"].to_list() == [14, 0, 1]
    assert found["words"].to_list() == [3, 0, 1]
    assert found["word_0"].to_list() == [True, False, False]  # need
    assert "label" not in found.columns


def test_threats_pinged_near_and_at_the_control_moment():
    found = pl.DataFrame(
        {
            "replay": ["r", "r", "r"],
            "frame": [60 * S, 60 * S, 60 * S + pings.CONTROL_SECONDS * S],
            "x": [1000.0, 1000.0, 1100.0],
            "z": [0.0, 0.0, 0.0],
            "ally_team_id": [1, 0, 0],
        }
    )
    threats = pl.DataFrame(
        {
            "replay": ["r", "r"],
            "frame": [55 * S, 19 * 60 * S],
            "last_frame": [70 * S, 19 * 60 * S],
            "event_x": [[0.0, 2400.0], [0.0]],
            "event_z": [[0.0, 0.0], [0.0]],
            "ally_team_id": [0, 0],
        }
    )
    found_threats = pings.threat_pings(threats, found)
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
