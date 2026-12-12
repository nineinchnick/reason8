"""Look up a player's commands without using threats or the executed unit queue."""

import polars as pl
import pytest

from reason8.army import orders
from reason8.context import builders


def packets(rows):
    defaults = dict(
        replay="game",
        player=1,
        team=1,
        frame=10,
        via="COMMAND",
        ai=None,
        command="MOVE",
        command_id=10,
        options=0,
        params=[120.0, 0.0, 300.0],
        inserted=False,
        insert_options=None,
        insert_position=None,
        targets=[4],
        units=None,
    )
    return pl.DataFrame(
        [{**defaults, "seq": index + 1, **row} for index, row in enumerate(rows)],
        schema_overrides={
            "targets": pl.List(pl.Int32),
            "units": pl.List(pl.Int32),
            "ai": pl.Int16,
            "options": pl.UInt8,
        },
    )


def lives():
    return pl.DataFrame(
        dict(
            unit_id=pl.Series([4, 5, 6, 7, 7, 8, 8, 9], dtype=pl.Int32),
            unit_def=["fighter"] * 6 + ["factory", "fighter"],
            from_frame=[0, 0, 0, 0, 11, 0, 11, 0],
            until_frame=[None, None, 10, 11, None, 11, None, None],
            team=[1, 1, 1, 1, 2, 1, 1, 2],
        )
    )


def extract(rows):
    return orders.player_orders(packets(rows), lives(), ["fighter"])


def test_drag_preserves_individual_places_and_one_decision_state():
    def formation(frame, unit, x):
        return dict(
            via="AICOMMANDS",
            ai=255,
            options=16,
            frame=frame,
            targets=[unit],
            params=[x, 0.0, 300.0],
        )

    found = extract(
        [
            formation(10, 4, 50.0),
            formation(10, 5, 280.0),
            formation(14, 4, 80.0),
            formation(14, 5, 290.0),
            formation(20, 4, 81.0),
            formation(20, 5, 291.0),
            formation(27, 4, 430.0),
        ]
    )
    assert found["gesture_seq"].to_list() == [1, 1, 3, 3, 5, 5, 7]
    assert found["step_index"].to_list() == [0] * 6 + [1]
    assert found["state_frame"].to_list() == [9] * 6 + [26]
    assert found["delay_frames"].to_list() == [10] * 6 + [7]
    assert found["unit_ids"].to_list()[:2] == [[4], [5]]
    assert found["params"].list.first().to_list() == [50, 280, 80, 290, 81, 291, 430]


def test_selection_queue_changes_and_enemy_ids_are_targets():
    found = extract(
        [
            {},
            dict(frame=11, targets=[4, 5]),
            dict(frame=12, targets=[4, 5], options=32),
            dict(frame=12, targets=[4, 5], options=32, params=[0.0, 0.0, 1.0]),
            dict(frame=13, command="ATTACK", command_id=20, params=[9.0]),
            dict(frame=13, command="STOP", command_id=0, params=[]),
            dict(frame=14, inserted=True, insert_options=128, insert_position=1.0),
        ]
    )
    assert found["step_index"].to_list() == list(range(7))
    assert found["shift"].to_list() == [False, False, True, True, False, False, False]
    assert found["delay_frames"].to_list() == [10, 1, 1, 0, 1, 0, 1]
    assert found["params"].to_list()[4:6] == [[9.0], []]
    assert found["insert_position"][-1] == 1.0
    assert "point_x" not in found.columns


def test_recipients_at_previous_frame_exclude_dead_transferred_and_reused_ids():
    found = extract(
        [dict(frame=f, targets=[4, 6, 7, 8, 9, 999]) for f in [10, 11, 12]]
        + [dict(frame=12, targets=[7], player=2, team=2)]
    )
    assert found["unit_ids"].to_list() == [[4, 6, 7, 8], [4, 7, 8], [4], [7]]
    assert found["step_index"].to_list() == [0, 1, 2, 0]


def test_click_uses_previous_selection_formation_uses_explicit_units():
    source = packets(
        [
            {},
            dict(via="AICOMMANDS", ai=255, options=16, units=[5]),
            dict(via="AICOMMAND", ai=0, options=16, units=[4]),
            dict(via="AICOMMAND", ai=255, options=0, units=[4]),
            {},
        ]
    ).drop("targets")
    selections = pl.DataFrame(
        dict(replay=["game"] * 2, player=[1, 1], seq=[0, 4], units=[[4, 9], [5]]),
        schema_overrides={"units": pl.List(pl.Int32)},
    )
    joined = builders.command_units(source.lazy(), selections.lazy()).collect()
    found = orders.player_orders(joined, lives(), ["fighter"])
    assert found["seq"].to_list() == [1, 2, 5]
    assert found["unit_ids"].to_list() == [[4], [5], [5]]
    assert found["origin"].to_list() == ["clicked", "formation", "clicked"]


def test_no_army_and_no_selection_do_not_invent_orders():
    assert extract([dict(targets=[]), dict(targets=[9])]).is_empty()


def test_never_mix_runs_or_accept_unknown_games(tmp_path):
    with pytest.raises(FileExistsError):
        orders.prepare(tmp_path, [1], tmp_path)
    pl.DataFrame({"match_id": [1]}).write_parquet(tmp_path / "games.parquet")
    with pytest.raises(ValueError, match="one army game"):
        orders.prepare(tmp_path, [1, 2], tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_mixed_splits_publish_nothing(tmp_path):
    import json

    table = tmp_path / "army"
    policy = tmp_path / "policy"
    table.mkdir()
    policy.mkdir()
    source = {"name": "policy", "built_at": "then"}
    (policy / "manifest.json").write_text(json.dumps(source))
    (table / "manifest.json").write_text(json.dumps({"name": "army", "policy_table": source}))
    pl.DataFrame({"match_id": [1], "team": [0]}).write_parquet(policy / "teams.parquet")
    pl.DataFrame({"class": ["raider"], "unit_def": ["fighter"]}).write_parquet(
        table / "unit_classes.parquet"
    )
    wrong = "validation" if orders.split_of(1) == "train" else "train"
    pl.DataFrame({"match_id": [1], "split": [wrong]}).write_parquet(table / "games.parquet")
    with pytest.raises(ValueError, match="Wrong split"):
        orders.prepare(table, [1], tmp_path / "orders")
    assert not (tmp_path / "orders").exists()


def test_frame_zero_and_reused_id_resolve_before_filtering_the_owner():
    # An open-ended old life must not match once the ID belongs to another team.
    units = lives().with_columns(
        pl.when(pl.col("unit_id") == 7)
        .then(None)
        .otherwise(pl.col("until_frame"))
        .alias("until_frame")
    )
    commands = packets(
        [
            dict(frame=0, targets=[7, 4, 7]),
            dict(frame=11, targets=[7]),
            dict(frame=12, targets=[7]),
            dict(frame=12, targets=[7], player=2, team=2),
        ]
    )
    result = orders.player_orders(commands, units, ["fighter"])
    assert result["seq"].to_list() == [1, 2, 4]
    assert result["unit_ids"].to_list() == [[4, 7], [7], [7]]
