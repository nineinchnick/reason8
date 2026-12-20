import numpy as np
import polars as pl
import pytest

from reason8.analysis import unit_classes
from reason8.context import builders, views_sql
from reason8.context.views_sql import table_of
from reason8.headless import tables as state_tables
from reason8.policy import memory_views_sql
from reason8.replays import tables as replay_tables

KINDS = pl.DataFrame(
    {
        "unit_def": ["armcom", "armck", "armrectr"],
        "kind": [builders.COMMANDER, builders.CONSTRUCTION, memory_views_sql.RESURRECTOR],
        "build_power": [300.0, 80.0, 50.0],
    }
)
EVENT_COLUMNS = ("frame", "kind", "unit_id", "unit_def", "team")


def events(*rows: tuple) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=list(EVENT_COLUMNS), orient="row")


def queues(*rows: tuple) -> pl.DataFrame:
    return queue_changes(
        *((frame, unit, "set", None, [] if empty else [40]) for frame, unit, empty in rows)
    )


def queue_changes(*rows: tuple) -> pl.DataFrame:
    return pl.DataFrame(
        [
            ("game", frame, unit, 0, change, dropped, [{"command": cmd} for cmd in added])
            for frame, unit, change, dropped, added in rows
        ],
        schema=state_tables.TABLE_SCHEMAS["queues"],
        orient="row",
    )


@pytest.fixture
def connection():
    with views_sql.connect(threads=1, memory_limit="1GB") as connection:
        yield connection


def commands(*rows: tuple) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["frame", "unit_id"], orient="row").with_columns(
        has_move=pl.lit(False)
    )


def commanded(game_queues: pl.DataFrame) -> pl.DataFrame:
    """A command of the player at every line of `game_queues`."""
    return game_queues.select("frame", "unit_id", has_move=pl.lit(True))


def stretches_of(connection, game_events, game_queues, game_commands=None, last_frame=1000):
    if game_commands is None:
        game_commands = commanded(game_queues)
    found = memory_views_sql.idle_builders(
        connection, game_events, game_queues, game_commands, KINDS, last_frame
    )
    return found.select("unit_id", "team", "from_frame", "until_frame").rows()


def test_a_builder_is_idle_from_an_idle_line_or_an_emptied_queue_until_a_command(connection):
    game_events = events(
        (0, "finished", 1, "armcom", 0),
        (100, "idle", 1, "armcom", 0),
        (0, "finished", 2, "armck", 0),
    )
    game_queues = queues((200, 1, False), (300, 1, True), (400, 1, False), (50, 2, True))
    assert stretches_of(connection, game_events, game_queues) == [
        (1, 0, 100, 200),
        (1, 0, 300, 400),
        (2, 0, 50, 1000),
    ]


def test_a_command_in_the_frame_of_the_idle_line_keeps_the_builder_busy(connection):
    game_events = events((0, "finished", 1, "armcom", 0), (100, "idle", 1, "armcom", 0))
    assert stretches_of(connection, game_events, queues((100, 1, False))) == []


def test_a_lone_move_after_idle_does_not_inherit_the_repair_it_replaced(connection):
    game_events = events(
        (0, "finished", 1, "armck", 0),
        (100, "idle", 1, "armck", 0),
        (120, "idle", 1, "armck", 0),
    )
    game_queues = queue_changes(
        (30, 1, "set", None, [40]),
        (100, 1, "head", None, [10]),
        (120, 1, "head", None, [10]),
        (140, 1, "set", None, []),
        (200, 1, "set", None, [40]),
    )
    assert stretches_of(connection, game_events, game_queues, commands((30, 1), (200, 1))) == [
        (1, 0, 100, 200)
    ]


@pytest.mark.parametrize("sent", [100, 100 - memory_views_sql.COMMAND_FRAMES])
def test_a_fresh_player_move_keeps_the_builder_busy_across_idle(connection, sent):
    game_events = events((0, "finished", 1, "armck", 0), (100, "idle", 1, "armck", 0))
    game_queues = queue_changes(
        (30, 1, "set", None, [40]),
        (100, 1, "head", None, [10]),
        (150, 1, "set", None, []),
    )
    sent_commands = commands((30, 1), (sent, 1))
    with_move = sent_commands.with_columns(has_move=pl.col("frame") == sent)
    assert stretches_of(connection, game_events, game_queues, with_move) == [(1, 0, 150, 1000)]
    assert stretches_of(connection, game_events, game_queues, sent_commands) == [(1, 0, 100, 1000)]


def test_a_cancellation_before_an_engine_move_does_not_restart_the_idle_clock(connection):
    game_events = events(
        (0, "finished", 1, "armck", 0),
        (100, "idle", 1, "armck", 0),
        (300, "idle", 1, "armck", 0),
    )
    game_queues = queue_changes((200, 1, "set", None, [10]), (300, 1, "set", None, []))
    assert stretches_of(connection, game_events, game_queues, commands((199, 1))) == [
        (1, 0, 100, 1000)
    ]


def test_a_surviving_waypoint_keeps_the_player_s_queue_busy(connection):
    game_events = events(
        (0, "finished", 1, "armck", 0),
        (100, "idle", 1, "armck", 0),
        (120, "idle", 1, "armck", 0),
    )
    game_queues = queue_changes(
        (30, 1, "set", None, [40, 10]),
        (100, 1, "head", None, [10]),
        (120, 1, "drop", 1, []),
        (150, 1, "set", None, []),
    )
    assert stretches_of(connection, game_events, game_queues, commands((30, 1))) == [
        (1, 0, 150, 1000)
    ]


def test_the_last_change_at_idle_wins_and_a_reused_id_keeps_its_factory_move(connection):
    game_events = events(
        (0, "finished", 1, "armck", 0),
        (100, "idle", 1, "armck", 0),
        (150, "destroyed", 1, "armck", 0),
        (160, "created", 1, "armck", 0),
        (200, "finished", 1, "armck", 0),
        (201, "idle", 1, "armck", 0),
    )
    game_queues = queue_changes(
        (30, 1, "set", None, [40, 10]),
        (100, 1, "drop", 1, []),
        (100, 1, "head", None, [10]),
        (201, 1, "set", None, [10]),
        (260, 1, "set", None, []),
    )
    assert stretches_of(connection, game_events, game_queues, commands((30, 1))) == [
        (1, 0, 100, 150),
        (1, 0, 260, 1000),
    ]


def test_a_gift_ends_the_giver_s_stretch_and_the_new_owner_gets_the_builder_as_left(
    connection,
):
    game_events = events(
        (0, "finished", 1, "armck", 0),
        (100, "idle", 1, "armck", 0),
        (300, "given", 1, "armck", 1),
        (500, "destroyed", 1, "armck", 1),
        (0, "finished", 2, "armck", 0),
        (300, "given", 2, "armck", 1),
    )
    game_queues = queues((200, 2, False), (400, 1, False), (450, 1, True), (600, 2, True))
    assert stretches_of(connection, game_events, game_queues) == [
        (1, 0, 100, 300),
        (1, 1, 300, 400),
        (1, 1, 450, 500),
        (2, 1, 600, 1000),
    ]


def test_a_gift_reads_the_giver_s_changes_only_from_the_builder_s_current_life(connection):
    # unit id 1 stood idle in its first life; the second unit of that id is given busy
    game_events = events(
        (0, "finished", 1, "armck", 0),
        (100, "idle", 1, "armck", 0),
        (200, "destroyed", 1, "armck", 0),
        (300, "created", 1, "armck", 0),
        (400, "finished", 1, "armck", 0),
        (500, "given", 1, "armck", 1),
    )
    assert stretches_of(connection, game_events, queues()) == [(1, 0, 100, 200)]


def test_a_builder_given_before_it_is_finished_stands_idle_only_once_finished(connection):
    game_events = events(
        (0, "created", 1, "armck", 0),
        (50, "given", 1, "armck", 1),
        (100, "finished", 1, "armck", 1),
    )
    game_queues = queues((20, 1, True), (150, 1, True))
    assert stretches_of(connection, game_events, game_queues) == [(1, 1, 150, 1000)]


def test_emptying_a_queue_no_command_filled_leaves_a_busy_builder_busy(connection):
    game_events = events((0, "finished", 1, "armck", 0))
    game_queues = queues((100, 1, False), (130, 1, False), (150, 1, True))
    assert stretches_of(connection, game_events, game_queues, commands()) == []


def test_the_idle_line_that_ends_an_order_no_command_gave_still_counts(connection):
    game_events = events((0, "finished", 1, "armck", 0), (150, "idle", 1, "armck", 0))
    game_queues = queues((100, 1, False), (150, 1, True))
    assert stretches_of(connection, game_events, game_queues, commands()) == [(1, 0, 150, 1000)]


def test_emptying_a_queue_a_command_filled_or_emptied_counts(connection):
    game_events = events((0, "finished", 1, "armck", 0), (0, "finished", 2, "armck", 0))
    game_queues = queues((100, 1, False), (150, 1, True), (100, 2, False), (150, 2, True))
    assert stretches_of(connection, game_events, game_queues, commands((100, 1), (150, 2))) == [
        (1, 0, 150, 1000),
        (2, 0, 150, 1000),
    ]


def test_builders_of_other_kinds_are_not_counted(connection):
    game_events = events((0, "finished", 1, "armlab", 0), (100, "idle", 1, "armlab", 0))
    assert stretches_of(connection, game_events, queues()) == []


def test_an_order_no_command_gave_does_not_end_the_stretch_until_one_does(connection):
    # Builder buggeroff moves the idle builder out of a building site at 200 and the
    # move ends at 260; the player orders it at 400 and the order ends at 500.
    game_events = events((0, "finished", 1, "armck", 0), (100, "idle", 1, "armck", 0))
    game_queues = queues((200, 1, False), (260, 1, True), (400, 1, False), (500, 1, True))
    assert stretches_of(connection, game_events, game_queues, commands((400, 1))) == [
        (1, 0, 100, 400),
        (1, 0, 500, 1000),
    ]


def test_the_lines_after_an_order_no_command_gave_count_from_the_first_commanded(
    connection,
):
    # two moves out of the way, the second left at 230 when the first is done; the
    # player adds an order to the queue at 250, which is done at 300
    game_events = events((0, "finished", 1, "armck", 0), (100, "idle", 1, "armck", 0))
    game_queues = queues((200, 1, False), (230, 1, False), (250, 1, False), (300, 1, True))
    assert stretches_of(connection, game_events, game_queues, commands((250, 1))) == [
        (1, 0, 100, 250),
        (1, 0, 300, 1000),
    ]


def test_a_commanded_move_ends_the_stretch(connection):
    game_events = events((0, "finished", 1, "armck", 0), (100, "idle", 1, "armck", 0))
    game_queues = queues((200, 1, False), (260, 1, True))
    assert stretches_of(connection, game_events, game_queues, commands((200, 1))) == [
        (1, 0, 100, 200),
        (1, 0, 260, 1000),
    ]


def test_an_ai_s_command_counts_for_the_queue_line_a_frame_later(connection):
    game_events = events((0, "finished", 1, "armck", 0), (100, "idle", 1, "armck", 0))
    game_queues = queues((200, 1, False), (260, 1, True))
    sent = 200 - memory_views_sql.COMMAND_FRAMES
    assert stretches_of(connection, game_events, game_queues, commands((sent, 1))) == [
        (1, 0, 100, 200),
        (1, 0, 260, 1000),
    ]


def test_a_command_too_early_after_the_line_or_to_another_unit_does_not_count(connection):
    game_events = events((0, "finished", 1, "armck", 0), (100, "idle", 1, "armck", 0))
    game_queues = queues((200, 1, False), (260, 1, True))
    too_early = 200 - memory_views_sql.COMMAND_FRAMES - 1
    found = stretches_of(
        connection, game_events, game_queues, commands((too_early, 1), (201, 1), (200, 2))
    )
    assert found == [(1, 0, 100, 1000)]


def test_the_factory_s_orders_keep_a_new_builder_busy_without_a_command(connection):
    # the engine reports the new builder idle in the frame it is finished, in which the
    # factory's moves off its pad arrive
    game_events = events((50, "finished", 1, "armck", 0), (50, "idle", 1, "armck", 0))
    game_queues = queue_changes(
        (50, 1, "set", None, [10]),
        (90, 1, "head", None, [10]),
        (120, 1, "set", None, []),
    )
    assert stretches_of(connection, game_events, game_queues, commands()) == [(1, 0, 120, 1000)]


def test_the_factory_s_orders_may_arrive_a_frame_after_the_builder_is_finished(connection):
    # the idle line of the finish holds until the orders arrive
    game_events = events((50, "finished", 1, "armck", 0), (50, "idle", 1, "armck", 0))
    arrival = 50 + memory_views_sql.ARRIVAL_FRAMES
    game_queues = queues((arrival, 1, False), (90, 1, False), (120, 1, True))
    assert stretches_of(connection, game_events, game_queues, commands()) == [
        (1, 0, 50, arrival),
        (1, 0, 120, 1000),
    ]


def test_an_order_a_frame_too_late_for_the_factory_needs_a_command(connection):
    game_events = events((50, "finished", 1, "armck", 0), (50, "idle", 1, "armck", 0))
    late = 50 + memory_views_sql.ARRIVAL_FRAMES + 1
    game_queues = queues((late, 1, False), (120, 1, True))
    assert stretches_of(connection, game_events, game_queues, commands()) == [(1, 0, 50, 1000)]


def test_builder_commands_resolve_selections_and_keep_only_the_builders(tmp_path):
    replay = "2026-05-23_05-49-52-536_Supreme Isthmus v2.1_2025.12.05"
    partition = tmp_path / "date=2026-05-23"
    partition.mkdir()
    selections = pl.DataFrame(
        {"replay": [replay], "seq": [1], "frame": [None], "player": [0], "units": [[1, 2, 9]]},
        schema=replay_tables.SCHEMAS[replay_tables.SELECTIONS],
    )
    commands = pl.DataFrame(
        {
            "replay": [replay] * 5,
            "seq": [2, 3, 4, 5, 6],
            "frame": [100, 120, 120, 130, None],
            "player": [0] * 5,
            "via": ["COMMAND", "AICOMMAND", "AICOMMAND", "COMMAND", "COMMAND"],
            "units": [[], [3], [3], [], []],
            "command": ["MOVE", "MOVE", "REMOVE", "STOP", "MOVE"],
        },
        schema_overrides={"via": replay_tables.SCHEMAS[replay_tables.COMMANDS]["via"]},
    )
    commands = commands.select(
        pl.col(name) if name in commands.columns else pl.lit(None, dtype).alias(name)
        for name, dtype in replay_tables.SCHEMAS[replay_tables.COMMANDS].items()
    ).cast(replay_tables.SCHEMAS[replay_tables.COMMANDS])
    files = {}
    for table, rows in ((replay_tables.SELECTIONS, selections), (replay_tables.COMMANDS, commands)):
        path = partition / replay_tables.table_name("2026-05-23", table)
        rows.write_parquet(path)
        files[table] = [path]
    source = replay_tables.Source(files=files, stored=frozenset([replay]))

    found = memory_views_sql.builder_commands(source, replay, pl.Series([1, 3], dtype=pl.Int32))

    assert found.rows() == [(100, 1, True), (130, 1, False), (120, 3, True)]
    with pytest.raises(LookupError, match="not in the replay tables"):
        memory_views_sql.builder_commands(source, "another", pl.Series([1], dtype=pl.Int32))


def test_idle_scalars_count_the_team_s_other_idle_builders_and_time_the_asked_one(connection):
    stretches = memory_views_sql.idle_builders(
        connection,
        events(
            (0, "finished", 1, "armcom", 0),
            (90, "idle", 1, "armcom", 0),
            (0, "finished", 2, "armrectr", 0),
            (30, "idle", 2, "armrectr", 0),
            (0, "finished", 3, "armrectr", 0),
            (60, "idle", 3, "armrectr", 0),
            (0, "finished", 4, "armck", 1),
            (0, "idle", 4, "armck", 1),
        ),
        queues(),
        commands(),
        KINDS,
        1000,
    )
    table_of(
        connection,
        "sample_rows",
        pl.DataFrame(
            {"sample_index": [0, 1, 2], "team": [0, 0, 0], "state_frame": [150, 150, 40]},
            schema_overrides={"sample_index": pl.Int64},
        ).with_columns(builder_id=pl.Series([2, 9, 2], dtype=pl.Int32)),
    )
    table_of(
        connection,
        "factory_states",
        pl.DataFrame(
            schema={
                "unit_id": pl.Int32,
                "frame": pl.Int32,
                "owner": pl.Int32,
                "state": pl.Int8,
            }
        ),
    )
    found = memory_views_sql.idle_scalars(connection, stretches)
    assert found.select(
        "sample_index",
        "idle_commanders",
        "idle_resurrectors",
        "idle_constructors",
        "idle_power_resurrectors",
        "builder_idle",
        "builder_idle_seconds",
    ).rows() == [
        # rezbot 2 asks: the commander and the other rezbot count, the enemy's ck does not
        (0, 1, 1, 0, 50.0, 1, 4.0),
        # a builder that is not idle counts every idle one of its team
        (1, 1, 2, 0, 100.0, 0, 0.0),
        (2, 0, 0, 0, 0.0, 1, pytest.approx(10 / 30)),
    ]


def test_stay_checkpoints_follow_the_idle_stretch_and_its_last_full_interval():
    stretches = pl.DataFrame(
        {
            "unit_id": [7],
            "team": [0],
            "unit_def": ["armrectr"],
            "builder_kind": [memory_views_sql.RESURRECTOR],
            "from_frame": [100],
            "until_frame": [1100],
        }
    )
    found = memory_views_sql.stay_checkpoints(
        stretches, "replay", {"armrectr": "armrectr"}, start=30, interval=300, keep_one_in=1
    )
    # 130, 430 and 730 leave a full interval before the next command at 1100; 1030 does not
    assert [checkpoint.frame for checkpoint in found] == [130, 430, 730]
    assert {checkpoint.builder_kind for checkpoint in found} == {memory_views_sql.RESURRECTOR}
    kept = memory_views_sql.stay_checkpoints(
        stretches.with_columns(until_frame=pl.lit(100_000)),
        "replay",
        {},
        start=30,
        interval=300,
        keep_one_in=4,
    )
    assert 0 < len(kept) < 333


def test_idle_builder_kinds_name_rezbots_and_skip_other_builders():
    types = pl.DataFrame(
        {
            "game": ["g1"] * 4 + ["g2"],
            "unit_def": ["armcom", "armrectr", "armfark", "armck", "armck"],
            "builder_unit": ["armcom", "armrectr", "armfark", "armck", "armck"],
            "builder_kind": [
                builders.COMMANDER,
                builders.OTHER_BUILDER,
                builders.OTHER_BUILDER,
                builders.CONSTRUCTION,
                builders.CONSTRUCTION,
            ],
            "can_resurrect": [False, True, False, False, False],
            "build_power": [300, 50, 80, 80, 90],
        }
    )
    found = memory_views_sql.idle_builder_kinds(types, "g1").sort("unit_def")
    assert found.rows() == [
        ("armck", builders.CONSTRUCTION, 80.0),
        ("armcom", builders.COMMANDER, 300.0),
        ("armrectr", memory_views_sql.RESURRECTOR, 50.0),
    ]


def test_lost_structures_and_spot_levels_come_from_the_lives(connection):
    connection.execute("set variable lost_frames = 300::integer")
    connection.execute("set variable spot_radius_squared = 2500::double")
    lives = pl.DataFrame(
        {
            "match_id": [1] * 5,
            "team": [0, 0, 0, 1, 2],
            "ally_team": [0, 0, 0, 0, 1],
            "unit_id": [10, 11, 12, 13, 14],
            # a destroyed extractor, a reclaimed one, a destroyed tank, an ally's upgraded
            # extractor and an enemy's extractor
            "type": [0, 0, 2, 1, 0],
            "moves": [False, False, True, False, False],
            "finished_frame": [10, 10, 10, 10, 10],
            "from_frame": [0, 0, 0, 0, 0],
            "until_frame": [200, 200, 200, 1000, 1000],
            "created_x": [100.0, 400.0, 0.0, 120.0, 400.0],
            "created_z": [100.0, 400.0, 0.0, 100.0, 400.0],
        }
    )
    table_of(connection, "lives", lives)
    table_of(
        connection,
        "moments",
        pl.DataFrame(
            {"match_id": [1, 1], "frame": [300, 600], "team": [0, 0], "ally_team": [0, 0]}
        ),
    )
    table_of(
        connection,
        "destroyed_units",
        pl.DataFrame(
            {
                "match_id": [1, 1, 1],
                "unit_id": [10, 11, 12],
                "frame": [200, 200, 200],
                "reclaimed": [False, True, False],
            }
        ),
    )
    table_of(
        connection,
        "extractor_levels",
        pl.DataFrame(
            {"type": [0, 1], "level": [1, 2]}, schema={"type": pl.Int32, "level": pl.Int8}
        ),
    )
    table_of(
        connection,
        "spots",
        pl.DataFrame(
            {"match_id": [1, 1], "spot_index": [0, 1], "x": [100.0, 400.0], "z": [100.0, 400.0]}
        ),
    )
    table_of(
        connection,
        "view_remembered",
        pl.DataFrame(
            schema={
                "match_id": pl.Int64,
                "frame": pl.Int32,
                "team": pl.Int32,
                "unit_id": pl.Int32,
                "type": pl.Int32,
                "x": pl.Float64,
                "z": pl.Float64,
                "age": pl.Int32,
                "moves": pl.Boolean,
            }
        ),
    )
    memory_views_sql.run_memory_queries(connection)
    lost = connection.sql("select frame, unit_id, age from view_lost order by frame").fetchall()
    # only the destroyed structure, and only within `lost_frames`
    assert lost == [(300, 10, 100)]
    levels = connection.sql(
        "select frame, spot_index, level from view_spot_levels order by frame, spot_index"
    ).fetchall()
    # the ally's upgraded extractor holds spot 0; the enemy's on spot 1 is not the team's
    assert levels == [(300, 0, 2), (600, 0, 2)]


def test_own_losses_count_what_the_player_lost_to_the_enemy_by_role_age_and_attacker(
    connection,
):
    # player 0 (ally team 0) loses assault units: 10 at 2500 to raider 20 it saw, 11 at
    # 1000 to unit 21 it never saw, and 15 at 2600 with no destroyer named after raider 20
    # hit it; 16 goes with no destroyer and no hit (an upgrade), 17 to its ally, 12 is
    # reclaimed, 13 never finished and 14 is its ally's: none of those is a loss
    lives = pl.DataFrame(
        {
            "match_id": [1] * 10,
            "unit_id": [10, 11, 12, 13, 14, 15, 16, 17, 20, 21],
            "team": [0, 0, 0, 0, 1, 0, 0, 0, 2, 2],
            "ally_team": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
            "type": [0, 0, 0, 0, 0, 0, 0, 0, 1, 2],
            "from_frame": [0] * 10,
            "finished_frame": [10, 10, 10, 3000, 10, 10, 10, 10, 10, 10],
            "until_frame": [2500, 1000, 2500, 2000, 2500, 2600, 2600, 2600, 9000, 9000],
        }
    )
    table_of(connection, "lives", lives)
    table_of(
        connection,
        "teams",
        pl.DataFrame({"match_id": [1, 1, 1], "team": [0, 1, 2], "ally_team": [0, 0, 1]}),
    )
    table_of(
        connection,
        "destroyed_units",
        pl.DataFrame(
            {
                "match_id": [1] * 8,
                "unit_id": [10, 11, 12, 13, 14, 15, 16, 17],
                "frame": [2500, 1000, 2500, 2000, 2500, 2600, 2600, 2600],
                "reclaimed": [False, False, True, False, False, False, False, False],
                "attacker": [20, 21, 20, 20, 20, -1, -1, 99],
                "by_team": [2, 2, 2, 2, 2, -1, -1, 1],
            }
        ),
    )
    table_of(
        connection,
        "unit_hits",
        pl.DataFrame(
            {
                "match_id": [1, 1],
                "unit_id": [15, 16],
                # a hit within 30 s before the end, and one long before it
                "frame": [2000, 100],
                "by": [20, 20],
                "by_team": [2, 2],
                "hit_order": [0, 1],
            }
        ),
    )
    table_of(
        connection,
        "enemy_sightings",
        pl.DataFrame(
            {
                "match_id": [1, 1],
                "viewer_ally_team": [0, 0],
                "in_sight": [True, True],
                "seen_from": [2400, 0],
                "seen_until": [2600, 500],
                "unit_id": [20, 21],
                "from_frame": [0, 0],
            }
        ),
    )
    table_of(
        connection,
        "unit_traits",
        pl.DataFrame(
            {
                "type": [0, 1, 2] * 2,
                "enemy": [False] * 3 + [True] * 3,
                "metal_cost": [100.0, 50.0, 300.0] * 2,
            }
        ),
    )
    table_of(
        connection,
        "sample_rows",
        pl.DataFrame(
            {"sample_index": [0, 1], "team": [0, 0], "state_frame": [3000, 500]},
            schema_overrides={"sample_index": pl.Int64},
        ),
    )
    classes = pl.DataFrame(
        {
            "unit_def": ["armpw", "armflash", "armart"],
            "class": [unit_classes.ASSAULT, unit_classes.RAIDER, unit_classes.ARTILLERY],
            "detail": [None, None, None],
        }
    )
    roles = memory_views_sql.unit_roles(
        classes, set(), ["armpw", "armflash", "armart"], np.arange(3, dtype=np.int32)
    )
    found = memory_views_sql.own_losses(connection, roles)
    # the next game's queries run on the same connection
    assert connection.execute("select 1").fetchall() == [(1,)]
    assert found.columns == list(memory_views_sql.LOSS_NUMERIC)
    nonzero = [
        {name: value for name, value in row.items() if value} for row in found.iter_rows(named=True)
    ]
    assert nonzero == [
        {
            "lost_assault_1_min": 200.0,
            "lost_assault_3_min": 300.0,
            "lost_to_raider_3_min": 200.0,
            "lost_to_unseen_3_min": 100.0,
        },
        {},
    ]


def lost_to(connection, hits, sightings):
    """The ``lost_to_*`` inputs at 3000 of player 0 (ally team 0), whose assault unit 10
    (100 metal) went at 2500 with no destroyer named, after the `hits` (``frame``, ``by``,
    in table order) by raider 20 and artillery 22 and the `sightings` of them
    (``unit_id``, ``in_sight``, ``seen_from``, ``seen_until``) by ally team 0."""
    table_of(
        connection,
        "lives",
        pl.DataFrame(
            {
                "match_id": [1] * 3,
                "unit_id": [10, 20, 22],
                "team": [0, 2, 2],
                "ally_team": [0, 1, 1],
                "type": [0, 1, 2],
                "from_frame": [0] * 3,
                "finished_frame": [10] * 3,
                "until_frame": [2500, 9000, 9000],
            }
        ),
    )
    table_of(
        connection, "teams", pl.DataFrame({"match_id": [1, 1], "team": [0, 2], "ally_team": [0, 1]})
    )
    table_of(
        connection,
        "destroyed_units",
        pl.DataFrame(
            {
                "match_id": [1],
                "unit_id": [10],
                "frame": [2500],
                "reclaimed": [False],
                "attacker": [-1],
                "by_team": [-1],
            }
        ),
    )
    table_of(
        connection,
        "unit_hits",
        pl.DataFrame(
            [(1, 10, frame, by, 2, order) for order, (frame, by) in enumerate(hits)],
            schema=["match_id", "unit_id", "frame", "by", "by_team", "hit_order"],
            orient="row",
        ),
    )
    table_of(
        connection,
        "enemy_sightings",
        pl.DataFrame(
            [
                (1, 0, in_sight, start, end, unit_id, 0)
                for unit_id, in_sight, start, end in sightings
            ],
            schema=[
                "match_id",
                "viewer_ally_team",
                "in_sight",
                "seen_from",
                "seen_until",
                "unit_id",
                "from_frame",
            ],
            orient="row",
        ),
    )
    table_of(
        connection,
        "unit_traits",
        pl.DataFrame(
            {"type": [0, 1, 2] * 2, "enemy": [False] * 3 + [True] * 3, "metal_cost": [100.0] * 6}
        ),
    )
    table_of(
        connection,
        "sample_rows",
        pl.DataFrame(
            {"sample_index": [0], "team": [0], "state_frame": [3000]},
            schema_overrides={"sample_index": pl.Int64},
        ),
    )
    classes = pl.DataFrame(
        {
            "unit_def": ["armpw", "armflash", "armart"],
            "class": [unit_classes.ASSAULT, unit_classes.RAIDER, unit_classes.ARTILLERY],
            "detail": [None, None, None],
        }
    )
    roles = memory_views_sql.unit_roles(
        classes, set(), ["armpw", "armflash", "armart"], np.arange(3, dtype=np.int32)
    )
    (row,) = memory_views_sql.own_losses(connection, roles).iter_rows(named=True)
    return {name for name, value in row.items() if value and name.startswith("lost_to_")}


def test_an_attacker_only_on_radar_has_no_role(connection):
    found = lost_to(connection, [(2000, 22)], [(22, False, 2400, 2600)])
    assert found == {"lost_to_unseen_3_min"}


def test_an_attacker_seen_earlier_in_its_life_shows_its_role_on_radar(connection):
    found = lost_to(connection, [(2000, 22)], [(22, True, 0, 500), (22, False, 2400, 2600)])
    assert found == {"lost_to_artillery_3_min"}


@pytest.mark.parametrize(
    ("hits", "role"),
    [
        ([(2000, 22), (2000, 20)], "lost_to_raider_3_min"),
        ([(2000, 20), (2000, 22)], "lost_to_artillery_3_min"),
    ],
)
def test_of_two_hits_in_the_last_frame_the_later_in_the_table_destroyed_the_unit(
    connection, hits, role
):
    sightings = [(20, True, 2400, 2600), (22, True, 2400, 2600)]
    assert lost_to(connection, hits, sightings) == {role}


def test_unit_roles_split_builders_air_and_towers_and_follow_disguises():
    classes = pl.DataFrame(
        {
            "unit_def": ["armrectr", "armck", "armrl", "armllt", "armpeep", "armthund"],
            "class": [
                unit_classes.BUILDER,
                unit_classes.BUILDER,
                unit_classes.DEFENCE,
                unit_classes.DEFENCE,
                unit_classes.AIR,
                unit_classes.AIR,
            ],
            "detail": [None, None, "aa", None, "scout", "bomber"],
        }
    )
    names = ["armrectr", "armck", "armrl", "armllt", "armpeep", "armthund", "unknown"]
    # the enemy sees the bomber as the scout plane it is disguised as
    disguises = np.array([0, 1, 2, 3, 4, 4, 6], dtype=np.int32)
    roles = memory_views_sql.unit_roles(classes, {"armrectr"}, names, disguises)
    own = roles.filter(~pl.col("enemy"))["role"].to_list()
    assert own == [
        "rezbot",
        "constructor",
        "antiair_tower",
        "tower",
        "air_scout",
        "air_bomber",
        "other",
    ]
    assert roles.filter(pl.col("enemy"))["role"][5] == "air_scout"
    assert set(own) <= set(memory_views_sql.LOSS_ROLES)


def test_extractor_level_marks_the_second_tier():
    assert memory_views_sql.extractor_level("armmex") == memory_views_sql.LEVEL_FIRST
    assert memory_views_sql.extractor_level("armmoho") == memory_views_sql.LEVEL_UPGRADED
    assert memory_views_sql.extractor_level("cormexp") == memory_views_sql.LEVEL_UPGRADED


def test_a_stretch_records_whether_an_order_ended_it(connection):
    game_events = events(
        (0, "finished", 1, "armcom", 0),
        (100, "idle", 1, "armcom", 0),
        (0, "finished", 2, "armck", 0),
        (50, "idle", 2, "armck", 0),
        (500, "destroyed", 2, "armck", 0),
        (0, "finished", 3, "armrectr", 0),
        (60, "idle", 3, "armrectr", 0),
        (80, "idle", 3, "armrectr", 0),
    )
    game_queues = queues((200, 1, False), (300, 1, True))
    found = memory_views_sql.idle_builders(
        connection, game_events, game_queues, commanded(game_queues), KINDS, 1000
    )
    assert found.select("unit_id", "from_frame", "until_frame", "ended_by_order").rows() == [
        (1, 100, 200, True),  # a command filled its queue
        (1, 300, 1000, False),  # the game's state ended
        (2, 50, 500, False),  # it died
        (3, 60, 1000, False),  # two idle lines are one stretch, to the end
    ]
