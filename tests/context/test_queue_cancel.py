from __future__ import annotations

import polars as pl
import pytest

from reason8.context import queue_cancel
from reason8.headless import tables as state_tables
from reason8.replays import tables as replay_tables


def _order(command: int, *params: int) -> dict:
    return {"command": command, "params": list(params)}


def _game_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "replay": ["2026-11-21_test"],
            "teams": [
                [
                    {"team": 0, "ally_team": 0, "ai": False, "side": "arm", "gaia": False},
                    {"team": 1, "ally_team": 1, "ai": True, "side": "cor", "gaia": False},
                ]
            ],
            "unit_defs": [
                [
                    {
                        "unit_def_id": 1,
                        "name": "armcom",
                        "static": False,
                        "build_power": 300.0,
                        "build_options": ["armmex", "armsolar"],
                    },
                    {
                        "unit_def_id": 2,
                        "name": "armck",
                        "static": False,
                        "build_power": 80.0,
                        "build_options": ["armmex", "armsolar"],
                    },
                    {
                        "unit_def_id": 3,
                        "name": "armlab",
                        "static": True,
                        "build_power": 100.0,
                        "build_options": ["armck"],
                    },
                    {
                        "unit_def_id": 160,
                        "name": "armnanotc",
                        "static": True,
                        "build_power": 200.0,
                        "build_options": [],
                    },
                    {
                        "unit_def_id": 20,
                        "name": "armmex",
                        "static": True,
                        "build_power": 0.0,
                        "build_options": [],
                    },
                    {
                        "unit_def_id": 5,
                        "name": "armrectr",
                        "static": False,
                        "build_power": 150.0,
                        "build_options": [],
                    },
                ]
            ],
        }
    )


def _events_df(rows: list[tuple[int, str]], *events: dict, team: int = 0) -> pl.DataFrame:
    created = [
        {"kind": "created", "frame": 0, "team": team, "unit_id": unit_id, "unit_def": name}
        for unit_id, name in rows
    ]
    return pl.DataFrame([*created, *events], schema=state_tables.TABLE_SCHEMAS["events"])


def _build(
    builder: int,
    x: int,
    z: int,
    start: int,
    finish: int | None,
    *,
    unit_id: int = 100,
    name: str = "armmex",
    team: int = 0,
) -> list[dict]:
    unit = {"unit_id": unit_id, "unit_def": name, "team": team, "x": x, "z": z}
    events = [dict(unit, kind="created", frame=start, builder=builder)]
    if finish is not None:
        events.append(dict(unit, kind="finished", frame=finish))
    return events


def _command(frame: int, builder: int, order: dict, **overrides) -> dict:
    return {
        "frame": frame,
        "team": 0,
        "targets": [builder],
        "command_id": order["command"],
        "params": order["params"],
        "options": 0,
        "inserted": False,
        **overrides,
    }


def _queues_df(rows: list[tuple[int, int, int, str, int | None, list[dict]]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "replay": ["2026-11-21_test"] * len(rows),
            "frame": [r[0] for r in rows],
            "unit_id": [r[1] for r in rows],
            "team": [r[2] for r in rows],
            "change": [r[3] for r in rows],
            "dropped": [r[4] for r in rows],
            "orders": [r[5] for r in rows],
        },
        schema=state_tables.TABLE_SCHEMAS["queues"],
    )


def test_mobile_builder_filtering_excludes_factories_nanos_rezbots_and_ai() -> None:
    game = _game_df()
    assert queue_cancel.mobile_builder_defs(game) == {"armcom", "armck"}
    assert queue_cancel.human_teams(game) == {0}

    events = _events_df(
        [
            (10, "armcom"),
            (11, "armck"),
            (12, "armlab"),
            (13, "armnanotc"),
            (14, "armrectr"),
            (15, "armck"),  # AI team 1
        ]
    )
    rows = []
    commands = []
    for unit_id, team in ((10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 1)):
        commands.append(_command(250, unit_id, _order(-30, 5, 6), team=team))
        rows.extend(
            [
                (100, unit_id, team, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4)]),
                (200, unit_id, team, "drop", 1, []),
                (250, unit_id, team, "set", None, [_order(-30, 5, 6)]),
            ]
        )
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        events,
        game,
        "2026-11-21_test",
        commands=pl.DataFrame(commands),
        subsample=False,
    )
    assert [cp.unit_id for cp in checkpoints] == [10, 11]
    assert all(cp.cancel == 1 for cp in checkpoints)


def test_completed_build_before_move_preserving_four_other_nanos() -> None:
    # Match 9809054. The builder started the first remaining nano one frame
    # before the drop was written. A REMOVE, not a player MOVE, was recorded.
    nanos = [
        _order(-160, 216, 169, 9672, 2),
        _order(-160, 264, 169, 9672, 2),
        _order(-160, 312, 168, 9672, 2),
        _order(-160, 264, 171, 9624, 2),
        _order(-160, 312, 170, 9624, 2),
        _order(-160, 360, 169, 9624, 2),
    ]
    rows = [
        (41956, 702, 6, "set", None, nanos),
        (42090, 702, 6, "drop", 1, []),
        (42224, 702, 6, "head", None, [_order(queue_cancel.CMD_MOVE, 335, 168, 9591)]),
        (42294, 702, 6, "drop", 1, []),
    ]
    events = _events_df(
        [(702, "armck")],
        *_build(702, 264, 9672, 42089, 42219, unit_id=26033, name="armnanotc", team=6),
        *_build(702, 312, 9672, 42294, None, unit_id=11679, name="armnanotc", team=6),
        team=6,
    )
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        events,
        _game_df(),
        "9809054",
        commands=pl.DataFrame([_command(42224, 702, _order(2, 45), team=6)]),
        allowed_teams={6},
        subsample=False,
    )
    assert [(cp.frame, cp.cancel, cp.remaining_queue_len) for cp in checkpoints] == [(42090, 0, 5)]


def test_finish_requires_matching_builder_site_type_and_time() -> None:
    rows = [
        (100, 10, 0, "set", None, [_order(-10), _order(-20, 32, 0, 48)]),
        (200, 10, 0, "drop", 1, []),
        (300, 10, 0, "set", None, []),
    ]
    events = _events_df(
        [(10, "armcom")],
        *_build(10, 32, 48, 101, 199),
        *_build(11, 32, 48, 210, 220),
        *_build(10, 64, 48, 221, 240),
        *_build(10, 32, 48, 250, 260, name="armnanotc"),
        *_build(10, 32, 48, 270, 301),
    )
    assert not queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        events,
        _game_df(),
        "test",
        subsample=False,
    )


@pytest.mark.parametrize(("finish", "expected"), [(120, [0]), (121, [])])
def test_finish_inside_cutoff_before_next_queue_edit(finish: int, expected: list[int]) -> None:
    rows = [
        (90, 10, 0, "set", None, [_order(-10), _order(-20, 32, 0, 48)]),
        (100, 10, 0, "drop", 1, []),
        (150, 10, 0, "set", None, []),
    ]
    events = _events_df([(10, "armcom")], *_build(10, 32, 48, 105, finish))
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        events,
        _game_df(),
        "test",
        until_frame=120,
        subsample=False,
    )
    assert [cp.cancel for cp in checkpoints] == expected


def test_temporary_front_order_does_not_resolve_original_checkpoint() -> None:
    original = _order(-20, 32, 0, 48)
    temporary = _order(queue_cancel.CMD_MOVE, 64, 0, 64)
    replacement = _order(-30, 96, 0, 48)
    rows = [
        (100, 10, 0, "set", None, [_order(-10), original]),
        (200, 10, 0, "drop", 1, []),
        (220, 10, 0, "set", None, [temporary, original]),
        (300, 10, 0, "drop", 1, []),
        (340, 10, 0, "head", None, [replacement]),
    ]
    commands = [_command(220, 10, temporary, inserted=True), _command(340, 10, replacement)]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        _events_df([(10, "armcom")]),
        _game_df(),
        "test",
        commands=pl.DataFrame(commands),
        subsample=False,
    )
    assert [(cp.frame, cp.cancel) for cp in checkpoints] == [(200, 1), (300, 1)]


def test_preserved_tail_without_original_or_completion_is_ambiguous() -> None:
    tail = _order(-30, 5, 6)
    rows = [
        (100, 10, 0, "set", None, [_order(-10), _order(-20, 32, 0, 48), tail]),
        (200, 10, 0, "drop", 1, []),
        (220, 10, 0, "set", None, [_order(-99), _order(-98), tail]),
        (300, 10, 0, "drop", 1, []),
    ]
    assert not queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), _events_df([(10, "armcom")]), _game_df(), "test", subsample=False
    )


def test_tail_shortening_keeps_original_until_it_finishes() -> None:
    original = _order(-20, 32, 0, 48)
    rows = [
        (100, 10, 0, "set", None, [_order(-10), original, _order(-30)]),
        (200, 10, 0, "drop", 1, []),
        (230, 10, 0, "set", None, [original]),
        (300, 10, 0, "set", None, []),
    ]
    events = _events_df([(10, "armcom")], *_build(10, 32, 48, 205, 299))
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), events, _game_df(), "test", subsample=False
    )
    assert [(cp.frame, cp.cancel) for cp in checkpoints] == [(200, 0)]


@pytest.mark.parametrize("order", [_order(queue_cancel.CMD_GUARD, 42), _order(-20, 32, 0, 48)])
def test_stop_last_order_and_censor_unexplained_empty_queue(order: dict) -> None:
    rows = [
        (100, 10, 0, "set", None, [_order(-10), order]),
        (200, 10, 0, "drop", 1, []),
        (300, 10, 0, "set", None, []),
    ]
    events = _events_df([(10, "armcom")], *_build(10, 32, 48, 205, None))
    stop = _order(queue_cancel.CMD_STOP)
    unrelated = [
        _command(300, 11, stop),
        _command(300, 10, stop, team=1),
        _command(300, 10, stop, inserted=True),
        _command(299, 10, stop),
    ]
    for commands, expected in [(unrelated, []), ([_command(300, 10, stop)], [1])]:
        checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
            _queues_df(rows),
            events,
            _game_df(),
            "test",
            commands=pl.DataFrame(commands),
            subsample=False,
        )
        assert [cp.cancel for cp in checkpoints] == expected


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (_order(-20, 32, 0, 48), _order(-20, 96, 0, 48)),
        (_order(queue_cancel.CMD_GUARD, 42), _order(queue_cancel.CMD_GUARD, 43)),
    ],
)
def test_same_command_new_target_requires_matching_player_order(
    original: dict, replacement: dict
) -> None:
    rows = [
        (100, 10, 0, "set", None, [_order(-10), original]),
        (200, 10, 0, "drop", 1, []),
        (230, 10, 0, "head", None, [replacement]),
        (300, 10, 0, "set", None, []),
    ]
    events = _events_df([(10, "armcom")], *_build(10, 96, 48, 231, 299))
    unrelated = [
        _command(230, 10, original),
        _command(230, 10, replacement, options=replay_tables.SHIFT),
        _command(230, 10, replacement, options=replay_tables.INTERNAL),
        _command(230, 10, replacement, inserted=True),
    ]
    for commands, expected in [(unrelated, []), ([_command(230, 10, replacement)], [1])]:
        checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
            _queues_df(rows),
            events,
            _game_df(),
            "test",
            commands=pl.DataFrame(commands),
            subsample=False,
        )
        assert [cp.cancel for cp in checkpoints] == expected


def test_engine_updates_area_reclaim_target_then_advances() -> None:
    area = [32, 0, 48, 256]
    reclaim = queue_cancel.CMD_RECLAIM
    rows = [
        (100, 10, 0, "set", None, [_order(-10), _order(reclaim, *area), _order(-30)]),
        (200, 10, 0, "drop", 1, []),
        (220, 10, 0, "head", None, [_order(reclaim, 42005, *area)]),
        (240, 10, 0, "head", None, [_order(reclaim, 42550, *area)]),
        (300, 10, 0, "drop", 1, []),
    ]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), _events_df([(10, "armcom")]), _game_df(), "test", subsample=False
    )
    assert [(cp.frame, cp.cancel) for cp in checkpoints] == [(200, 0)]


@pytest.mark.parametrize(("frame", "expected"), [(120, [1]), (121, []), (150, [])])
def test_outcome_cutoff_includes_last_trusted_frame(frame: int, expected: list[int]) -> None:
    replacement = _order(-30, 96, 0, 48)
    rows = [
        (90, 10, 0, "set", None, [_order(-10), _order(-20, 32, 0, 48)]),
        (100, 10, 0, "drop", 1, []),
        (frame, 10, 0, "head", None, [replacement]),
    ]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        _events_df([(10, "armcom")]),
        _game_df(),
        "test",
        commands=pl.DataFrame([_command(frame, 10, replacement)]),
        until_frame=120,
        subsample=False,
    )
    assert [cp.cancel for cp in checkpoints] == expected


def test_head_replacement_and_repair_guard_normalization() -> None:
    game = _game_df()
    events = _events_df([(10, "armcom"), (11, "armck")])
    rows = [
        # Unit 10: 1-to-1 different-order replacement encoded as change=="head" -> cancel = 1.
        (100, 10, 0, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4)]),
        (200, 10, 0, "drop", 1, []),
        (240, 10, 0, "head", None, [_order(-30, 5, 6)]),
        # Unit 11: [REPAIR, GUARD] normalized as GUARD; engine prepending/dropping REPAIR
        # does not emit a bogus checkpoint or cancel; true replacement afterwards does.
        (100, 11, 0, "set", None, [_order(-10, 1, 2), _order(queue_cancel.CMD_GUARD, 42)]),
        (200, 11, 0, "drop", 1, []),  # remaining: [GUARD]
        (
            210,
            11,
            0,
            "set",
            None,
            [_order(queue_cancel.CMD_REPAIR, 99), _order(queue_cancel.CMD_GUARD, 42)],
        ),
        (220, 11, 0, "drop", 1, []),  # [REPAIR, GUARD] -> [GUARD], normalized unchanged!
        (250, 11, 0, "head", None, [_order(-30, 5, 6)]),  # GUARD -> BUILD(-30) => cancel = 1!
    ]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        events,
        game,
        "2026-11-21_test",
        subsample=False,
        commands=pl.DataFrame(
            [_command(240, 10, _order(-30, 5, 6)), _command(250, 11, _order(-30, 5, 6))]
        ),
    )
    assert [(cp.unit_id, cp.frame, cp.cancel) for cp in checkpoints] == [
        (10, 200, 1),
        (11, 200, 1),
    ]


def test_queue_cancel_scalars() -> None:
    game = _game_df()
    events = _events_df([(10, "armcom"), (11, "armck"), (12, "armck")])
    rows = [
        # Unit 10: finished -10, next is -10 (same build, not open-ended, not job), len=2.
        (100, 10, 0, "set", None, [_order(-10, 1, 2), _order(-10, 3, 4), _order(-20, 5, 6)]),
        (200, 10, 0, "drop", 1, []),
        (250, 10, 0, "set", None, [_order(-99, 1, 1)]),
        # Unit 11: finished -10, next is GUARD (different, open-ended, job), len=1.
        (100, 11, 0, "set", None, [_order(-10, 1, 2), _order(queue_cancel.CMD_GUARD, 50)]),
        (200, 11, 0, "drop", 1, []),
        (250, 11, 0, "head", None, [_order(-99, 1, 1)]),
        # Unit 12: finished -10, next is RECLAIM (different, not open-ended, job), len=1.
        (100, 12, 0, "set", None, [_order(-10, 1, 2), _order(queue_cancel.CMD_RECLAIM, 77)]),
        (200, 12, 0, "drop", 1, []),
        (250, 12, 0, "head", None, [_order(-99, 1, 1)]),
    ]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows),
        events,
        game,
        "2026-11-21_test",
        subsample=False,
        commands=pl.DataFrame(
            [_command(250, builder, _order(-99, 1, 1)) for builder in (10, 11, 12)]
        ),
    )
    by_unit = {cp.unit_id: cp.scalars() for cp in checkpoints}
    assert by_unit[10] == (2.0, 1.0, 0.0, 0.0)
    assert by_unit[11] == (1.0, 0.0, 1.0, 1.0)
    assert by_unit[12] == (1.0, 0.0, 0.0, 1.0)


def test_deterministic_subsampling_and_weights() -> None:
    game = _game_df()
    events = _events_df([(10, "armcom")])
    rows: list[tuple[int, int, int, str, int | None, list[dict]]] = []
    for idx in range(200):
        base = idx * 100
        rows.append(
            (
                base,
                10,
                0,
                "set",
                None,
                [_order(-10, idx, 0), _order(queue_cancel.CMD_RECLAIM, idx), _order(-20, idx, 1)],
            )
        )
        rows.append((base + 30, 10, 0, "drop", 1, []))
        rows.append((base + 60, 10, 0, "drop", 1, []))  # cancel = 0
    subsampled = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), events, game, "2026-11-21_test", subsample=True
    )
    repeat = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), events, game, "2026-11-21_test", subsample=True
    )
    assert subsampled == repeat
    assert 5 <= len(subsampled) <= 40
    assert all(cp.cancel == 0 and cp.sample_weight == 10.0 for cp in subsampled)
