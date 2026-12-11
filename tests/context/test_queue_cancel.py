from __future__ import annotations

import polars as pl

from reason8.context import queue_cancel
from reason8.headless import tables as state_tables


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
                        "unit_def_id": 4,
                        "name": "armnanotc",
                        "static": True,
                        "build_power": 200.0,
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


def _events_df(rows: list[tuple[int, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "kind": ["created"] * len(rows),
            "unit_id": [unit_id for unit_id, _ in rows],
            "unit_def": [unit_def for _, unit_def in rows],
        }
    )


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
    for unit_id, team in ((10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 1)):
        rows.extend(
            [
                (100, unit_id, team, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4)]),
                (200, unit_id, team, "drop", 1, []),
                (250, unit_id, team, "set", None, [_order(-30, 5, 6)]),
            ]
        )
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), events, game, "2026-11-21_test", subsample=False
    )
    assert [cp.unit_id for cp in checkpoints] == [10, 11]
    assert all(cp.cancel == 1 for cp in checkpoints)


def test_pitfall_1_front_insertion_excluded() -> None:
    game = _game_df()
    events = _events_df([(10, "armcom"), (11, "armck")])
    rows = [
        # Unit 10: front-insertion keeps `before` intact at tail, then finishes -> cancel = 0.
        (100, 10, 0, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4), _order(-30, 5, 6)]),
        (200, 10, 0, "drop", 1, []),  # remaining: [-20, -30]
        (220, 10, 0, "set", None, [_order(-99, 9, 9), _order(-20, 3, 4), _order(-30, 5, 6)]),
        (300, 10, 0, "drop", 1, []),
        # Unit 11: front-insertion keeps `before[1:]` at tail, then finishes -> cancel = 0.
        (100, 11, 0, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4), _order(-30, 5, 6)]),
        (200, 11, 0, "drop", 1, []),  # remaining: [-20, -30]
        (220, 11, 0, "set", None, [_order(-99, 9, 9), _order(-98, 8, 8), _order(-30, 5, 6)]),
        (300, 11, 0, "drop", 1, []),
    ]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), events, game, "2026-11-21_test", subsample=False
    )
    at_200 = [cp for cp in checkpoints if cp.frame == 200]
    assert [(cp.unit_id, cp.cancel) for cp in at_200] == [(10, 0), (11, 0)]


def test_pitfall_2_tail_shortening_excluded() -> None:
    game = _game_df()
    events = _events_df([(10, "armcom")])
    rows = [
        (100, 10, 0, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4), _order(-30, 5, 6)]),
        (200, 10, 0, "drop", 1, []),  # remaining: [-20, -30]
        # Player removes -30 from tail while -20 stays at head -> not a cancel.
        (230, 10, 0, "set", None, [_order(-20, 3, 4)]),
        # Then -20 finishes normally (len(before)==1 -> len(after)==0).
        (300, 10, 0, "set", None, []),
    ]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), events, game, "2026-11-21_test", subsample=False
    )
    assert len(checkpoints) == 1
    assert checkpoints[0].frame == 200
    assert checkpoints[0].cancel == 0


def test_pitfall_3_last_order_completion_vs_stop() -> None:
    game = _game_df()
    events = _events_df([(10, "armcom"), (11, "armck")])
    rows = [
        # Unit 10: 1 remaining order -> empty queue via set => normal last-order completion (0).
        (100, 10, 0, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4)]),
        (200, 10, 0, "drop", 1, []),
        (300, 10, 0, "set", None, []),
        # Unit 11: 2 remaining orders -> empty queue via set => STOP (1).
        (100, 11, 0, "set", None, [_order(-10, 1, 2), _order(-20, 3, 4), _order(-30, 5, 6)]),
        (200, 11, 0, "drop", 1, []),
        (250, 11, 0, "set", None, []),
    ]
    checkpoints = queue_cancel.extract_queue_cancel_checkpoints(
        _queues_df(rows), events, game, "2026-11-21_test", subsample=False
    )
    assert [(cp.unit_id, cp.cancel, cp.remaining_queue_len) for cp in checkpoints] == [
        (10, 0, 1),
        (11, 1, 2),
    ]


def test_pitfall_4_head_replacement_and_repair_guard_normalization() -> None:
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
        _queues_df(rows), events, game, "2026-11-21_test", subsample=False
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
        _queues_df(rows), events, game, "2026-11-21_test", subsample=False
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
        rows.append((base, 10, 0, "set", None, [_order(-10, idx, 0), _order(-20, idx, 1)]))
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
