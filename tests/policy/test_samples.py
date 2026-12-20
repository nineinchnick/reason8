"""Tests for the samples of the neural policy: places as anchors and cells, order kinds."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from reason8.context import factory_state, global_awareness, team_views_sql, views_sql
from reason8.context.entities import BUILD_SCHEMA
from reason8.context.table import state_stem
from reason8.headless import tables
from reason8.policy import command, looks, memory_views_sql, sample_scalars_sql, sample_set, samples
from reason8.replays import tables as replay_tables


def test_a_place_is_labelled_with_its_nearest_anchor_and_cell():
    anchors_x = np.array([0.0, 1000.0, 300.0])
    anchors_z = np.array([0.0, 0.0, 300.0])
    valid = np.array([True, True, True])
    anchor, cell = samples.place_label((310.0, 250.0), anchors_x, anchors_z, valid)
    assert anchor == 2
    offset_x, offset_z = samples.cell_centre(np.array(cell))
    assert abs(anchors_x[anchor] + offset_x - 310.0) <= samples.CELL / 2
    assert abs(anchors_z[anchor] + offset_z - 250.0) <= samples.CELL / 2


def test_a_place_out_of_every_grid_has_no_label():
    far = samples.HALF_GRID + 1.0
    found = samples.place_label((far, 0.0), np.array([0.0]), np.array([0.0]), np.array([True]))
    assert found == (-1, -1)
    hidden = samples.place_label((10.0, 0.0), np.array([0.0]), np.array([0.0]), np.array([False]))
    assert hidden == (-1, -1)


def test_cells_cover_the_grid_around_the_anchor():
    cells = np.arange(samples.GRID * samples.GRID)
    offset_x, offset_z = samples.cell_centre(cells)
    assert offset_x.min() == -samples.HALF_GRID + samples.CELL / 2
    assert offset_z.max() == samples.HALF_GRID - samples.CELL / 2
    for cell in (0, 37, cells[-1]):
        x, z = samples.cell_centre(np.array(cell))
        assert samples.place_label((x, z), np.zeros(1), np.zeros(1), np.ones(1, bool)) == (0, cell)


def test_order_kinds():
    extractors = {"armmex"}
    job = {
        "kind": "job",
        "answer": "assist",
        "job": "assist",
        "job_command": "REPAIR",
        "job_target": "unit",
        "target_resolved": True,
        "target_feature": None,
    }
    assert samples.order_kind(job, extractors) == samples.ASSIST_BUILD
    assert samples.order_kind(job | {"job_command": "GUARD"}, extractors) == samples.GUARD
    reclaim = job | {"job": "reclaim", "job_command": "RECLAIM", "target_feature": 5}
    assert samples.order_kind(reclaim, extractors) == samples.RECLAIM_FEATURE
    assert samples.order_kind(job | {"job_target": "area"}, extractors) == samples.AREA_JOB
    assert samples.order_kind(job | {"target_resolved": False}, extractors) == (
        samples.UNRESOLVED_JOB
    )
    structure = {"kind": "structure", "answer": "armmex"}
    assert samples.order_kind(structure, extractors) == samples.EXTRACTOR
    assert samples.order_kind(structure | {"answer": "armsolar"}, extractors) == samples.STRUCTURE
    assert samples.order_kind({"kind": "factory", "answer": "armpw"}, extractors) == (
        samples.FACTORY
    )


def test_a_chunk_is_there_whole_or_not_at_all(tmp_path):
    out = tmp_path / "train" / "part-0000"
    # what a machine going down left: the folder of a chunk half written
    left = out.with_name(out.name + samples.WRITING)
    left.mkdir(parents=True)
    (left / f"{samples.LAST_ARRAY}.npy").write_bytes(b"")
    assert not samples.complete(left)
    assert not samples.complete(out)

    samples.write_part(out, {samples.LAST_ARRAY: np.arange(3)}, {"note": "three\n"})

    assert samples.complete(out)
    assert not left.exists()
    assert np.load(out / f"{samples.LAST_ARRAY}.npy").tolist() == [0, 1, 2]
    assert (out / "note").read_text() == "three\n"
    # written again, it replaces what was there
    samples.write_part(out, {samples.LAST_ARRAY: np.arange(2)})
    assert sorted(path.name for path in out.iterdir()) == [f"{samples.LAST_ARRAY}.npy"]


def test_builds_are_the_structures_snapshots_seen_with_health(tmp_path):
    replay = "2026-11-01_10-00-00-000_map_engine"
    policy, states = tmp_path / "policy", tmp_path / "states"
    (policy / "timelines" / "units").mkdir(parents=True)
    pl.DataFrame({"match_id": [7, 8], "replay": [replay, "another"]}).write_parquet(
        policy / "games.parquet"
    )
    # unit 1 is a structure, unit 2 moves, unit 3 is a structure of another game
    pl.DataFrame(
        {"match_id": [7, 7, 8], "unit_id": [1, 2, 3], "moves": [False, True, False]}
    ).write_parquet(policy / "timelines" / "units" / "validation.parquet")
    path = tables.table_path(state_stem(states, replay), "units")
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 3],
            "frame": [150, 300, 450, 150, 150],
            "health_pct": [10, None, 30, 50, 60],
            "build_pct": [5, 50, None, 20, 70],
        }
    ).write_parquet(path)
    found = samples.game_builds(policy, states, "validation", [7])
    assert found.schema == pl.Schema(BUILD_SCHEMA)
    # the reading without health is of a radar contact; a missing percentage counts as 0
    assert found.rows() == [(7, 1, 150, 5), (7, 1, 450, 0)]


def test_make_inputs_adds_v6_scalars_and_stay_idle_for_builders_that_can_wait(tmp_path):
    import json

    from reason8.context import builders, inputs_and_answers

    policy_dir = tmp_path / "policy"
    policy_dir.mkdir()
    (policy_dir / "manifest.json").write_text(
        json.dumps({"strategy": {"roles": ["mex", "lab"]}, "extractors": ["armmex"]})
    )
    pl.DataFrame({"type": [0, 1], "unit_def": ["armcom", "armlab"]}).write_parquet(
        policy_dir / "unit_types.parquet"
    )
    pl.DataFrame({"map": ["MapA"]}).write_parquet(policy_dir / "games.parquet")
    pl.DataFrame(
        [
            (
                "g1",
                "armlab",
                "armlab",
                builders.FACTORY,
                False,
                100.0,
                False,
                False,
                False,
                False,
                ["armpw"],
            ),
            (
                "g1",
                "armck",
                "armck",
                builders.CONSTRUCTION,
                True,
                80.0,
                True,
                True,
                True,
                False,
                ["armmex"],
            ),
            (
                "g1",
                "armcom",
                "armcom",
                builders.COMMANDER,
                True,
                300.0,
                True,
                True,
                True,
                False,
                ["armlab"],
            ),
            (
                "g1",
                "armrectr",
                "armrectr",
                builders.OTHER_BUILDER,
                True,
                100.0,
                False,
                True,
                False,
                True,
                [],
            ),
        ],
        schema=builders.BUILDER_TYPE_SCHEMA,
        orient="row",
    ).write_parquet(policy_dir / "builder_types.parquet")

    definition = inputs_and_answers.InputsAndAnswers(
        name="test_v2",
        answers=["armmex", "armlab", "armpw", "assist", "reclaim", "resurrect", "<unknown>"],
        unknown="<unknown>",
        inputs=[
            inputs_and_answers.Input("time_s", "time", inputs_and_answers.NUMERIC),
            inputs_and_answers.Input("metal_income", "economy", inputs_and_answers.NUMERIC),
            inputs_and_answers.Input(
                "builder_kind", "builder", inputs_and_answers.CATEGORICAL, ("commander", "factory")
            ),
        ],
        builders={},
        skill_quantiles={"0.9": 30.0},
    )
    built = samples.make_inputs(definition, policy_dir)
    assert built.answers == [
        "armmex",
        "armlab",
        "armpw",
        "assist",
        "reclaim",
        "resurrect",
        samples.RECLAIM_UNIT_ANSWER,
        samples.STAY_IDLE,
        "<unknown>",
    ]
    assert built.numeric == [
        "time_s",
        "metal_income",
        *samples.V5_NUMERIC,
        *samples.GLOBAL_AWARENESS_NUMERIC,
        *memory_views_sql.IDLE_SCALARS,
        *samples.WRECK_NUMERIC,
        *memory_views_sql.LOSS_NUMERIC,
    ]

    stay_idle_idx = built.answers.index(samples.STAY_IDLE)
    reclaim_idx = built.answers.index("reclaim")
    reclaim_unit_idx = built.answers.index(samples.RECLAIM_UNIT_ANSWER)
    lab_mask = built.masks[built.mask_index["g1|armlab"]]
    ck_mask = built.masks[built.mask_index["g1|armck"]]
    com_mask = built.masks[built.mask_index["g1|armcom"]]
    rez_mask = built.masks[built.mask_index["g1|armrectr"]]
    assert stay_idle_idx in lab_mask
    assert stay_idle_idx in ck_mask
    assert stay_idle_idx in com_mask
    assert stay_idle_idx in rez_mask
    assert reclaim_unit_idx not in lab_mask
    assert reclaim_idx in ck_mask and reclaim_unit_idx in ck_mask
    assert reclaim_idx in com_mask and reclaim_unit_idx in com_mask
    assert reclaim_idx in rez_mask and reclaim_unit_idx in rez_mask


def test_builder_answers_follow_the_steps_order_within_a_frame():
    # two players order builder 7 in one frame; the later player's order comes last, as
    # it does in the steps' builder_previous, whatever the order of the rows
    orders = pl.DataFrame(
        {
            "player_slot": [1, 0, 0, 1],
            "decision_index": [0, 4, 3, 1],
            "frame": [300, 300, 300, 100],
            "builder_id": [7, 7, 7, 7],
            "answer": ["armpw", "armmex", "armsolar", "armwin"],
        }
    )
    assert samples.builder_answers(orders) == {
        7: ([100, 300, 300, 300], ["armwin", "armsolar", "armmex", "armpw"])
    }


@pytest.mark.parametrize(
    "left", [None, True, False], ids=["checkpoint", "look-left", "look-ordered"]
)
def test_idle_checkpoint_samples_encode_weight_masks_and_unpolluted_history(left):
    from types import SimpleNamespace

    from reason8.context import entities

    built_inputs = samples.Inputs(
        answers=["armpw", "armmex", samples.STAY_IDLE, "<unknown>"],
        numeric=[
            "step_idx",
            "ordered_mex",
            "ordered_other",
            "time_s",
            "metal_income",
            "own_done_lab",
            "own_building_other",
            "builder_moves",
            "builder_build_power",
            "team_build_power",
            "team_build_power_factory",
            "skill",
            *samples.V5_NUMERIC,
            *samples.GLOBAL_AWARENESS_NUMERIC,
        ],
        categorical={
            "faction": ["Armada", "Cortex"],
            "map": ["MapA"],
            "position": ["P1"],
            "role": ["front"],
            "previous_1": ["<start>", "armmex", "armpw"],
            "builder_kind": ["commander", "factory"],
            "builder_role": ["com", "lab"],
            "builder_previous": ["<start>", "armpw"],
        },
        roles=["mex", "lab"],
        unit_types=["armlab", "armshltx"],
        masks=[[0, 1, 2, 3], [0, 2, 3]],
        mask_index={"g1|armlab": 1},
        extractors=[],
        maps=["MapA"],
    )
    game_steps = pl.DataFrame(
        {
            "match_id": [1],
            "player_slot": [0],
            "step_idx": [0],
            "frame": [300],
            "unit": ["armmex"],
            "previous_1": ["<start>"],
            "ordered_mex": [0.0],
            "ordered_other": [0.0],
            "faction": ["Armada"],
            "map": ["MapA"],
            "position": ["P1"],
            "role": ["front"],
            "skill": [30.0],
        }
    )
    factory_orders = pl.DataFrame(
        {"frame": [500], "builder_id": [10], "unit": ["armpw"], "count": [1]}
    )
    resources = pl.DataFrame({"frame": [1500], "team": [0], "metal_income": [25.0]})
    type_moves = np.array([False, False], dtype=bool)
    type_costs = np.array([500.0, 7900.0], dtype=np.float32)

    view = SimpleNamespace(
        units={
            "unit_id": np.array([10, 20], dtype=np.int32),
            "type": np.array([0, 1], dtype=np.int16),
            "side": np.array([entities.OWN, entities.OWN], dtype=np.int8),
            "task": np.array([0, 0], dtype=np.int8),
            "x": np.array([100.0, 200.0], dtype=np.float32),
            "z": np.array([100.0, 200.0], dtype=np.float32),
            "health": np.array([1.0, 0.5], dtype=np.float32),
            "build": np.array([1.0, 0.5], dtype=np.float32),
            "place_age": np.array([0, 0], dtype=np.int32),
            "finished": np.array([True, False], dtype=bool),
            "in_sight": np.array([True, True], dtype=bool),
        },
        features={
            "feature_id": np.zeros(0, dtype=np.int32),
            "x": np.zeros(0, dtype=np.float32),
            "z": np.zeros(0, dtype=np.float32),
            "metal": np.zeros(0, dtype=np.float32),
            "energy": np.zeros(0, dtype=np.float32),
            "wreck_of": np.zeros(0, dtype=np.int16),
        },
        spots={
            "spot": np.zeros(0, dtype=np.int32),
            "x": np.zeros(0, dtype=np.float32),
            "z": np.zeros(0, dtype=np.float32),
            "metal": np.zeros(0, dtype=np.float32),
            "state": np.zeros(0, dtype=np.int8),
        },
    )
    fake_game = SimpleNamespace(at=lambda _frame, _team: view)
    timeline = factory_state.FactoryTimeline(
        team_frames={0: [1000]}, team_counts={0: [(0, 1)]}, idle_intervals=[]
    )
    checkpoint_type = factory_state.IdleCheckpoint if left is None else looks.LookCheckpoint
    checkpoint = checkpoint_type(
        team=0,
        unit_id=10,
        unit_def="armlab",
        builder_unit="armlab",
        frame=1800,
        x=100.0,
        z=100.0,
        left=left,
        ordered_after=12 if left is False else None,
        **({} if left is None else {"idle_frame": 1500}),
    )

    normal_count = 2
    idle_count = 2
    arrays = samples._empty(normal_count + idle_count)
    arrays["orders_what"][:normal_count, 0] = [0, 1]
    if left is not None:
        for name in (samples.LOOK_UNIT_ID, samples.LOOK_IDLE_FRAME):
            arrays[name] = np.full(normal_count + idle_count, samples.NOT_A_LOOK, np.int32)
        arrays[samples.LOOK_LEFT] = np.full(normal_count + idle_count, samples.NOT_A_LOOK, np.int8)
        arrays[samples.LOOK_ORDERED_AFTER] = np.full(
            normal_count + idle_count, samples.NOT_A_LOOK, np.int16
        )
    idle_numeric = np.zeros((idle_count, len(built_inputs.numeric)), dtype=np.float16)
    idle_categorical = np.zeros((idle_count, len(built_inputs.categorical)), dtype=np.int16)
    idle_meta = {
        name: np.zeros(idle_count, dtype=dtype)
        for name, dtype in (
            ("match_id", np.int64),
            ("player_slot", np.int16),
            ("step_idx", np.int32),
            ("frame", np.int32),
            ("what", np.int16),
            ("mask", np.int16),
            ("builder_kind", np.int8),
            ("map", np.int8),
            ("in_opening", np.uint8),
            ("clicked", np.uint8),
        )
    }

    with views_sql.connect() as connection:
        views_sql.table_of(
            connection,
            "view_units",
            pl.DataFrame(view.units).with_columns(match_id=1, team=0, frame=checkpoint.frame - 1),
        )
        scalars = sample_scalars_sql.game_scalars(
            connection,
            1,
            pl.DataFrame(
                {
                    "team": [0],
                    "state_frame": [checkpoint.frame - 1],
                    "builder_id": [10],
                    "step_income": [None],
                }
            ),
            sample_scalars_sql.unit_traits(
                type_moves, type_costs, type_moves, type_moves, np.arange(2)
            ),
            timeline,
            resources,
        )
    second_game_steps = game_steps.with_columns(match_id=2, faction=pl.lit("Cortex"), skill=40.0)
    for idle_offset, steps in enumerate((game_steps, second_game_steps)):
        samples.idle_checkpoint_samples(
            [checkpoint],
            match_id=steps["match_id"][0],
            game_version="g1",
            game_steps=steps,
            factory_orders=factory_orders,
            scalars=scalars,
            builder_info={"armlab": ("factory", 100.0)},
            game=fake_game,
            inputs=built_inputs,
            type_moves=type_moves,
            arrays=arrays,
            sample_offset=normal_count + idle_offset,
            idle=samples.IdleRows(
                numeric=idle_numeric,
                categorical=idle_categorical,
                metadata=idle_meta,
                idle_offset=idle_offset,
            ),
            look_weight=3.0,
        )

    stay_idle_idx = built_inputs.answers.index(samples.STAY_IDLE)
    # a look teaches no answer but whether the unit is left to the next look
    answer = stay_idle_idx if left is None else samples.NO_ANSWER
    assert arrays["orders_what"][:, 0].tolist() == [0, 1, answer, answer]
    if left is not None:
        np.testing.assert_array_equal(arrays[samples.LOOK_UNIT_ID], [-1, -1, 10, 10])
        np.testing.assert_array_equal(arrays[samples.LOOK_IDLE_FRAME], [-1, -1, 1500, 1500])
        assert arrays[samples.LOOK_LEFT].tolist() == [samples.NOT_A_LOOK] * 2 + [int(left)] * 2
        ordered_after = samples.NOT_A_LOOK if left else 12
        assert (
            arrays[samples.LOOK_ORDERED_AFTER].tolist()
            == [samples.NOT_A_LOOK] * 2 + [ordered_after] * 2
        )
    assert arrays["units_health"][:, 0].tolist() == [samples.HEALTH_UNKNOWN] * 2 + [100, 100]
    assert arrays["orders_what"][normal_count, 1] == -1
    assert arrays["orders_stop"][normal_count, 0] == (1 if left is None else -1)
    assert arrays["orders_target"][normal_count, 0] == -1
    assert arrays["orders_spot"][normal_count, 0] == -1
    assert arrays["orders_anchor"][normal_count, 0] == -1
    assert arrays["orders_cell"][normal_count, 0] == -1
    assert arrays["orders_facing"][normal_count, 0] == -1
    weight = samples.IDLE_SAMPLE_WEIGHT if left is None else 3.0
    assert arrays["sample_weight"].tolist() == [1, 1, weight, weight]
    assert idle_meta["match_id"].tolist() == [1, 2]
    assert idle_meta["what"].tolist() == [answer, answer]
    assert idle_meta["mask"].tolist() == [1, 1]
    assert idle_categorical[:, list(built_inputs.categorical).index("faction")].tolist() == [0, 1]
    np.testing.assert_array_equal(
        idle_numeric[:, built_inputs.numeric.index("skill")], np.log1p([30, 40]).astype(np.float16)
    )
    # OrderHistory reflects the 1 prior normal step ("armmex") without adding stay_idle.
    num_idx = {name: pos for pos, name in enumerate(built_inputs.numeric)}
    expected_rem = float(
        samples.signed_log(np.array(7900.0 * 0.5, dtype=np.float32)).astype(np.float16)
    )
    assert float(idle_numeric[0, num_idx["unfinished_metal_remaining"]]) == expected_rem
    assert float(idle_numeric[0, num_idx["idle_factories"]]) == float(
        samples.signed_log(np.array(1.0, dtype=np.float32)).astype(np.float16)
    )
    assert idle_numeric[0, num_idx["metal_income"]] == np.float16(np.log1p(25))
    assert idle_numeric[0, num_idx["unfinished_metal_seconds"]] == np.float16(np.log1p(3950 / 25))
    assert idle_categorical[0, list(built_inputs.categorical).index("previous_1")] == 1  # "armmex"
    assert (
        idle_categorical[0, list(built_inputs.categorical).index("builder_previous")] == 1
    )  # "armpw"


def test_game_samples_splits_reclaim_unit_and_reclaim_feature_answers():
    from types import SimpleNamespace

    from reason8.context import entities

    built_inputs = samples.Inputs(
        answers=["reclaim", samples.RECLAIM_UNIT_ANSWER, samples.STAY_IDLE, "<unknown>"],
        numeric=["metal_income"],
        categorical={},
        roles=[],
        unit_types=["armcom", "armlab"],
        masks=[[0, 1, 2, 3]],
        mask_index={},
        extractors=[],
        maps=["MapA"],
    )
    steps = pl.DataFrame(
        {
            "player_slot": [0, 0, 0, 0, 0, 0, 0],
            "decision_index": [0, 1, 2, 3, 4, 5, 6],
            "metal_income": [10.0] * 7,
            "builder_kind": [
                "commander",
                "commander",
                "commander",
                "commander",
                "commander",
                "commander",
                "tower",
            ],
        }
    )
    base_job = {
        "match_id": 1,
        "player_slot": 0,
        "kind": "job",
        "answer": "reclaim",
        "job": "reclaim",
        "job_command": "RECLAIM",
        "job_target": "unit",
        "target_unit": 20,
        "target_feature": None,
        "target_resolved": True,
        "target_x": 150.0,
        "target_z": 150.0,
        "place_x": None,
        "place_z": None,
        "area_radius": None,
        "facing": None,
        "spot": None,
        "builder_id": 10,
        "builder_x": 100.0,
        "builder_z": 100.0,
        "state_frame": 100,
        "batch_size": 1,
        "in_batch": 0,
    }
    orders = pl.DataFrame(
        [
            base_job | {"decision_index": 0, "batch_index": 0, "target_unit": 20},
            base_job
            | {
                "decision_index": 1,
                "batch_index": 1,
                "job_target": "feature",
                "target_unit": None,
                "target_feature": 99,
                "target_x": 160.0,
                "target_z": 160.0,
            },
            base_job
            | {
                "decision_index": 2,
                "batch_index": 2,
                "job_target": "area",
                "target_unit": None,
                "target_resolved": False,
                "target_x": None,
                "target_z": None,
                "place_x": 200.0,
                "place_z": 200.0,
                "area_radius": 450.0,
            },
            # Enemy, mobile-unit and ally reclaims are not reclaim_unit; a turret's
            # reclaim of an own structure is.
            base_job | {"decision_index": 3, "batch_index": 3, "target_unit": 30},
            base_job | {"decision_index": 4, "batch_index": 4, "target_unit": 40},
            base_job | {"decision_index": 5, "batch_index": 5, "target_unit": 50},
            base_job | {"decision_index": 6, "batch_index": 6, "target_unit": 20},
        ]
    )
    view = SimpleNamespace(
        units={
            "unit_id": np.array([10, 20, 30, 40, 50], dtype=np.int32),
            "type": np.array([0, 1, 1, 0, 1], dtype=np.int16),
            "side": np.array(
                [entities.OWN, entities.OWN, entities.ENEMY, entities.OWN, entities.ALLY],
                dtype=np.int8,
            ),
            "task": np.array([0, 0, 0, 0, 0], dtype=np.int8),
            # Enemy unit 30 is closer than own structure 20 to verify the nearest-target baseline.
            "x": np.array([100.0, 150.0, 110.0, 160.0, 165.0], dtype=np.float32),
            "z": np.array([100.0, 150.0, 110.0, 160.0, 165.0], dtype=np.float32),
            "health": np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "build": np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "place_age": np.array([0, 0, 0, 0, 0], dtype=np.int32),
            "finished": np.array([True, True, True, True, True], dtype=bool),
            "in_sight": np.array([True, True, True, True, True], dtype=bool),
        },
        features={
            "feature_id": np.array([99], dtype=np.int32),
            "x": np.array([160.0], dtype=np.float32),
            "z": np.array([160.0], dtype=np.float32),
            "metal": np.array([100.0], dtype=np.float32),
            "energy": np.array([0.0], dtype=np.float32),
            "wreck_of": np.array([1], dtype=np.int16),
        },
        spots={
            "spot": np.zeros(0, dtype=np.int32),
            "x": np.zeros(0, dtype=np.float32),
            "z": np.zeros(0, dtype=np.float32),
            "metal": np.zeros(0, dtype=np.float32),
            "state": np.zeros(0, dtype=np.int8),
        },
    )
    fake_game = SimpleNamespace(at=lambda _frame, _team: view)
    arrays = samples._empty(7)
    samples.game_samples(
        steps,
        orders,
        fake_game,
        built_inputs,
        np.array([True, False], dtype=bool),
        arrays,
        0,
    )
    reclaim_idx = built_inputs.answers.index("reclaim")
    reclaim_unit_idx = built_inputs.answers.index(samples.RECLAIM_UNIT_ANSWER)
    assert arrays["orders_kind"][0, 0] == samples.RECLAIM_UNIT
    assert arrays["orders_what"][0, 0] == reclaim_unit_idx
    assert arrays["orders_target"][0, 0] == 2  # unit slot for unit_id 20 (behind closer enemy 30)
    assert arrays["orders_baseline"][0, 0] == 1  # closer enemy 30 does not beat own structure 20
    assert arrays["orders_kind"][1, 0] == samples.RECLAIM_FEATURE
    assert arrays["orders_what"][1, 0] == reclaim_idx
    assert arrays["orders_target"][1, 0] == samples.MAX_UNITS  # feature slot 0 for feature_id 99
    assert arrays["orders_kind"][2, 0] == samples.AREA_JOB
    assert arrays["orders_what"][2, 0] == reclaim_idx
    np.testing.assert_array_equal(arrays["orders_area"][:3, 0], [0, 0, 1])
    np.testing.assert_array_equal(
        arrays["orders_radius"][:3, 0], [-1, -1, samples.radius_bin(450.0)]
    )
    edges = samples.RADIUS_EDGES
    assert edges[samples.radius_bin(450.0) - 1] <= 450.0 < edges[samples.radius_bin(450.0)]
    assert samples.radius_bin(50.0) == 0
    assert samples.radius_bin(5000.0) == samples.RADIUS_BINS - 1
    assert arrays["orders_kind"][6, 0] == samples.RECLAIM_UNIT
    assert arrays["orders_what"][6, 0] == reclaim_unit_idx
    assert arrays["orders_target"][6, 0] == 2
    for sample_idx in (3, 4, 5):
        assert arrays["orders_kind"][sample_idx, 0] == samples.UNRESOLVED_JOB
        assert arrays["orders_what"][sample_idx, 0] == reclaim_idx
        assert arrays["orders_target"][sample_idx, 0] == -1


def test_sample_scalars_match_the_single_moment_loaders():
    from tests.context import test_team_views_sql as tiny

    tables = tiny.timelines()
    game = tiny.GameEntities(tables, tiny.TEAMS, tiny.SPOTS, tiny.VOCABULARY, tiny.EXTRACTORS)
    # Opponents see the third type as the first. Its allies still see the real cost.
    moves = np.array([True, False, True, False, False, False, False])
    costs = np.array([48, 1000, 3000, 85, 0, 500, 60], np.float32)
    can_fly = np.array([True, False, False, False, False, False, False])
    armed = np.array([True, False, True, True, False, False, False])
    enemy_types = np.array([0, 1, 0, 3, 4, 5, 6])
    traits = sample_scalars_sql.unit_traits(moves, costs, can_fly, armed, enemy_types)
    moments = tiny.team_moments()
    rows = pl.DataFrame(moments, schema=["state_frame", "team"], orient="row").with_columns(
        builder_id=1, step_income=2.5
    )
    with tiny.loaded(tables) as connection:
        tiny.loaded(tiny.other_timelines(), match_id=2, connection=connection)
        team_views_sql.run_queries(connection)
        result = sample_scalars_sql.game_scalars(
            connection, 1, rows, traits, factory_state.FactoryTimeline({}, {}, []), None
        )
    expected = []
    for frame, team in moments:
        units = game.at(frame, team).units
        expected.append(
            (
                *factory_state.unfinished_structure_scalars(units, moves, costs, 2.5),
                0,
                0,
                *global_awareness.global_awareness_scalars(
                    units, moves, costs, can_fly, armed, enemy_types
                ),
            )
        )
    actual = result.select(*samples.V5_NUMERIC, *samples.GLOBAL_AWARENESS_NUMERIC)
    np.testing.assert_array_equal(actual.to_numpy(), expected)


def test_same_view_different_builders_and_income_sources():
    from reason8.context.entities import ALLY, ENEMY, OWN

    timeline = factory_state.FactoryTimeline(
        team_frames={0: [10, 20]},
        team_counts={0: [(2, 1), (1, 1)]},
        idle_intervals=[],
        factory_frames={1: [10, 20], 2: [10]},
        factory_states={1: [(0, 1), (1, 1)], 2: [(0, 2)]},
    )
    rows = pl.DataFrame(
        {
            "team": [0, 0, 0, 0, 0],
            "state_frame": [10, 20, 10, 9, 10],
            "builder_id": [1, 1, None, 2, 2],
            "step_income": [5.0, None, float("inf"), None, None],
        }
    )
    readings = pl.DataFrame(
        {"team": [0, 1, 0], "frame": [10, 10, 21], "metal_income": [25.0, 15.0, 35.0]}
    )
    units = pl.DataFrame(
        {
            "type": [0, 0, 1, 2, 3, -1, 4],
            "side": [OWN, OWN, ALLY, ENEMY, ENEMY, ENEMY, ENEMY],
            "finished": [False, False, True, True, True, True, True],
            "in_sight": [True, True, True, True, True, True, False],
            "build": [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    ).with_columns(match_id=1, frame=10, team=0)
    traits = sample_scalars_sql.unit_traits(
        np.array([False, True, True, False]),
        np.array([1000.0, 48.0, 75.0, 85.0]),
        np.array([False, False, True, False]),
        np.array([True, True, True, True]),
        np.arange(4),
    )
    with views_sql.connect() as connection:
        views_sql.table_of(connection, "view_units", units)
        result = sample_scalars_sql.game_scalars(connection, 1, rows, traits, timeline, readings)

    assert result.select("busy_factories", "idle_factories").rows() == [
        timeline.counts_at(team, frame, exclude_unit_id=builder)
        for team, frame, builder, _ in rows.iter_rows()
    ]
    assert result["unfinished_metal_seconds"].to_list() == [100, 0, 500, 0, 20]
    assert result["unfinished_heavy_count"].to_list() == [1, 0, 1, 0, 1]
    assert result["metal_income"].to_list() == [5, 25, float("inf"), 0, 25]
    got = result.row(0, named=True)
    assert got["enemy_seen_mobile_light"] == 0
    assert got["enemy_seen_air"] == 1
    assert got["enemy_seen_defense"] == 1
    assert got["enemy_seen_metal"] == 160
    assert got["enemy_radar_count"] == 1
    assert got["ally_mobile_light"] == 1
    assert got["ally_combat_metal"] == 48


def test_prepare_refuses_to_mix_old_enemy_counts_with_new_samples(tmp_path):
    part = tmp_path / "train" / "part-train-000000"
    arrays = {samples.LAST_ARRAY: np.arange(2)}
    record = samples.sample_settings(
        samples.ALL_ROWS, look_keep_one_in=looks.LOOK_KEEP_ONE_IN, late_share=1.0
    )
    texts = {samples.CHUNK_SETTINGS: json.dumps(record)}
    samples.write_part(part, arrays, texts)
    with pytest.raises(ValueError, match="predates enemy disguises"):
        samples.check_map_inputs(tmp_path)
    samples.write_part(part, arrays, {**texts, samples.ENEMY_DISGUISES: "1\n"})
    samples.check_map_inputs(tmp_path)


def test_resume_numbers_the_steps_masks_again_and_keeps_the_idle_checkpoints(tmp_path):
    part = tmp_path / "part-train-000000.parquet"
    pl.DataFrame(
        {
            "match_id": [1, 1],
            "player_slot": [0, 0],
            "split": ["train", "train"],
            "step_idx": [1, 0],
            "frame": [20, 10],
            "game_version": ["v", "v"],
            "builder_unit": ["armcom", "armck"],
        }
    ).write_parquet(part)
    out = tmp_path / "train" / "part-train-000000"
    out.mkdir(parents=True)
    idle_checkpoint = 7
    written = {"v|armck": 5, "v|armcom": 4, "v|armrectr": idle_checkpoint}

    def write_chunk(masks, numbering):
        np.save(out / "mask.npy", np.array(masks, np.int16))
        (out / samples.MASK_NUMBERING).unlink(missing_ok=True)
        if numbering is not None:
            (out / samples.MASK_NUMBERING).write_text(samples.mask_numbering(numbering))

    write_chunk([5, 4, idle_checkpoint], written)
    samples.renumber_masks(part, SimpleNamespace(mask_index=written), out)
    assert np.load(out / "mask.npy").tolist() == [5, 4, idle_checkpoint]

    # without idle checkpoints the steps' masks are all there is, whatever the numbering
    write_chunk([1, 2], None)
    samples.renumber_masks(part, SimpleNamespace(mask_index=written), out)
    assert np.load(out / "mask.npy").tolist() == [5, 4]
    assert (out / samples.MASK_NUMBERING).read_text() == samples.mask_numbering(written)

    # the steps' builders keep their rows, the one only a checkpoint has moved
    moved = {"v|armck": 5, "v|armcom": 4, "v|armrectr": idle_checkpoint + 1}
    for numbering in (written, None):
        write_chunk([5, 4, idle_checkpoint], numbering)
        with pytest.raises(RuntimeError, match="numbered anew"):
            samples.renumber_masks(part, SimpleNamespace(mask_index=moved), out)


@pytest.mark.parametrize("part", ["part-train-000000.parquet", "train/part-train-000000"])
def test_resume_requires_the_same_clean_players(tmp_path, part):
    path = tmp_path / part
    path.parent.mkdir(exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="fresh steps"):
        samples._check_selection(tmp_path, "first")
    path.unlink()
    samples._check_selection(tmp_path, "first")
    path.touch()
    samples._check_selection(tmp_path, "first")
    with pytest.raises(ValueError, match="fresh steps"):
        samples._check_selection(tmp_path, "second")


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], samples.NAME),
        (["--rows", "looks"], f"{samples.NAME}_looks"),
        (["--rows", "looks", "--out", "custom"], "custom"),
    ],
)
def test_prepare_uses_separate_default_folders_for_steps_and_looks(
    arguments, expected, monkeypatch
):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    outputs = []

    def prepare(table, policy, inputs, out, *args, **kwargs):
        outputs.append(out)
        return {"samples": {}, "seconds": 0.0}

    monkeypatch.setattr(samples, "prepare", prepare)
    command.run(parser.parse_args(["prepare", *arguments]))
    assert outputs == [Path("custom") if expected == "custom" else samples.cache_dir(expected)]


@pytest.mark.parametrize("rate", [0, -1])
def test_prepare_rejects_nonpositive_look_rates_before_reading_inputs(tmp_path, rate):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["prepare", "--rows", "looks", "--keep-one-look-in", str(rate)])
    assert error.value.code == 2
    with pytest.raises(ValueError, match="positive"):
        samples.prepare(
            tmp_path, tmp_path, None, tmp_path, 1, rows=samples.LOOK_ROWS, look_keep_one_in=rate
        )


@pytest.mark.parametrize(
    ("saved", "requested"),
    [
        ({}, samples.LOOK_ROWS),
        ({"rows": "looks"}, samples.ALL_ROWS),
        ({"rows": "looks", "looks": {"keep_one_in": 8}}, samples.LOOK_ROWS),
        ({"rows": "looks", "looks": {**looks.LOOK_GRID.to_json(), "keep_one_in": 1}}, "looks"),
    ],
)
def test_prepare_refuses_to_relabel_an_existing_folder(tmp_path, saved, requested):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="fresh output"):
        samples.prepare(tmp_path, tmp_path, None, tmp_path, 1, rows=requested)
    assert json.loads(path.read_text()) == saved


@pytest.mark.parametrize("rows", samples.ROWS)
@pytest.mark.parametrize("with_manifest", [False, True])
def test_preparation_refuses_chunks_from_before_factory_controls(tmp_path, rows, with_manifest):
    chunk = tmp_path / "train" / "part-train-000000"
    arrays = {samples.LAST_ARRAY: np.arange(2)}
    texts = {samples.ENEMY_DISGUISES: "1\n"}
    if rows == samples.LOOK_ROWS:
        arrays[samples.LOOK_LEFT] = np.array([0, 1])
        texts["looks.json"] = json.dumps(
            {
                "looks": {**looks.LOOK_GRID.to_json(), "keep_one_in": looks.LOOK_KEEP_ONE_IN},
                "settings": {"late_share": 1.0},
            }
        )
    samples.write_part(chunk, arrays, texts)
    if with_manifest:
        manifest = samples.sample_settings(
            rows, look_keep_one_in=looks.LOOK_KEEP_ONE_IN, late_share=1.0
        )
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fresh output"):
        samples.prepare(tmp_path, tmp_path, None, tmp_path, 1, rows=rows)


def test_a_retry_never_gives_looks_the_masks_of_steps(tmp_path):
    part = tmp_path / "part-train-000000.parquet"
    pl.DataFrame(
        {
            "match_id": [1],
            "player_slot": [0],
            "split": ["train"],
            "step_idx": [0],
            "frame": [10],
            "game_version": ["v"],
            "builder_unit": ["armcom"],
        }
    ).write_parquet(part)
    out = tmp_path / "train" / part.stem
    inputs = SimpleNamespace(mask_index={"v|armcom": 1, "v|armck": 2})
    samples.write_part(
        out,
        {"mask": np.array([2], np.int16), samples.LOOK_LEFT: np.array([1])},
        {samples.MASK_NUMBERING: samples.mask_numbering(inputs.mask_index)},
    )
    samples.renumber_masks(part, inputs, out)
    np.testing.assert_array_equal(np.load(out / "mask.npy"), [2])
    inputs.mask_index["v|armck"] = 3
    with pytest.raises(RuntimeError, match="numbered anew"):
        samples.renumber_masks(part, inputs, out)
    np.testing.assert_array_equal(np.load(out / "mask.npy"), [2])


@pytest.mark.parametrize("rows", samples.ROWS)
def test_retry_checks_labels_and_sampling_in_each_chunk_without_a_manifest(tmp_path, rows):
    chunk = tmp_path / "train" / "part-train-000000"
    arrays = {samples.LAST_ARRAY: np.arange(2)}
    record = samples.sample_settings(rows, look_keep_one_in=1, late_share=0.5)
    if rows == samples.LOOK_ROWS:
        arrays[samples.LOOK_LEFT] = np.array([0, 1])
    texts = {samples.ENEMY_DISGUISES: "1\n", samples.CHUNK_SETTINGS: json.dumps(record)}
    samples.write_part(chunk, arrays, texts)
    samples.check_map_inputs(tmp_path, rows=rows, look_keep_one_in=1, late_share=0.5)
    with pytest.raises(ValueError, match="fresh output"):
        samples.check_map_inputs(tmp_path, rows=rows, look_keep_one_in=1, late_share=1.0)

    other = samples.LOOK_ROWS if rows == samples.ALL_ROWS else samples.ALL_ROWS
    with pytest.raises(ValueError, match="rows differ"):
        samples.check_map_inputs(tmp_path, rows=other, look_keep_one_in=1, late_share=0.5)

    changed = [
        {"settings": {**record["settings"], "factory_playback": "older"}},
        {"settings": {**record["settings"], "grid": 42}},
        {"settings": {**record["settings"], "stay_idle": {}}},
        {"rows": "other"},
    ]
    if rows == samples.LOOK_ROWS:
        changed.extend(
            {"looks": {**record["looks"], **change}}
            for change in ({"every_frames": 60}, {"keep_one_in": 3}, {"keep_one_in": True})
        )
    for change in changed:
        (chunk / samples.CHUNK_SETTINGS).write_text(json.dumps({**record, **change}))
        with pytest.raises(ValueError, match="fresh output"):
            samples.check_map_inputs(tmp_path, rows=rows, look_keep_one_in=1, late_share=0.5)


def test_only_folders_with_the_same_factory_playback_can_be_read_together(tmp_path):
    steps = _sample_folder(tmp_path / "steps", samples.ALL_ROWS)
    idle = _sample_folder(tmp_path / "looks", samples.LOOK_ROWS)
    assert sample_set.open_set([steps, idle]).has_looks
    path = steps / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["settings"]["factory_playback"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="factory playback"):
        sample_set.open_set(steps)
    (sample_set.parts_of(steps, "train")[0] / samples.CHUNK_SETTINGS).unlink()
    assert not sample_set.open_set(steps).has_looks
    with pytest.raises(ValueError, match="factory_playback"):
        sample_set.open_set([steps, idle])


def test_a_current_manifest_cannot_vouch_for_an_older_chunk(tmp_path):
    steps = _sample_folder(tmp_path / "steps", samples.ALL_ROWS)
    idle = _sample_folder(tmp_path / "looks", samples.LOOK_ROWS)
    (sample_set.parts_of(steps, "train")[0] / samples.CHUNK_SETTINGS).unlink()
    with pytest.raises(ValueError, match="unknown or changed settings"):
        sample_set.open_set(steps)
    with pytest.raises(ValueError, match="unknown or changed settings"):
        sample_set.open_set([steps, idle])


def test_a_boolean_is_not_a_look_rate_of_one(tmp_path):
    steps = _sample_folder(tmp_path / "steps", samples.ALL_ROWS)
    idle = _sample_folder(tmp_path / "looks", samples.LOOK_ROWS)
    path = idle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["looks"]["keep_one_in"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="invalid look rate"):
        sample_set.open_set([steps, idle])


def _sample_folder(folder, rows):
    from tests.policy.test_look_rows import games_of
    from tests.policy.test_training import inputs

    chunk = folder / "train" / "part-train-000000"
    arrays = {samples.LAST_ARRAY: np.arange(1), "match_id": np.array(games_of("train", 1))}
    if rows == samples.LOOK_ROWS:
        arrays[samples.LOOK_LEFT] = np.array([1])
    record = samples.sample_settings(rows, look_keep_one_in=1, late_share=0.5)
    samples.write_part(chunk, arrays, {samples.CHUNK_SETTINGS: json.dumps(record)})
    (folder / "manifest.json").write_text(json.dumps({**record, "inputs": inputs().to_json()}))
    return folder


def test_factory_looks_follow_repeat_until_the_player_stops_production(tmp_path):
    replay = "2026-05-23_05-49-52-536_Supreme Isthmus v2.1_2025.12.05"
    partition = tmp_path / "date=2026-05-23"
    partition.mkdir()
    selections = pl.DataFrame({"replay": [replay], "seq": [1], "player": [0], "units": [[10]]})
    commands = pl.DataFrame(
        {
            "replay": [replay] * 4,
            "seq": [3, 4, 5, 6],
            "frame": [20, 260, 275, 300],
            "player": [0] * 4,
            "via": ["COMMAND", "COMMAND", "AICOMMAND", "COMMAND"],
            "units": [[], [], [10], []],
            "command": ["REPEAT", "STOP_PRODUCTION", "WAIT", "WAIT"],
            "params": [[1.0], [], [], []],
            "options": [0] * 4,
            "inserted": [False] * 4,
            "insert_position": [None] * 4,
            "insert_options": [0] * 4,
        }
    )
    files = {}
    for table, rows in ((replay_tables.SELECTIONS, selections), (replay_tables.COMMANDS, commands)):
        path = partition / replay_tables.table_name("2026-05-23", table)
        rows.write_parquet(path)
        files[table] = [path]
    source = replay_tables.Source(files=files, stored=frozenset([replay]))
    orders = pl.DataFrame(
        {
            "frame": [20, 400],
            "seq": [2, 7],
            "builder_id": [10, 10],
            "unit": ["armpw", "armck"],
            "count": [1, 1],
            "options": [0, 0],
        }
    )
    events = pl.DataFrame(
        {
            "frame": [0, 10, 30, 80, 180, 210],
            "kind": ["created", "finished", "created", "finished", "created", "finished"],
            "unit_id": [10, 10, 101, 101, 102, 102],
            "unit_def": ["armlab", "armlab", "armpw", "armpw", "armpw", "armpw"],
            "builder": [None, None, 10, None, 10, None],
            "team": [0] * 6,
        }
    )
    timeline = factory_state.play_back_factories(
        events,
        samples.factory_commands(source, replay, orders),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=500,
    )
    assert timeline.counts_at(0, 150) == (1, 0)
    assert timeline.counts_at(0, 260) == (0, 1)
    assert timeline.counts_at(0, 275) == (1, 0)
    found = looks.factory_looks(timeline, replay, looks.LOOK_GRID, keep_one_in=1)
    assert [(row.frame, row.left, row.ordered_after) for row in found] == [
        (330, True, None),
        (360, False, 40),
    ]
