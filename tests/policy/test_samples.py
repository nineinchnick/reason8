"""Tests for the samples of the neural policy: places as anchors and cells, order kinds."""

import dataclasses

import numpy as np
import polars as pl
import pytest

from reason8.context import factory_state, global_awareness, team_views_sql, views_sql
from reason8.context.entities import BUILD_SCHEMA, ENTRY_SCHEMA
from reason8.context.table import state_stem
from reason8.headless import tables
from reason8.policy import sample_scalars_sql, samples

NO_ORDERS = pl.DataFrame(schema=sample_scalars_sql.FACTORY_ORDER_SCHEMA)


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


def test_make_inputs_adds_v5_scalars_and_factory_only_stay_idle(tmp_path):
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
    assert built.numeric == ["time_s", "metal_income", *samples.VIEW_NUMERIC]

    stay_idle_idx = built.answers.index(samples.STAY_IDLE)
    reclaim_idx = built.answers.index("reclaim")
    reclaim_unit_idx = built.answers.index(samples.RECLAIM_UNIT_ANSWER)
    lab_mask = built.masks[built.mask_index["g1|armlab"]]
    ck_mask = built.masks[built.mask_index["g1|armck"]]
    com_mask = built.masks[built.mask_index["g1|armcom"]]
    rez_mask = built.masks[built.mask_index["g1|armrectr"]]
    assert stay_idle_idx in lab_mask
    assert stay_idle_idx not in ck_mask
    assert stay_idle_idx not in com_mask
    assert stay_idle_idx not in rez_mask
    assert reclaim_unit_idx not in lab_mask
    assert reclaim_idx in ck_mask and reclaim_unit_idx in ck_mask
    assert reclaim_idx in com_mask and reclaim_unit_idx in com_mask
    assert reclaim_idx in rez_mask and reclaim_unit_idx not in rez_mask


def test_idle_checkpoint_samples_encode_weight_masks_and_unpolluted_history():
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
            *samples.VIEW_NUMERIC,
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
        {
            "frame": [500, 600],
            "builder_id": [10, 10],
            "unit": ["armpw", "armck"],
            "count": [1, -1],  # taking a unit out is no order of the factory's history
        }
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
        team_frames={0: [1000]},
        team_counts={0: [(0, 1)]},
        idle_intervals=[],
        repeat_frames={10: [1200]},
        repeat_states={10: [True]},
    )
    checkpoint = factory_state.IdleCheckpoint(
        team=0, unit_id=10, unit_def="armlab", builder_unit="armlab", frame=1800, x=100.0, z=100.0
    )

    normal_count = 2
    idle_count = 3
    arrays = samples._empty(normal_count + idle_count)
    arrays["orders_what"][:normal_count, 0] = [0, 1]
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
                    "builder_x": [100.0],
                    "builder_z": [100.0],
                    "batch_index": [None],
                    "step_income": [None],
                }
            ),
            sample_scalars_sql.unit_traits(
                type_moves, type_costs, type_moves, type_moves, type_moves, np.arange(2)
            ),
            timeline,
            resources,
            NO_ORDERS,
        )
    second_game_steps = game_steps.with_columns(match_id=2, faction=pl.lit("Cortex"), skill=40.0)
    third_game_steps = second_game_steps.with_columns(match_id=3)
    left_alone = dataclasses.replace(checkpoint, running=True)
    changed = dataclasses.replace(left_alone, changed=True)
    for idle_offset, (moment, steps) in enumerate(
        [(checkpoint, game_steps), (left_alone, second_game_steps), (changed, third_game_steps)]
    ):
        samples.idle_checkpoint_samples(
            [moment],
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
        )

    stay_idle_idx = built_inputs.answers.index(samples.STAY_IDLE)
    assert arrays["orders_what"][:, 0].tolist() == [0, 1, stay_idle_idx, -1, -1]
    # the samples of a running factory answer the check, not what to order
    assert arrays["queue_changed"].tolist() == [-1, -1, -1, 0, 1]
    assert arrays["units_health"][:, 0].tolist() == [samples.HEALTH_UNKNOWN] * 2 + [100] * 3
    assert arrays["orders_what"][normal_count, 1] == -1
    assert arrays["orders_stop"][normal_count, 0] == 1
    assert arrays["orders_target"][normal_count, 0] == -1
    assert arrays["orders_spot"][normal_count, 0] == -1
    assert arrays["orders_anchor"][normal_count, 0] == -1
    assert arrays["orders_cell"][normal_count, 0] == -1
    assert arrays["orders_facing"][normal_count, 0] == -1
    assert arrays["sample_weight"].tolist() == [
        1,
        1,
        samples.IDLE_SAMPLE_WEIGHT,
        samples.IDLE_SAMPLE_WEIGHT,
        1,
    ]
    assert idle_meta["match_id"].tolist() == [1, 2, 3]
    assert idle_meta["what"].tolist() == [stay_idle_idx] * 3
    assert idle_meta["mask"].tolist() == [1, 1, 1]
    assert idle_categorical[:, list(built_inputs.categorical).index("faction")].tolist() == [
        0,
        1,
        1,
    ]
    np.testing.assert_array_equal(
        idle_numeric[:, built_inputs.numeric.index("skill")],
        np.log1p([30, 40, 40]).astype(np.float16),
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
    assert idle_numeric[0, num_idx["factory_repeat"]] > 0
    assert (arrays["orders_repeat"] == -1).all()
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
                "other",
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
            },
            # Enemy, ally, mobile-unit, and other-builder reclaims must not be reclaim_unit.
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
    for sample_idx in (3, 4, 5, 6):
        assert arrays["orders_kind"][sample_idx, 0] == samples.UNRESOLVED_JOB
        assert arrays["orders_what"][sample_idx, 0] == reclaim_idx
        assert arrays["orders_target"][sample_idx, 0] == -1


def test_sample_scalars_match_the_single_moment_loaders():
    from tests.context import test_team_views_sql as tiny

    entries = pl.DataFrame(
        [
            {
                **{"match_id": 1, "unit_id": unit_id, "ally_team": ally_team},
                **{"in_sight": True, "frame": frame, "x": x, "z": z},
            }
            for unit_id, ally_team, frame, x, z in (
                (7, 0, 10, 880, 905),
                (7, 0, 400, 460, 885),
                (4, 0, 0, 140, 100),  # its own unit, before an enemy has the id
                (1, 1, 20, 105, 100),
                (9, 0, 110, 690, 295),
            )
        ],
        schema=ENTRY_SCHEMA,
    )
    tables = tiny.timelines() | {"entries": entries}
    game = tiny.GameEntities(tables, tiny.TEAMS, tiny.SPOTS, tiny.VOCABULARY, tiny.EXTRACTORS)
    # Opponents see the third type as the first. Its allies still see the real cost.
    moves = np.array([True, False, True, False, False, False, False])
    costs = np.array([48, 1000, 3000, 85, 0, 500, 60], np.float32)
    can_fly = np.array([True, False, False, False, False, False, False])
    armed = np.array([True, False, True, True, False, False, False])
    strike_air = np.array([True, False, False, True, False, False, False])
    enemy_types = np.array([0, 1, 0, 3, 4, 5, 6])
    traits = sample_scalars_sql.unit_traits(moves, costs, can_fly, armed, strike_air, enemy_types)
    moments = tiny.team_moments()
    builder = (310.0, 1250.0)
    rows = pl.DataFrame(moments, schema=["state_frame", "team"], orient="row").with_columns(
        builder_id=1, builder_x=builder[0], builder_z=builder[1], batch_index=0, step_income=2.5
    )
    with tiny.loaded(tables) as connection:
        tiny.loaded(tiny.other_timelines(), match_id=2, connection=connection)
        team_views_sql.run_queries(connection)
        result = sample_scalars_sql.game_scalars(
            connection,
            1,
            rows,
            traits,
            factory_state.FactoryTimeline({}, {}, []),
            None,
            NO_ORDERS,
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
                *global_awareness.strike_air_scalars(units, builder, strike_air, enemy_types),
                0,
            )
        )
    np.testing.assert_array_equal(result.select(samples.VIEW_NUMERIC).to_numpy(), expected)
    nearest = result["enemy_strike_air_distance"]
    assert nearest.min() < global_awareness.NO_STRIKE_AIR_DISTANCE == nearest.max()


def test_samples_place_an_enemy_where_the_team_first_saw_it():
    from tests.context import test_team_views_sql as tiny

    # The state writes unit 7's place at frames 0 and 90, and its team's enemy sees it from
    # frame 10. Where it was at 0 is not known to them.
    tables = tiny.timelines() | {"entries": tiny.entries((7, 0, True, 10, 300, 900))}
    corak = np.arange(len(tiny.VOCABULARY)) == tiny.VOCABULARY.index("corak")
    none = np.zeros(corak.size, bool)
    traits = sample_scalars_sql.unit_traits(
        corak, none.astype(np.float32), corak, none, corak, np.arange(corak.size)
    )
    frames = [9, 10, 89, 90]
    rows = pl.DataFrame(
        {"state_frame": frames, "team": 0, "builder_id": 1, "builder_x": 0.0, "builder_z": 900.0}
    ).with_columns(step_income=0.0, batch_index=None)
    with tiny.loaded(tables) as connection:
        team_views_sql.run_queries(connection)
        scalars = sample_scalars_sql.game_scalars(
            connection,
            1,
            rows,
            traits,
            factory_state.FactoryTimeline({}, {}, []),
            None,
            NO_ORDERS,
        )
        game = team_views_sql.GameViews(connection, 1)
    unseen = global_awareness.NO_STRIKE_AIR_DISTANCE
    assert scalars["enemy_strike_air_distance"].to_list() == [unseen, 300, 300, 700]
    for frame, dx in zip(frames[1:], (300, 300, 700), strict=True):
        arrays = samples._empty(1)
        slots = samples.entity_arrays(game.at(frame, 0), (0.0, 900.0), corak, arrays, 0)
        slot = slots.unit_slot[7]
        assert (arrays["units_dx"][0, slot], arrays["units_dz"][0, slot]) == (dx, 0)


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
    ).with_columns(builder_x=0.0, builder_z=0.0, batch_index=None)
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
    ).with_columns(match_id=1, frame=10, team=0, x=0.0, z=0.0, unit_id=pl.int_range(pl.len()))
    traits = sample_scalars_sql.unit_traits(
        np.array([False, True, True, False]),
        np.array([1000.0, 48.0, 75.0, 85.0]),
        np.array([False, False, True, False]),
        np.array([True, True, True, True]),
        np.array([False, False, True, False]),
        np.arange(4),
    )
    with views_sql.connect() as connection:
        views_sql.table_of(connection, "view_units", units)
        result = sample_scalars_sql.game_scalars(
            connection, 1, rows, traits, timeline, readings, NO_ORDERS
        )

    assert result.select("busy_factories", "idle_factories").rows() == [
        timeline.counts_at(team, frame, exclude_unit_id=builder)
        for team, frame, builder in rows.select("team", "state_frame", "builder_id").iter_rows()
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


def factory_clicks(batches: list[list[int]], taking_out: tuple[int, ...] = ()) -> pl.DataFrame:
    """Orders to one factory given the frames of each batch; those `taking_out` remove."""
    return pl.DataFrame(
        [
            (1, 0, batch, frame, -1 if batch in taking_out else 1)
            for batch, frames in enumerate(batches)
            for frame in frames
        ],
        schema=sample_scalars_sql.FACTORY_ORDER_SCHEMA,
        orient="row",
    )


def looks_at_a_factory(
    looks: list[list[int]],
    switches: list[tuple[int, bool]],
    names: tuple[str, ...] = ("factory_repeat", sample_scalars_sql.REPEAT_AFTER),
    *,
    taking_out: tuple[int, ...] = (),
    emptied: list[int] | None = None,
    busy_since: int | None = None,
) -> list[tuple[int, ...]]:
    """What is read before and left after each look, given the frames of its orders."""
    orders = factory_clicks(looks, taking_out)
    adding = [(batch, frames[0]) for batch, frames in enumerate(looks) if batch not in taking_out]
    rows = pl.DataFrame(
        {
            "team": [0] * len(adding),
            "state_frame": [frame - 1 for _, frame in adding],
            "builder_id": [1] * len(adding),
            "batch_index": [batch for batch, _ in adding],
        }
    ).with_columns(builder_x=None, builder_z=None, step_income=1.0)
    timeline = factory_state.FactoryTimeline(
        {},
        {},
        [],
        repeat_frames={1: [f for f, _ in switches]},
        repeat_states={1: [s for _, s in switches]},
        factory_frames={1: [busy_since]} if busy_since is not None else {},
        factory_states={1: [(0, 1)]} if busy_since is not None else {},
        emptied_frames={1: emptied or []},
    )
    none = np.zeros(1, bool)
    traits = sample_scalars_sql.unit_traits(none, np.zeros(1), none, none, none, np.arange(1))
    units = pl.DataFrame(
        schema={name: pl.Int32 for name in ("match_id", "unit_id", "team", "frame", "type", "side")}
        | {name: pl.Float32 for name in ("x", "z", "build")}
        | {name: pl.Boolean for name in ("finished", "in_sight")}
    )
    with views_sql.connect() as connection:
        views_sql.table_of(connection, "view_units", units)
        found = sample_scalars_sql.game_scalars(connection, 1, rows, traits, timeline, None, orders)
    return found.select(names).rows()


@pytest.mark.parametrize(
    ("switch", "expected"),
    [
        (939, [(1, 1), (1, 1)]),  # long before the look: what the player found
        (940, [(0, 1), (1, 1)]),  # right before the clicks: part of the look
        (1060, [(0, 1), (1, 1)]),  # right after the last of them
        (1061, [(0, 0), (1, 1)]),  # between the looks: found by the later one
        (1940, [(0, 0), (0, 1)]),
        (2061, [(0, 0), (0, 0)]),  # long after both
    ],
)
def test_a_switch_belongs_to_the_look_it_is_next_to(switch, expected):
    assert looks_at_a_factory([[1000], [2000]], [(switch, True)]) == expected


@pytest.mark.parametrize("switch", range(990, 1175, 7))
def test_a_switch_between_two_close_looks_counts_once(switch):
    (_, left), (found, _) = looks_at_a_factory([[1000, 1010], [1110]], [(switch, True)])
    assert left == found == (switch <= 1070)


@pytest.mark.parametrize(
    ("batches", "taking_out", "emptied", "expected"),
    [
        ([[1000], [2000]], (), [], [0, 0]),
        ([[990], [1000], [2000]], (0,), [990], [1, 0]),  # out, then in
        ([[1000], [1050], [2000]], (1,), [1050], [1, 0]),  # in, then out
        ([[1000], [1050], [1100]], (1,), [1050], [0, 1]),  # told of the look that follows
        ([[900], [1000]], (0,), [900], [0]),  # another visit
        ([[990], [1000]], (0,), [], [0]),  # only some of the queue taken out
    ],
)
def test_a_look_replaces_the_queue_emptied_next_to_it(batches, taking_out, emptied, expected):
    found = looks_at_a_factory(
        batches,
        [],
        (sample_scalars_sql.REPLACES_QUEUE,),
        taking_out=taking_out,
        emptied=emptied,
        busy_since=500,
    )
    assert [replaces for (replaces,) in found] == expected


def test_only_a_look_at_a_queue_can_replace_it():
    names = (sample_scalars_sql.REPLACES_QUEUE,)
    assert looks_at_a_factory([[1000], [2000]], [], names, busy_since=1500) == [(-1,), (0,)]


def test_the_log_tells_idle_factories_from_running_ones():
    idle = factory_state.IdleCheckpoint(
        team=0, unit_id=10, unit_def="armlab", builder_unit="armlab", frame=1800, x=0.0, z=0.0
    )
    left_alone = dataclasses.replace(idle, running=True)
    changed = dataclasses.replace(left_alone, changed=True)
    counts = samples.count_checkpoints([idle, left_alone, left_alone, left_alone, changed, changed])
    line = samples.describe_part(
        {"part": "part-train-0", "samples": 90, "checkpoints": counts, "seconds": 3.2}
    )
    assert "90 samples (1 stay_idle, 3 running factories left alone, 2 changed)" in line


def test_a_look_that_first_takes_units_out_is_seen_as_before():
    clicks = factory_clicks([[990, 995], [1010, 1020], [2000]], taking_out=(0,))
    clicks = clicks.with_columns(match_id=pl.lit(7, pl.Int64))
    orders = pl.DataFrame(
        {
            "match_id": [7] * 4,
            "player_slot": [0] * 4,
            "builder_id": [1, 1, 1, None],
            "batch_index": [1, 1, 2, 3],
            "state_frame": [1009, 1019, 1999, 2500],
        }
    )
    seen = samples.with_look_states(orders, clicks)
    assert seen.select("state_frame", samples.STATE_IS_EARLIER).rows() == [
        (989, True),
        (989, True),
        (1999, False),
        (2500, False),
    ]


def test_a_look_seen_as_before_counts_the_unit_it_cancels():
    """All inputs of a sample are of one moment: the unit under construction, which the
    entities still hold, is also in the counts, with the resources of then."""
    from types import SimpleNamespace

    from reason8.context import entities

    building = {
        "type": np.array([0, 1, 1, 0]),
        "side": np.array([entities.OWN] * 3 + [entities.ALLY], np.int8),
        "finished": np.array([True, True, False, True]),
    }
    cancelled = {name: values[[0, 1, 3]] for name, values in building.items()}
    game = SimpleNamespace(
        at=lambda frame, _team: SimpleNamespace(units=building if frame < 990 else cancelled)
    )
    numeric = ["skill", "time_s", "metal", "metal_income", "own_done_lab", "own_done_pw"]
    numeric += ["own_building_pw", "ordered_pw", "team_build_power", "team_build_power_factory"]
    inputs = SimpleNamespace(numeric=numeric, unit_types=["armlab", "armpw"])
    readings = pl.DataFrame(dict.fromkeys(samples.RESOURCES, [7.0, 8.0]))

    found = samples.earlier_state_inputs(
        pl.DataFrame({"state_frame": [989, 1009], "team": [0, 0]}),
        readings,
        game,
        inputs,
        samples.OwnUnitInputs(inputs, {"armlab": ("factory", 100.0)}),
    )

    names = [numeric[position] for position in samples.state_inputs(inputs)]
    assert not {"skill", "ordered_pw"} & set(names)
    before, after = (dict(zip(names, row, strict=True)) for row in found.tolist())
    assert before == {
        "time_s": 33.0,
        "metal": 7.0,
        "metal_income": 7.0,
        "own_done_lab": 1.0,
        "own_done_pw": 1.0,
        "own_building_pw": 1.0,
        "team_build_power": 100.0,
        "team_build_power_factory": 100.0,
    }
    assert after["own_building_pw"] == 0


def test_an_order_counts_rare_units_as_the_checks_and_the_library_do(tmp_path):
    """The table has columns for some types the inputs do not name (`gant`) and none for others
    (`shltx`). Both are other units in a game, so they have to be in every kind of sample."""
    from types import SimpleNamespace

    from reason8.bot import model_inputs
    from reason8.context import entities

    table_roles = ["lab", "gant", "banth", "silo", "other"]
    names = ["armlab", "armlab", "armshltx", "corgant", "armbanth", "corjugg", "armsilo"]
    names += ["corsilo", "corgant", "armbanth", "corsilo", "armlab"]
    finished = [True] * 8 + [False] * 4
    counts = {f"own_{state}_{role}": 0 for role in table_roles for state in ("done", "building")}
    for name, done in zip(names, finished, strict=True):
        role = samples.unit_role(name)
        role = role if role in table_roles else "other"
        counts[f"own_{'done' if done else 'building'}_{role}"] += 1
    assert counts["own_done_other"] == 2  # the gantry and the juggernaut without a column
    player = {"match_id": 1, "player_slot": 0, "faction": "Armada"}
    rows = [player | counts | {"step_idx": step} for step in (1, None, 0)]
    pl.DataFrame(rows).write_parquet(tmp_path / "part.parquet")

    numeric = ["own_done_lab", "own_done_other", "own_building_lab", "own_building_other"]
    unit_types = sorted(set(names))
    inputs = SimpleNamespace(
        numeric=numeric, categorical={"faction": ["Armada"]}, unit_types=unit_types
    )
    steps = samples.read_steps(tmp_path / "part.parquet", inputs)
    assert steps["step_idx"].to_list() == [0, 1]
    assert set(steps.columns) == {"match_id", "player_slot", "step_idx", "faction", *numeric}
    order = steps.select(numeric).row(0)
    assert order == (2, 6, 1, 3)
    np.testing.assert_array_equal(
        samples.vector_arrays(steps, inputs)["numeric"],
        np.tile(samples.signed_log(np.array(order, np.float32)).astype(np.float16), (2, 1)),
    )

    check = np.zeros(len(numeric), np.float32)
    view = {
        "type": np.array([unit_types.index(name) for name in names]),
        "side": np.full(len(names), entities.OWN, np.int8),
        "finished": np.array(finished),
    }
    samples.OwnUnitInputs(inputs, {}).count_into(check, view)
    assert tuple(check) == order

    records = [{"t": "header", "unitdefs": {str(k): name for k, name in enumerate(unit_types)}}]
    for unit, (name, done) in enumerate(zip(names, finished, strict=True)):
        record = {"f": 0, "u": unit, "d": unit_types.index(name), "team": 0}
        records += [record | {"t": kind} for kind in ("created", "finished")[: 1 + done]]
    decision = {"frame": 1, "history": None, "unit": "armlab", "unit_id": 0, "kind": "factory"}
    expected = model_inputs.expected_inputs(
        decision,
        model_inputs.GameState(records, team=0),
        SimpleNamespace(builders={}),
        ["lab", "other"],
        {},
    )
    assert tuple(expected[name] for name in numeric) == order


def test_earlier_orders_of_rare_units_count_as_the_library_counts_them(tmp_path):
    """At every order, at a check between two orders and at one after the last of them."""
    from types import SimpleNamespace

    from reason8.bot import model_inputs

    table_roles = ["lab", "gant", "banth", "silo", "other"]
    answers = ["armlab", "corgant", "armshltx", "repair", "armbanth", "corjugg", "armsilo"]
    answers += ["armlab", "corsilo"]
    frames = [300 * (order + 1) for order in range(len(answers))]
    history = model_inputs.History()
    before, rows = [], []
    counts = {f"ordered_{name}": 0 for name in (*table_roles, "repair")}
    # the inputs own_done_<type> say which types are counted by name, also among the orders
    no_units = {"own_done_lab": 0, "own_done_other": 0}
    for order, (answer, frame) in enumerate(zip(answers, frames, strict=True)):
        before.append(history.inputs(10, ["lab", "other"]))
        player = {"match_id": 1, "player_slot": 0, "faction": "Armada", "skill": 30.0}
        given = {"step_idx": order, "frame": frame, "unit": answer, "previous_1": None}
        rows.append(player | given | counts | no_units)
        history.record(10, answer, frame)
        role = samples.unit_role(answer)
        counts[f"ordered_{role if role in (*table_roles, 'repair') else 'other'}"] += 1
    before.append(history.inputs(10, ["lab", "other"]))
    pl.DataFrame(rows).write_parquet(tmp_path / "part.parquet")

    numeric = ["ordered_lab", "ordered_other"]
    inputs = SimpleNamespace(
        answers=[samples.STAY_IDLE],
        numeric=[*numeric, *no_units, "metal_income"],
        categorical={"faction": ["Armada"]},
        unit_types=["armlab"],
        mask_index={},
        maps=[],
    )
    steps = samples.read_steps(tmp_path / "part.parquet", inputs)
    library = [tuple(history[name] for name in numeric) for history in before]
    assert library[-1] == (2, 6)  # the repair is a job, not another unit
    assert steps.select(numeric).rows() == library[:-1]

    view = SimpleNamespace(
        units=dict.fromkeys(
            ("unit_id", "type", "side", "task", "x", "z", "health", "build", "place_age"),
            np.zeros(0, np.int32),
        )
        | dict.fromkeys(("finished", "in_sight"), np.zeros(0, bool)),
        features=dict.fromkeys(
            ("feature_id", "x", "z", "metal", "energy", "wreck_of"), np.zeros(0, np.int32)
        ),
        spots=dict.fromkeys(("spot", "x", "z", "metal", "state"), np.zeros(0, np.int32)),
    )
    checks = {frames[7] - 100: library[7], frames[-1] + 100: library[-1]}
    metadata = ("match_id", "player_slot", "step_idx", "frame", "what", "mask", "builder_kind")
    metadata += ("map", "in_opening", "clicked")
    idle = samples.IdleRows(
        numeric=np.zeros((len(checks), len(inputs.numeric)), np.float16),
        categorical=np.zeros((len(checks), 1), np.int16),
        metadata={name: np.zeros(len(checks), np.int64) for name in metadata},
        idle_offset=0,
    )
    samples.idle_checkpoint_samples(
        [
            factory_state.IdleCheckpoint(
                team=0,
                unit_id=10,
                unit_def="armlab",
                builder_unit="armlab",
                frame=frame,
                x=0.0,
                z=0.0,
            )
            for frame in checks
        ],
        match_id=1,
        game_version="g1",
        game_steps=steps,
        factory_orders=pl.DataFrame(),
        scalars=pl.DataFrame({"metal_income": [0.0] * len(checks)}),
        builder_info={},
        game=SimpleNamespace(at=lambda _frame, _team: view),
        inputs=inputs,
        type_moves=np.zeros(1, bool),
        arrays=samples._empty(len(checks)),
        sample_offset=0,
        idle=idle,
    )
    np.testing.assert_array_equal(
        idle.numeric[:, : len(numeric)],
        samples.signed_log(np.array(list(checks.values()), np.float32)).astype(np.float16),
    )


def test_what_a_look_left_is_a_label_of_the_last_order_kept():
    arrays = samples._empty(4)
    arrays["orders_what"][0, :3] = 5
    arrays["orders_what"][1, :] = 5
    arrays["orders_what"][2, :1] = 5
    scalars = {
        sample_scalars_sql.REPEAT_AFTER: [1, 0, -1, 1],
        sample_scalars_sql.REPLACES_QUEUE: [-1, 1, 0, 1],
    }
    samples.label_looks(arrays, 0, pl.DataFrame(scalars))
    expected = np.full((4, samples.SEQUENCE), -1)
    expected[0, 2] = 1
    expected[1, -1] = 0
    np.testing.assert_array_equal(arrays["orders_repeat"], expected)
    expected[:] = -1
    expected[1, -1] = 1
    expected[2, 0] = 0
    np.testing.assert_array_equal(arrays["orders_replace"], expected)


def weighed_looks(rows):
    """The arrays and weights of samples given as (player, batch, builder kind, orders held),
    after an untouched one of another game."""
    held = np.array([1, *(row[3] for row in rows)])
    arrays = {
        "orders_what": np.where(np.arange(samples.SEQUENCE) < held[:, None], 3, -1),
        "sample_weight": np.ones(held.size, np.float32),
    }
    steps = pl.DataFrame(
        [row[:3] for row in rows], schema=["team", "batch_index", "builder_kind"], orient="row"
    )
    samples.weigh_factory_looks(arrays, 1, steps)
    return held, arrays["sample_weight"]


def test_a_look_at_a_factory_weighs_as_much_as_its_orders():
    looks = [(0, 0, 3), (0, 1, 1), (0, 2, 12), (1, 2, 2)]
    rows = [(p, b, "factory", left) for p, b, n in looks for left in range(n, 0, -1)]
    held, weight = weighed_looks(rows)
    in_loss = held[1:] * weight[1:]
    first = np.cumsum([0, *(n for _, _, n in looks[:-1])])
    np.testing.assert_allclose(np.add.reduceat(in_loss, first), [3, 1, 12, 2])
    np.testing.assert_allclose(weight[1:4], 1 / 2)  # its samples hold 3, 2 and 1 orders


def test_a_look_longer_than_a_sample_weighs_what_a_sample_holds():
    orders = samples.SEQUENCE + 4
    rows = [(0, 0, "factory", min(left, samples.SEQUENCE)) for left in range(orders, 0, -1)]
    held, weight = weighed_looks(rows)
    assert (held[1:] * weight[1:]).sum() == pytest.approx(samples.SEQUENCE)


def test_only_looks_at_factories_are_weighed():
    batch = [(0, 0, "construction", left) for left in (3, 2, 1)]
    unmatched = [(0, None, "factory", 1), (0, None, "factory", 0), (0, 1, "factory", 0)]
    _, weight = weighed_looks([*batch, *unmatched])
    assert weight.tolist() == [1] * 7


@pytest.mark.parametrize(
    ("held", "missing"),
    [
        ([], "enemy disguises in map inputs and rare units counted as other units"),
        (["enemy_disguises"], "rare units counted as other units"),
        (["rare_units"], "enemy disguises in map inputs"),
    ],
)
def test_prepare_refuses_to_resume_chunks_with_older_values(tmp_path, held, missing):
    def prepare():
        samples.prepare(tmp_path / "table", tmp_path / "policy", None, tmp_path / "out", 1)

    first, second = (tmp_path / "out" / "train" / f"part-train-{k:06d}" for k in (0, 25))
    arrays = {samples.LAST_ARRAY: np.arange(2)}
    current = dict.fromkeys(samples.CORRECTIONS, "1\n")
    samples.write_part(first, arrays, current)
    samples.write_part(second, arrays, dict.fromkeys(held, "1\n"))
    with pytest.raises(ValueError, match=f"{second.name} predates {missing}. Prepare .* fresh"):
        prepare()
    samples.write_part(second, arrays, current)
    with pytest.raises(FileNotFoundError):  # past the check, to the tables this test lacks
        prepare()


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
