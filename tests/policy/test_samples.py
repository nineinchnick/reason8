"""Tests for the samples of the neural policy: places as anchors and cells, order kinds."""

import numpy as np
import polars as pl

from reason8.context.entities import BUILD_SCHEMA
from reason8.context.table import state_stem
from reason8.headless import tables
from reason8.policy import samples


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
    assert built.numeric == [
        "time_s",
        "metal_income",
        *samples.V5_NUMERIC,
        *samples.GLOBAL_AWARENESS_NUMERIC,
        *samples.QUEUE_CANCEL_NUMERIC,
    ]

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

    from reason8.context import entities, factory_state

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
    checkpoint = factory_state.IdleCheckpoint(
        team=0, unit_id=10, unit_def="armlab", builder_unit="armlab", frame=1800, x=100.0, z=100.0
    )

    arrays = samples._empty(1)
    idle_numeric = np.zeros((1, len(built_inputs.numeric)), dtype=np.float16)
    idle_categorical = np.zeros((1, len(built_inputs.categorical)), dtype=np.int16)
    idle_meta = {
        name: np.zeros(1, dtype=dtype)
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

    samples.idle_checkpoint_samples(
        [checkpoint],
        match_id=1,
        game_version="g1",
        game_steps=game_steps,
        factory_orders=factory_orders,
        resources=resources,
        builder_info={"armlab": ("factory", 100.0)},
        game=fake_game,
        inputs=built_inputs,
        type_moves=type_moves,
        type_metal_costs=type_costs,
        factory_timeline=timeline,
        arrays=arrays,
        offset=0,
        idle_numeric=idle_numeric,
        idle_categorical=idle_categorical,
        idle_meta=idle_meta,
        idle_offset=0,
        type_can_fly=np.array([False, False], dtype=bool),
        type_armed=np.array([False, False], dtype=bool),
    )

    stay_idle_idx = built_inputs.answers.index(samples.STAY_IDLE)
    assert arrays["orders_what"][0, 0] == stay_idle_idx
    assert arrays["orders_what"][0, 1] == -1
    assert arrays["orders_stop"][0, 0] == 1
    assert arrays["orders_target"][0, 0] == -1
    assert arrays["orders_spot"][0, 0] == -1
    assert arrays["orders_anchor"][0, 0] == -1
    assert arrays["orders_cell"][0, 0] == -1
    assert arrays["orders_facing"][0, 0] == -1
    assert arrays["sample_weight"][0] == samples.IDLE_SAMPLE_WEIGHT
    assert idle_meta["what"][0] == stay_idle_idx
    assert idle_meta["mask"][0] == 1
    # OrderHistory reflects the 1 prior normal step ("armmex") without adding stay_idle.
    num_idx = {name: pos for pos, name in enumerate(built_inputs.numeric)}
    expected_rem = float(
        samples.signed_log(np.array(7900.0 * 0.5, dtype=np.float32)).astype(np.float16)
    )
    assert float(idle_numeric[0, num_idx["unfinished_metal_remaining"]]) == expected_rem
    assert float(idle_numeric[0, num_idx["idle_factories"]]) == float(
        samples.signed_log(np.array(1.0, dtype=np.float32)).astype(np.float16)
    )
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


def test_game_samples_fills_global_awareness_scalars():
    from types import SimpleNamespace

    from reason8.context import entities

    built_inputs = samples.Inputs(
        answers=["armmex", "<unknown>"],
        numeric=["metal_income", *samples.V5_NUMERIC, *samples.GLOBAL_AWARENESS_NUMERIC],
        categorical={},
        roles=[],
        unit_types=["armcom", "armpw", "armfig", "armllt"],
        masks=[[0, 1]],
        mask_index={},
        extractors=["armmex"],
        maps=["MapA"],
    )
    steps = pl.DataFrame(
        {
            "player_slot": [0],
            "decision_index": [0],
            "metal_income": [10.0],
            "builder_kind": ["commander"],
        }
    )
    orders = pl.DataFrame(
        [
            (
                0,
                0,
                "structure",
                "armmex",
                None,
                None,
                None,
                None,
                None,
                False,
                None,
                None,
                100.0,
                100.0,
                0,
                None,
                1,
                100.0,
                100.0,
                30,
                0,
                1,
                0,
            )
        ],
        schema=[
            "player_slot",
            "decision_index",
            "kind",
            "answer",
            "job",
            "job_command",
            "job_target",
            "target_unit",
            "target_feature",
            "target_resolved",
            "target_x",
            "target_z",
            "place_x",
            "place_z",
            "facing",
            "spot",
            "builder_id",
            "builder_x",
            "builder_z",
            "state_frame",
            "batch_index",
            "batch_size",
            "in_batch",
        ],
        orient="row",
    )
    view = SimpleNamespace(
        units={
            "unit_id": np.array([1, 2, 3, 4, 5], dtype=np.int32),
            "type": np.array([0, 1, 2, 3, 4], dtype=np.int16),
            "side": np.array(
                [entities.OWN, entities.ALLY, entities.ENEMY, entities.ENEMY, entities.ENEMY],
                dtype=np.int8,
            ),
            "task": np.full(5, -1, dtype=np.int8),
            "x": np.array([100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float32),
            "z": np.array([100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float32),
            "health": np.array([1.0, 1.0, 1.0, 1.0, np.nan], dtype=np.float32),
            "build": np.ones(5, dtype=np.float32),
            "place_age": np.zeros(5, dtype=np.int32),
            "finished": np.ones(5, dtype=bool),
            "in_sight": np.array([True, True, True, True, False], dtype=bool),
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
    arrays = samples._empty(1)
    awareness = np.zeros((1, len(samples.GLOBAL_AWARENESS_NUMERIC)), dtype=np.float32)
    samples.game_samples(
        steps,
        orders,
        fake_game,
        built_inputs,
        np.array([True, True, True, False], dtype=bool),
        arrays,
        0,
        type_metal_costs=np.array([1200.0, 48.0, 75.0, 85.0], dtype=np.float32),
        type_can_fly=np.array([False, False, True, False], dtype=bool),
        type_armed=np.array([True, True, True, True], dtype=bool),
        awareness_scalars=awareness,
    )
    got = dict(zip(samples.GLOBAL_AWARENESS_NUMERIC, awareness[0].tolist(), strict=True))
    assert got["enemy_seen_mobile_light"] == 0.0
    assert got["enemy_seen_air"] == 1.0
    assert got["enemy_seen_defense"] == 1.0
    assert got["enemy_seen_metal"] == 160.0
    assert got["enemy_radar_count"] == 1.0
    assert got["ally_mobile_light"] == 1.0
    assert got["ally_combat_metal"] == 48.0


def test_queue_cancel_checkpoint_samples_encodes_scalars_and_labels():
    from types import SimpleNamespace

    from reason8.context.factory_state import FactoryTimeline
    from reason8.context.queue_cancel import QUEUE_CANCEL_NUMERIC, QueueCancelCheckpoint

    built_inputs = samples.Inputs(
        answers=["armmex", samples.STAY_IDLE, "<unknown>"],
        numeric=[
            "time_s",
            "step_idx",
            "ordered_repair",
            "team_build_power",
            "idle_build_power",
            "idle_build_power_construction",
            "builder_moves",
            "builder_build_power",
            *samples.V5_NUMERIC,
            *samples.GLOBAL_AWARENESS_NUMERIC,
            *QUEUE_CANCEL_NUMERIC,
        ],
        categorical={
            "builder_kind": ["commander", "construction", "factory"],
            "builder_previous": ["<start>", "armmex", "repair"],
            "previous_1": ["<start>", "armmex", "repair"],
        },
        roles=["mex"],
        unit_types=["armcom"],
        masks=[[0, 1, 2]],
        mask_index={"g1|armcom": 0},
        extractors=["armmex"],
        maps=["MapA"],
    )
    view = SimpleNamespace(
        units={
            "unit_id": np.array([10], dtype=np.int32),
            "type": np.array([0], dtype=np.int16),
            "side": np.array([0], dtype=np.int8),
            "x": np.array([200.0], dtype=np.float32),
            "z": np.array([300.0], dtype=np.float32),
            "health": np.array([1.0], dtype=np.float32),
            "build": np.array([1.0], dtype=np.float32),
            "finished": np.array([True], dtype=bool),
            "in_sight": np.array([True], dtype=bool),
            "on_radar": np.array([True], dtype=bool),
            "place_age": np.array([10], dtype=np.int32),
            "task": np.array([0], dtype=np.int8),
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
    game_steps = pl.DataFrame(
        {
            "player_slot": [0],
            "frame": [100],
            "step_idx": [1],
            "previous_1": ["<start>"],
            "unit": ["armmex"],
            "faction": ["Armada"],
            "map": ["MapA"],
            "position": ["front"],
            "role": ["mex"],
            "skill": [25.0],
        }
    )
    checkpoints = [
        QueueCancelCheckpoint(
            team=0,
            unit_id=10,
            unit_def="armcom",
            builder_unit="armcom",
            frame=300,
            cancel=1,
            sample_weight=1.0,
            remaining_queue_len=3,
            next_is_same_as_finished=True,
            next_is_open_ended=False,
            next_is_job=False,
        )
    ]
    arrays = samples._empty(1)
    cancel_numeric = np.zeros((1, len(built_inputs.numeric)), dtype=np.float16)
    cancel_categorical = np.zeros((1, len(built_inputs.categorical)), dtype=np.int16)
    cancel_meta = {
        key: np.zeros(1, dtype=dtype)
        for key, dtype in (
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
    # A multi-builder repair on the completion frame, followed by a new
    # order on the next update. Only the repair is known at observation.
    orders = samples.queue_history.order_rows(
        pl.LazyFrame(
            {
                "match_id": [1] * 4,
                "player_slot": [0] * 4,
                "frame": [100, 300, 300, 301],
                "decision_index": [0, 1, 1, 2],
                "builder_id": [10, 11, 10, 10],
                "builder_index": [0, 0, 1, 0],
                "answer": ["armmex", "repair", "repair", "armmex"],
                "unit": ["armmex", None, None, "armmex"],
            }
        )
    )

    def at(frame, team):
        assert (frame, team) == (300, 0)
        return view

    samples.queue_cancel_checkpoint_samples(
        checkpoints,
        match_id=1,
        game_version="g1",
        game_steps=game_steps,
        resources=pl.DataFrame(),
        builder_info={"armcom": ("commander", 300.0)},
        game=SimpleNamespace(at=at),
        order_rows=orders,
        resets=pl.DataFrame({"frame": [1], "unit_id": [10]}),
        idle_power=pl.DataFrame(
            {
                "team": [0, 0],
                "frame": [300, 301],
                "idle_build_power": [90.0, 0.0],
                "idle_build_power_construction": [90.0, 0.0],
            }
        ),
        inputs=built_inputs,
        type_moves=np.array([True], dtype=bool),
        type_metal_costs=np.array([1200.0], dtype=np.float32),
        factory_timeline=FactoryTimeline({}, {}, []),
        arrays=arrays,
        offset=0,
        cancel_numeric=cancel_numeric,
        cancel_categorical=cancel_categorical,
        cancel_meta=cancel_meta,
        cancel_offset=0,
        type_can_fly=np.array([False], dtype=bool),
        type_armed=np.array([True], dtype=bool),
    )
    assert arrays["cancel_label"][0] == 1
    assert arrays["cancel_unit_id"][0] == 10
    assert arrays["sample_weight"][0] == 1.0
    assert arrays["orders_what"][0, 0] == -1
    assert cancel_meta["what"][0] == -1
    num_idx = {name: pos for pos, name in enumerate(built_inputs.numeric)}
    assert cancel_categorical[0].tolist() == [0, 2, 2]
    assert cancel_meta["frame"][0] == 301
    for name, value in {
        "ordered_repair": 1,
        "step_idx": 2,
        "team_build_power": 300,
        "idle_build_power": 90,
        "idle_build_power_construction": 90,
        "time_s": 301 / 30,
    }.items():
        np.testing.assert_allclose(cancel_numeric[0, num_idx[name]], np.log1p(value), rtol=1e-3)
    np.testing.assert_allclose(
        cancel_numeric[0, num_idx["remaining_queue_len"]],
        samples.signed_log(np.array([3.0]))[0],
        rtol=1e-2,
    )
    np.testing.assert_allclose(
        cancel_numeric[0, num_idx["next_is_same_as_finished"]],
        samples.signed_log(np.array([1.0]))[0],
        rtol=1e-2,
    )
    assert cancel_numeric[0, num_idx["next_is_open_ended"]] == 0.0
    assert cancel_numeric[0, num_idx["next_is_job"]] == 0.0


def test_queue_history_separates_players_and_reused_ids_and_counts_drag_clicks():
    from types import SimpleNamespace

    orders = pl.DataFrame(
        {
            "player_slot": [0, 0, 1, 0],
            "frame": [10, 12, 14, 16],
            "decision_index": [0, 1, 0, 2],
            "builder_id": [7, 7, 8, 8],
            "answer": ["armwin", "armwin", "repair", "reclaim"],
        }
    )
    checkpoints = [
        SimpleNamespace(team=0, frame=frame, unit_id=unit)
        for frame, unit in [(16, 7), (12, 7), (15, 8), (16, 8)]
    ]
    resets = pl.DataFrame({"frame": [13], "unit_id": [7]})
    history = samples.queue_history.histories(checkpoints, orders, resets, {"win"})
    assert history[0].builder_previous == "<start>"
    assert history[1].builder_previous == "armwin"
    assert history[1].steps == 1
    assert history[1].ordered == {"win": 2}
    assert history[2].builder_previous == "<start>"
    assert history[3].builder_previous == "reclaim"
    assert history[3].ordered == {"win": 2, "reclaim": 1}
