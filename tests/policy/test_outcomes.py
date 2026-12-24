"""Tests for outcome weighting, action leverage weighting, weighted losses, and KL fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from reason8.policy import command, outcomes, samples, training
from tests.policy.test_training import synthetic_part

RICH_ANSWERS = [
    "armck",
    "armnanotc",
    "armmex",
    "armwin",
    "armgeo",
    "armageo",
    "armfus",
    "armllt",
    "armvp",
    "armavp",
    "armshltx",
    "armmoho",
    "armpw",
    "armraz",
    "assist",
    "reclaim",
    "<unknown>",
]


def _rich_inputs() -> samples.Inputs:
    return samples.Inputs(
        answers=RICH_ANSWERS,
        numeric=["time_s", "metal"],
        categorical={"faction": ["Armada", "Cortex"], "position": ["P1", "P2"]},
        roles=["mex", "solar", "other"],
        unit_types=["armck", "armmex", "<radar>"],
        masks=[list(range(len(RICH_ANSWERS))), [1, 2, 3, 4, 8, 9, 10]],
        mask_index={},
        extractors=["armmex", "armmoho"],
        maps=["MapA"],
    )


def _write_objectives(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    # Build two distinct positions on MapA:
    # - P1 (frontline): moderate eco (2000-4000), high military (2000-6000)
    # - P8 (backline eco): high eco (8000-14000), zero military at minute 10
    player_rows = []
    minute_rows = []
    match_id = 100
    for game_index in range(8):
        replay = f"replay_{game_index}"
        split = "train" if game_index < 6 else "validation"
        # team 0 (P1 front): alternates strong winner vs collapsed loser
        strong_front = game_index % 2 == 0
        player_rows.append(
            {
                "match_id": match_id + game_index,
                "replay": replay,
                "map": "MapA",
                "split": split,
                "team": 0,
                "position": "P1",
                "role": "front",
                "won": strong_front,
                "skill": 25.0,
            }
        )
        # team 1 (P8 backline eco): strong eco, zero mil at minute 10
        strong_eco = game_index % 2 == 0
        player_rows.append(
            {
                "match_id": match_id + game_index,
                "replay": replay,
                "map": "MapA",
                "split": split,
                "team": 1,
                "position": "P8",
                "role": "tech",
                "won": strong_eco,
                "skill": 25.0,
            }
        )
        eco_front = 4200.0 + 100.0 * game_index if strong_front else 1600.0 + 50.0 * game_index
        mil_front = 5500.0 + 200.0 * game_index if strong_front else 900.0 + 50.0 * game_index
        eco_back = 13500.0 + 200.0 * game_index if strong_eco else 7500.0 + 100.0 * game_index
        minute_rows.append(
            {
                "replay": replay,
                "team": 0,
                "minute": 10,
                "unit_value": eco_front + mil_front,
                "eco_value": eco_front,
                "mil_value": mil_front,
                "metal_income": 25.0,
            }
        )
        minute_rows.append(
            {
                "replay": replay,
                "team": 1,
                "minute": 10,
                "unit_value": eco_back,
                "eco_value": eco_back,
                "mil_value": 0.0,
                "metal_income": 40.0,
            }
        )
        # Leave game 4 without minute 15 to test short-game fallback cleanly.
        if game_index != 4:
            minute_rows.append(
                {
                    "replay": replay,
                    "team": 0,
                    "minute": 15,
                    "unit_value": 2.0 * (eco_front + mil_front),
                    "eco_value": 2.0 * eco_front,
                    "mil_value": 2.0 * mil_front,
                    "metal_income": 45.0,
                }
            )
            minute_rows.append(
                {
                    "replay": replay,
                    "team": 1,
                    "minute": 15,
                    "unit_value": 2.0 * eco_back,
                    "eco_value": 2.0 * eco_back,
                    "mil_value": 500.0 if strong_eco else 100.0,
                    "metal_income": 80.0,
                }
            )

    pl.DataFrame(player_rows).with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("team").cast(pl.Int16),
    ).write_parquet(directory / "players.parquet")
    pl.DataFrame(minute_rows).with_columns(
        pl.col("team").cast(pl.Int16),
        pl.col("minute").cast(pl.Int32),
    ).write_parquet(directory / "minutes.parquet")

    unit_rows = [
        {"unit_def": "armck", "bucket": "builders", "tech": 1, "static": False},
        {"unit_def": "armnanotc", "bucket": "builders", "tech": 1, "static": True},
        {"unit_def": "armmex", "bucket": "economy", "tech": 1, "static": True},
        {"unit_def": "armwin", "bucket": "economy", "tech": 1, "static": True},
        {"unit_def": "armgeo", "bucket": "economy", "tech": 1, "static": True},
        {"unit_def": "armageo", "bucket": "economy", "tech": 2, "static": True},
        {"unit_def": "armfus", "bucket": "economy", "tech": 2, "static": True},
        {"unit_def": "armllt", "bucket": "defense", "tech": 1, "static": True},
        {"unit_def": "armvp", "bucket": "factories", "tech": 1, "static": True},
        {"unit_def": "armavp", "bucket": "factories", "tech": 2, "static": True},
        {"unit_def": "armshltx", "bucket": "factories", "tech": 3, "static": True},
        {"unit_def": "armmoho", "bucket": "economy", "tech": 2, "static": True},
        {"unit_def": "armpw", "bucket": "army", "tech": 1, "static": False},
        {"unit_def": "armraz", "bucket": "army", "tech": 3, "static": False},
    ]
    pl.DataFrame(unit_rows).write_parquet(directory / "unit_types.parquet")
    return directory


@pytest.fixture
def rich_samples_dir(tmp_path: Path) -> Path:
    generator = np.random.default_rng(7)
    samples_dir = tmp_path / "samples"
    for split, games in (("train", 3), ("validation", 2)):
        for game in range(games):
            part_dir = samples_dir / split / f"part-{split}-{game:06d}"
            part_dir.mkdir(parents=True)
            arrays = synthetic_part(40, 100 + game, generator)
            arrays["player_slot"] = generator.integers(0, 2, 40).astype(np.int16)
            arrays["orders_what"][:, :3] = generator.integers(0, len(RICH_ANSWERS) - 1, (40, 3))
            arrays["what"] = arrays["orders_what"][:, 0].copy()
            for name, array in arrays.items():
                np.save(part_dir / f"{name}.npy", array)
    manifest = {"built_at": "now", "inputs": _rich_inputs().to_json()}
    (samples_dir / "manifest.json").write_text(json.dumps(manifest))
    return samples_dir


def test_outcome_table_position_normalises_and_falls_back(tmp_path: Path):
    objectives = _write_objectives(tmp_path / "objectives")
    table = outcomes.load_outcome_table(objectives)

    # Winners with strong position-relative stats beat losers with collapsed stats,
    # for both frontline (P1) and backline eco (P8) positions.
    front_win, front_loss, eco_win, eco_loss, short_game, missing = table.lookup(
        np.array([100, 101, 100, 101, 104, 999999], dtype=np.int64),
        np.array([0, 0, 1, 1, 0, 0], dtype=np.int16),
    )
    assert front_win > 1.3 and front_loss < 0.75
    assert eco_win > 1.3 and eco_loss < 0.75
    assert short_game > 1.3  # game 104 lacks minute 15 but still scores from minute 10 + won
    assert missing == pytest.approx(1.0)

    # Training-split mean is normalised to 1.0 and values remain safely bounded.
    train_match_ids = np.repeat(np.arange(100, 106, dtype=np.int64), 2)
    train_slots = np.tile(np.array([0, 1], dtype=np.int16), 6)
    train_weights = table.lookup(train_match_ids, train_slots)
    assert train_weights.mean() == pytest.approx(1.0, abs=1e-5)
    assert (train_weights >= 0.2).all() and (train_weights <= 2.6).all()


def test_action_leverage_weights_prioritise_factories_defences_and_t2(tmp_path: Path):
    objectives = _write_objectives(tmp_path / "objectives")
    unit_types = outcomes.load_unit_types(objectives / "unit_types.parquet")
    answer_weights = outcomes.answer_leverage_weights(
        RICH_ANSWERS, unit_types, extractors=["armmex", "armmoho"]
    )

    index_of = {name: idx for idx, name in enumerate(RICH_ANSWERS)}
    assert answer_weights[index_of["armavp"]] > answer_weights[index_of["armvp"]]
    assert answer_weights[index_of["armshltx"]] == pytest.approx(outcomes.FACTORY_T2_MULTIPLIER)
    assert answer_weights[index_of["armraz"]] == pytest.approx(outcomes.COMBAT_T2_UNIT_MULTIPLIER)
    assert answer_weights[index_of["armllt"]] > answer_weights[index_of["armwin"]]
    assert answer_weights[index_of["armmex"]] == pytest.approx(outcomes.EXTRACTOR_MULTIPLIER)
    assert answer_weights[index_of["armmoho"]] == pytest.approx(outcomes.EXTRACTOR_T2_MULTIPLIER)
    assert answer_weights[index_of["armfus"]] > answer_weights[index_of["armmoho"]]
    assert answer_weights[index_of["armmoho"]] > answer_weights[index_of["armwin"]]
    assert answer_weights[index_of["armmex"]] > answer_weights[index_of["armwin"]]
    assert answer_weights[index_of["armpw"]] > answer_weights[index_of["assist"]]
    assert answer_weights[index_of["armck"]] == pytest.approx(1.0)  # mobile constructors preserved
    assert answer_weights[index_of["armnanotc"]] == pytest.approx(
        outcomes.CONSTRUCTION_TURRET_MULTIPLIER
    )  # static construction turrets downweighted

    factory_kind = samples.BUILDER_KINDS.index("factory")
    tower_kind = samples.BUILDER_KINDS.index("tower")
    none_kind = samples.BUILDER_KINDS.index("none")
    construction_kind = samples.BUILDER_KINDS.index("construction")

    clicked = np.array([1, 0, 1, 1], dtype=np.uint8)
    builder_kind = np.array([factory_kind, tower_kind, none_kind, construction_kind], dtype=np.int8)
    orders_what = np.array(
        [
            [index_of["armpw"], index_of["armck"]],
            [index_of["assist"], -1],
            [index_of["armwin"], -1],
            [index_of["armllt"], index_of["armavp"]],
        ],
        dtype=np.int16,
    )
    raw = outcomes.raw_action_weights(clicked, builder_kind, orders_what, answer_weights)
    assert raw[1, 1] == 0.0  # padded orders are zeroed
    assert raw[0, 0] > raw[1, 0]  # clicked factory fighter >> unclicked tower assist
    assert raw[0, 1] == pytest.approx(outcomes.FACTORY_BUILDER_MULTIPLIER)
    assert raw[0, 0] > 2.0 * raw[0, 1]  # fighters favoured over mobile builders in factories
    assert raw[2, 0] == pytest.approx(outcomes.UNCLICKED_MULTIPLIER)  # builder_kind == "none"
    assert raw[3, 1] > raw[3, 0] > 1.0  # T2 factory > T1 defence > baseline


def test_unclicked_t2_extractors_and_geothermals_are_exempt_while_t1_stays_downweighted(
    tmp_path: Path,
):
    objectives = _write_objectives(tmp_path / "objectives")
    unit_types = outcomes.load_unit_types(objectives / "unit_types.parquet")
    extractors = ["armmex", "armmoho"]
    answer_weights = outcomes.answer_leverage_weights(
        RICH_ANSWERS, unit_types, extractors=extractors
    )
    exempt_mask = outcomes.unclicked_exempt_answer_mask(
        RICH_ANSWERS, unit_types, extractors=extractors
    )
    index_of = {name: idx for idx, name in enumerate(RICH_ANSWERS)}

    construction_kind = samples.BUILDER_KINDS.index("construction")
    none_kind = samples.BUILDER_KINDS.index("none")

    # Row 0: unclicked batch mixing armmoho, armmex, armgeo, armageo, armwin, and assist.
    # Only Tech 2+ extractors and geothermals are exempt; T1 armmex stays downweighted.
    # Row 1: unclicked armmoho with unknown builder ("none") stays downweighted.
    clicked = np.array([0, 0], dtype=np.uint8)
    builder_kind = np.array([construction_kind, none_kind], dtype=np.int8)
    orders_what = np.array(
        [
            [
                index_of["armmoho"],
                index_of["armmex"],
                index_of["armgeo"],
                index_of["armageo"],
                index_of["armwin"],
                index_of["assist"],
            ],
            [index_of["armmoho"], -1, -1, -1, -1, -1],
        ],
        dtype=np.int16,
    )
    raw = outcomes.raw_action_weights(
        clicked,
        builder_kind,
        orders_what,
        answer_weights,
        unclicked_exempt_answers=exempt_mask,
    )
    assert raw[0, 0] == pytest.approx(outcomes.EXTRACTOR_T2_MULTIPLIER)
    assert raw[0, 1] == pytest.approx(outcomes.UNCLICKED_MULTIPLIER * outcomes.EXTRACTOR_MULTIPLIER)
    assert raw[0, 2] == pytest.approx(outcomes.DEFAULT_ANSWER_MULTIPLIER)
    assert raw[0, 3] == pytest.approx(outcomes.T2_STRUCTURE_MULTIPLIER)
    assert raw[0, 4] == pytest.approx(outcomes.UNCLICKED_MULTIPLIER)
    assert raw[0, 5] == pytest.approx(outcomes.UNCLICKED_MULTIPLIER)
    assert raw[1, 0] == pytest.approx(
        outcomes.UNCLICKED_MULTIPLIER * outcomes.EXTRACTOR_T2_MULTIPLIER
    )


def test_t1_factory_multiplier_is_time_gated_while_t2_and_t3_stay_boosted(tmp_path: Path):
    objectives = _write_objectives(tmp_path / "objectives")
    unit_types = outcomes.load_unit_types(objectives / "unit_types.parquet")
    answer_weights = outcomes.answer_leverage_weights(
        RICH_ANSWERS, unit_types, extractors=["armmex", "armmoho"]
    )
    t1_factory_mask = outcomes.t1_factory_answer_mask(RICH_ANSWERS, unit_types)
    index_of = {name: idx for idx, name in enumerate(RICH_ANSWERS)}

    construction_kind = samples.BUILDER_KINDS.index("construction")
    frames = np.array(
        [
            outcomes.FACTORY_T1_BOOST_END_FRAME,  # exactly 15:00 -> boosted
            outcomes.FACTORY_T1_BOOST_END_FRAME + 1,  # 15:00 + 1 frame -> baseline
            outcomes.FACTORY_T1_LATE_START_FRAME,  # exactly 20:00 -> baseline
            outcomes.FACTORY_T1_LATE_START_FRAME + 1,  # >20:00 -> downweighted
        ],
        dtype=np.int32,
    )
    clicked = np.ones(len(frames), dtype=np.uint8)
    builder_kind = np.full(len(frames), construction_kind, dtype=np.int8)
    # Each row compares T1 factory (armvp), T2 factory (armavp), and T3 gantry (armshltx).
    orders_what = np.tile(
        np.array([index_of["armvp"], index_of["armavp"], index_of["armshltx"]], dtype=np.int16),
        (len(frames), 1),
    )
    raw = outcomes.raw_action_weights(
        clicked,
        builder_kind,
        orders_what,
        answer_weights,
        frame=frames,
        t1_factory_answers=t1_factory_mask,
    )
    assert raw[0, 0] == pytest.approx(outcomes.FACTORY_T1_MULTIPLIER)
    assert raw[1, 0] == pytest.approx(outcomes.DEFAULT_ANSWER_MULTIPLIER)
    assert raw[2, 0] == pytest.approx(outcomes.DEFAULT_ANSWER_MULTIPLIER)
    assert raw[3, 0] == pytest.approx(outcomes.FACTORY_T1_LATE_MULTIPLIER)
    # T2 factories and T3 gantries keep full FACTORY_T2_MULTIPLIER at every minute.
    np.testing.assert_allclose(raw[:, 1], outcomes.FACTORY_T2_MULTIPLIER)
    np.testing.assert_allclose(raw[:, 2], outcomes.FACTORY_T2_MULTIPLIER)


def test_outcome_table_scores_minute_20_and_late_minutes_when_present(tmp_path: Path):
    directory = tmp_path / "late_objectives"
    directory.mkdir()
    # Two teams on the same (map, position) with identical minute 10/15 values and won=True:
    # team 0 scales strongly at minutes 20/25/30; team 1 stalls after minute 15.
    players = []
    minutes_rows = []
    for idx in range(6):
        replay = f"late_{idx}"
        scaled = idx % 2 == 0
        players.append(
            {
                "match_id": 500 + idx,
                "replay": replay,
                "map": "MapA",
                "split": "train",
                "team": 0,
                "position": "P1",
                "won": True,
            }
        )
        for minute, eco, mil in (
            (10, 3000.0, 2000.0),
            (15, 6000.0, 4000.0),
            (20, 18000.0 if scaled else 7000.0, 12000.0 if scaled else 4500.0),
            (25, 36000.0 if scaled else 8000.0, 22000.0 if scaled else 5000.0),
            (30, 60000.0 if scaled else 9000.0, 35000.0 if scaled else 5500.0),
        ):
            # Game 504 ends before minute 20 to verify short-game fallback.
            if idx == 4 and minute >= 20:
                continue
            minutes_rows.append(
                {
                    "replay": replay,
                    "team": 0,
                    "minute": minute,
                    "eco_value": eco,
                    "mil_value": mil,
                }
            )
    pl.DataFrame(players).with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("team").cast(pl.Int16),
    ).write_parquet(directory / "players.parquet")
    full_minutes = pl.DataFrame(minutes_rows).with_columns(
        pl.col("team").cast(pl.Int16),
        pl.col("minute").cast(pl.Int32),
    )

    # 1. Existing 20-minute table (minutes 10, 15, 20): minute 20 separates scaler vs staller.
    full_minutes.filter(pl.col("minute") <= 20).write_parquet(directory / "minutes.parquet")
    table_20 = outcomes.load_outcome_table(directory)
    scaler_20, staller_20, short_20 = table_20.lookup(
        np.array([500, 501, 504], dtype=np.int64),
        np.array([0, 0, 0], dtype=np.int16),
    )
    assert scaler_20 > staller_20 * 1.15
    assert np.isfinite(short_20) and short_20 > 0.0

    # 2. Extended 30-minute table (minutes 10, 15, 20, 25, 30): late scaling separates even more.
    full_minutes.write_parquet(directory / "minutes.parquet")
    table_30 = outcomes.load_outcome_table(directory)
    scaler_30, staller_30 = table_30.lookup(
        np.array([500, 501], dtype=np.int64),
        np.array([0, 0], dtype=np.int16),
    )
    assert scaler_30 > staller_30 * 1.35

    # 3. Table with no matching OUTCOME_MINUTES still scores cleanly from won alone.
    full_minutes.filter(pl.col("minute") == 5).write_parquet(directory / "minutes.parquet")
    table_empty = outcomes.load_outcome_table(directory)
    empty_weights = table_empty.lookup(
        np.array([500, 501], dtype=np.int64),
        np.array([0, 0], dtype=np.int16),
    )
    np.testing.assert_allclose(empty_weights, 1.0, atol=1e-5)


def test_sample_weighter_calibrates_and_streams_through_pinned_pool(
    rich_samples_dir: Path, tmp_path: Path
):
    objectives = _write_objectives(tmp_path / "objectives")
    manifest = json.loads((rich_samples_dir / "manifest.json").read_text())
    train_parts = training.parts_of(rich_samples_dir, "train")
    weighter = outcomes.SampleWeighter(
        manifest,
        use_outcome_weights=True,
        use_action_weights=True,
        objectives_path=objectives,
        train_parts=train_parts,
    )

    names = training.array_names(use_entities=False, use_strategy=False)
    pool = training.PinnedBatchPool(slots=3, pin=False)
    all_weights = []
    all_valid = []
    for batch in training.batches(
        train_parts,
        names,
        size=32,
        generator=np.random.default_rng(0),
        parts_at_once=2,
        shuffle=False,
        pool=pool,
        weighter=weighter,
    ):
        assert "order_weights" in batch
        # Temporary metadata arrays used to compute weights should not stay in model batches.
        assert "match_id" not in batch and "clicked" not in batch and "frame" not in batch
        all_weights.append(batch["order_weights"].clone())
        all_valid.append(batch["orders_what"] >= 0)

    weights_tensor = torch.cat(all_weights, dim=0)
    valid_tensor = torch.cat(all_valid, dim=0)
    assert weights_tensor[~valid_tensor].abs().max().item() == 0.0
    assert weights_tensor[valid_tensor].mean().item() == pytest.approx(1.0, abs=1e-4)


def _steps(rows: list[tuple[int, int, int, int, str]]) -> dict[str, np.ndarray]:
    match_id, slot, step, frame, kind = zip(*rows, strict=True)
    return {
        "match_id": np.array(match_id, np.int64),
        "player_slot": np.array(slot, np.int16),
        "step_idx": np.array(step, np.int32),
        "frame": np.array(frame, np.int32),
        "builder_kind": np.array([samples.BUILDER_KINDS.index(name) for name in kind], np.int8),
    }


def test_the_first_batch_is_what_the_commander_got_in_the_first_frame():
    group = _steps(
        [
            (7, 1, 0, 40, "commander"),
            (7, 1, 1, 40, "commander"),  # a later order of the same batch
            (7, 1, 2, 90, "commander"),
            (7, 0, 0, 90, "commander"),  # another player starts later
            (7, 0, 1, 90, "factory"),
            (8, 0, 1, 90, "commander"),  # a game whose first step is not here
        ]
    )
    assert outcomes.first_batch_steps(group).tolist() == [True, True, False, True, False, False]


def test_the_first_batch_weighs_one_and_the_rest_keeps_a_mean_of_one(
    rich_samples_dir: Path, tmp_path: Path
):
    objectives = _write_objectives(tmp_path / "objectives")
    manifest = json.loads((rich_samples_dir / "manifest.json").read_text())
    parts = training.parts_of(rich_samples_dir, "train")
    for part in parts:
        kinds = np.load(part / "builder_kind.npy")
        kinds[0] = samples.BUILDER_KINDS.index("commander")
        np.save(part / "builder_kind.npy", kinds)
    weighter = outcomes.SampleWeighter(
        manifest,
        use_outcome_weights=True,
        use_action_weights=True,
        objectives_path=objectives,
        train_parts=parts,
    )
    group = training.load_parts(parts, ["orders_what", *weighter.required_arrays()])
    weights = weighter(group)
    first = outcomes.first_batch_steps(group)
    valid = group["orders_what"] >= 0
    assert first.sum() == len(parts)
    assert (weights[first] == valid[first]).all()
    assert np.unique(weights[~first][valid[~first]]).size > 5
    assert weights[~first][valid[~first]].mean() == pytest.approx(1.0, abs=1e-4)


def test_what_the_first_batch_holds_does_not_change_later_weights(
    rich_samples_dir: Path, tmp_path: Path
):
    objectives = _write_objectives(tmp_path / "objectives")
    manifest = json.loads((rich_samples_dir / "manifest.json").read_text())
    parts = training.parts_of(rich_samples_dir, "train")

    def later_weights(first_answer: str) -> np.ndarray:
        for part in parts:
            changed = {name: np.load(part / f"{name}.npy") for name in ("builder_kind", "clicked")}
            changed["orders_what"] = np.load(part / "orders_what.npy")
            changed["builder_kind"][0] = samples.BUILDER_KINDS.index("commander")
            changed["clicked"][0] = 1
            changed["orders_what"][0, :] = RICH_ANSWERS.index(first_answer)
            for name, array in changed.items():
                np.save(part / f"{name}.npy", array)
        weighter = outcomes.SampleWeighter(
            manifest,
            use_outcome_weights=True,
            use_action_weights=True,
            objectives_path=objectives,
            train_parts=parts,
        )
        group = training.load_parts(parts, ["orders_what", *weighter.required_arrays()])
        return weighter(group)[~outcomes.first_batch_steps(group)]

    np.testing.assert_array_equal(later_weights("armwin"), later_weights("armshltx"))


def test_weighted_cross_entropy_and_bce_match_reference():
    torch.manual_seed(0)
    logits = torch.randn(3, 4, 5, requires_grad=True)
    labels = torch.tensor([[1, 2, -1, -1], [0, 4, 3, -1], [-1, -1, -1, -1]])
    where = labels >= 0
    weights = torch.tensor([[2.0, 0.5, 9.0, 0.0], [1.5, 0.25, 3.0, 5.0], [1.0, 1.0, 1.0, 1.0]])

    loss, count, weight = training._cross_entropy(logits, labels, where, weights)
    assert int(count.item()) == int(where.sum())
    per_item = torch.nn.functional.cross_entropy(logits[where], labels[where], reduction="none")
    w_valid = weights[where]
    ref = (per_item * w_valid).sum() / w_valid.sum()
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(weight, w_valid.sum())

    (grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
    (ref_grad,) = torch.autograd.grad(ref, logits)
    torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-8)

    # Constant weight 1.0 matches unweighted path identically.
    ones = torch.ones_like(weights)
    unweighted, _, _ = training._cross_entropy(logits, labels, where)
    ones_loss, _, _ = training._cross_entropy(logits, labels, where, ones)
    torch.testing.assert_close(ones_loss, unweighted, rtol=1e-5, atol=1e-8)

    # Empty mask yields 0 loss and 0 gradient.
    empty = torch.zeros_like(where)
    empty_loss, empty_count, _ = training._cross_entropy(logits, labels, empty, weights)
    assert empty_loss.item() == 0.0 and int(empty_count.item()) == 0
    (empty_grad,) = torch.autograd.grad(empty_loss, logits)
    assert torch.equal(empty_grad, torch.zeros_like(logits))

    # Weighted binary cross entropy.
    stop_logits = torch.randn(3, 4, requires_grad=True)
    stop_labels = torch.randint(0, 2, (3, 4)).float()
    bce, bce_count, _ = training._binary_cross_entropy(stop_logits, stop_labels, where, weights)
    assert int(bce_count.item()) == int(where.sum())
    per_bce = torch.nn.functional.binary_cross_entropy_with_logits(
        stop_logits[where], stop_labels[where], reduction="none"
    )
    ref_bce = (per_bce * w_valid).sum() / w_valid.sum()
    torch.testing.assert_close(bce, ref_bce, rtol=1e-5, atol=1e-8)


def test_kl_divergence_and_combine_losses():
    torch.manual_seed(1)
    anchor_logits = torch.randn(2, 3, 6)
    current_logits = anchor_logits.clone().detach().requires_grad_(True)
    allowed = torch.tensor(
        [
            [[True, True, False, True, False, False]] * 3,
            [[False, True, True, True, True, False]] * 3,
        ]
    )
    where = torch.tensor([[True, True, False], [True, False, False]])

    # Identical logits give exactly 0 KL even with huge garbage in masked-out slots.
    noisy_current = current_logits.clone()
    noisy_current[~allowed] = 1e6
    zero_kl, count, _ = training._kl_divergence(noisy_current, anchor_logits, allowed, where)
    assert int(count.item()) == 3
    assert zero_kl.item() == pytest.approx(0.0, abs=1e-6)

    # Shifted logits give positive finite KL matching explicit forward KL over allowed slots.
    shifted = (anchor_logits + 0.5 * torch.randn_like(anchor_logits)).requires_grad_(True)
    kl, _, _ = training._kl_divergence(shifted, anchor_logits, allowed, where)
    assert torch.isfinite(kl) and kl.item() > 0.0
    (grad,) = torch.autograd.grad(kl, shifted)
    assert torch.isfinite(grad).all()
    assert torch.equal(grad[~where], torch.zeros_like(grad[~where]))

    found = {
        "what": training.HeadLoss(torch.tensor(2.0), torch.tensor(100), torch.tensor(100.0)),
        "spot": training.HeadLoss(torch.tensor(4.0), torch.tensor(4), torch.tensor(4.0)),
        "kl": training.HeadLoss(torch.tensor(0.5), torch.tensor(100), torch.tensor(100.0)),
    }
    combined = training.combine_losses(found, weighting="sqrt", kl_weight=0.2)
    assert torch.isclose(combined, torch.tensor(2.0 + 4.0 * 0.2 + 0.2 * 0.5))


def test_init_from_validation_and_kl_finetuning(rich_samples_dir: Path, tmp_path: Path):
    objectives = _write_objectives(tmp_path / "objectives")
    models_out = tmp_path / "models"

    # Default Config.to_json keeps backward compatibility by omitting new default fields.
    default_json = training.Config().to_json()
    for field in ("init_from", "kl_weight", "outcome_weights", "action_weights", "objectives_dir"):
        assert field not in default_json

    base_config = training.Config(
        name="base",
        epochs=1,
        batch=32,
        warmup_steps=1,
        use_entities=False,
        use_strategy=False,
        seed=0,
    )
    base_path = training.train(rich_samples_dir, models_out, base_config, log=lambda _: None)
    base_doc = torch.load(base_path, weights_only=False)

    # Validation errors on invalid flags or incompatible checkpoint shapes.
    with pytest.raises(ValueError, match="requires init_from"):
        training.train(
            rich_samples_dir,
            models_out,
            training.Config(name="bad1", kl_weight=0.1),
            log=lambda _: None,
        )
    with pytest.raises(ValueError, match="non-negative"):
        training.train(
            rich_samples_dir,
            models_out,
            training.Config(name="bad2", init_from=str(base_path), kl_weight=-0.1),
            log=lambda _: None,
        )
    with pytest.raises(ValueError, match="shape does not match"):
        training.train(
            rich_samples_dir,
            models_out,
            training.Config(
                name="bad3",
                init_from=str(base_path),
                use_entities=True,  # base was trained with use_entities=False
                use_strategy=False,
            ),
            log=lambda _: None,
        )

    # Fine-tune with outcome weights, action weights, and strong vs zero KL anchor.
    finetune_zero_kl = training.Config(
        name="ft_zero_kl",
        epochs=2,
        batch=32,
        learning_rate=5e-3,
        warmup_steps=1,
        use_entities=False,
        use_strategy=False,
        loss_weighting="sqrt",
        init_from=str(base_path),
        kl_weight=0.0,
        outcome_weights=True,
        action_weights=True,
        objectives_dir=str(objectives),
        seed=1,
    )
    finetune_strong_kl = training.Config(
        name="ft_strong_kl",
        epochs=2,
        batch=32,
        learning_rate=5e-3,
        warmup_steps=1,
        use_entities=False,
        use_strategy=False,
        loss_weighting="sqrt",
        init_from=str(base_path),
        kl_weight=5.0,
        outcome_weights=True,
        action_weights=True,
        objectives_dir=str(objectives),
        seed=1,
    )
    zero_path = training.train(rich_samples_dir, models_out, finetune_zero_kl, log=lambda _: None)
    strong_path = training.train(
        rich_samples_dir, models_out, finetune_strong_kl, log=lambda _: None
    )

    zero_doc = torch.load(zero_path, weights_only=False)
    strong_doc = torch.load(strong_path, weights_only=False)

    # Normalisation buffers from --init-from are preserved verbatim.
    assert torch.equal(strong_doc["state"]["numeric_mean"], base_doc["state"]["numeric_mean"])
    assert torch.equal(strong_doc["state"]["numeric_scale"], base_doc["state"]["numeric_scale"])

    # Validation history logs finite KL without counting it inside validation["total"].
    val = strong_doc["training"]["history"][-1]["validation"]
    assert "kl" in val and np.isfinite(val["kl"]) and val["kl"] >= 0.0
    head_sum = sum(v for k, v in val.items() if k not in ("total", "kl"))
    assert val["total"] == pytest.approx(head_sum, abs=1e-6)

    # Strong KL keeps the fine-tuned model closer to the base checkpoint than zero KL.
    base_what_w = base_doc["state"]["what.weight"]
    drift_zero = (zero_doc["state"]["what.weight"] - base_what_w).norm().item()
    drift_strong = (strong_doc["state"]["what.weight"] - base_what_w).norm().item()
    assert drift_strong < drift_zero


def test_command_parses_finetune_flags():
    import argparse

    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    args = parser.parse_args(
        [
            "train",
            "--init-from",
            "/tmp/base.pt",
            "--kl-weight",
            "0.1",
            "--outcome-weights",
            "--action-weights",
            "--objectives-dir",
            "/tmp/objectives",
        ]
    )
    assert args.init_from == Path("/tmp/base.pt")
    assert args.kl_weight == pytest.approx(0.1)
    assert args.outcome_weights is True
    assert args.action_weights is True
    assert args.objectives_dir == Path("/tmp/objectives")
