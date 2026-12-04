"""Tests for telling the outcome of a fight from the state and the answer
(`reason8.army.outcome_scores`)."""

import numpy as np
import pytest

from reason8.analysis import unit_classes as classes
from reason8.army import outcome_scores, samples

INPUTS = {
    "numeric": [*samples.ECONOMY, "own_done_tank", "own_building_tank", *samples.BUILD_POWER]
    + ["skill"],
    "categorical": {name: ["a", "b"] for name in samples.CATEGORICAL},
    "unit_types": ["tank", "scout", "tower"],
    "type_class": [
        classes.CLASSES.index(classes.ASSAULT),
        classes.CLASSES.index(classes.SCOUT),
        classes.CLASSES.index(classes.DEFENCE),
    ],
}
#: The metal of each type, then of a radar blip and of a type beyond them.
METAL = np.array([200.0, 20.0, 90.0, 0.0, 0.0], np.float32)


def write_part(path):
    """A chunk of two moments: the player sends two tanks 500 from the threat and pulls a
    scout back, then does nothing."""
    entities = {
        group: {name: np.zeros(0, kind) for name, kind in fields.items()}
        for group, fields in samples.FIELDS.items()
    }
    entities["army"] = {
        name: np.zeros(3, kind) for name, kind in samples.FIELDS["army"].items()
    } | {
        "unit_id": np.array([11, 12, 13], np.int32),
        "type": np.array([0, 0, 1], np.int16),
        "dx": np.array([300, 400, 2000], np.int16),
        "health": np.array([100, 50, samples.HEALTH_UNKNOWN], np.uint8),
        "order": np.array([0, -1, -1], np.int8),
    }
    entities["enemies"] = {
        name: np.zeros(2, kind) for name, kind in samples.FIELDS["enemies"].items()
    } | {
        "type": np.array([2, 3], np.int16),
        "dz": np.array([600, 1500], np.int16),
        "flags": np.array([samples.IN_SIGHT, samples.MOVES], np.uint8),
    }
    entities["threats"] = {
        name: np.zeros(1, kind) for name, kind in samples.FIELDS["threats"].items()
    } | {"kinds": np.array([0b1100], np.uint8)}
    writer = samples.Writer()
    fixed = {
        "match_id": 7,
        "player_slot": 2,
        "frame": 3 * outcome_scores.MINUTE,
        "base_dx": 3000,
        "base_dz": 4000,
        "vector_index": -1,
        "vector_age": 0.0,
    }
    moment = {"threats_open": 1, "since_last_moment_s": 5.0}
    answers = [
        {"answer": "send", "threat_number": 0, "unit_ids": [11, 12], "command": "FIGHT"}
        | {"point_x": 300.0, "point_z": 400.0},
        {"answer": "pull_back", "threat_number": 0, "unit_ids": [13], "command": "MOVE"}
        | {"point_x": None, "point_z": None},
    ]
    samples.moment_samples(
        writer, entities, moment, answers, (0.0, 0.0), fixed | {"decision_index": 0}
    )
    samples.moment_samples(writer, entities, moment, [], (0.0, 0.0), fixed | {"decision_index": 1})
    arrays = writer.arrays(samples.MOMENT_TYPES)
    arrays["vectors_numeric"] = np.zeros((1, len(INPUTS["numeric"])), np.float16)
    arrays["vectors_categorical"] = np.zeros((1, len(samples.CATEGORICAL)), np.int16)
    path.mkdir()
    for name, array in arrays.items():
        np.save(path / f"{name}.npy", array)
    return path


def test_the_state_is_summed_up_per_sample(tmp_path):
    names, state = outcome_scores.state_features(write_part(tmp_path / "part"), INPUTS, METAL)
    first = dict(zip(names, state[0].tolist(), strict=True))
    assert state.shape[0] == 4  # three samples of the first moment, one of the second
    assert first["minute"] == 3.0 and first["base_distance"] == 5000.0
    assert first["army_units"] == 3 and first["army_metal"] == 420.0
    assert first["army_near"] == 2 and first["army_metal_near"] == 400.0
    assert first["army_health"] == 75.0 and first["army_nearest"] == 300.0
    assert first["army_assault"] == 2 and first["army_scout"] == 1
    assert first["army_ordered"] == 1
    assert first["enemies_units"] == 2 and first["enemies_metal"] == 90.0
    assert first["enemies_in_sight"] == 1 and first["enemies_moving"] == 1
    assert first["enemies_defence"] == 1 and first["enemies_near"] == 1
    assert first["any_threat_economy"] == 1 and first["threat_front"] == 1
    assert first["any_threat_sighted"] == 0
    # no hurt units, no allies and no team vector: none, not zero
    assert first["hurt_units"] == 0 and np.isnan(first["hurt_nearest"])
    assert np.isnan(first["allies_distance"]) and np.isnan(first["metal_income"])


def test_the_answer_is_the_moments_gestures(tmp_path):
    answer, firsts = outcome_scores.answer_features(write_part(tmp_path / "part"), METAL)
    assert firsts.tolist() == [0, 3]
    found = dict(zip(outcome_scores.ANSWER_FEATURES, answer[0].tolist(), strict=True))
    assert found["first_send"] == 1 and found["first_none"] == 0
    assert found["gestures"] == 2 and found["sends"] == 1 and found["pull_backs"] == 1
    assert found["units"] == 3 and found["metal"] == 420.0 and found["share_of_army"] == 1.0
    assert found["sent_metal"] == 400.0 and found["pulled_metal"] == 20.0
    assert found["first_place_distance"] == 500.0 and found["first_attack_move"] == 1
    assert found["first_units_distance"] == 350.0
    nothing = dict(zip(outcome_scores.ANSWER_FEATURES, answer[1].tolist(), strict=True))
    assert nothing["first_none"] == 1 and nothing["gestures"] == 0 and nothing["units"] == 0
    assert np.isnan(nothing["first_place_distance"])


def test_explained_variance_and_its_gain():
    truth = np.array([0.0, 1.0, 2.0, 3.0])
    mean = np.full(4, 1.5)
    assert outcome_scores.explained(truth, truth) == 1.0
    assert outcome_scores.explained(truth, mean) == 0.0
    games = np.array([1, 1, 2, 2])
    gain, low, high = outcome_scores.explained_gain(games, truth, mean, truth, 50)
    assert gain == pytest.approx(1.0) and low == pytest.approx(1.0) and high == pytest.approx(1.0)


def test_auc_counts_ties_half_and_weighs_rows():
    truth = np.array([False, False, True, True])
    assert outcome_scores.auc(truth, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert outcome_scores.auc(truth, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    score = np.array([0.1, 0.4, 0.3, 0.5])
    assert outcome_scores.auc(truth, score) == 0.75
    # without the second row nothing is out of order
    assert outcome_scores.auc(truth, score, np.array([1.0, 0.0, 1.0, 1.0])) == 1.0


def test_strata_hold_about_as_many_rows_each():
    stratum = outcome_scores.strata_of(np.arange(100.0), 4)
    assert np.bincount(stratum).tolist() == [25, 25, 25, 25]


def test_moments_are_compared_within_their_stratum():
    # answered moments lie mostly in the stratum where fights go well anyway
    stratum = np.repeat([0, 1], 100)
    treated = np.r_[np.arange(100) < 10, np.arange(100) < 90]
    value = np.where(stratum == 1, 1.0, 0.0)
    games = np.tile(np.arange(10), 20)
    whole = outcome_scores.matched(games, np.zeros(200, np.int64), treated, ~treated, value, 50)
    alike = outcome_scores.matched(games, stratum, treated, ~treated, value, 50)
    assert whole[0] == pytest.approx(0.9 - 0.1)
    assert alike[0] == pytest.approx(0.0) and alike[3] == 1.0
    # a stratum with no moment left alone cannot be compared
    alone = ~treated & (stratum == 0)
    assert outcome_scores.matched(games, stratum, treated, alone, value, 50)[3] == pytest.approx(
        0.1
    )
