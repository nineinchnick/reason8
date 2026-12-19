import numpy as np

from reason8.policy import draws, samples

ANSWERS = ["armmex", "armlab", "armwin", "assist", "armpw"]
KINDS = draws.answer_kinds(ANSWERS, ["armmex"])


def test_answer_kinds():
    assert KINDS.tolist() == ["extractor", "factory", "energy", "job", "other"]


def test_a_share_of_the_top_leaves_out_the_outlier():
    # the commander's first order of a real game: an extractor 0.74, a bot lab 0.22
    probabilities = np.array([[0.74, 0.22, 0.04, 0.0, 0.0]])
    rules = draws.rules(probabilities)
    assert rules["5%"][0].tolist() == [True, True, False, False, False]
    assert rules["5% and 0.50 of the top"][0].tolist() == [True, False, False, False, False]
    assert rules["the most likely"][0].tolist() == [True, False, False, False, False]
    # top-p 0.8 keeps the answers until 0.8 is reached, the one that reaches it included
    assert rules["5% and top-p 0.8"][0].tolist() == [True, True, False, False, False]


def test_measures_of_a_rule():
    probabilities = np.array([[0.6, 0.4, 0.0, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0, 0.0]])
    truth = np.array([0, 1])
    loose = draws.measures(probabilities, probabilities >= 0.05, truth)
    assert loose["agree"] == 0.5  # (0.6 + 0.4) / 2
    assert loose["covered"] == 1.0
    assert loose["outlier"] == 0.0  # 0.4 is at least half of 0.6
    assert loose["answers"] == 2.0
    tight = draws.measures(probabilities, probabilities >= 0.6, truth)
    assert tight["agree"] == 0.5 and tight["covered"] == 0.5 and tight["answers"] == 1.0


def test_none_kept_falls_back_to_the_most_likely():
    probabilities = np.array([[0.05, 0.09, 0.06, 0.8, 0.0]]) / 1.0
    chances = draws.drawn(probabilities, np.zeros_like(probabilities, bool))
    assert chances[0].tolist() == [0, 0, 0, 1, 0]


def meta_of(players, steps, frames, what):
    return {
        "match_id": np.array([1] * len(players)),
        "player_slot": np.array(players),
        "step_idx": np.array(steps),
        "frame": np.array(frames),
        "what": np.array(what),
        "builder_kind": np.zeros(len(players), np.int8),
    }


def test_the_opening_ends_with_a_factory_and_the_extractors():
    meta = meta_of([0, 0, 0, 0, 1], [0, 1, 2, 3, 0], [0, 30, 60, 90, 0], [0, 0, 1, 2, 0])
    orders = np.array(
        [
            [0, 0, -1],  # two extractors in one batch
            [0, -1, -1],
            [1, -1, -1],  # the factory: the opening is in place after this step
            [2, -1, -1],
            [0, -1, -1],
        ]
    )
    assert draws.in_opening(meta, orders, KINDS, 3).tolist() == [True, True, True, False, True]
    times = draws.opening_times(meta, orders, KINDS, extractors=(3,))
    assert times["players"] == 2
    assert times["factory and 3 extractors"]["never"] == 0.5
    assert times["factory and 3 extractors"]["p50"] == round(60 / 1800, 2)


def test_decision_index_counts_each_players_steps():
    meta = meta_of([0, 1, 0, 1, 0], [5, 2, 1, 7, 9], [0] * 5, [0] * 5)
    assert draws.decision_index(meta, np.arange(5)).tolist() == [1, 0, 0, 1, 2]


def test_compare_reports_every_rule():
    meta = meta_of([0, 0, 1], [0, 1, 0], [0, 40, 0], [0, 1, 0])
    probabilities = np.array(
        [[0.74, 0.22, 0.04, 0, 0], [0.3, 0.5, 0.2, 0, 0], [0.9, 0.1, 0, 0, 0]], float
    )
    orders = np.array([[0, -1], [1, -1], [0, -1]])
    found = draws.compare(probabilities, meta, orders, KINDS)
    assert found["steps"] == 3
    first = found["commander_decisions"][1]
    assert first["players"]["extractor"] == 1.0
    assert first["rules"]["5% and 0.50 of the top"]["kinds"]["factory"] == 0.0
    assert first["rules"]["5%"]["kinds"]["factory"] > 0.0


def test_every_job_on_a_target_is_a_job():
    kinds = draws.answer_kinds(
        [samples.RECLAIM_UNIT_ANSWER, "reclaim", "repair", "resurrect", samples.STAY_IDLE], []
    )
    assert kinds.tolist() == ["job", "job", "job", "job", "other"]
