import numpy as np

from reason8.bot import events, model_inputs, policy_inputs
from reason8.policy import export


def test_logged_stops_are_computed_again(tmp_path):
    model, inputs = export.synthetic_model()
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    header = export.read_header(path)
    inputs_text = "time_s=12.5; metal=300; faction=Armada; builder_kind=commander"
    entities_text = (
        "100 100; units 7:0:0:-1:0:0:100:100:15:15 9:1:2:-1:300:0:255:100:0:3; "
        "features 40:-50:0:12.5:0:-1; spots 0:900:0:9.01562:1"
    )
    arrays = policy_inputs.decision_arrays(
        model_inputs.parse_inputs(inputs_text), policy_inputs.parse_entities(entities_text), header
    )
    arrays["orders_what"][0, 0] = 2
    arrays["orders_dx"][0, 0] = 64
    arrays["orders_has_place"][0, 0] = 1
    logits = export.OnnxPolicy.load(path).stop_logits(arrays)
    first, second = 1.0 / (1.0 + np.exp(-logits[:2]))
    names = inputs["answers"]
    lines = [
        f"frame 31: armcom 7 commander: inputs {inputs_text}",
        f"frame 31: armcom 7 commander: entities at {entities_text}",
        f"frame 31: armcom 7 commander: order 2 of the batch follows {names[2]} at 64 0 "
        f"(placed), whose stop is {first:.4f}",
        f"frame 31: armcom 7 commander: order 3 of the batch follows {names[0]} at 0 0 "
        f"(no place), whose stop is 0.9999; the batch ends",
    ]
    found = policy_inputs.compare_stops(lines, path)
    assert found["orders"] == 2 and found["by_order"] == {1: 1, 2: 1}
    # the first is the one computed here, the second a stop the policy does not give
    assert np.isclose(found["largest_difference"], abs(0.9999 - float(second)), atol=1e-4)
    assert found["within_0.001"] == 0.5


def test_logged_answers_about_a_queue_are_computed_again():
    path = export.FACTORY_VECTORS.with_name("policy_factory_vectors.r8onnx")
    policy = export.OnnxPolicy.load(path)
    names = policy.header["inputs"]["answers"]
    logged_inputs = {"time_s": 12.5, "metal": 300, "faction": "Armada", "builder_kind": "factory"}
    entities = {
        "centre": [100, 100],
        "units": [[7, 0, 0, -1, 0, 0, 100, 100, 15, 15], [9, 1, 2, -1, 300, 0, 255, 100, 0, 3]],
        "features": [[40, -50, 0, 12.5, 0, -1]],
        "spots": [[0, 900, 0, 9.01562, 1]],
    }

    def record(kind, frame, **fields):
        return events.make(kind, team=0, frame=frame, unit=7, **fields)

    place = {"x": 100, "z": 100}
    drawn = {"running": True, "replaces": False, "taken_out": 0, "repeat": True, "was_repeat": True}

    def look(frame, change, replace, repeat, answers):
        return [
            record("factory_check", frame, p=change, changes=True, **place),
            record("inputs", frame, inputs=logged_inputs),
            record("entities", frame, **entities),
            record(
                "factory_queue",
                frame,
                answers=answers,
                p_replace=replace,
                p_repeat=repeat,
                **drawn,
            ),
        ]

    arrays = policy_inputs.decision_arrays(
        events.numbers(logged_inputs),
        policy_inputs.entities_of(record("entities", 1, **entities)),
        policy.header,
    )
    orders = [{"answer": answer, "dx": 0, "dz": 0, "has_place": False} for answer in (4, 3)]
    first, last = policy.evaluate_decision(arrays, orders)
    change = _probability(policy.encode(arrays)["change"])
    replace, repeat = _probability(last["replace"]), _probability(last["repeat"])
    assert abs(_probability(first["repeat"]) - repeat) > 1e-3  # the last order's is another
    given = [names[4], names[3]]
    found = policy_inputs.compare_queue_answers(
        [
            *look(31, change, replace, repeat, given),
            *look(931, change + 0.1, replace, repeat, given[:1]),
            # without inputs: left out
            # without inputs: left out
            record("factory_check", 1831, p=0.5, changes=False, **place),
        ],
        path,
    )
    assert {answer: row["looks"] for answer, row in found.items()} == {
        "change": 2,
        "replace": 2,
        "repeat": 2,
    }
    assert np.isclose(found["change"]["largest_difference"], 0.1, atol=1e-4)
    # the second look's answers are those of its only order, not of the first look's last one
    assert {answer: row["within_0.001"] for answer, row in found.items()} == {
        "change": 0.5,
        "replace": 1.0,  # next to 0 for either order of this policy
        "repeat": 0.5,
    }


def _probability(logit):
    return float(1.0 / (1.0 + np.exp(-np.asarray(logit).reshape(-1)[0])))
