import json
from dataclasses import replace

import numpy as np
import onnx
import pytest

from reason8.policy import export, network, samples


def test_vectors_hold_for_their_file():
    assert export.check_vectors(export.VECTORS)


@pytest.mark.parametrize(
    ("attention", "skill_quantiles"),
    [(False, {"0.9": 45.5}), (True, {})],
    ids=["plain", "attention"],
)
def test_file_evaluates_to_the_same_logits(tmp_path, attention, skill_quantiles):
    model, inputs = export.synthetic_model(seed=3, attention=attention)
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": skill_quantiles})
    policy = export.OnnxPolicy.load(path)
    batch = export.synthetic_batch(inputs, 3, seed=4)
    expected = export.decision_vectors(model, batch, orders=2)
    for sample, written in enumerate(expected):
        got = policy.evaluate_decision(
            {name: batch[name][sample : sample + 1] for name in export.SAMPLE_ARRAYS},
            written["orders"],
        )
        for expected_order, actual_order in zip(written["orders"], got, strict=True):
            heads = [*export.VECTOR_HEADS, *(export.AREA_OUTPUTS if attention else ())]
            assert set(heads) <= set(actual_order)
            for head in heads:
                np.testing.assert_allclose(
                    actual_order[head],
                    expected_order[head],
                    rtol=1e-3,
                    atol=1e-3,
                    equal_nan=False,
                    err_msg=head,
                )
        if attention:
            leave = policy.encode(
                {name: batch[name][sample : sample + 1] for name in export.SAMPLE_ARRAYS}
            )[export.LEAVE_OUTPUT]
            np.testing.assert_allclose(leave, written[export.LEAVE_OUTPUT], rtol=1e-3, atol=1e-3)
        else:
            assert export.LEAVE_OUTPUT not in written


def test_header_names_the_inputs(tmp_path):
    model, inputs = export.synthetic_model()
    path = tmp_path / "policy.r8onnx"
    size = export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    data = path.read_bytes()
    assert size == len(data)
    assert data[:8] == export.MAGIC
    length = int.from_bytes(data[8:12], "little")
    header = json.loads(data[12 : 12 + length])
    assert header["format"] == export.FORMAT_2  # a policy trained without looks
    assert header["inputs"]["answers"] == inputs["answers"]
    assert set(header["models"]) == {"encode", "order", "heads", "cell"}
    payload = data[12 + length :]
    assert len(payload) == header["model_bytes"]
    native_example = export.VECTORS.with_suffix(export.SUFFIX).read_bytes()
    assert _encoder_inputs(data) == _encoder_inputs(native_example)
    for meta in header["models"].values():
        proto = onnx.load_from_string(payload[meta["offset"] : meta["offset"] + meta["size"]])
        onnx.checker.check_model(proto)


def _encoder_inputs(data):
    header_end = 12 + int.from_bytes(data[8:12], "little")
    encoder = json.loads(data[12:header_end])["models"]["encode"]
    start = header_end + encoder["offset"]
    model = onnx.load_from_string(data[start : start + encoder["size"]])
    return [(value.name, value.type.tensor_type) for value in model.graph.input]


def test_header_names_the_state_format_of_the_entities(tmp_path):
    model, inputs = export.synthetic_model()
    extra = {"name": "test", "skill_quantiles": {}}
    export.write_file(tmp_path / "old.r8onnx", model, inputs, extra)
    export.write_file(tmp_path / "new.r8onnx", model, inputs, extra, entities_format=8)
    # a file that does not say is of format 7 to the library
    assert "state_format" not in export.read_header(tmp_path / "old.r8onnx")["settings"]
    assert export.read_header(tmp_path / "new.r8onnx")["settings"]["state_format"] == 8


def test_header_says_when_to_look_again_and_the_radii_of_areas(tmp_path):
    model, inputs = export.synthetic_model(attention=True)
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    settings = export.read_header(path)["settings"]
    assert settings["stay_idle"]["mobile"] == {
        "first_frames": samples.MOBILE_STAY_START,
        "every_frames": samples.MOBILE_STAY_INTERVAL,
    }
    assert settings["stay_idle"]["factory"]["every_frames"] > 0
    radii = settings["area_radii"]
    assert len(radii) == samples.RADIUS_BINS
    # every radius falls in its own bin, so that the head's bin is what the library gives
    assert [samples.radius_bin(radius) for radius in radii] == list(range(samples.RADIUS_BINS))
    assert export.read_header(path)["shape"]["leave_answer"] == inputs["answers"].index(
        samples.STAY_IDLE
    )
    plain, plain_inputs = export.synthetic_model()
    export.write_file(tmp_path / "plain.r8onnx", plain, plain_inputs, {"name": "plain"})
    assert "area_radii" not in export.read_header(tmp_path / "plain.r8onnx")["settings"]


def test_radii_are_the_middles_of_their_bins():
    assert export.area_radii((100, 200, 400)) == [50.0, 150.0, 300.0, 500.0]


@pytest.mark.parametrize("name", ["memories", "spot_levels"])
def test_inputs_the_library_does_not_gather_are_refused(tmp_path, name):
    model, inputs = export.synthetic_model()
    model = network.Policy(replace(model.shape, **{name: True}))
    with pytest.raises(ValueError, match="no place for"):
        export.write_file(tmp_path / "policy.r8onnx", model, inputs, {"name": "test"})


def test_attention_vectors_hold_for_their_file():
    assert export.read_header(export.ATTENTION_VECTORS.with_suffix(export.SUFFIX))["shape"][
        "attention_layers"
    ]
    assert export.check_vectors(export.ATTENTION_VECTORS)
    orders = json.loads(export.ATTENTION_VECTORS.read_text())["decisions"][0]["orders"]
    assert len(orders[0]["radius"]) == samples.RADIUS_BINS and len(orders[0]["area"]) == 1


def test_look_again_schedule_is_the_samples_own():
    settings = {
        "stay_idle": {"start_offset_frames": 450, "interval_frames": 900},
        "mobile_stay": {"start_offset_frames": 30, "interval_frames": 300},
    }
    assert export.stay_idle_schedule(settings) == {
        "factory": {"first_frames": 450, "every_frames": 900},
        "mobile": {"first_frames": 30, "every_frames": 300},
    }
    assert export.stay_idle_schedule(None)["mobile"] == {
        "first_frames": samples.MOBILE_STAY_START,
        "every_frames": samples.MOBILE_STAY_INTERVAL,
    }
