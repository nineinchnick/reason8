import numpy as np
import torch

from reason8.bot import model_inputs, policy_inputs
from reason8.policy import export


def test_logged_stops_are_computed_again(tmp_path):
    model, inputs = export.synthetic_model()
    path = tmp_path / "policy.r8policy"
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
    with torch.no_grad():
        out = export.read_file(path)({name: torch.from_numpy(a) for name, a in arrays.items()})
    first, second = torch.sigmoid(out["stop"][0, :2]).numpy()
    wrong = (float(second) + 0.5) % 1  # a stop the policy does not give
    names = inputs["answers"]
    lines = [
        f"frame 31: armcom 7 commander: inputs {inputs_text}",
        f"frame 31: armcom 7 commander: entities at {entities_text}",
        f"frame 31: armcom 7 commander: order 2 of the batch follows {names[2]} at 64 0 "
        f"(placed), whose stop is {first:.4f}",
        f"frame 31: armcom 7 commander: order 3 of the batch follows {names[0]} at 0 0 "
        f"(no place), whose stop is {wrong:.4f}; the batch ends",
    ]
    found = policy_inputs.compare_stops(lines, path)
    assert found["orders"] == 2 and found["by_order"] == {1: 1, 2: 1}
    # the first is the one computed here, the second a stop the policy does not give
    assert np.isclose(found["largest_difference"], abs(wrong - float(second)), atol=1e-4)
    assert found["within_0.001"] == 0.5
