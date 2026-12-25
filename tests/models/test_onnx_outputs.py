"""The graph ``ai/native/test_onnx_model.cpp`` runs: one output of each type it tells apart."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

GRAPH = Path(__file__).with_name("onnx_outputs.onnx")
OUTPUTS = {"floats": TensorProto.FLOAT, "integers": TensorProto.INT64, "flags": TensorProto.BOOL}


def outputs_graph() -> onnx.ModelProto:
    """Its input, any number of rows of two numbers, as each type. No rows give outputs
    without elements."""

    def port(name: str, kind: int) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(name, kind, ["rows", 2])

    graph = helper.make_graph(
        [helper.make_node("Cast", ["values"], [name], to=kind) for name, kind in OUTPUTS.items()],
        "outputs",
        [port("values", TensorProto.FLOAT)],
        [port(name, kind) for name, kind in OUTPUTS.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)


def test_the_committed_graph_is_the_one_made_here():
    graph = outputs_graph()
    onnx.checker.check_model(graph)
    assert onnx.load(GRAPH) == graph
