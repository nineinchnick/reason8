"""The bundle of a general that also decides pushes (tools/export_army_general_push.py)."""

import json
import shutil

import numpy as np
import onnx
import pytest

from reason8.army import general, general_export, general_push
from reason8.bot import build, promote
from tests.portable import assert_no_local_paths
from tools import export_army_general as plain
from tools import export_army_general_push as export


@pytest.fixture
def folder(tmp_path):
    return shutil.copytree(export.SYNTHETIC, tmp_path / "general")


@pytest.fixture(scope="module")
def moments():
    """The committed vectors as a training's ``expected.npz`` holds them."""
    vectors = json.loads((export.SYNTHETIC / "vectors.json").read_text())["general"]
    stacked = {
        name: np.concatenate([plain.tensor(vector[name]) for vector in vectors])
        for name in (*general_push.INPUTS, *general_push.OUTPUTS)
    }
    return {name: stacked[name] for name in general_push.INPUTS} | {
        f"out{index}": stacked[name] for index, name in enumerate(general_push.OUTPUTS)
    }


def change_manifest(folder, change) -> None:
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def test_the_committed_vectors_hold_and_name_nothing_of_the_exporting_machine():
    assert plain.check(export.SYNTHETIC)["general"] <= plain.TOLERANCE
    for path in export.SYNTHETIC.iterdir():
        assert_no_local_paths(path)


def test_the_committed_vectors_need_the_last_target_and_the_open_starts(moments):
    told = list(zip(moments["last_target"].tolist(), moments["out2"].tolist(), strict=True))
    assert told == [(-1, -1), (-1, -1), (77, 77), (-1, 40), (77, 40), (40, -1)]
    # the second and the third moment differ in the last target alone
    np.testing.assert_array_equal(moments["inputs"][1], moments["inputs"][2])


def test_every_command_that_takes_a_general_takes_one_that_pushes(folder):
    assert general_export.verify_export(folder)["general_error"] <= plain.TOLERANCE
    files, facts = build.army_general_files(folder)
    assert facts["format"] == plain.FORMAT
    assert len(files) == 4  # the vectors stay out of the bot
    checked = promote.validate_candidate(kind=promote.ARMY_GENERAL_KIND, source=folder)
    assert checked.vectors.name == "vectors.json"


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda manifest: manifest.update(push=True), "the cut None"),
        (lambda manifest: manifest.update(push={}), "the cut None"),
        (lambda manifest: manifest["push"].update(cut=True), "the cut True"),
        (lambda manifest: manifest["push"].update(cut=1), "the cut 1,"),
        (
            lambda manifest: manifest["push"].update(cut=0.5),
            "from the chance 0.8, its manifest says 0.5",
        ),
        (lambda manifest: manifest["push"].update(cut=10**400), "not a chance"),
        (lambda manifest: manifest["general"]["inputs"].pop(), "other inputs or outputs"),
        (lambda manifest: manifest["general"]["outputs"].reverse(), "other inputs or outputs"),
        (lambda manifest: manifest["channels"]["cells"].remove("own_heading"), "every channel"),
        (lambda manifest: manifest.pop("channels"), "every channel"),
        (lambda manifest: manifest["classes"].reverse(), "classes"),
        (lambda manifest: manifest["classes"].pop(), "classes"),
        (lambda manifest: manifest.pop("pings"), "no pings"),
        (lambda manifest: manifest["pings"]["kinds"].reverse(), "ping kinds"),
        (lambda manifest: manifest["pings"]["labels"].reverse(), "ping labels"),
        (lambda manifest: manifest["pings"]["thresholds"].pop(), "ping thresholds"),
        (lambda manifest: manifest["pings"].update(thresholds=[0.5, 0.4, 0.9]), "ping thresholds"),
        (lambda manifest: manifest["pings"].update(bot_cap_20m=0), "bot_cap_20m"),
        (lambda manifest: manifest["pings"].update(team_refill_frames=1.5), "team_refill_frames"),
    ],
)
def test_the_check_refuses_a_manifest_that_is_not_its_networks(folder, change, problem):
    change_manifest(folder, change)
    with pytest.raises(ValueError, match=problem):
        plain.check(folder)


def every_verification(folder) -> dict:
    """The commands that take a general before it plays, by what they are for."""
    return {
        "export": lambda: general_export.verify_export(folder),
        "build": lambda: build.army_general_files(folder),
        "promote": lambda: promote.validate_candidate(
            kind=promote.ARMY_GENERAL_KIND, source=folder
        ),
    }


@pytest.mark.parametrize("command", ["export", "build", "promote"])
def test_a_cut_other_than_the_networks_is_refused_before_play(folder, command):
    """0.8001 lies between no two chances of the vectors: only the graph tells it apart."""
    every_verification(folder)[command]()
    change_manifest(folder, lambda manifest: manifest["push"].update(cut=0.8001))
    with pytest.raises((ValueError, SystemExit), match="its manifest says 0.8001"):
        every_verification(folder)[command]()


def change_network(folder, change) -> None:
    path = folder / "general.onnx"
    model = onnx.load(path)
    change(model.graph)
    path.write_bytes(model.SerializeToString())
    sha256 = plain.file_sha256(path)
    change_manifest(folder, lambda manifest: manifest["general"].update(sha256=sha256))


def port(graph, name):
    return next(value for value in (*graph.input, *graph.output) if value.name == name)


def retype(name, kind):
    return lambda graph: setattr(port(graph, name).type.tensor_type, "elem_type", kind)


def resize(name, axis, size):
    return lambda graph: setattr(
        port(graph, name).type.tensor_type.shape.dim[axis], "dim_value", size
    )


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (retype("push_target", onnx.TensorProto.FLOAT), "push_target is not a tensor of int64"),
        (retype("last_target", onnx.TensorProto.INT32), "last_target is not a tensor of int64"),
        (retype("on_map", onnx.TensorProto.BOOL), "on_map is not a tensor of float32"),
        (resize("shares", 1, 8), "shares is not a tensor"),
        (resize("ping_logits", 1, 2), "ping_logits is not a tensor"),
        (resize("inputs", 0, 2), "inputs is not a tensor"),
        (
            lambda graph: port(graph, "push_chance").type.tensor_type.shape.dim.add(dim_value=1),
            "push_chance is not a tensor",
        ),
        (lambda graph: graph.output.append(graph.output[0]), "other outputs"),
        (lambda graph: graph.output.pop(), "other outputs"),
        (lambda graph: graph.input.pop(), "other inputs"),
    ],
)
def test_a_network_the_library_would_refuse_is_refused(folder, change, problem):
    change_network(folder, change)
    with pytest.raises(ValueError, match=problem):
        plain.check(folder)


def test_a_size_the_network_leaves_open_fits_as_in_the_library(folder):
    change_network(
        folder,
        lambda graph: port(graph, "shares").type.tensor_type.shape.dim[0].ClearField("dim_value"),
    )
    assert plain.check(folder)["general"] <= plain.TOLERANCE


@pytest.fixture
def answers(folder):
    """A network that gives what the first vector says, or what is put in its place."""
    vector = json.loads((folder / "vectors.json").read_text())["general"][0]
    outputs = {name: plain.tensor(vector[name]) for name in general_push.OUTPUTS}

    class Network:
        def run(self, names, _):
            return [outputs[name] for name in names]

    return vector, outputs, lambda: plain.check_pushing(Network(), [vector], 0.8)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        # int() would make a target of each of these
        ("push_target", lambda value: value.astype(np.float32) - 0.4),
        ("push_target", lambda value: value.astype(np.int32)),
        ("push_target", lambda value: value[0]),
        ("push_chance", lambda value: value.astype(np.float64)),
        ("push_chance", lambda value: value[None]),
        ("shares", lambda value: value[:, :8]),
        ("shares", lambda value: value[:, :, :2]),
        ("shares", lambda value: np.concatenate([value, value])),
        ("ping_logits", lambda value: value[:, :2]),
        ("ping_logits", lambda value: value.astype(np.float16)),
    ],
)
def test_an_answer_of_another_type_or_shape_is_refused(answers, name, change):
    _, outputs, check = answers
    check()
    outputs[name] = change(outputs[name])
    with pytest.raises(ValueError, match=f"{name} is .*, not "):
        check()


def test_pings_have_to_be_numbers_on_the_map_alone(answers):
    vector, outputs, check = answers
    on_map = plain.tensor(vector["on_map"])[0] > 0
    outputs["ping_logits"][..., ~on_map] = np.nan
    check()
    outputs["ping_logits"][0, 1, np.flatnonzero(on_map)[0]] = np.inf
    with pytest.raises(ValueError, match="ping logit"):
        check()


@pytest.mark.parametrize(
    ("name", "problem"),
    [
        ("shares", "a share that is no share"),
        ("push_chance", "the push chance is nan"),
        ("ping_logits", "ping logit"),
    ],
)
def test_a_reference_that_is_no_number_does_not_pass_as_equal(answers, name, problem):
    vector, _, check = answers
    vector[name]["values"][0] = None
    with pytest.raises(ValueError, match=problem):
        check()


def test_a_reference_of_another_type_or_without_a_part_is_refused(answers):
    vector, _, check = answers
    vector["push_target"]["dtype"] = "float32"
    with pytest.raises(ValueError, match="push_target is float32"):
        check()
    del vector["push_target"]
    with pytest.raises(ValueError, match=r"without \['push_target'\]"):
        check()


def cut_of_type(kind):
    def change(graph):
        (cut,) = (value for value in graph.initializer if value.name == "cut")
        cut.data_type = kind

    return change


@pytest.mark.parametrize(
    "kind",
    [
        onnx.TensorProto.UNDEFINED,
        99,  # a type of no name
        onnx.TensorProto.DOUBLE,  # more bytes than it holds
    ],
)
def test_a_cut_that_cannot_be_decoded_is_refused(folder, kind):
    change_network(folder, cut_of_type(kind))
    with pytest.raises(ValueError, match="general.onnx: its cut cannot be read") as refused:
        general_push.check_bundle(folder)
    assert refused.value.__cause__ is not None
    with pytest.raises(ValueError, match="its cut cannot be read"):
        general_push.graph_cut(folder / "general.onnx")


def in_every_node(field, value):
    def change(graph):
        for node in graph.node:
            setattr(node, field, value)

    return change


def test_a_network_that_cannot_be_run_is_refused(folder):
    """The checker of the ports reads neither: the first has no operators, the second an
    operator that is not told what it needs."""
    change_network(folder, in_every_node("domain", "nowhere"))
    with pytest.raises(ValueError, match="general.onnx: cannot be run"):
        general_push.load_network(folder / "general.onnx")


@pytest.mark.parametrize("error", [RuntimeError("no kernel"), KeyError("weights"), IndexError()])
def test_a_network_that_stops_on_its_inputs_is_refused(moments, error):
    class Network:
        def run(self, *_):
            raise error

    with pytest.raises(ValueError, match=f"does not run: {type(error).__name__}"):
        general_push.answer(Network(), moments["inputs"][0], moments["on_map"][0], -1, cut=0.8)


@pytest.mark.parametrize(
    ("last_target", "valid"),
    [(-2, False), (-1, True), (general.CELLS - 1, True), (general.CELLS, False)],
)
def test_a_last_target_is_a_cell_or_none_as_in_the_library(answers, last_target, valid):
    vector, _, check = answers
    vector["last_target"]["values"] = [last_target]
    if valid:
        check()
        return
    with pytest.raises(ValueError, match=f"the last target {last_target} is no cell"):
        check()


def test_an_export_with_a_corrupted_last_target_is_refused(folder):
    vectors = json.loads((folder / "vectors.json").read_text())
    vectors["general"][0]["last_target"]["values"] = [-2]
    (folder / "vectors.json").write_text(json.dumps(vectors))
    sha256 = plain.file_sha256(folder / "vectors.json")
    change_manifest(folder, lambda manifest: manifest["vectors"].update(sha256=sha256))
    with pytest.raises(ValueError, match="the last target -2"):
        general_export.verify_export(folder)


def test_a_bundle_without_vectors_is_refused(folder):
    (folder / "vectors.json").write_text('{"general": []}')
    sha256 = plain.file_sha256(folder / "vectors.json")
    change_manifest(folder, lambda manifest: manifest["vectors"].update(sha256=sha256))
    with pytest.raises(ValueError, match="no vectors"):
        plain.check(folder)


def test_a_bundled_network_says_nothing_of_the_machine_that_exported_it(
    tmp_path, moments, monkeypatch
):
    base, network, expected = make_sources(tmp_path, moments, monkeypatch)
    model = onnx.load(network)
    model.graph.node[0].doc_string = 'File "/home/someone/train.py", line 1'
    model.graph.node[0].metadata_props.add(key="pkg.torch.stack", value="/home/someone/train.py")
    traced = tmp_path / "traced.onnx"
    traced.write_bytes(model.SerializeToString())
    out = tmp_path / "out"
    out.mkdir()
    export.bundle(out, network=traced, expected=expected, base=base)
    assert_no_local_paths(out / "general.onnx")
    assert (out / "general.onnx").read_bytes() == network.read_bytes()
    entry = json.loads((out / "manifest.json").read_text())["general"]
    assert entry["source"]["sha256"] == plain.file_sha256(traced)
    assert entry["sha256"] == plain.file_sha256(out / "general.onnx") != entry["source"]["sha256"]

    model.graph.node[0].name = "/home/someone/node"  # no note of the exporter: part of the graph
    traced.write_bytes(model.SerializeToString())
    with pytest.raises(ValueError, match="local filesystem path"):
        export.bundle(out, network=traced, expected=expected, base=base)


def test_a_bundle_takes_its_tables_and_retreat_from_the_base(tmp_path, moments, monkeypatch):
    base, network, expected = make_sources(tmp_path, moments, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    export.bundle(out, network=network, expected=expected, base=base)
    assert plain.check(out)["general"] <= plain.TOLERANCE
    manifest = json.loads((out / "manifest.json").read_text())
    before = json.loads((base / "manifest.json").read_text())
    assert manifest["push"] == {"cut": 0.8}
    assert manifest["general"]["source"]["base_sha256"] == before["general"]["sha256"]
    for key in ("unit_classes", "maps", "pings", "starts", "settings", "retreat"):
        assert manifest[key] == before[key]
    assert (out / "retreat_trees.json").read_bytes() == b"trees"
    assert (out / "general.onnx").read_bytes() == network.read_bytes()


def test_a_bundle_refuses_a_network_that_changed_the_base_where_it_holds(
    tmp_path, moments, monkeypatch
):
    base, network, expected = make_sources(tmp_path, moments, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    changed = moments | {"out0": moments["out0"].copy()}
    changed["out0"][0, 0, 0, :2] += np.float32([0.01, -0.01])
    np.savez(expected, **changed)
    with pytest.raises(ValueError, match="moment 0: shares without a push"):
        export.bundle(out, network=network, expected=expected, base=base)
    np.savez(expected, **moments)
    with pytest.raises(ValueError, match="not a plain army general"):
        export.bundle(out, network=network, expected=expected, base=export.SYNTHETIC)


def make_sources(tmp_path, moments, monkeypatch):
    """The synthetic pushing network and vectors, and a base general that answers what the
    network answers where it holds."""
    base = tmp_path / "base"
    plain.write_synthetic(base)
    contents = {"retreat_trees.json": b"trees", "retreat_units.json": b"units"}
    retreat = {"cut": 0.5}
    for key, name in (("trees", "retreat_trees.json"), ("units", "retreat_units.json")):
        (base / name).write_bytes(contents[name])
        retreat[key] = {"file": name, "sha256": plain.file_sha256(base / name)}
    change_manifest(base, lambda manifest: manifest.update(retreat=retreat))
    expected = tmp_path / "push.expected.npz"
    np.savez(expected, **moments)

    class Base:
        def run(self, _, given):
            row = next(
                index
                for index, inputs in enumerate(moments["inputs"])
                if np.array_equal(inputs, given["inputs"][0])
            )
            with np.errstate(divide="ignore"):
                return np.log(moments["out0"][row : row + 1]), moments["out3"][row : row + 1]

    evaluator = plain.evaluator
    monkeypatch.setattr(
        plain,
        "evaluator",
        lambda path: Base() if path.parent == base else evaluator(path),
    )
    return base, export.SYNTHETIC / "general.onnx", expected


def test_the_cut_is_read_from_the_network(tmp_path):
    assert general_push.graph_cut(export.SYNTHETIC / "general.onnx") == 0.8
    with pytest.raises(ValueError, match="holds 0 cuts"):
        general_push.graph_cut(plain.SYNTHETIC / "general.onnx")


def test_answers_the_library_refuses_are_refused():
    on_map = np.ones(general.CELLS, bool)
    on_map[-1] = False
    shares = np.full((9, 3, general.CELLS), 1 / (general.CELLS - 1))
    shares[..., -1] = 0
    general_push.check_shares(shares, on_map)
    for cell, value in ((0, np.nan), (0, -0.1), (0, 0.5), (general.CELLS - 1, 1e-3)):
        broken = shares.copy()
        broken[4, 1, cell] = value
        with pytest.raises(ValueError, match="share"):
            general_push.check_shares(broken, on_map)
    open_starts = np.zeros(general.CELLS, bool)
    open_starts[40] = True
    for chance, target, starts, valid in (
        (0.9, 40, open_starts, True),
        (0.8, 40, open_starts, True),
        (0.7, -1, open_starts, True),
        (0.9, -1, ~on_map & open_starts, True),
        (0.9, -1, open_starts, False),
        (0.7, 40, open_starts, False),
        (0.9, 41, open_starts, False),
        (np.nan, -1, open_starts, False),
    ):
        found = general_push.Answer(
            shares=shares, chance=chance, target=target, ping_logits=np.zeros((3, general.CELLS))
        )
        if valid:
            general_push.check_push(found, starts, 0.8)
            continue
        with pytest.raises(ValueError, match="push"):
            general_push.check_push(found, starts, 0.8)
