"""Bundle a pushing general for the bot's library: one network that places the army and
decides whether the player pushes and at which enemy start.

    uv run python -m tools.export_army_general_push OUT --network PUSH.onnx \\
        --expected PUSH.expected.npz --base FOLDER

PUSH.onnx is the whole network, its cut inside (`reason8.army.general_push`), and
PUSH.expected.npz the answers PyTorch gave for some moments: ``inputs``, ``on_map``,
``last_target`` and one array ``out0`` to ``out3`` per output. FOLDER is the plain general it
was trained on top of (`tools.export_army_general`): its unit classes, maps, retreat and
ping settings go into OUT as they are, and where the new network does not push it has to
answer what FOLDER's network answers.

OUT gets the files of format ``reason8.army-general/3`` with ``push`` in the manifest
(docs/reference/army-general-file.md) and every moment of PUSH.expected.npz in
``vectors.json``, one a row. The network loses what its exporter noted of the exporting
machine, and the manifest's ``source`` keeps the SHA-256 of PUSH.onnx as it was.

`write_synthetic` writes such a folder for a small random network to
``tests/models/army_general_push``, which every build of the library checks.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reason8.army import general, general_push
from reason8.bot.local_paths import check_no_local_paths
from reason8.onnx_export import serialize_without_debug_info
from tools import export_army_general as plain

SYNTHETIC = Path(__file__).resolve().parents[1] / "tests" / "models" / "army_general_push"
CUT = 0.8


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="a new directory for the files")
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="a plain general's folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    bundle(args.out, network=args.network, expected=args.expected, base=args.base)
    print(json.dumps(plain.check(args.out), indent=1))


def bundle(out: Path, *, network: Path, expected: Path, base: Path) -> None:
    manifest = json.loads((base / "manifest.json").read_text())
    if manifest["format"] != plain.FORMAT or "push" in manifest or "pings" not in manifest:
        raise ValueError(f"{base}: not a plain army general with pings")
    if tuple(manifest["classes"]) != general.PLACED_CLASSES:
        raise ValueError(f"{base}: places other classes than a pushing general")
    with np.load(expected) as saved:
        moments = {name: saved[name] for name in saved.files}
    require_base_answers(base, manifest, moments)
    for entry in (manifest["unit_classes"], manifest["maps"]):
        copy_checked(base, out, entry)
    (out / "general.onnx").write_bytes(portable_network(network))
    write_vectors(
        out,
        [
            {
                "inputs": moments["inputs"][row],
                "on_map": moments["on_map"][row],
                "last_target": moments["last_target"][row],
                **{
                    name: moments[f"out{index}"][row]
                    for index, name in enumerate(general_push.OUTPUTS)
                },
            }
            for row in range(len(moments["inputs"]))
        ],
    )
    retreat = manifest.pop("retreat", None)
    write_manifest(
        out,
        manifest,
        cut=general_push.graph_cut(network),
        source={
            "name": network.name,
            "sha256": plain.file_sha256(network),
            "base_sha256": manifest["general"]["sha256"],
        },
    )
    if retreat:
        plain.carry_retreat(out, base)


def require_base_answers(base: Path, manifest: dict, moments: dict) -> None:
    """Where the network holds, its shares are the base general's; so are its pings on
    every moment."""
    entry = manifest["general"]
    if plain.file_sha256(base / entry["file"]) != entry["sha256"]:
        raise ValueError(f"{base / entry['file']}: SHA-256 differs from the manifest")
    network = plain.evaluator(base / entry["file"])
    names = [name for group in manifest["channels"].values() for name in group]
    read = [general.CHANNELS.index(name) for name in names]
    for row, target in enumerate(moments["out2"]):
        log_shares, ping_logits = network.run(
            ["log_shares", "ping_logits"],
            {
                "inputs": moments["inputs"][row : row + 1, read],
                "on_map": moments["on_map"][row : row + 1] > 0,
            },
        )
        if target == general_push.NO_TARGET:
            apart = np.abs(np.exp(log_shares[0]) - moments["out0"][row]).max()
            plain.require(float(apart), f"moment {row}: shares without a push")
        plain.require(
            plain.difference(ping_logits[0], moments["out3"][row]), f"moment {row}: pings"
        )


def copy_checked(source: Path, out: Path, entry: dict) -> None:
    if plain.file_sha256(source / entry["file"]) != entry["sha256"]:
        raise ValueError(f"{source / entry['file']}: SHA-256 differs from the manifest")
    (out / entry["file"]).write_bytes((source / entry["file"]).read_bytes())


def portable_network(path: Path) -> bytes:
    """The network without what its exporter wrote about the exporting machine. The bytes, and
    so the SHA-256, stay the same when there is nothing of it."""
    import onnx

    content = serialize_without_debug_info(onnx.load(path))
    check_no_local_paths(path, content)
    return content


def write_vectors(directory: Path, moments: list[dict]) -> None:
    vectors = [
        {
            name: plain.as_tensor(np.asarray(moment[name])[None])
            for name in (*general_push.INPUTS, *general_push.OUTPUTS)
        }
        for moment in moments
    ]
    (directory / "vectors.json").write_text(
        json.dumps({"general": vectors}, separators=(",", ":")) + "\n"
    )


def write_manifest(directory: Path, base: dict, *, cut: float, source: dict | None = None) -> None:
    channels = plain.base_manifest()["channels"]
    plain.write_manifest(
        directory,
        {
            **base,
            "channels": channels,
            "push": {"cut": cut},
            "general": {
                "file": "general.onnx",
                "inputs": list(general_push.INPUTS),
                "outputs": list(general_push.OUTPUTS),
                **({"source": source} if source else {}),
            },
        },
    )


class SyntheticPush(nn.Module):
    """A small random general whose push is easy to steer: its chance grows with the
    player's army and with a target already held, and it pushes at the target held, else at
    the uncleared start of the lowest cell."""

    def __init__(self) -> None:
        super().__init__()
        self.body = general.General(
            width=4, blocks=1, placed_classes=len(general.PLACED_CLASSES), pings=True
        )
        self.register_buffer("cut", torch.tensor(CUT))
        self.register_buffer("cells", torch.arange(general.CELLS))

    def forward(self, inputs: torch.Tensor, on_map: torch.Tensor, last_target: torch.Tensor):
        planes = inputs.flatten(2)
        on = planes[:, general.CHANNELS.index("on_map")]
        army = (planes[:, general.CHANNELS.index("own_army")] * on).sum(1) / on.sum(1)
        chance = torch.sigmoid(8 * army - 2 + (last_target >= 0).float())
        starts = planes[:, general.CHANNELS.index(general_push.OPEN_STARTS)] > 0
        held = (self.cells[None] == last_target[:, None]).float()
        wanted = (general.CELLS * held - self.cells[None]).masked_fill(~starts, -1e9)
        pushes = (chance >= self.cut) & starts.any(1)
        target = torch.where(pushes, wanted.argmax(1), general_push.NO_TARGET)
        log_shares, _, ping_logits = self.body.forward_all(inputs, on_map > 0)
        near = 8 * (self.cells[None] == target[:, None]).float()
        shares = torch.softmax(log_shares + near[:, None, None], dim=3)
        return shares, chance, target, ping_logits


def write_synthetic(directory: Path = SYNTHETIC, seed: int = 589) -> None:
    """The moments differ in the army, the target held and the uncleared starts, so that a
    library that ignores one of them answers one of them wrong."""
    plain.write_synthetic(directory, seed)
    torch.manual_seed(seed)
    model = SyntheticPush().eval()
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.2)
    moments = [
        synthetic_moment(seed, army=army, last_target=last, open_starts=starts)
        for army, last, starts in (
            (0.0, general_push.NO_TARGET, (40, 77)),  # too weak to push
            (0.4, general_push.NO_TARGET, (40, 77)),  # between the chances with and without
            (0.4, 77, (40, 77)),  # the same moment once it pushes at the second start
            (0.9, general_push.NO_TARGET, (40, 77)),
            (0.9, 77, (40,)),  # the start it pushed at is cleared
            (0.9, 40, ()),  # every start is cleared
        )
    ]
    sample = tuple(torch.from_numpy(moments[0][name][None]) for name in general_push.INPUTS)
    plain.export_onnx(
        model,
        sample,
        directory / "general.onnx",
        list(general_push.INPUTS),
        list(general_push.OUTPUTS),
        {},
    )
    for moment in moments:
        with torch.no_grad():
            found = model(*(torch.from_numpy(moment[name][None]) for name in general_push.INPUTS))
        for name, part in zip(general_push.OUTPUTS, found, strict=True):
            moment[name] = part[0].numpy()
    write_vectors(directory, moments)
    base = json.loads((directory / "manifest.json").read_text())
    write_manifest(directory, base, cut=general_push.graph_cut(directory / "general.onnx"))


def synthetic_moment(
    seed: int, *, army: float, last_target: int, open_starts: tuple[int, ...]
) -> dict:
    rng = np.random.default_rng(seed)
    shape = (len(general.CHANNELS), general.CELLS)
    inputs = np.where(rng.random(shape) < 0.05, rng.normal(size=shape).round(1), 0.0)
    on_map = np.zeros((general.SIDE, general.SIDE))
    on_map[:8, :10] = 1
    inputs[general.CHANNELS.index("on_map")] = on_map.ravel()
    inputs[general.CHANNELS.index("own_army")] = army
    inputs[general.CHANNELS.index(general_push.OPEN_STARTS)] = 0
    inputs[general.CHANNELS.index(general_push.OPEN_STARTS), list(open_starts)] = 1
    return {
        "inputs": inputs.reshape(-1, general.SIDE, general.SIDE).astype(np.float32),
        "on_map": on_map.ravel().astype(np.float32),
        "last_target": np.int64(last_target),
    }


if __name__ == "__main__":
    main()
