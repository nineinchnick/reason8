"""Compare two exported generals on the same clean validation moments at 60 seconds."""

import argparse
import json
from pathlib import Path

import onnx
import polars as pl
import torch

from reason8.army import general, general_memory
from reason8.army.general_data import LAST_MOMENT
from tools.export_army_general import file_sha256, tensor
from tools.general_belief_data import load_labels


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("baseline", type=Path, help="shipped bundle or previous score parquet")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--belief-labels", type=Path)
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    packed = general.Packed.load(args.heldout)
    manifest = json.loads((args.candidate / "manifest.json").read_text())
    family = manifest["general"]["health"]["settings"].get("family")
    memory = general_memory.load(args.memory, packed.moments, family)
    data = general.OnDevice(packed, device, memory=memory)
    cached = args.baseline.suffix == ".parquet"
    baseline = None if cached else load_network(args.baseline).to(device)
    candidate = load_network(args.candidate).to(device)
    distances = general.cell_distances(device)
    if args.belief_labels:
        labels = load_labels(args.belief_labels, packed.moments).to(device)
        scores = score_belief(candidate, data, packed.moments, labels, distances)
        scores.write_parquet(args.out.with_suffix(".belief.parquet"))
    scores = []
    for moments in torch.arange(data.size, device=device).split(1024):
        current, _, later, _ = data.army_targets(moments).unbind(1)
        moved = (later - current).abs().sum(1) * 0.5 > general.MOVED
        moments = moments[moved]
        if not len(moments):
            continue
        inputs = data.inputs(moments)
        mask = data.on_map(moments)
        metal = data.class_metal[moments]
        predicted = general.army_shares(candidate(inputs, mask).exp(), metal)[:, 1]
        placements = {"candidate": predicted}
        if baseline is not None:
            inputs[:, general.CHANNELS.index("minute")].clamp_max_(
                float(torch.tensor(LAST_MOMENT / (20 * 60 * general.SECOND), dtype=torch.float16))
            )
            shipped = baseline(inputs[:, : len(general.CHANNELS)], mask)
            placements["baseline"] = general.army_shares(shipped.exp(), metal)[:, 1]
            placements["stay"] = current[moved]
        scores.append(
            packed.moments[moments.cpu().numpy()]
            .select("match_id", "team", "frame", "map")
            .with_columns(
                **{
                    name: pl.Series(
                        general.earth_movers(placement, later[moved], distances).cpu().numpy()
                    )
                    for name, placement in placements.items()
                }
            )
        )
        if len(scores) % 20 == 0:
            print(len(scores), "batches", flush=True)
    table = pl.concat(scores).with_columns(late=pl.col("frame") > LAST_MOMENT)
    if cached:
        reference = pl.read_parquet(args.baseline)
        keys = ["match_id", "team", "frame", "map", "late"]
        if not reference.select(keys).equals(table.select(keys)):
            raise ValueError(f"{args.baseline} scored different moments")
        table = table.hstack(reference.select("stay", "baseline"))
    table.write_parquet(args.out)
    print(summary(table).write_csv())


def score_belief(model, data, moments, labels, distances):
    names = general.CHANNELS + general_memory.FAMILIES["both"]
    scores = []
    living = torch.where(labels.sum(1) > 0)[0]
    for indices in living.split(1024):
        inputs = data.inputs(indices)
        _, belief = model.predict(inputs, data.on_map(indices))
        planes = inputs.flatten(2).float()
        starts = planes[:, names.index("enemy_starts")]
        all_starts = starts + planes[:, names.index("across_start")]
        visible = planes[:, names.index("enemy_commander")].sum(1) > 0
        if (starts.sum(1) <= 0).any():
            raise ValueError("Missing enemy start prior")
        predictions = {
            "starts": starts / starts.sum(1, keepdim=True),
            "all_starts": all_starts / all_starts.sum(1, keepdim=True),
            "belief": belief.exp(),
        }
        scores.append(
            moments[indices.cpu().numpy()]
            .select("match_id", "team", "frame", "map")
            .with_columns(
                visible=pl.Series(visible.cpu().numpy()),
                **{
                    name: pl.Series(
                        general.earth_movers(values, labels[indices], distances).cpu().numpy()
                    )
                    for name, values in predictions.items()
                },
            )
        )
        if len(scores) % 20 == 0:
            print(len(scores), "commander batches", flush=True)
    return pl.concat(scores)


def load_network(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    entry = manifest["general"]
    network = directory / entry["file"]
    if file_sha256(network) != entry["sha256"]:
        raise ValueError(f"{network} differs from its manifest")
    settings = entry["health"]["settings"]
    extras = manifest["channels"].get("memory", [])
    model = general.General(
        settings["width"],
        settings["blocks"],
        extra_channels=len(extras),
        belief=settings.get("belief", False),
    ).eval()
    weights = {
        array.name.removeprefix("model."): torch.from_numpy(
            onnx.numpy_helper.to_array(array).copy()
        )
        for array in onnx.load(network).graph.initializer
        if array.name.startswith("model.")
    }
    if settings.get("freeze_belief_at") is not None:
        model.freeze_belief()
    model.load_state_dict(weights)
    vectors = json.loads((directory / "vectors.json").read_text())
    for case in vectors["general"]:
        inputs, mask, expected = (
            torch.from_numpy(tensor(case[key])) for key in ("inputs", "on_map", "log_shares")
        )
        actual, belief = model.predict(inputs, mask)
        if belief is not None:
            reference = torch.from_numpy(tensor(case["enemy_commander_belief"]))
            torch.testing.assert_close(belief[mask], reference[mask], atol=1e-4, rtol=1e-4)
        valid = mask[:, None, None, :].expand_as(actual)
        torch.testing.assert_close(actual[valid], expected[valid], atol=1e-4, rtol=1e-4)
    return model


def summary(table):
    combined = pl.concat([table, table.with_columns(map=pl.lit("All"))])
    return (
        combined.group_by("late", "map")
        .agg(
            games=pl.col("match_id").n_unique(),
            moments=pl.len(),
            **{name: pl.col(name).mean() for name in ("stay", "baseline", "candidate")},
        )
        .with_columns(
            **{
                f"{name}_gain": 100 * (1 - pl.col(name) / pl.col("stay"))
                for name in ("baseline", "candidate")
            }
        )
        .sort("late", "map")
    )


if __name__ == "__main__":
    main()
