"""The scale of the general's forward tilt: at which β = 2 puts players' forward share of
the army on the enemy half.

    uv run python -m tools.army_tilt_calibration RUN PACKED OUT [--live LIVE]

``RUN`` holds a trained general (``model.pt`` of `tools.army_general_train`), ``PACKED``
the packed split of held-out moments, ``LIVE`` the live controller's layouts of those
moments (`tools.army_general_live`, by default ``PACKED/live_v2.npz``). On the CPU, the
general's 60 s shares are made for three states of every moment: as it was
(``state``), with the player's and the allies' army at their starts (``home``, the
state a team that never left its base shows) and as the live controller left it
(``live``, the moments that have a layout). The scale is found on the moments of
minutes 2-10 of each state (`reason8.army.general_tilt`); ``OUT`` gets each moment's
share on the enemy half at β 0 to 3 for the scale of the live layouts, and the scales.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from polars import col

from reason8.army import general, general_tilt
from reason8.markdown import table

#: The second horizon: the 60 s the library plays.
PLAYED = 1
BETAS = (0, 1, 2, 3)
#: Minutes the scale is found on: those both the at-home state and the live layouts
#: (games of 10:30) have, from the first minute the tilt plays in (1:30).
CALIBRATION_MINUTES = (2, 10)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args(argv)
    torch.set_num_threads(arguments.threads)
    device = torch.device("cpu")
    saved = torch.load(arguments.run / "model.pt", map_location=device)
    settings = saved["settings"]
    model = general.General(settings["width"], settings["blocks"])
    model.load_state_dict(saved["state"])
    model.eval()
    packed = general.Packed.load(arguments.packed, skip=("scouts",))
    data = general.OnDevice(packed, device)
    live = np.load(arguments.live or arguments.packed / "live_v2.npz")
    layout = tuple(torch.from_numpy(live[name]) for name in ("chosen", "own", "allies"))
    front = data.static[data.player, general.STATIC.index("front")].float()
    enemy_half = front > general.ENEMY_HALF
    moments = packed.moments.select(
        "match_id",
        "map",
        (col("frame") / 1800).floor().cast(pl.Int32).alias("minute"),
        pl.Series("live", live["chosen"]),
        pl.Series("players", (_players(data)[:, PLAYED + 1] * enemy_half).sum(1).numpy()),
    )
    states = {
        "state": log_shares(model, data, settings["events"]),
        "home": log_shares(model, data, settings["events"], home=True),
        "live": log_shares(model, data, settings["events"], layout=layout),
    }
    low, high = CALIBRATION_MINUTES
    in_minutes = moments["minute"].is_between(low, high).to_numpy()
    scales = {}
    for name, shares in states.items():
        chosen = in_minutes & (moments["live"].to_numpy() if name == "live" else True)
        scales[name] = general_tilt.calibrated_scale(
            shares[chosen], front[chosen], class_metal=data.class_metal[chosen]
        )
    scale = scales["live"]
    columns = {}
    for name, shares in states.items():
        for beta in BETAS:
            share = general_tilt.enemy_half_share(shares, front, beta * scale, data.class_metal)
            columns[f"{name}_{beta}"] = share.numpy()
    table_rows = moments.with_columns(
        **{name: pl.Series(values) for name, values in columns.items()}
    )
    arguments.out.mkdir(parents=True, exist_ok=True)
    table_rows.write_parquet(arguments.out / "shares.parquet")
    (arguments.out / "scales.json").write_text(json.dumps(scales, indent=2) + "\n")
    print(report(table_rows, scales, scale))


def _players(data) -> torch.Tensor:
    return torch.cat([data.army_targets(part) for part in torch.arange(data.size).split(8192)])


@torch.no_grad()
def log_shares(model, data, events, home=False, layout=None, batch=2048) -> torch.Tensor:
    """The general's 60 s log-shares of every moment and class, in the state asked for."""
    found = []
    for begin in range(0, data.size, batch):
        moments = torch.arange(begin, min(begin + batch, data.size))
        hidden = torch.zeros(len(moments), dtype=torch.bool)
        at_home = torch.full((len(moments),), home)
        chosen = None if layout is None else tuple(part[moments] for part in layout)
        inputs = data.inputs(moments, hidden, events, at_home, chosen)
        found.append(model(inputs, data.on_map(moments))[:, :, PLAYED])
    return torch.cat(found)


def report(rows: pl.DataFrame, scales: dict, scale: float) -> str:
    low, high = CALIBRATION_MINUTES
    lines = [
        f"Scale for β=2 at {general_tilt.PLAYERS_FORWARD:.0%} on the enemy half, minutes "
        f"{low}-{high}: " + ", ".join(f"{name} {value:.3f}" for name, value in scales.items()),
        f"Shares below at the live layouts' scale, {scale:.3f}.",
        "",
    ]
    for state in ("home", "live", "state"):
        chosen = rows.filter(col("live")) if state == "live" else rows
        grouped = (
            chosen.filter(col("minute").is_in([2, 4, 6, 8, 10, 12, 14, 16]))
            .group_by("map", "minute")
            .agg(
                pl.len().alias("moments"),
                col("players").mean(),
                *(col(f"{state}_{beta}").mean() for beta in BETAS),
            )
            .sort("map", "minute")
        )
        header = ["Map", "Minute", "Moments", "Players", *(f"β={beta}" for beta in BETAS)]
        body = [
            [row["map"], row["minute"], row["moments"], f"{row['players']:.1%}"]
            + [f"{row[f'{state}_{beta}']:.1%}" for beta in BETAS]
            for row in grouped.iter_rows(named=True)
        ]
        overall = chosen.filter(col("minute").is_between(low, high))
        body.append(
            ["all", f"{low}-{high}", len(overall), f"{overall['players'].mean():.1%}"]
            + [f"{overall[f'{state}_{beta}'].mean():.1%}" for beta in BETAS]
        )
        lines += [f"State: {state}", "", *table(header, body), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
