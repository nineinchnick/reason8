"""How trained generals (`reason8.army.general`) place the army in the plays their inputs
are for, on held-out moments, 60 s ahead:

    uv run python -m tools.army_general_plays PACKED GAMES RUN [RUN ...] --out plays.json

Each play is a set of cells chosen from what the team knew at the moment, the same for
every network; a play's error is how far the predicted share of the army's metal in
those cells is from the share players put there (mean absolute difference, lower is
better):

``raid``, ``attack``
    the strikes of the human-plays study (``data/scratch/human-plays/plays.sql``, run
    on the held-out games by ``--strikes``): the player's army share 60 s after its
    last moment 30-90 s before a strike's first hit, in the 3 x 3 cells around the
    strike, predicted against players'. A raid is a deep strike mostly on economy away
    from the enemy army seen; an attack any other deep strike on buildings.
``towers``
    cells in reach of enemy towers the team knows of, without own or allied buildings;
    moments where the army moves.
``fighters``
    the fighters' place between the own start (0) and the enemy's (1) by the `front`
    map: the predicted one against players', per moment, and their medians.
``moved``
    the earth mover's distance of the whole army where at least `BIG_MOVE` of it stands
    elsewhere 60 s later.
``finish``
    on Isthmus, the winning side's moments in the last `FINISH_FRAMES` of its games:
    the share of the army within a cell of the enemy starts the team has not seen
    cleared (players: about 22% within 1,500 map units of a losing start in the last 3
    minutes).
``approach``
    enemy army of at least `APPROACH_METAL` in sight within a cell of own or allied
    buildings, in a cell where the team saw none 20 s before: the army share within a
    cell of it.
``heading``
    the earth mover's distance on moving moments split by whether the army's queued
    destinations already hold most of where it stands 60 s later (`ORDERED`): a network
    that only copies the queue gains on the first and not on the second.

Every measure is given for the moments up to 18:00 and after it (`SPLIT_MINUTE`).

With the births answer (``fit --births``), ``births`` holds how far its point for each
new unit (the centre of its most likely cell) is from where the player sent the unit, in
map units, against the network's own 60 s map for the unit's class and against the
point the factory's previous unit was sent to; and how often the point changes for a
factory, per minute and per unit, against players.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from polars import col

from reason8.army import general
from tools.army_general_train import _distances_on, _score_split, load_model

#: The last minute of the earlier networks' training moments.
SPLIT_MINUTE = 18
#: A strike is judged from the player's last moment this long before its first hit.
STRIKE_LEAD = (30 * general.SECOND, 90 * general.SECOND)
#: The winners' last minutes of a game.
FINISH_FRAMES = 5 * 60 * general.SECOND
#: A big move: this share of the army's metal stands elsewhere 60 s later.
BIG_MOVE = 0.30
#: The army's queued destinations hold this share of where it stands 60 s later.
ORDERED = 0.50
#: The least enemy army metal in a cell that counts as an approach.
APPROACH_METAL = 300
#: Players' points closer than this are the same point (`data/scratch/rally/where.py`).
SAME_POINT = 150
#: Units made within this many map units of each other come out of the same factory.
FACTORY_SPACING = 200


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("packed", type=Path)
    parser.add_argument("games", type=Path, help="the examples the packing was made from")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--strikes", type=Path, help="the study's strikes of the games")
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    packed = general.Packed.load(arguments.packed / arguments.split)
    data = general.OnDevice(packed, device)
    strikes = None
    if arguments.strikes:
        strikes = strike_moments(packed, pl.read_parquet(arguments.strikes / "*.parquet"))
    pools = {
        "early": data.within(SPLIT_MINUTE),
        "late": data.within(0, first_minute=SPLIT_MINUTE),
    }
    finishing = packed.moments.select(
        col("map").str.starts_with("Supreme Isthmus")
        & col("won")
        & (col("frame") >= col("game_end_frame") - FINISH_FRAMES)
    ).to_series()
    finish_pool = torch.nonzero(torch.from_numpy(finishing.to_numpy())).flatten().to(device)
    results = {}
    for run in arguments.runs:
        model, settings = load_model(run, device)
        found = {}
        with torch.no_grad():
            for name, pool in pools.items():
                if len(pool) == 0:
                    found[name] = {"moments": 0}  # e.g. after 18:00 in a default extraction
                    continue
                found[name] = {
                    "score": _score_split(model, data, pool)["army"],
                    **plays(model, data, pool),
                }
                if strikes is not None:
                    found[name].update(strike_plays(model, data, strikes, pool))
            found["finish"] = finish(model, data, finish_pool)
            if model.births:
                # the games the split was packed from, as `army_general_train` packs them
                source = "train" if arguments.split == "train" else "validation"
                found["births"] = births(model, data, packed, arguments.games / source)
        results[run.name] = found
        print(json.dumps({run.name: found}), flush=True)
    if arguments.out:
        arguments.out.write_text(json.dumps(results, indent=2) + "\n")


def _within_a_cell(cells):
    """The cells of `cells` (moments x side x side) and their eight neighbours."""
    grown = torch.nn.functional.max_pool2d(cells.float()[:, None], 3, stride=1, padding=1)
    return grown[:, 0] > 0


def channel(inputs, name):
    return inputs[:, general.CHANNELS.index(name)]


def known(inputs, *names):
    """Cells where any of the channels `names` is above zero."""
    return sum(channel(inputs, name) for name in names) > 0


@torch.no_grad()
def plays(model, data, pool, batch=1024):
    distances = _distances_on(data.device)
    fighter = general.PLACED_CLASSES.index("fighter")
    errors = {name: [] for name in ("towers", "fighters")}
    approach = {"predicted": [], "players": []}
    fighter_places = {"predicted": [], "players": []}
    moved_emd, moved_stay = [], []
    heading = {"ordered": [], "new": []}
    for moments in pool.split(batch):
        inputs = data.inputs(moments)
        predicted = model(inputs, data.on_map(moments)).exp()[:, :, 1]
        targets = data.class_targets(moments)
        metal = data.class_metal[moments]
        actual = general.army_shares(targets, metal)[:, 2]
        now = general.army_shares(targets, metal)[:, 0]
        forecast = general.army_shares(predicted, metal)
        has_army = metal[:, : len(general.CLASSES)].sum(1) > 0
        moved = has_army & (0.5 * (actual - now).abs().sum(1) > general.MOVED)

        buildings = known(
            inputs,
            *(
                f"{side}_buildings_{kind}"
                for side in ("own", "ally")
                for kind in general.BUILDING_KINDS
            ),
        )
        towers = (known(inputs, "enemy_tower_reach") & ~buildings).flatten(1).float()
        chosen = moved & (towers.sum(1) > 0)
        errors["towers"].append(((forecast - actual) * towers).sum(1)[chosen])

        near_buildings = _within_a_cell(known(inputs, "own_structures", "ally_structures"))
        enemy, before = channel(inputs, "enemy_army"), channel(inputs, "enemy_army_before")
        coming = near_buildings & (before == 0) & (enemy >= np.log1p(APPROACH_METAL / 100))
        around = _within_a_cell(coming).flatten(1).float()
        chosen = has_army & (around.sum(1) > 0)
        approach["predicted"].append((forecast * around).sum(1)[chosen])
        approach["players"].append((actual * around).sum(1)[chosen])

        front = data.static[data.player[moments], general.STATIC.index("front")].float()
        fighters = metal[:, fighter] > 0
        predicted_front = (predicted[:, fighter] * front).sum(1)[fighters]
        players_front = (targets[:, fighter, 2] * front).sum(1)[fighters]
        errors["fighters"].append(predicted_front - players_front)
        fighter_places["predicted"].append(predicted_front)
        fighter_places["players"].append(players_front)

        big = has_army & (0.5 * (actual - now).abs().sum(1) > BIG_MOVE)
        if big.any():
            moved_emd.append(general.earth_movers(forecast[big], actual[big], distances))
            moved_stay.append(general.earth_movers(now[big], actual[big], distances))

        queued = torch.expm1(channel(inputs, "own_heading").flatten(1))
        has_queue = moved & (queued.sum(1) > 0)
        queued = queued / queued.sum(1, keepdim=True).clamp_min(1e-6)
        overlap = torch.minimum(queued, actual).sum(1)
        for name, chosen in (
            ("ordered", has_queue & (overlap >= ORDERED)),
            ("new", has_queue & (overlap < ORDERED)),
        ):
            if chosen.any():
                heading[name].append(
                    general.earth_movers(forecast[chosen], actual[chosen], distances)
                )

    def summary(values):
        values = torch.cat(values).abs()
        return {"moments": len(values), "error": values.mean().item()}

    result = {name: summary(values) for name, values in errors.items()}
    predicted_near, players_near = torch.cat(approach["predicted"]), torch.cat(approach["players"])
    result["approach"] = {
        "moments": len(predicted_near),
        "predicted": predicted_near.mean().item(),
        "players": players_near.mean().item(),
        "error": (predicted_near - players_near).abs().mean().item(),
    }
    result["fighters"]["median_predicted"] = torch.cat(fighter_places["predicted"]).median().item()
    result["fighters"]["median_players"] = torch.cat(fighter_places["players"]).median().item()
    result["moved"] = {"moments": 0}  # no large move in the pool
    if moved_emd:
        emd, stay = torch.cat(moved_emd), torch.cat(moved_stay)
        result["moved"] = {
            "moments": len(emd),
            "emd": emd.mean().item(),
            "stay": stay.mean().item(),
            "vs_stay": 1 - emd.mean().item() / stay.mean().item(),
        }
    result["heading"] = {
        name: {"moments": len(torch.cat(values)), "emd": torch.cat(values).mean().item()}
        for name, values in heading.items()
        if values
    }
    return result


@torch.no_grad()
def finish(model, data, pool):
    """`finish` (module docs)."""
    predicted, actual = [], []
    for moments in pool.split(1024):
        inputs = data.inputs(moments)
        uncleared = known(inputs, "enemy_starts_uncleared")
        near = torch.nn.functional.max_pool2d(uncleared.float()[:, None], 3, 1, 1)[:, 0]
        near = near.flatten(1)
        placed = model(inputs, data.on_map(moments)).exp()[:, :, 1]
        metal = data.class_metal[moments]
        forecast = general.army_shares(placed, metal)
        players = general.army_shares(data.class_targets(moments), metal)[:, 2]
        chosen = (uncleared.flatten(1).any(1)) & (metal[:, : len(general.CLASSES)].sum(1) > 0)
        predicted.append((forecast * near).sum(1)[chosen])
        actual.append((players * near).sum(1)[chosen])
    predicted, actual = torch.cat(predicted), torch.cat(actual)
    return {
        "moments": len(predicted),
        "predicted": predicted.mean().item(),
        "players": actual.mean().item(),
        "error": (predicted - actual).abs().mean().item(),
    }


def strike_moments(packed, strikes):
    """The raids and attacks of `strikes` with the moment each is judged from
    (`STRIKE_LEAD`) and its 3 x 3 canonical cells (strikes x 9)."""
    moments = packed.moments.with_row_index("moment").select(
        "moment", "match_id", "team", "frame", "flips", "columns", "rows"
    )
    chosen = (
        strikes.filter(col("what").is_in(["raid", "attack"]))
        .select("match_id", col("team").cast(pl.Int32), "t0", "x", "z", "what")
        .join(moments.with_columns(col("team").cast(pl.Int32)), on=["match_id", "team"])
        .filter(
            (col("frame") >= col("t0") - STRIKE_LEAD[1])
            & (col("frame") <= col("t0") - STRIKE_LEAD[0])
        )
        .sort("frame")
        .unique(["match_id", "team", "t0", "x", "z"], keep="last")
        .sort("match_id", "team", "t0")
    )
    columns = chosen["columns"].to_numpy().astype(np.int64)
    rows = chosen["rows"].to_numpy().astype(np.int64)
    cx = np.clip(chosen["x"].to_numpy() // general.CELL, 0, columns - 1).astype(np.int64)
    cz = np.clip(chosen["z"].to_numpy() // general.CELL, 0, rows - 1).astype(np.int64)
    flips = chosen["flips"].to_numpy()
    cx = np.where(flips & 1, columns - 1 - cx, cx)
    cz = np.where(flips & 2, rows - 1 - cz, cz)
    mask = np.zeros((len(chosen), general.SIDE, general.SIDE), bool)
    for offset_z in (-1, 0, 1):
        for offset_x in (-1, 0, 1):
            row = np.clip(cz + offset_z, 0, general.SIDE - 1)
            column = np.clip(cx + offset_x, 0, general.SIDE - 1)
            mask[np.arange(len(chosen)), row, column] = True
    return chosen.with_columns(cells=pl.Series(mask.reshape(len(chosen), -1)))


@torch.no_grad()
def strike_plays(model, data, strikes, pool):
    """`raid` and `attack` (module docs) on the strikes whose moments are in `pool`."""
    in_pool = set(pool.cpu().tolist())
    results = {}
    for what in ("raid", "attack"):
        chosen = strikes.filter((col("what") == what) & col("moment").is_in(list(in_pool)))
        if chosen.is_empty():
            continue
        moments = torch.from_numpy(chosen["moment"].to_numpy().astype(np.int64)).to(data.device)
        cells = torch.from_numpy(np.stack(chosen["cells"].to_list())).to(data.device).float()
        predicted, actual = [], []
        for part, part_cells in zip(moments.split(1024), cells.split(1024), strict=True):
            placed = model(data.inputs(part), data.on_map(part)).exp()[:, :, 1]
            metal = data.class_metal[part]
            forecast = general.army_shares(placed, metal)
            players = general.army_shares(data.class_targets(part), metal)[:, 2]
            predicted.append((forecast * part_cells).sum(1))
            actual.append((players * part_cells).sum(1))
        predicted, actual = torch.cat(predicted), torch.cat(actual)
        results[what] = {
            "strikes": len(predicted),
            "error": (predicted - actual).abs().mean().item(),
            "predicted": predicted.mean().item(),
            "players": actual.mean().item(),
        }
    return results


@torch.no_grad()
def births(model, data, packed, games, batch=1024):
    """Where the births answer sends each held-out new unit against players (module
    docs)."""
    moments = packed.moments.with_row_index("moment")
    points = []
    for moment_rows in torch.arange(data.size, device=data.device).split(batch):
        placed, sent = model.forward_births(data.inputs(moment_rows), data.on_map(moment_rows))
        points.append(
            (
                sent[:, :, : general.CELLS].argmax(2).cpu(),
                placed[:, :, 1].argmax(2).cpu(),
                sent[:, :, general.UNSENT].exp().cpu(),
            )
        )
    sent_cell = torch.cat([point[0] for point in points]).numpy()
    map_cell = torch.cat([point[1] for point in points]).numpy()
    unsent = torch.cat([point[2] for point in points]).numpy()
    # the classes the model places: an eight-class model has no scouts
    placed = general.PLACED_CLASSES[: sent_cell.shape[1]]
    class_of = {name: index for index, name in enumerate(placed)}
    born = []
    for match in moments["match_id"].unique().to_list():
        path = games / str(match) / "births.parquet"
        if path.exists():
            born.append(pl.read_parquet(path).with_columns(match_id=pl.lit(match, pl.Int64)))
    born = pl.concat(born).filter(col("class").is_in(list(class_of)))
    # each unit once, at the last moment before it was finished
    born = (
        born.join(
            moments.select("moment", "match_id", "team", "frame", "flips", "columns", "rows"),
            on=["match_id", "team", "frame"],
        )
        .sort("frame")
        .unique(["match_id", "unit_id"], keep="last")
        .with_columns(class_index=col("class").replace_strict(class_of, return_dtype=pl.Int32))
        .sort("match_id", "team", "finished_frame")
    )
    moment = born["moment"].to_numpy()
    class_index = born["class_index"].to_numpy()

    def place(cells):
        """Map coordinates of the centres of canonical cells, for each unit's moment."""
        cx, cz = cells % general.SIDE, cells // general.SIDE
        flips = born["flips"].to_numpy()
        width = born["columns"].to_numpy() * general.CELL
        height = born["rows"].to_numpy() * general.CELL
        x = (cx + 0.5) * general.CELL
        z = (cz + 0.5) * general.CELL
        return np.where(flips & 1, width - x, x), np.where(flips & 2, height - z, z)

    answer_x, answer_z = place(sent_cell[moment, class_index])
    map_x, map_z = place(map_cell[moment, class_index])
    born = born.with_columns(
        answer_x=answer_x,
        answer_z=answer_z,
        map_x=map_x,
        map_z=map_z,
        unsent_predicted=unsent[moment, class_index],
        factory_x=col("created_x") // FACTORY_SPACING,
        factory_z=col("created_z") // FACTORY_SPACING,
    )
    factory = ["match_id", "team", "factory_x", "factory_z"]
    sent = born.filter(col("sent")).with_columns(
        previous_x=col("x").shift(1).over(factory, order_by="finished_frame"),
        previous_z=col("z").shift(1).over(factory, order_by="finished_frame"),
        previous_answer_x=col("answer_x").shift(1).over(factory, order_by="finished_frame"),
        previous_answer_z=col("answer_z").shift(1).over(factory, order_by="finished_frame"),
    )

    def distance(x, z):
        return ((col(x) - col("x")) ** 2 + (col(z) - col("z")) ** 2).sqrt()

    compared = sent.filter(col("previous_x").is_not_null()).select(
        answer=distance("answer_x", "answer_z"),
        general_map=distance("map_x", "map_z"),
        previous_unit=distance("previous_x", "previous_z"),
        players_changed=distance("previous_x", "previous_z") >= SAME_POINT,
        players_changed_cell=(
            (col("x") // general.CELL != col("previous_x") // general.CELL)
            | (col("z") // general.CELL != col("previous_z") // general.CELL)
        ),
        answer_changed=(col("answer_x") != col("previous_answer_x"))
        | (col("answer_z") != col("previous_answer_z")),
    )
    spans = sent.group_by(factory).agg(
        minutes=(col("finished_frame").max() - col("finished_frame").min()) / (60 * general.SECOND)
    )
    minutes = spans["minutes"].sum()
    return {
        "units_sent": len(sent),
        "units_compared": len(compared),
        "median_distance": {
            name: compared[name].median() for name in ("answer", "general_map", "previous_unit")
        },
        "mean_distance": {
            name: compared[name].mean() for name in ("answer", "general_map", "previous_unit")
        },
        "changes_per_unit": {
            "answer": compared["answer_changed"].mean(),
            "players": compared["players_changed"].mean(),
            "players_cell": compared["players_changed_cell"].mean(),
        },
        "changes_per_factory_minute": {
            "answer": compared["answer_changed"].sum() / minutes,
            "players": compared["players_changed"].sum() / minutes,
            "players_cell": compared["players_changed_cell"].sum() / minutes,
        },
        "unsent": {
            "players": 1 - born["sent"].mean(),
            "predicted": born["unsent_predicted"].mean(),
        },
    }


if __name__ == "__main__":
    main()
