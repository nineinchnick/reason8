"""Whole threats as the army model would decide them, from its own earlier orders.

In training and scoring every decision point shows the army's current orders as the player
gave them, so a point after a send already shows the units on their way: the model is told
what the player did. In the game the model sees its own orders instead. `run` decides every
threat of a few held-out games, a player's threats together and in time, as the bot would:

- the own army's current orders are the model's, where it gave one;
- a unit the model has not ordered keeps the order it had when the player's run of
  threats began (threats that overlap in time are one run): the player's orders given
  during the run are taken out, whether they answered this threat or another;
- the model's order is given in the middle of the 5 s after a point, where players'
  answers fall on average, so the next point sees it as old as it would see a player's.

What stays the player's: the units' places (the units do not move as the model would have
moved them), the hurt events, the threat's features (the own army near it among them) and
the team vector. Only a game can show what the model's orders would have changed there.

At each point the answer is decided in one of three ways (`MODES`): drawn from the
model's probabilities (seeded), the most likely one, or a send whenever its probability
passes a threshold and the most likely of the other answers otherwise. `tune` finds the
threshold at which the model sends at as many points as the players do, on games apart
from those reported. For a send, pull back or move in place the units are those above a
half and the place the most likely cell around the most likely anchor, and the units get
that order. The threats are then set beside the players' answers at the same points: how
many get a send, how soon, how many of those are pulled back and how soon.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from reason8.army import network, samples, training
from reason8.context.army import DECISION_STEP
from reason8.context.army_loader import ORDER_COMMANDS, ArmyDataset

MOVE_ORDER = ORDER_COMMANDS.index("MOVE")
FIGHT_ORDER = ORDER_COMMANDS.index("FIGHT")
ROLLOUT_META = ("match_id", "player_slot", "threat_index", "moment", "decision_index")
#: Kept groups the model's orders make start here, apart from the players' groups.
MODEL_GROUP = 1 << 24
#: The model's order counts as given this long after its decision point.
ORDER_DELAY = DECISION_STEP // 2
NO_ORDER = (-1, np.nan, np.nan, None, -1)
#: How an answer is decided: drawn, the most likely, or a threshold on a send (a number).
DRAWN, MOST_LIKELY = "drawn", "most likely"
MODES = (DRAWN, MOST_LIKELY)


def mode_name(mode: str | float) -> str:
    return mode if isinstance(mode, str) else f"send at p > {mode:.3f}"


def _army_arrays(fields: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The army fields of several points (`samples.entity_fields`), padded as a batch."""
    limit = samples.MAX_ARMY
    found = {}
    count = np.array([item["dx"].size for item in fields])
    found["army_mask"] = np.arange(limit)[None, :] < count[:, None]
    for name, kind in samples.FIELDS["army"].items():
        array = np.zeros((len(fields), limit), kind)
        for row, item in enumerate(fields):
            array[row, : item[name].size] = item[name]
        found[f"army_{name}"] = array
    found["army_chosen"] = np.zeros((len(fields), limit), np.uint8)
    return found


def orders_of(army: dict[str, np.ndarray], state: int) -> dict[int, tuple]:
    """Each unit's current order: (order, x, z, frame given or None, group)."""
    found = {}
    for index, unit in enumerate(army["unit_id"].tolist()):
        age = int(army["order_age"][index])
        found[unit] = (
            int(army["order"][index]),
            float(army["order_x"][index]),
            float(army["order_z"][index]),
            None if age < 0 else state - age,
            int(army["group"][index]),
        )
    return found


def with_own_orders(
    army: dict[str, np.ndarray],
    state: int,
    run_start: int,
    at_start: dict[int, tuple],
    given: dict[int, tuple],
) -> dict[str, np.ndarray]:
    """The army of a view with the current orders the model would know of at `state`: the
    model's own (`given`), else the player's given before the run of threats began at
    `run_start`, else the unit's order then (`at_start`)."""
    army = {name: values.copy() for name, values in army.items()}
    for index, unit in enumerate(army["unit_id"].tolist()):
        age = int(army["order_age"][index])
        player_frame = None if age < 0 else state - age
        found = None
        if player_frame is not None and player_frame > run_start:
            found = at_start.get(unit, NO_ORDER)
            player_frame = found[3]
        model = given.get(unit)
        if (
            model is not None
            and model[3] <= state
            and (player_frame is None or model[3] >= player_frame)
        ):
            found = model
        if found is None:
            continue
        order, x, z, frame, group = found
        army["order"][index] = order
        army["order_x"][index] = x
        army["order_z"][index] = z
        army["order_age"][index] = -1 if frame is None else state - frame
        army["group"][index] = group
    return army


def decide(
    model: network.ArmyModel,
    batch: dict[str, torch.Tensor],
    generator: torch.Generator,
    mode: str | float,
) -> dict[str, np.ndarray]:
    with torch.no_grad(), training.autocast(batch["answer"].device):
        torso, entities = model.encode(batch)
        probabilities = torch.softmax(model.what(torso).float(), dim=-1)
        if mode == DRAWN:
            answer = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        elif mode == MOST_LIKELY:
            answer = probabilities.argmax(-1)
        else:
            others = probabilities.clone()
            others[:, samples.SEND] = -1.0
            answer = torch.where(
                probabilities[:, samples.SEND] > float(mode),
                torch.full_like(others[:, 0], samples.SEND, dtype=torch.long),
                others.argmax(-1),
            )
        given = model.given_answer(torso, answer)
        chosen = (model.units(given, entities, batch).float() > 0) & batch["army_mask"]
        where = model.where(given, batch, entities, chosen.float())
        anchor = where["anchor"].float().argmax(-1)
        cell = model.cell_logits(where["placed"], where["anchor_encodings"], anchor).argmax(-1)
        at = torch.gather(where["anchor_places"], 1, anchor.view(-1, 1, 1).expand(-1, 1, 2))
        place = at.squeeze(1) + network.cell_offset(cell)
        command = model.command(where["placed"]).float().argmax(-1)
    return {
        "answer": answer.cpu().numpy(),
        "chosen": chosen.cpu().numpy(),
        "place": place.float().cpu().numpy(),
        "command": command.cpu().numpy(),
    }


def threat_runs(points: pl.DataFrame) -> dict[tuple[int, int], int]:
    """For every threat (player, threat index), the state frame its run of overlapping
    threats began at."""
    spans = (
        points.group_by("player_slot", "threat_index")
        .agg(pl.col("state").min().alias("start"), pl.col("state").max().alias("end"))
        .sort("player_slot", "start")
    )
    found: dict[tuple[int, int], int] = {}
    run_start, run_end, player = 0, -1, None
    for slot, index, start, end in spans.iter_rows():
        if slot != player or start > run_end:
            player, run_start, run_end = slot, start, end
        run_end = max(run_end, end)
        found[(slot, index)] = run_start
    return found


def roll(
    model: network.ArmyModel,
    dataset: ArmyDataset,
    arrays: dict[str, np.ndarray],
    device: torch.device,
    mode: str | float,
    seed: int,
    games: int | None = None,
) -> list[dict[str, Any]]:
    """Decide every threat of the games in `arrays` (`training.load_parts`) as the module
    docs say; one row per threat with the model's and the player's answers at each
    point."""
    generator = torch.Generator(device=device).manual_seed(seed)
    places = dataset.decision_rows.select(
        "match_id",
        pl.col("player_slot").cast(pl.Int16),
        "decision_index",
        "x",
        "z",
        pl.col("state_frame").alias("state"),
    )
    meta = (
        pl.DataFrame(
            {
                name: arrays[name]
                for name in ("match_id", "player_slot", "threat_index", "frame", "moment")
            }
            | {"decision_index": arrays["decision_index"]}
        )
        .with_row_index("row")
        .filter(pl.col("moment") == 1)
        .with_columns(pl.col("player_slot").cast(pl.Int16))
        .join(places, on=["match_id", "player_slot", "decision_index"], how="left")
    )
    if games is not None:
        kept = meta["match_id"].unique(maintain_order=True).head(games)
        meta = meta.filter(pl.col("match_id").is_in(kept.implode()))
    found: list[dict[str, Any]] = []
    for (match_id,), points in meta.group_by("match_id", maintain_order=True):
        game = dataset.game(match_id)
        runs = threat_runs(points)
        at_start: dict[tuple[int, int], dict[int, tuple]] = {}
        given: dict[int, dict[int, tuple]] = {}
        answers: dict[tuple[int, int], list[int]] = {}
        # points less than `ORDER_DELAY` apart cannot see each other's orders: decide them
        # together
        windows = points.sort("frame", "player_slot", "threat_index").with_columns(
            ((pl.col("frame") - pl.col("frame").min()) // ORDER_DELAY).alias("_window")
        )
        for (_,), batch_points in windows.group_by("_window", maintain_order=True):
            rows, fields, keys = [], [], []
            for point in batch_points.iter_rows(named=True):
                slot, threat = point["player_slot"], point["threat_index"]
                run_start = runs[(slot, threat)]
                if (slot, run_start) not in at_start:
                    at_start[(slot, run_start)] = orders_of(
                        game.at(run_start, slot).army, run_start
                    )
                view = game.at(point["state"], slot)
                view.army = with_own_orders(
                    view.army,
                    point["state"],
                    run_start,
                    at_start[(slot, run_start)],
                    given.setdefault(slot, {}),
                )
                fields.append(samples.entity_fields(view, (point["x"], point["z"]))["army"])
                rows.append(point["row"])
                keys.append(point)
            batch = training.padded(arrays, np.array(rows))
            batch |= _army_arrays(fields)
            batch = training.to_device(training.to_tensors(batch, False), device)
            decided = decide(model, batch, generator, mode)
            for index, point in enumerate(keys):
                answer = int(decided["answer"][index])
                answers.setdefault((point["player_slot"], point["threat_index"]), []).append(answer)
                if answer not in samples.MOVING:
                    continue
                kept = fields[index]["unit_id"]
                units = kept[decided["chosen"][index][: kept.size]]
                order = FIGHT_ORDER if decided["command"][index] else MOVE_ORDER
                place = decided["place"][index]
                stamp = point["frame"] + ORDER_DELAY
                group = MODEL_GROUP + point["row"]
                memory = given[point["player_slot"]]
                for unit in units.tolist():
                    memory[unit] = (
                        order,
                        point["x"] + float(place[0]),
                        point["z"] + float(place[1]),
                        stamp,
                        group,
                    )
        for (slot, threat), part in points.sort("frame").group_by(
            "player_slot", "threat_index", maintain_order=True
        ):
            frames = part["frame"].to_numpy()
            found.append(
                {
                    "match_id": match_id,
                    "player_slot": int(slot),
                    "threat_index": int(threat),
                    "seconds": ((frames - frames[0]) / samples.SECOND).tolist(),
                    "model": answers[(slot, threat)],
                    "player": arrays["answer"][part["row"].to_numpy()].astype(int).tolist(),
                }
            )
        dataset.game.cache_clear()
    return found


def threat_measures(threats: Sequence[dict[str, Any]], who: str) -> pl.DataFrame:
    """One row per threat: whether `who` sent army, after how long, how many sends, whether
    a later point pulled back and how long after the first send, and the points and the
    points with a send."""
    rows = []
    for threat in threats:
        answers = np.asarray(threat[who])
        seconds = np.asarray(threat["seconds"])
        sends = np.nonzero(answers == samples.SEND)[0]
        row = {
            "match_id": threat["match_id"],
            "player_slot": threat.get("player_slot"),
            "threat_index": threat.get("threat_index"),
            "sent": bool(sends.size),
            "first_send": None,
            "sends": int(sends.size),
            "pulled": None,
            "pulled_after": None,
            "points": int(answers.size),
            **{
                f"points_{answer}": int((answers == index).sum())
                for index, answer in enumerate(samples.ANSWERS)
            },
        }
        if sends.size:
            row["first_send"] = float(seconds[sends[0]])
            later = np.nonzero(answers[sends[0] + 1 :] == samples.PULL_BACK)[0]
            row["pulled"] = bool(later.size)
            if later.size:
                row["pulled_after"] = float(seconds[sends[0] + 1 + later[0]] - seconds[sends[0]])
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def by_games(match_ids: np.ndarray, statistic, rounds: int, seed: int = 0) -> list[float]:
    """`statistic` (of an array of row indices) on every row, and its 95% interval from
    resampling whole games."""
    games, game_of_row = np.unique(match_ids, return_inverse=True)
    rows_of = [np.nonzero(game_of_row == game)[0] for game in range(len(games))]
    generator = np.random.default_rng(seed)
    drawn = []
    for _ in range(rounds):
        chosen = generator.integers(0, len(games), len(games))
        drawn.append(statistic(np.concatenate([rows_of[game] for game in chosen])))
    drawn = np.sort(np.asarray(drawn, np.float64))
    value = statistic(np.arange(match_ids.size))
    return [float(value), float(drawn[int(0.025 * rounds)]), float(drawn[int(0.975 * rounds) - 1])]


def summary(threats: Sequence[dict[str, Any]], who: str, rounds: int = 200) -> dict[str, Any]:
    """How often and how soon `who` sends and pulls back over `threats`, each with its 95%
    interval from resampling whole games: [value, low, high]."""
    found = threat_measures(threats, who)
    match_ids = found["match_id"].to_numpy()
    sent = found["sent"].to_numpy()
    first = found["first_send"].fill_null(np.nan).to_numpy()
    pulled = found["pulled"].fill_null(False).to_numpy()
    after = found["pulled_after"].fill_null(np.nan).to_numpy()
    sends = found["sends"].to_numpy()
    points = found["points"].to_numpy()

    def median(values: np.ndarray):
        return lambda rows: (
            float(np.nanmedian(values[rows])) if np.isfinite(values[rows]).any() else np.nan
        )

    def share(numerator: np.ndarray, denominator: np.ndarray):
        return lambda rows: float(numerator[rows].sum() / max(denominator[rows].sum(), 1))

    return {
        "threats": int(found.height),
        "with a send": by_games(match_ids, share(sent, np.ones_like(sends)), rounds),
        "first send after (s, median)": by_games(match_ids, median(first), rounds),
        "sends per threat": by_games(match_ids, share(sends, np.ones_like(sends)), rounds),
        "pulled back after a send": by_games(match_ids, share(pulled, sent), rounds),
        "pulled back after (s, median)": by_games(match_ids, median(after), rounds),
        "answers at the points": {
            answer: by_games(match_ids, share(found[f"points_{answer}"].to_numpy(), points), rounds)
            for answer in samples.ANSWERS
        },
    }


def paired(
    first: Sequence[dict[str, Any]],
    second: Sequence[dict[str, Any]],
    rounds: int = 1000,
) -> dict[str, list[float]]:
    """The second rollout's measures less the first's, threat by threat on the threats
    both decided, with 95% intervals from resampling whole games: the share of threats
    with a send, sends per threat, and the share of points with a send."""
    keys = ["match_id", "player_slot", "threat_index"]
    joined = threat_measures(first, "model").join(
        threat_measures(second, "model"), on=keys, suffix="_second"
    )
    match_ids = joined["match_id"].to_numpy()
    found = {}
    for name, column, denominator in (
        ("with a send", "sent", None),
        ("sends per threat", "sends", None),
        ("points: send", "points_send", "points"),
    ):
        a = joined[column].cast(pl.Float64).to_numpy()
        b = joined[f"{column}_second"].cast(pl.Float64).to_numpy()
        if denominator is None:
            found[name] = by_games(
                match_ids, lambda rows, a=a, b=b: float((b[rows] - a[rows]).mean()), rounds
            )
        else:
            da = joined[denominator].to_numpy()
            db = joined[f"{denominator}_second"].to_numpy()
            found[name] = by_games(
                match_ids,
                lambda rows, a=a, b=b, da=da, db=db: float(
                    b[rows].sum() / max(db[rows].sum(), 1) - a[rows].sum() / max(da[rows].sum(), 1)
                ),
                rounds,
            )
    return found


def tune(
    model: network.ArmyModel,
    dataset: ArmyDataset,
    arrays: dict[str, np.ndarray],
    device: torch.device,
    seed: int,
    games: int,
    steps: int = 6,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """The threshold on a send at which the model, deciding from its own orders, sends at
    as many points of `games` games of `arrays` as the players do: bisection over the
    threshold, since a higher one sends less."""
    low, high = 0.05, 0.6
    tried = []
    for _ in range(steps):
        middle = (low + high) / 2
        threats = roll(model, dataset, arrays, device, middle, seed, games)
        model_share = summary(threats, "model")["answers at the points"][samples.ANSWERS[0]]
        player_share = summary(threats, "player")["answers at the points"][samples.ANSWERS[0]]
        tried.append({"threshold": middle, "model": model_share, "players": player_share})
        log(f"send at p > {middle:.3f}: {model_share:.3f} of points, players {player_share:.3f}")
        if model_share > player_share:
            low = middle
        else:
            high = middle
    best = min(tried, key=lambda found: abs(found["model"] - found["players"]))
    return {"threshold": best["threshold"], "tried": tried}


def run(
    model_path: Path,
    table_dir: Path,
    samples_dir: Path,
    split: str,
    games: int,
    seed: int = 0,
    modes: Sequence[str | float] = MODES,
    tune_part: int | None = None,
    tune_games: int = 10,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Roll out the threats of the games of the first chunks of `split` that hold `games`,
    deciding the answer in each of `modes`, and summarise them beside the players. With
    `tune_part`, first find the threshold that sends as often as players (`tune`) on
    `tune_games` games of that chunk of the split, and roll it out as well."""
    started = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = training.load(model_path, device)
    parts = samples.parts_of(samples_dir, split)
    wanted = -(-games // samples.GAMES_PER_CHUNK)
    found: dict[str, Any] = {"model": model_path.name, "split": split}
    modes = list(modes)
    if tune_part is not None:
        if tune_part < wanted:
            raise ValueError("tune on a chunk apart from the games rolled out")
        arrays = training.load_parts([parts[tune_part]], extra=ROLLOUT_META)
        dataset = ArmyDataset(table_dir, split, match_ids=np.unique(arrays["match_id"]).tolist())
        found["tuned"] = tune(model, dataset, arrays, device, seed, tune_games, log=log)
        found["tuned"]["chunk"] = parts[tune_part].name
        modes.append(found["tuned"]["threshold"])
    rolled: dict[str, list] = {mode_name(mode): [] for mode in modes}
    for part in parts[:wanted]:
        arrays = training.load_parts([part], extra=ROLLOUT_META)
        match_ids = np.unique(arrays["match_id"]).tolist()
        dataset = ArmyDataset(table_dir, split, match_ids=match_ids)
        for mode in modes:
            rolled[mode_name(mode)] += roll(model, dataset, arrays, device, mode, seed)
        log(
            f"{part.name}: {len(rolled[mode_name(modes[0])])} threats, "
            f"{time.monotonic() - started:.0f} s"
        )
    found["players"] = summary(rolled[mode_name(modes[0])], "player")
    for name, threats in rolled.items():
        found[f"model, {name}"] = summary(threats, "model")
    found["seconds"] = time.monotonic() - started
    found["threats"] = rolled
    return found


def save_threats(rolled: dict[str, list], path: Path) -> None:
    """Every threat's answers of every mode, to compare rollouts of other models."""
    rows = [{**threat, "mode": mode} for mode, threats in rolled.items() for threat in threats]
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(path)


def load_threats(path: Path) -> dict[str, list]:
    found: dict[str, list] = {}
    for row in pl.read_parquet(path).iter_rows(named=True):
        found.setdefault(row.pop("mode"), []).append(row)
    return found
