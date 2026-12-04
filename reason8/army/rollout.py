"""Whole runs of threats as the army model would decide them, from its own earlier orders.

In training and scoring every sample shows the army's current orders as the player gave
them, so a moment after a send already shows the units on their way: the model is told
what the player did. In the game the model sees its own orders instead.

At every moment of a team (`reason8.context.army`, ``moments``) the model decides its
gestures one after the other, as the bot does: the answer drawn from its probabilities (or
the most likely), then for a send, pull back or move in place the most likely threat, the
units above a half (none an earlier gesture of the moment took), the most likely anchor and
cell and command; then the next gesture, seeing the units given and the threat answered,
until it answers nothing or has given `samples.MAX_GESTURES`. The units' current orders are
the model's where it gave one, else the player's from before the team's run of moments
began (`with_own_orders`), given in the middle of the time to the next moment; places,
hurt events, the threats and the team vector stay the player's.

For each of the team's threats (as the table numbers them, before joining) and each moment
it is open at, the answer to it is the strongest of the gestures to the joined threat it is
part of (a send, else a pull back, else a move in place, else nothing), for the model and
for the player, so that `summary` sets it beside the players' answers and `paired` beside
another rollout's on the same threats. Each unit order also records whether it took the
unit from another threat's answer (`churn`), the churn answering one threat at a time made,
and whether it turned the unit round: an answer of another kind than the unit's last one,
within `FLIP_WITHIN` of it (`steadiness`, beside the players' own gestures, every one the
table has).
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
from reason8.policy.samples import signed_log

MOVE_ORDER = ORDER_COMMANDS.index("MOVE")
FIGHT_ORDER = ORDER_COMMANDS.index("FIGHT")
#: Kept groups the model's orders make start here, apart from the players' groups.
MODEL_GROUP = 1 << 24
#: The model's order counts as given this long after its decision point.
ORDER_DELAY = DECISION_STEP // 2
NO_ORDER = (-1, np.nan, np.nan, None, -1)
#: How an answer is decided: drawn, the most likely, or a threshold on a send (a number).
DRAWN, MOST_LIKELY = "drawn", "most likely"
#: A unit ordered for a threat had an answer to another if the model ordered it for that
#: other threat this recently.
PASSED_WITHIN = 30 * samples.SECOND
MODES = (DRAWN, MOST_LIKELY)
#: An answer of another kind this soon after a unit's last one turns the unit round:
#: players' units keep a send for a median of 7.1 s before a pull back.
FLIP_WITHIN = 7 * samples.SECOND


class Turns:
    """The answers each unit of a team got, to count the turns among them."""

    def __init__(self) -> None:
        self.last: dict[tuple, tuple[int, int]] = {}

    def add(self, key: tuple, answer: int, frame: int) -> dict[str, bool]:
        """The unit `key` got `answer` at `frame`: whether it had another answer within
        `FLIP_WITHIN` before, and whether that was of another kind."""
        earlier = self.last.get(key)
        self.last[key] = (answer, frame)
        soon = earlier is not None and frame - earlier[1] <= FLIP_WITHIN
        return {"again": soon, "turned": soon and earlier[0] != answer}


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


META = ("match_id", "player_slot", "decision_index", "position")
STRENGTH = {samples.SEND: 3, samples.PULL_BACK: 2, samples.IN_PLACE: 1, samples.NONE: 0}


def decide(
    model: network.ArmyModel,
    batch: dict[str, torch.Tensor],
    generator: torch.Generator,
    mode: str,
) -> dict[str, np.ndarray]:
    with torch.no_grad(), training.autocast(batch["answer"].device):
        torso, entities = model.encode(batch)
        probabilities = torch.softmax(model.what(torso).float(), dim=-1)
        if mode == DRAWN:
            answer = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        else:
            answer = probabilities.argmax(-1)
        given = model.given_answer(torso, answer)
        threat = model.threats(given, entities, batch).float().argmax(-1)
        threat_place = model.threat_place(batch, threat)
        given = model.given_threat_state(given, entities, threat)
        present = batch["army_mask"] & (batch["army_given"] == 0)
        chosen = (model.units(given, entities, batch, threat_place).float() > 0) & present
        where = model.where(given, batch, entities, chosen.float(), threat_place)
        anchor = where["anchor"].float().argmax(-1)
        cell = model.cell_logits(where["placed"], where["anchor_encodings"], anchor).argmax(-1)
        at = torch.gather(where["anchor_places"], 1, anchor.view(-1, 1, 1).expand(-1, 1, 2))
        place = at.squeeze(1) + network.cell_offset(cell)
        command = model.command(where["placed"]).float().argmax(-1)
    return {
        "answer": answer.cpu().numpy(),
        "threat": threat.cpu().numpy(),
        "chosen": chosen.cpu().numpy(),
        "place": place.float().cpu().numpy(),
        "command": command.cpu().numpy(),
    }


def roll(
    model: network.ArmyModel,
    dataset: ArmyDataset,
    arrays: dict[str, np.ndarray],
    device: torch.device,
    mode: str,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decide every moment of the games in `arrays` (`training.load_parts` of samples of
    moments) as the module docs say: one row per threat with the model's and the
    player's answers at each moment it is open, and one per unit order of the model."""
    generator = torch.Generator(device=device).manual_seed(seed)
    first = np.nonzero(arrays["position"] == 0)[0]
    meta = pl.DataFrame(
        {
            "row": first,
            "match_id": arrays["match_id"][first],
            "player_slot": arrays["player_slot"][first].astype(np.int16),
            "moment_index": arrays["decision_index"][first],
        }
    ).join(
        dataset.moment_rows.select(
            "match_id",
            pl.col("player_slot").cast(pl.Int16),
            "moment_index",
            "frame",
            "state_frame",
            "threats_open",
            "since_last_moment_s",
        ),
        on=["match_id", "player_slot", "moment_index"],
    )
    threats_of = {}
    for row in dataset.moment_threat_rows.iter_rows(named=True):
        key = (row["match_id"], int(row["player_slot"]), row["moment_index"])
        threats_of.setdefault(key, []).append(row)
    gestures_of: dict[tuple, list[dict]] = {}
    for row in dataset.moment_answer_rows.iter_rows(named=True):
        key = (row["match_id"], int(row["player_slot"]), row["moment_index"])
        gestures_of.setdefault(key, []).append(row)
    first_frame = {
        (row["match_id"], int(row["player_slot"]), row["threat_index"]): row["frame"]
        for row in dataset.threat_rows.iter_rows(named=True)
    }
    found: list[dict[str, Any]] = []
    unit_orders: list[dict[str, Any]] = []
    for (match_id,), points in meta.sort("frame").group_by("match_id", maintain_order=True):
        game = dataset.game(match_id)
        at_start: dict[tuple[int, int], dict[int, tuple]] = {}
        given: dict[int, dict[int, tuple]] = {}
        last_threat: dict[tuple[int, int], tuple[frozenset, int]] = {}
        run_of: dict[int, int] = {}
        last_moment: dict[int, int] = {}
        answers: dict[tuple[int, int], dict[str, list]] = {}
        turns, player_turns = Turns(), Turns()
        windows = points.with_columns(
            ((pl.col("frame") - pl.col("frame").min()) // ORDER_DELAY).alias("_window")
        )
        for (_,), batch_points in windows.group_by("_window", maintain_order=True):
            moments_now = []
            for point in batch_points.iter_rows(named=True):
                slot = point["player_slot"]
                key = (match_id, slot, point["moment_index"])
                threats = sorted(threats_of[key], key=lambda row: row["threat_number"])
                kept = threats[: samples.MAX_THREATS]
                if slot not in last_moment or point["frame"] - last_moment[slot] > DECISION_STEP:
                    run_of[slot] = point["state_frame"]
                last_moment[slot] = point["frame"]
                run_start = run_of[slot]
                if (slot, run_start) not in at_start:
                    at_start[(slot, run_start)] = orders_of(
                        game.at(run_start, slot).army, run_start
                    )
                view = game.at(point["state_frame"], slot)
                view.army = with_own_orders(
                    view.army,
                    point["state_frame"],
                    run_start,
                    at_start[(slot, run_start)],
                    given.setdefault(slot, {}),
                )
                centre = (float(kept[0]["x"]), float(kept[0]["z"]))
                near = np.array([(row["x"], row["z"]) for row in kept], np.float64)
                army = samples.entity_fields(view, centre, near)["army"]
                moments_now.append(
                    {
                        **point,
                        "threats": kept,
                        "centre": centre,
                        "army": army,
                        "given": np.zeros(army["dx"].size, bool),
                        "answered": np.zeros(len(kept), bool),
                        "model": [],
                        "active": True,
                    }
                )
            for position in range(samples.MAX_GESTURES):
                active = [item for item in moments_now if item["active"]]
                if not active:
                    break
                batch = training.padded(arrays, np.array([item["row"] for item in active]))
                fields = []
                for item in active:
                    army = dict(item["army"])
                    army["given"] = item["given"].astype(np.uint8)
                    fields.append(army)
                batch |= _army_arrays(fields)
                for index, item in enumerate(active):
                    count = len(item["threats"])
                    batch["threats_answered"][index, :count] = item["answered"]
                    features = [position, count, item["threats_open"], item["since_last_moment_s"]]
                    batch["threat"][index] = signed_log(np.array(features, np.float32)).astype(
                        np.float16
                    )
                tensors = training.to_device(training.to_tensors(batch, False), device)
                decided = decide(model, tensors, generator, mode)
                for index, item in enumerate(active):
                    answer = int(decided["answer"][index])
                    number = int(decided["threat"][index])
                    kept_ids = item["army"]["unit_id"]
                    units = kept_ids[decided["chosen"][index][: kept_ids.size]]
                    if answer not in samples.MOVING or not units.size:
                        item["active"] = False
                        continue
                    item["model"].append((answer, number))
                    slot = item["player_slot"]
                    place = decided["place"][index]
                    x, z = item["centre"][0] + float(place[0]), item["centre"][1] + float(place[1])
                    order = FIGHT_ORDER if decided["command"][index] else MOVE_ORDER
                    stamp = item["frame"] + ORDER_DELAY
                    group = MODEL_GROUP + int(item["row"]) * 4 + position
                    members = frozenset(item["threats"][number]["threat_indices"])
                    for unit in units.tolist():
                        given[slot][unit] = (order, x, z, stamp, group)
                        earlier = last_threat.get((slot, unit))
                        passed = (
                            earlier is not None
                            and not (earlier[0] & members)
                            and item["frame"] - earlier[1] <= PASSED_WITHIN
                        )
                        unit_orders.append(
                            {
                                "match_id": match_id,
                                "player_slot": slot,
                                "who": "model",
                                "passed": passed,
                                **turns.add((slot, unit), answer, item["frame"]),
                            }
                        )
                        last_threat[(slot, unit)] = (members, item["frame"])
                    chosen = np.isin(kept_ids, units)
                    item["given"] |= chosen
                    army = item["army"]
                    army["order"] = np.where(chosen, order, army["order"]).astype(np.int8)
                    army["order_dx"] = np.where(
                        chosen, samples._clip16(x - item["centre"][0]), army["order_dx"]
                    ).astype(np.int16)
                    army["order_dz"] = np.where(
                        chosen, samples._clip16(z - item["centre"][1]), army["order_dz"]
                    ).astype(np.int16)
                    army["order_age"] = np.where(chosen, 0, army["order_age"]).astype(np.uint8)
                    item["answered"][number] = True
            for item in moments_now:
                key = (match_id, item["player_slot"], item["moment_index"])
                player = [
                    (samples.ANSWERS.index(row["answer"]), row["threat_number"])
                    for row in gestures_of.get(key, [])
                ]
                for row in gestures_of.get(key, []):
                    for unit in row["unit_ids"] or []:
                        unit_orders.append(
                            {
                                "match_id": match_id,
                                "player_slot": item["player_slot"],
                                "who": "player",
                                "passed": False,
                                **player_turns.add(
                                    (item["player_slot"], unit),
                                    samples.ANSWERS.index(row["answer"]),
                                    int(row["step_frame"]),
                                ),
                            }
                        )
                unit_orders.append(
                    {
                        "match_id": match_id,
                        "player_slot": item["player_slot"],
                        "who": "moment",
                        "passed": bool(item["model"]),  # the model answered
                        "again": bool(player),  # the player answered
                        "turned": False,
                    }
                )
                for number, threat in enumerate(item["threats"]):
                    model_answer = max(
                        (a for a, n in item["model"] if n == number),
                        key=STRENGTH.get,
                        default=samples.NONE,
                    )
                    player_answer = max(
                        (a for a, n in player if n == number),
                        key=STRENGTH.get,
                        default=samples.NONE,
                    )
                    for index in threat["threat_indices"]:
                        record = answers.setdefault(
                            (item["player_slot"], index),
                            {"seconds": [], "model": [], "player": []},
                        )
                        start = first_frame[(match_id, item["player_slot"], index)]
                        record["seconds"].append((item["frame"] - start) / samples.SECOND)
                        record["model"].append(model_answer)
                        record["player"].append(player_answer)
        for (slot, index), record in answers.items():
            found.append(
                {"match_id": match_id, "player_slot": slot, "threat_index": index, **record}
            )
        dataset.game.cache_clear()
    return found, unit_orders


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


def run(
    model_path: Path,
    table_dir: Path,
    samples_dir: Path,
    split: str,
    games: int,
    seed: int = 0,
    modes: Sequence[str] = MODES,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Roll out the moments of the games of the first chunks of `split` that hold `games`,
    deciding the answer in each of `modes`, and summarise them beside the players: how
    often and how soon threats are sent to and pulled back, and the churn."""
    started = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = training.load(model_path, device)
    parts = samples.parts_of(samples_dir, split)
    wanted = -(-games // samples.GAMES_PER_CHUNK)
    found: dict[str, Any] = {"model": model_path.name, "split": split}
    rolled: dict[str, list] = {mode: [] for mode in modes}
    orders: dict[str, list] = {mode: [] for mode in modes}
    for part in parts[:wanted]:
        arrays = training.load_parts([part], extra=META)
        match_ids = np.unique(arrays["match_id"]).tolist()
        dataset = ArmyDataset(table_dir, split, match_ids=match_ids)
        for mode in modes:
            threats, unit_orders = roll(model, dataset, arrays, device, mode, seed)
            rolled[mode] += threats
            orders[mode] += unit_orders
        log(f"{part.name}: {len(rolled[modes[0]])} threats, {time.monotonic() - started:.0f} s")
    found["players"] = summary(rolled[modes[0]], "player")
    for mode, threats in rolled.items():
        found[f"model, {mode}"] = summary(threats, "model")
        found[f"model, {mode}"]["churn"] = churn(orders[mode])
        found[f"model, {mode}"]["steadiness"] = steadiness(orders[mode], "model")
    found["players"]["steadiness"] = steadiness(orders[modes[0]], "player")
    found["seconds"] = time.monotonic() - started
    found["threats"] = rolled
    return found


def churn(unit_orders: Sequence[dict[str, Any]], rounds: int = 200) -> dict[str, Any]:
    """How many of the model's unit orders took the unit from another threat's answer."""
    frame = pl.DataFrame(unit_orders).filter(pl.col("who") == "model") if unit_orders else None
    if frame is None or frame.height == 0:
        return {"unit orders": 0}
    passed = frame["passed"].to_numpy().astype(np.float64)
    return {
        "unit orders": frame.height,
        "from another threat's answer": by_games(
            frame["match_id"].to_numpy(), lambda rows: float(passed[rows].mean()), rounds
        ),
    }


def steadiness(unit_orders: Sequence[dict[str, Any]], who: str, rounds: int = 200) -> dict:
    """How steady the answers of `who` (the model or the player) are: the share of moments
    without an answer, and of the unit orders of answers, those to a unit answered within
    `FLIP_WITHIN` before and those that turned it to another kind of answer."""
    if not unit_orders:
        return {}
    frame = pl.DataFrame(unit_orders)
    moments = frame.filter(pl.col("who") == "moment")
    answered = moments["passed" if who == "model" else "again"].to_numpy().astype(np.float64)
    found: dict[str, Any] = {
        "moments": moments.height,
        "moments without an answer": by_games(
            moments["match_id"].to_numpy(), lambda rows: float(1 - answered[rows].mean()), rounds
        ),
    }
    orders = frame.filter(pl.col("who") == who)
    if orders.height:
        match_ids = orders["match_id"].to_numpy()
        again = orders["again"].to_numpy().astype(np.float64)
        turned = orders["turned"].to_numpy().astype(np.float64)
        found |= {
            "unit orders": orders.height,
            "to a unit answered within 7 s": by_games(
                match_ids, lambda rows: float(again[rows].mean()), rounds
            ),
            "turning it to another kind within 7 s": by_games(
                match_ids, lambda rows: float(turned[rows].mean()), rounds
            ),
        }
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
