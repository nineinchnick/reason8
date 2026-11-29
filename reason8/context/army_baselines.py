"""The rules an army model that answers threats has to beat, scored on the army table.

Usage::

    uv run reason8 context army-baselines        # data/datasets/army_v1 -> the tables

A model of the army decides, at each decision point of the table (`reason8.context.army`,
``decisions``), whether to send anyone; when it sends, which units and where; and later
when to pull them back. Each rule here is scored on exactly the rows a model would be
scored on, of the validation split (ADR 0016), with rates fitted on the training split:

whether
    every decision point; the answer is `SEND` or not. Rules give a probability: the
    training rate overall, by threat kind, by kind and the enemy army seen near it, and by
    kind, enemy and time since the threat began (log-loss, AUC); and as decisions, always,
    never, and sending when the fitted rate is above a half.
which units
    the decision points whose answer is a send; the true units are those of the step that
    sent them. Rules pick among the team's own finished army at the point: the nearest N
    to the threat (N the training median by kind, or the true count, as a reference), all
    within a radius, or the group of recently co-selected units (`army.with_groups`)
    nearest to it (mean Jaccard, precision, recall).
where
    the same rows; the place of the sending step against the threat's latest event, the
    centroid of its events so far, and the enemy in sight or radar nearest to it.
when to pull back
    the threats whose player sent army within the first minute (``answers``); the time from
    the first send to the order that pulls at least half of those units away, censored at
    `army.PULL_BACK_WITHIN`. Rules: never, the training median by kind, and when the threat
    has had no event for Q seconds.

Results are broken down by threat kind, the role of the start position, game minute and
skill band.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context import army
from reason8.context.army_loader import ArmyDataset
from reason8.markdown import table

SECOND = army.SECOND
WORKERS = 6
#: The enemy army seen near a threat, in metal, binned (lower bounds).
ENEMY_BINS = (0.0, 1.0, 500.0, 1500.0, 4000.0)
#: Seconds since the threat began, binned (lower bounds).
SINCE_BINS = (0.0, 5.0, 15.0, 30.0, 60.0)
RADII = (1000, 2000)
QUIET_S = (10, 20, 30)
SKILL_BANDS = ((None, 10, "below 10"), (10, 20, "10-20"), (20, 30, "20-30"))
SKILL_BANDS += ((30, 40, "30-40"), (40, None, "40 and up"))
MINUTES = (0, 4, 8, 12, 16)
EPSILON = 1e-4


def _bin(column: str, edges: tuple[float, ...]) -> pl.Expr:
    value = pl.col(column).fill_null(0)
    found = pl.lit(0)
    for index, edge in enumerate(edges[1:], start=1):
        found = pl.when(value >= edge).then(pl.lit(index)).otherwise(found)
    return found.cast(pl.Int8)


def skill_band() -> pl.Expr:
    skill = pl.col("skill")
    found = pl.lit(None, pl.String)
    for low, high, name in SKILL_BANDS:
        condition = pl.lit(True)
        if low is not None:
            condition &= skill >= low
        if high is not None:
            condition &= skill < high
        found = pl.when(skill.is_not_null() & condition).then(pl.lit(name)).otherwise(found)
    return found.alias("skill_band")


def minute_bin(column: str = "frame") -> pl.Expr:
    minute = pl.col(column) / (60 * SECOND)
    found = pl.lit(f"{MINUTES[0]}-{MINUTES[1]}")
    for low, high in zip(MINUTES[1:], [*MINUTES[2:], 20], strict=True):
        found = pl.when(minute >= low).then(pl.lit(f"{low}-{high}")).otherwise(found)
    return found.alias("minute")


def with_breakdowns(rows: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    return rows.join(
        players.select(
            "match_id", pl.col("player_slot").cast(rows["player_slot"].dtype), "role", "skill"
        ),
        on=["match_id", "player_slot"],
        how="left",
    ).with_columns(skill_band(), minute_bin())


def decision_frame(directory: Path, split: str) -> pl.DataFrame:
    return pl.read_parquet(directory / "decisions" / f"{split}.parquet").with_columns(
        (pl.col("answer") == army.SEND).alias("sent"),
        _bin("enemy_metal", ENEMY_BINS).alias("enemy_bin"),
        _bin("since_threat_s", SINCE_BINS).alias("since_bin"),
    )


# --- scores


def log_loss(truth: np.ndarray, probability: np.ndarray) -> float:
    p = np.clip(probability, EPSILON, 1 - EPSILON)
    return float(-np.mean(np.where(truth, np.log(p), np.log(1 - p))))


def auc(truth: np.ndarray, score: np.ndarray) -> float:
    """The area under the ROC curve, ties counted half."""
    positives = int(truth.sum())
    negatives = truth.size - positives
    if positives == 0 or negatives == 0:
        return math.nan
    ranks = pl.Series(score).rank("average").to_numpy()
    return float((ranks[truth].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def pct(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{100 * value:.{digits}f}%"


def num(value: float | None, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{value:,.{digits}f}"


def show(lines: list[str], title: str, header: list[str], rows: list[list]) -> None:
    lines += ["", f"### {title}", ""]
    lines += table(header, [[str(cell) for cell in row] for row in rows])


# --- whether to send


def rate_rules(train: pl.DataFrame) -> dict[str, list[str]]:
    return {
        "training rate": [],
        "by kind": ["moment", "kind"],
        "by kind and enemy seen": ["moment", "kind", "enemy_bin"],
        "by kind, enemy seen and time": ["moment", "kind", "enemy_bin", "since_bin"],
    }


def fitted(train: pl.DataFrame, rows: pl.DataFrame, keys: list[str]) -> np.ndarray:
    overall = float(train["sent"].mean())
    if not keys:
        return np.full(rows.height, overall)
    rates = train.group_by(keys).agg(pl.col("sent").mean().alias("_rate"), pl.len().alias("_n"))
    # a small group leans on the overall rate
    rates = rates.with_columns(
        ((pl.col("_rate") * pl.col("_n") + overall * 20) / (pl.col("_n") + 20)).alias("_rate")
    )
    return (
        rows.join(rates.select(*keys, "_rate"), on=keys, how="left", maintain_order="left")["_rate"]
        .fill_null(overall)
        .to_numpy()
    )


def whether(train: pl.DataFrame, rows: pl.DataFrame, lines: list[str]) -> pl.DataFrame:
    truth = rows["sent"].to_numpy()
    found = []
    best = None
    for name, keys in rate_rules(train).items():
        probability = fitted(train, rows, keys)
        decided = probability > 0.5
        hit = decided & truth
        found.append(
            [
                name,
                num(log_loss(truth, probability), 4),
                num(auc(truth, probability), 3),
                pct(float((decided == truth).mean())),
                pct(float(hit.sum() / max(decided.sum(), 1))),
                pct(float(hit.sum() / max(truth.sum(), 1))),
            ]
        )
        best = probability
    for name, decided in (
        ("never", np.zeros(truth.size, bool)),
        ("always", np.ones(truth.size, bool)),
    ):
        hit = decided & truth
        found.append(
            [
                name,
                "",
                "",
                pct(float((decided == truth).mean())),
                pct(float(hit.sum() / decided.sum())) if decided.any() else "",
                pct(float(hit.sum() / max(truth.sum(), 1))),
            ]
        )
    show(
        lines,
        f"Whether to send: {rows.height:,} decision points, {pct(float(truth.mean()))} sends",
        ["rule", "log-loss", "AUC", "accuracy", "precision", "recall"],
        found,
    )
    first = rows.filter((pl.col("moment") == "quiet") | (pl.col("since_threat_s") == 0))
    by_moment = []
    for label, part in (
        ("at the threat's first event", first.filter(pl.col("moment") == "threat")),
        ("while it is open, later", rows.filter(pl.col("since_threat_s") > 0)),
        ("at the matched quiet moment", first.filter(pl.col("moment") == "quiet")),
    ):
        answers = part["answer"].value_counts()
        share = {
            a: c / max(part.height, 1) for a, c in answers.select("answer", "count").iter_rows()
        }
        by_moment.append(
            [label, f"{part.height:,}", *[pct(share.get(a, 0.0)) for a in army.ANSWERS]]
        )
    show(
        lines,
        "What players did in the 5 s after a decision point",
        ["decision point", "points", *army.ANSWERS],
        by_moment,
    )
    return rows.with_columns(pl.Series("p_send", best))


# --- which units and where, per game


def _jaccard(predicted: set, truth: set) -> tuple[float, float, float]:
    if not predicted and not truth:
        return 1.0, 1.0, 1.0
    shared = len(predicted & truth)
    union = len(predicted | truth)
    return (
        shared / union if union else 0.0,
        shared / len(predicted) if predicted else 0.0,
        shared / len(truth) if truth else 0.0,
    )


def _game_rows(directory: Path, match_id: int, sizes: dict[str, int]) -> list[dict]:
    dataset = _dataset(directory)
    game = dataset.game(match_id)
    decisions = dataset.decisions(match_id).filter(pl.col("answer") == army.SEND)
    steps = dataset.steps(match_id).select(
        "player_slot", "step_index", "unit_ids", "point_x", "point_z"
    )
    decisions = decisions.join(
        steps.rename({"step_index": "answer_step"}),
        on=["player_slot", "answer_step"],
        how="left",
    )
    rows = []
    for row in decisions.iter_rows(named=True):
        view = game.at(row["state_frame"], row["player_slot"])
        units = view.army
        x, z = row["x"], row["z"]
        distance = np.hypot(units["x"] - x, units["z"] - z)
        order = np.argsort(distance, kind="stable")
        ids = units["unit_id"]
        truth = set(row["unit_ids"] or [])
        result: dict[str, Any] = {
            "match_id": match_id,
            "player_slot": row["player_slot"],
            "frame": row["frame"],
            "kind": row["kind"],
            "army": int(ids.size),
            "true_units": len(truth),
        }
        picks = {
            "nearest N (training median)": set(ids[order[: sizes.get(row["kind"], 5)]].tolist()),
            "nearest N (true N)": set(ids[order[: len(truth)]].tolist()),
            **{f"all within {radius}": set(ids[distance <= radius].tolist()) for radius in RADII},
            "every unit": set(ids.tolist()),
        }
        groups = units["group"]
        known = groups >= 0
        group_pick: set = set()
        if known.any():
            best, best_distance = -1, math.inf
            for group in np.unique(groups[known]):
                members = groups == group
                centre = (units["x"][members].mean(), units["z"][members].mean())
                d = math.hypot(centre[0] - x, centre[1] - z)
                if d < best_distance:
                    best, best_distance = group, d
            group_pick = set(ids[groups == best].tolist())
        picks["nearest kept group"] = group_pick
        for name, picked in picks.items():
            result[f"jaccard|{name}"], result[f"precision|{name}"], result[f"recall|{name}"] = (
                _jaccard(picked, truth)
            )
        # where
        px, pz = row["point_x"], row["point_z"]
        if px is not None and np.isfinite(px):
            enemies = view.enemies
            if enemies["x"].size:
                nearest = int(np.argmin(np.hypot(enemies["x"] - x, enemies["z"] - z)))
                enemy = (float(enemies["x"][nearest]), float(enemies["z"][nearest]))
            else:
                enemy = None
            places = {
                "the threat's latest event": (x, z),
                "the centroid of its events": (row["centre_x"], row["centre_z"]),
                "the nearest enemy to it": enemy,
            }
            for name, place in places.items():
                result[f"where|{name}"] = (
                    math.hypot(place[0] - px, place[1] - pz) if place is not None else math.inf
                )
        rows.append(result)
    return rows


_cache: dict[Path, ArmyDataset] = {}


def _dataset(directory: Path) -> ArmyDataset:
    if directory not in _cache:
        _cache[directory] = ArmyDataset(directory, "validation")
    return _cache[directory]


def _games(directory: Path, match_ids: list[int], sizes: dict[str, int]) -> list[dict]:
    rows = []
    for match_id in match_ids:
        rows += _game_rows(directory, match_id, sizes)
    return rows


def units_and_places(
    directory: Path, train: pl.DataFrame, workers: int, log
) -> tuple[pl.DataFrame, dict[str, int]]:
    """One row per validation decision point whose answer is a send, with each rule's
    scores for the units and the place (`_game_rows`)."""
    steps = pl.scan_parquet(directory / "steps" / "train.parquet").select(
        "match_id", "player_slot", "step_index", "n_army"
    )
    sent = (
        train.lazy()
        .filter(pl.col("answer") == army.SEND)
        .select("match_id", "player_slot", "kind", pl.col("answer_step").alias("step_index"))
        .join(steps, on=["match_id", "player_slot", "step_index"])
        .group_by("kind")
        .agg(pl.col("n_army").median())
        .collect()
    )
    sizes = {kind: max(int(size), 1) for kind, size in sent.iter_rows()}
    match_ids = sorted(
        pl.read_parquet(directory / "decisions" / "validation.parquet", columns=["match_id"])[
            "match_id"
        ]
        .unique()
        .to_list()
    )
    parts = [match_ids[index::workers] for index in range(workers)]
    context = multiprocessing.get_context("spawn")
    rows: list[dict] = []
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        for found in pool.map(_games, [directory] * workers, parts, [sizes] * workers):
            rows += found
            log(f"units and places: {len(rows):,} rows")
    return pl.DataFrame(rows, infer_schema_length=None), sizes


def show_units_and_places(found: pl.DataFrame, sizes: dict[str, int], lines: list[str]) -> None:
    names = sorted({column.split("|")[1] for column in found.columns if column.startswith("jac")})
    rows = []
    for name in names:
        rows.append(
            [
                name,
                pct(found[f"jaccard|{name}"].mean()),
                pct(found[f"precision|{name}"].mean()),
                pct(found[f"recall|{name}"].mean()),
                pct((found[f"jaccard|{name}"] >= 0.999).mean()),
            ]
        )
    show(
        lines,
        f"Which units: {found.height:,} sends; a median of "
        f"{num(found['true_units'].median())} units of {num(found['army'].median())} "
        f"(training medians by kind: {', '.join(f'{k} {v}' for k, v in sorted(sizes.items()))})",
        ["rule", "Jaccard", "precision", "recall", "exact"],
        rows,
    )
    rows = []
    for name in sorted({c.split("|")[1] for c in found.columns if c.startswith("where|")}):
        distance = found[f"where|{name}"].drop_nulls()
        rows.append(
            [
                name,
                pct(float((distance <= army.AT / 2).mean())),
                pct(float((distance <= army.AT).mean())),
                num(float(distance.replace(math.inf, None).median())),
            ]
        )
    show(
        lines,
        "Where: the place of the sending step against each rule",
        ["rule", f"within {army.AT // 2}", f"within {army.AT}", "median distance"],
        rows,
    )


# --- when to pull back


def quiet_time(events: np.ndarray, send: int, quiet: int) -> float:
    """Seconds from `send` until the threat has had no event for `quiet` frames."""
    before = events[events <= send]
    last = int(before[-1]) if before.size else send
    end = max(last + quiet, send)
    for event in events[events > send]:
        if event > end:
            break
        end = int(event) + quiet
    return (end - send) / SECOND


def pull_back(
    directory: Path, split: str, medians: dict[str, float] | None = None
) -> tuple[pl.DataFrame, dict[str, float]]:
    """The threats with a send in their first minute, with the true time to pull back
    (censored at `army.PULL_BACK_WITHIN`) and each rule's guess."""
    answers = pl.read_parquet(directory / "answers" / f"{split}.parquet").filter(
        (pl.col("moment") == "threat") & pl.col("first_send_s").is_not_null()
    )
    threats = pl.read_parquet(
        directory / "threats" / f"{split}.parquet",
        columns=["match_id", "player_slot", "threat_index", "kind", "event_frames"],
    )
    rows = answers.join(
        threats.with_columns(pl.col("player_slot").cast(answers["player_slot"].dtype)),
        on=["match_id", "player_slot", "threat_index"],
    )
    limit = army.PULL_BACK_WITHIN / SECOND
    rows = rows.with_columns(pl.col("pull_back_s").fill_null(limit).alias("truth"))
    if medians is None:
        medians = dict(
            rows.filter(pl.col("pull_back_s").is_not_null())
            .group_by("kind")
            .agg(pl.col("pull_back_s").median())
            .iter_rows()
        )
    guesses: dict[str, list[float]] = {"never": [], "training median by kind": []}
    guesses |= {f"no event for {q} s": [] for q in QUIET_S}
    for kind, frame, first, events in rows.select(
        "kind", "frame", "first_send_s", "event_frames"
    ).iter_rows():
        send = int(frame + first * SECOND)
        found = np.asarray(events, np.int64)
        guesses["never"].append(limit)
        guesses["training median by kind"].append(min(medians.get(kind, limit), limit))
        for q in QUIET_S:
            guesses[f"no event for {q} s"].append(min(quiet_time(found, send, q * SECOND), limit))
    return rows.with_columns(
        *[pl.Series(f"guess|{name}", values) for name, values in guesses.items()]
    ), medians


def show_pull_back(rows: pl.DataFrame, lines: list[str]) -> None:
    limit = army.PULL_BACK_WITHIN / SECOND
    truth = rows["truth"].to_numpy()
    found = []
    for column in [c for c in rows.columns if c.startswith("guess|")]:
        guess = rows[column].to_numpy()
        error = np.abs(guess - truth)
        found.append(
            [
                column.split("|")[1],
                pct(float((error <= 10).mean())),
                pct(float((error <= 30).mean())),
                num(float(np.median(error)), 1),
                pct(float(((guess < limit) == (truth < limit)).mean())),
            ]
        )
    pulled = rows.filter(pl.col("pull_back_s").is_not_null())
    show(
        lines,
        f"When to pull back: {rows.height:,} threats with a send; "
        f"{pct(pulled.height / max(rows.height, 1))} pulled back within {limit:.0f} s, "
        f"after a median of {num(pulled['pull_back_s'].median(), 1)} s",
        ["rule", "within 10 s", "within 30 s", "median error (s)", "pulled back or not"],
        found,
    )


# --- breakdowns


def breakdown(rows: pl.DataFrame, value: pl.Expr, title: str, lines: list[str], label: str) -> None:
    found = []
    for column, name in (
        ("kind", "threat kind"),
        ("role", "role"),
        ("minute", "minute"),
        ("skill_band", "skill band"),
    ):
        part = (
            rows.group_by(column).agg(pl.len().alias("n"), value.alias("v")).sort(column)
        ).drop_nulls(column)
        for key, count, metric in part.iter_rows():
            found.append([name, key, f"{count:,}", metric])
    show(lines, title, ["by", "value", "rows", label], found)


def holdings(directory: Path, lines: list[str]) -> None:
    """What the table holds, over every split: steps, groups, threats, answers and decision
    points."""
    steps = pl.scan_parquet(directory / "steps" / "*.parquet")
    found = steps.select(
        pl.len().alias("steps"),
        (pl.col("target_kind") != "state").sum().alias("orders"),
        (pl.len() + pl.col("repeats").sum()).alias("gestures"),
        (pl.col("origin") == army.CLICKED).mean().alias("clicked"),
        (pl.col("origin") == army.FORMATION).mean().alias("formation"),
        (pl.col("origin") == army.WIDGET).mean().alias("widget"),
        (pl.col("repeats") > 0).mean().alias("held"),
        pl.col("n_army").median().alias("units"),
        (pl.col("batch_size") > 1).mean().alias("batched"),
        pl.col("shift").mean().alias("queued"),
    ).collect()
    row = found.row(0, named=True)
    show(
        lines,
        "Steps",
        ["steps", "without states", "gestures", "clicked", "formation", "widget", "held"]
        + ["median units", "in a batch of more", "queued"],
        [
            [
                f"{row['steps']:,}",
                f"{row['orders']:,}",
                f"{row['gestures']:,}",
                pct(row["clicked"]),
                pct(row["formation"]),
                pct(row["widget"]),
                pct(row["held"]),
                num(row["units"]),
                pct(row["batched"]),
                pct(row["queued"]),
            ]
        ],
    )
    by_hand = steps.filter(
        pl.col("origin").is_in(list(army.BY_HAND)) & pl.col("point_x").is_not_null()
    )
    relative = (
        by_hand.group_by("relative_to")
        .agg(pl.len().alias("n"))
        .collect()
        .sort("n", descending=True)
    )
    total = relative["n"].sum()
    show(
        lines,
        f"What the point of a step by hand lies at, within {army.AT} ({total:,} steps)",
        ["the point is at", "share"],
        [[name, pct(count / total)] for name, count in relative.iter_rows()],
    )
    groups = (
        steps.filter(pl.col("origin").is_in(list(army.BY_HAND)) & (pl.col("n_army") > 0))
        .select(
            (pl.col("group_overlap") >= army.GROUP_OVERLAP).mean().alias("joined"),
            (pl.col("group_overlap") >= 0.999).mean().alias("same"),
            pl.col("group_age_s").median().alias("age"),
        )
        .collect()
        .row(0, named=True)
    )
    per_player = (
        steps.group_by("match_id", "player_slot")
        .agg((pl.col("group_id").max() + 1).alias("groups"))
        .select(pl.col("groups").median())
        .collect()
        .item()
    )
    show(
        lines,
        "Kept groups: steps by hand",
        ["join a recent group", "the same units", "group last used (median s)", "groups a player"],
        [
            [
                pct(groups["joined"]),
                pct(groups["same"]),
                num(groups["age"], 1),
                num(per_player),
            ]
        ],
    )
    threats = pl.scan_parquet(directory / "threats" / "*.parquet")
    players = pl.scan_parquet(directory / "steps" / "*.parquet").select(
        pl.struct("match_id", "player_slot").n_unique()
    )
    player_games = players.collect().item()
    kinds = (
        threats.group_by("kind")
        .agg(
            pl.len().alias("n"),
            pl.col("enemy_metal").median().alias("enemy"),
            (pl.col("enemy_radar") > 0).mean().alias("radar"),
            pl.col("own_army_units").median().alias("own"),
        )
        .collect()
        .sort("kind")
    )
    answers = pl.scan_parquet(directory / "answers" / "*.parquet")
    joined = (
        answers.join(
            threats.select("match_id", "player_slot", "threat_index", "kind").with_columns(
                pl.col("player_slot").cast(pl.Int16)
            ),
            on=["match_id", "player_slot", "threat_index"],
        )
        .group_by("kind", "moment")
        .agg(
            pl.col("sent_15").mean(),
            pl.col("sent_units_15").filter(pl.col("sent_15")).median().alias("units"),
            pl.col("sent_from_15").median().alias("from"),
            pl.col("pulled_away_15").mean(),
            pl.col("in_place_15").mean(),
            pl.col("pull_back_s")
            .is_not_null()
            .filter(pl.col("first_send_s") <= 60)
            .mean()
            .alias("pulled"),
            pl.col("pull_back_s").median().alias("pull_back"),
            pl.col("answer_s").median().alias("answer"),
            pl.col("clicked_answer_s").median().alias("clicked"),
        )
        .collect()
    )
    rows = []
    for kind, count, enemy, radar, own in kinds.iter_rows():
        after = joined.filter((pl.col("kind") == kind) & (pl.col("moment") == "threat"))
        quiet = joined.filter((pl.col("kind") == kind) & (pl.col("moment") == "quiet"))
        if not after.height or not quiet.height:
            continue
        a, q = after.row(0, named=True), quiet.row(0, named=True)
        rows.append(
            [
                kind,
                num(count / player_games, 2),
                num(enemy),
                pct(radar, 0),
                num(own),
                f"{pct(a['sent_15'], 0)} / {pct(q['sent_15'], 0)}",
                num(a["units"]),
                num(a["from"]),
                f"{pct(a['pulled_away_15'], 0)} / {pct(q['pulled_away_15'], 0)}",
                pct(a["pulled"], 0),
                num(a["pull_back"], 1),
                f"{num(a['answer'], 1)} / {num(a['clicked'], 1)}",
            ]
        )
    show(
        lines,
        "Threats and answers: within 15 s, after the threat / at the quiet moment",
        [
            "kind",
            "per player-game",
            "enemy seen (metal, median)",
            "with radar blips",
            "own army near (units)",
            "army sent",
            "units sent",
            "sent from",
            "army pulled away",
            "pulled back in 180 s",
            "after (s)",
            "first answer by hand / clicked (s)",
        ],
        rows,
    )
    decisions = (
        pl.scan_parquet(directory / "decisions" / "*.parquet")
        .group_by("moment", "answer")
        .len()
        .collect()
    )
    rows = []
    for moment in ("threat", "quiet"):
        part = decisions.filter(pl.col("moment") == moment)
        total = part["len"].sum()
        share = dict(part.select("answer", "len").iter_rows())
        rows.append(
            [moment, f"{total:,}", *[pct(share.get(a, 0) / max(total, 1)) for a in army.ANSWERS]]
        )
    show(lines, "Decision points, every split", ["moment", "points", *army.ANSWERS], rows)


def report(directory: Path, workers: int = WORKERS, log=print) -> str:
    lines = [f"What {directory.name} holds, every split."]
    holdings(directory, lines)
    lines += ["", f"Validation split of {directory.name}; rates fitted on the training split."]
    players = pl.read_parquet(directory / "players.parquet")
    train = decision_frame(directory, "train")
    rows = with_breakdowns(decision_frame(directory, "validation"), players)
    rows = whether(train, rows, lines)
    truth = pl.col("sent")
    p = pl.col("p_send").clip(EPSILON, 1 - EPSILON)
    loss = -(pl.when(truth).then(p.log()).otherwise((1 - p).log())).mean()
    breakdown(
        rows,
        pl.format(
            "{} sends, log-loss {}",
            (truth.mean() * 100).round(1),
            loss.round(4),
        ),
        "Whether to send, by kind, enemy seen and time: the share of sends and the log-loss",
        lines,
        "sends (%), log-loss",
    )
    found, sizes = units_and_places(directory, train, workers, log)
    found = with_breakdowns(found, players)
    show_units_and_places(found, sizes, lines)
    breakdown(
        found,
        (pl.col("jaccard|every unit").mean() * 100).round(1),
        "Which units, every unit of the army: mean Jaccard",
        lines,
        "Jaccard (%)",
    )
    breakdown(
        found,
        ((pl.col("where|the threat's latest event") <= army.AT).mean() * 100).round(1),
        f"Where, the threat's latest event: within {army.AT}",
        lines,
        "within (%)",
    )
    _, medians = pull_back(directory, "train")
    pulled, _ = pull_back(directory, "validation", medians)
    pulled = with_breakdowns(pulled, players)
    show_pull_back(pulled, lines)
    breakdown(
        pulled,
        (
            ((pl.col("guess|training median by kind") - pl.col("truth")).abs() <= 10).mean() * 100
        ).round(1),
        "When to pull back, the training median by kind: within 10 s",
        lines,
        "within 10 s (%)",
    )
    return "\n".join(lines) + "\n"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--table", type=Path, default=army.dataset_dir())
    parser.add_argument("--workers", type=int, default=WORKERS)


def run(args: argparse.Namespace) -> int:
    print(report(args.table, args.workers, log=lambda m: print(m, file=sys.stderr)))
    return 0
