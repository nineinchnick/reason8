"""The tables of docs/research/answering-the-enemy.md, from the parts `reason8.analysis.army`
writes (``uv run reason8 analysis army --report``).

Every table is printed as Markdown. The orders table is large (a row per gesture, about
19,000 per game), so it is read lazily, a few columns at a time.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from reason8.analysis import army
from reason8.analysis import unit_classes as classes
from reason8.analysis.apm import SKILL_BANDS
from reason8.markdown import table

SECOND = army.SECOND
#: Gestures to the same lead unit with the same command at most this many frames apart are
#: one step: holding the right button repeats a move every 4 frames (ADR 0016's rule for
#: runs of clicks uses 6).
REPEAT_FRAMES = 6
PLACE_COMMANDS = ("MOVE", "FIGHT", "PATROL")
NEAR = 400
FAR = 800


def scan(out: Path, name: str) -> pl.LazyFrame:
    paths = sorted(
        path
        for path in (out / "parts").glob(f"*/{name}.parquet")
        if not path.parent.name.endswith(".tmp")
    )
    return pl.scan_parquet(paths)


def skill_band(column: str = "skill") -> pl.Expr:
    expression = pl.lit(None, dtype=pl.String)
    for name, low, high in reversed(SKILL_BANDS):
        expression = (
            pl.when((pl.col(column) >= low) & (pl.col(column) < high))
            .then(pl.lit(name))
            .otherwise(expression)
        )
    return expression.alias("skill_band")


def pct(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{100 * value:.{digits}f}%"


def num(value: float | None, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if digits == 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def show(title: str, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    print(f"\n### {title}\n")
    print("\n".join(table([str(h) for h in header], [[str(c) for c in row] for row in rows])))


def collect(frame: pl.LazyFrame) -> pl.DataFrame:
    return frame.collect(engine="streaming")


# --- orders


def section_orders(out: Path) -> None:
    columns = [
        "match_id",
        "split",
        "team",
        "frame",
        "command",
        "origin",
        "shift",
        "n_units",
        "n_army",
        "lead_unit",
        *[f"n_{name}" for name in army.GESTURE_CLASSES],
    ]
    everything = scan(out, "orders").select(columns)
    totals = collect(
        everything.group_by(pl.col("n_army") > 0, "origin").agg(
            pl.len().alias("gestures"), pl.col("n_units").sum().alias("unit_orders")
        )
    )
    total = totals["gestures"].sum()
    rows = []
    for to_army in (True, False):
        part = totals.filter(pl.col("n_army") == to_army)
        row = ["to the army" if to_army else "to other units or none"]
        row.append(num(part["gestures"].sum()))
        row.append(pct(part["gestures"].sum() / total))
        for origin in army.ORIGINS:
            value = part.filter(pl.col("origin") == origin)["gestures"].sum()
            row.append(pct(value / max(part["gestures"].sum(), 1)))
        rows.append(row)
    show(
        "Gestures by what they went to and where they came from",
        ["gestures", "count", "share", *army.ORIGINS],
        rows,
    )
    found = collect(
        everything.filter(pl.col("n_army") > 0).with_columns(
            (
                (pl.col("command") == pl.col("command").shift(1))
                & (pl.col("lead_unit") == pl.col("lead_unit").shift(1))
                & (pl.col("frame") - pl.col("frame").shift(1) <= REPEAT_FRAMES)
            )
            .over(["match_id", "team"], order_by="frame")
            .fill_null(False)
            .alias("repeat")
        )
    )
    found = found.with_columns(
        pl.concat_list(*[pl.col(f"n_{name}") for name in classes.ARMY])
        .list.arg_max()
        .replace_strict(dict(enumerate(classes.ARMY)), return_dtype=pl.String)
        .alias("main_class")
    )
    army_total = found.height
    by_command = (
        found.group_by("command")
        .agg(
            pl.len().alias("gestures"),
            (pl.col("origin") == army.CLICKED).mean().alias("clicked"),
            (pl.col("origin") == army.FORMATION).mean().alias("formation"),
            (pl.col("origin") == army.WIDGET).mean().alias("widget"),
            pl.col("shift").mean().alias("shift"),
            pl.col("repeat").mean().alias("repeat"),
            pl.col("n_army").median().alias("units"),
            pl.col("n_army").sum().alias("unit_orders"),
        )
        .sort("gestures", descending=True)
    )
    show(
        "Army gestures by command",
        [
            "command",
            "gestures",
            "share",
            "clicked",
            "formation",
            "widget",
            "queued (shift)",
            "repeat",
            "median units",
        ],
        [
            [
                r["command"],
                num(r["gestures"]),
                pct(r["gestures"] / army_total, 2),
                pct(r["clicked"]),
                pct(r["formation"]),
                pct(r["widget"]),
                pct(r["shift"]),
                pct(r["repeat"]),
                num(r["units"]),
            ]
            for r in by_command.head(25).iter_rows(named=True)
        ],
    )
    # per class: gestures with a unit of the class, unit orders, and orders per unit-minute
    players = collect(scan(out, "players"))
    rows = []
    for name in (*classes.ARMY, classes.COMMANDER, classes.DEFENCE):
        column = f"n_{name}"
        part = found.filter(pl.col(column) > 0)
        seconds = players[f"seconds_{name}"].sum()
        top = (
            part.group_by("command")
            .len()
            .sort("len", descending=True)
            .head(3)
            .with_columns((pl.col("len") / part.height).alias("share"))
        )
        rows.append(
            [
                name,
                num(part.height),
                pct(part.height / army_total),
                num(part[column].sum()),
                num(part[column].sum() / (seconds / 60), 2) if seconds else "",
                pct((part["origin"] == army.CLICKED).mean()),
                num(part.filter(pl.col("origin") == army.CLICKED)["n_army"].median()),
                ", ".join(f"{c} {pct(s, 0)}" for c, s in top.select("command", "share").rows()),
            ]
        )
    show(
        "Army gestures by the class of the units they went to "
        "(a gesture counts for every class it holds; commanders and defences when the gesture "
        "also went to the army)",
        [
            "class",
            "gestures",
            "share",
            "unit orders",
            "per unit-minute",
            "clicked",
            "median units (clicked)",
            "top commands",
        ],
        rows,
    )
    # commanders on their own: every gesture to a commander that is not a build or a job
    commander = collect(
        scan(out, "orders")
        .filter(
            (pl.col("n_commander") > 0)
            & ~pl.col("command").is_in(["BUILD", "REPAIR", "RECLAIM", "RESURRECT", "GUARD"])
        )
        .group_by("command")
        .agg(pl.len(), (pl.col("origin") == army.CLICKED).mean().alias("clicked"))
        .sort("len", descending=True)
    )
    seconds = players["seconds_commander"].sum()
    show(
        "Commanders' gestures other than builds and jobs",
        ["command", "gestures", "per commander-minute", "clicked"],
        [
            [r["command"], num(r["len"]), num(r["len"] / (seconds / 60), 3), pct(r["clicked"])]
            for r in commander.head(8).iter_rows(named=True)
        ],
    )
    # selection sizes
    clicked = found.filter(pl.col("origin") == army.CLICKED)
    rows = []
    for label, part in (
        ("clicked", clicked),
        ("formation", found.filter(pl.col("origin") == army.FORMATION)),
        ("widget", found.filter(pl.col("origin") == army.WIDGET)),
    ):
        values = part["n_army"]
        rows.append(
            [label, num(part.height)]
            + [num(values.quantile(q, "nearest")) for q in (0.25, 0.5, 0.75, 0.9, 0.99)]
            + [pct((values == 1).mean())]
        )
    show(
        "Army units per gesture",
        ["origin", "gestures", "p25", "median", "p75", "p90", "p99", "one unit"],
        rows,
    )
    by_class = []
    for name in classes.ARMY:
        part = clicked.filter(pl.col("main_class") == name)
        if part.height == 0:
            continue
        values = part["n_army"]
        by_class.append(
            [name, num(part.height)]
            + [num(values.quantile(q, "nearest")) for q in (0.5, 0.9)]
            + [pct((values == 1).mean())]
        )
    show(
        "Army units per clicked gesture, by the class most of them have",
        ["class", "gestures", "median", "p90", "one unit"],
        by_class,
    )
    # per player-minute, by skill
    found = found.join(
        players.select("match_id", "team", "skill", "role", "until_frame"),
        on=["match_id", "team"],
        how="left",
    )
    per_player = (
        found.group_by("match_id", "team")
        .agg(
            pl.len().alias("all"),
            (pl.col("origin") == army.CLICKED).sum().alias("clicked"),
            ((pl.col("origin") == army.CLICKED) & ~pl.col("repeat")).sum().alias("steps"),
            pl.col("skill").first(),
            pl.col("until_frame").first(),
        )
        .with_columns(skill_band())
    )
    everything_per_player = collect(
        everything.filter(pl.col("origin") == army.CLICKED)
        .group_by("match_id", "team")
        .agg(pl.len().alias("clicked_any"))
    )
    per_player = per_player.join(everything_per_player, on=["match_id", "team"], how="left")
    rows = []
    for band in [name for name, _, _ in SKILL_BANDS] + ["all"]:
        part = per_player if band == "all" else per_player.filter(pl.col("skill_band") == band)
        if part.height == 0:
            continue
        minutes = part["until_frame"] / (60 * SECOND)
        rows.append(
            [
                band,
                num(part.height),
                num((part["all"] / minutes).median(), 1),
                num((part["clicked"] / minutes).median(), 1),
                num((part["steps"] / minutes).median(), 1),
                pct((part["clicked"] / part["clicked_any"]).median(), 0),
            ]
        )
    show(
        "Army gestures per player-minute (median over player-games), by skill",
        ["skill band", "players", "all", "clicked", "clicked steps", "share of clicked gestures"],
        rows,
    )
    # by minute of the game
    minute = found.with_columns((pl.col("frame") // (60 * SECOND)).alias("minute"))
    by_minute = minute.group_by("minute").agg(
        pl.len().alias("all"), (pl.col("origin") == army.CLICKED).sum().alias("clicked")
    )
    alive = players.select("match_id", "team", "until_frame")
    rows = []
    for m in range(0, 20, 2):
        count = by_minute.filter(pl.col("minute").is_between(m, m + 1))
        players_there = alive.filter(pl.col("until_frame") >= (m + 2) * 60 * SECOND).height
        if players_there == 0:
            continue
        rows.append(
            [
                f"{m}-{m + 2}",
                num(count["all"].sum() / players_there / 2, 1),
                num(count["clicked"].sum() / players_there / 2, 1),
            ]
        )
    show(
        "Army gestures per player-minute, by minute of the game (mean)",
        ["minutes", "all", "clicked"],
        rows,
    )


def section_targets(out: Path) -> None:
    found = collect(
        scan(out, "orders")
        .filter(pl.col("n_army") > 0)
        .select("command", "target_kind", "target_status", "target_seen", "target_class")
    )
    show(
        "What army gestures point at",
        ["target", "gestures", "share"],
        [
            [r["target_kind"], num(r["len"]), pct(r["len"] / found.height)]
            for r in found.group_by("target_kind")
            .len()
            .sort("len", descending=True)
            .iter_rows(named=True)
        ],
    )
    units = found.filter(pl.col("target_kind") == "unit")
    resolved = units["target_status"].is_in(["own", "ally", "enemy", "gaia"])
    rows = []
    for command, part in units.with_columns(pl.Series("resolved", resolved)).group_by("command"):
        rows.append(
            [
                command[0],
                part.height,
                pct(part["resolved"].mean(), 2),
                pct((part["target_status"] == "enemy").mean()),
                pct((part["target_status"] == "own").mean()),
                pct((part["target_status"] == "ally").mean()),
                pct((part["target_status"] == "dead").mean(), 2),
                pct(
                    (part["target_seen"] == "los").sum()
                    / max((part["target_status"] == "enemy").sum(), 1)
                ),
                pct(
                    (part["target_seen"] == "radar").sum()
                    / max((part["target_status"] == "enemy").sum(), 1)
                ),
                pct(
                    (part["target_seen"] == "seen_before").sum()
                    / max((part["target_status"] == "enemy").sum(), 1)
                ),
                pct(
                    (part["target_seen"] == "never").sum()
                    / max((part["target_status"] == "enemy").sum(), 1)
                ),
            ]
        )
    rows.sort(key=lambda r: -r[1])
    show(
        "Army gestures on one unit: resolved at the frame before them",
        [
            "command",
            "gestures",
            "resolved",
            "enemy",
            "own",
            "ally",
            "dead",
            "enemy in sight",
            "on radar",
            "seen before, not now",
            "never seen",
        ],
        [[r[0], num(r[1]), *r[2:]] for r in rows[:10]],
    )
    enemy = units.filter(pl.col("target_status") == "enemy")
    show(
        "Classes of the enemy units army gestures point at",
        ["class", "share"],
        [
            [r["target_class"], pct(r["len"] / enemy.height)]
            for r in enemy.group_by("target_class")
            .len()
            .sort("len", descending=True)
            .head(10)
            .iter_rows(named=True)
        ],
    )


def section_places(out: Path) -> None:
    found = collect(
        scan(out, "orders")
        .filter(
            (pl.col("n_army") > 0)
            & pl.col("command").is_in([*PLACE_COMMANDS, "ATTACK"])
            & pl.col("target_kind").is_in(["place", "area"])
        )
        .select(
            "command",
            "origin",
            "n_army",
            *[f"n_{name}" for name in classes.ARMY],
            "d_units",
            "d_enemy",
            "d_enemy_recent",
            "d_threat",
            "d_own",
            "d_ally",
            "d_start",
            "axis",
            "closing",
            "enemies_visible",
        )
    )
    total = found.height
    place = pl.col
    category = (
        pl.when(place("d_enemy") <= NEAR)
        .then(pl.lit("at an enemy in sight or radar"))
        .when(place("d_threat") <= NEAR)
        .then(pl.lit("where own units were hurt in the last 30 s"))
        .when(place("d_own") <= NEAR)
        .then(pl.lit("at own structures"))
        .when(place("d_ally") <= NEAR)
        .then(pl.lit("at an ally's structures"))
        .when(place("d_enemy_recent") <= NEAR)
        .then(pl.lit("where an enemy was seen in the last minute"))
        .when(place("d_units") <= NEAR)
        .then(pl.lit("next to the units"))
        .when(place("d_units").is_null())
        .then(pl.lit("units' place unknown"))
        .otherwise(pl.lit("open ground"))
    )
    found = found.with_columns(category.alias("category"))
    rows = []
    categories = found.group_by("category").len().sort("len", descending=True)["category"].to_list()
    for name in categories:
        part = found.filter(pl.col("category") == name)
        row = [name, pct(part.height / total)]
        for command in PLACE_COMMANDS:
            of = found.filter(pl.col("command") == command)
            row.append(pct(part.filter(pl.col("command") == command).height / max(of.height, 1)))
        rows.append(row)
    show(
        f"Where the places of army moves and attack-moves lie (first that holds, within {NEAR})",
        ["the place is", "all", *PLACE_COMMANDS],
        rows,
    )
    rows = []
    for column, label in (
        ("d_units", "from the units' middle"),
        ("d_enemy", "from the nearest enemy in sight or radar"),
        ("d_enemy_recent", "from the nearest enemy seen in the last minute"),
        ("d_threat", "from the nearest own unit hurt in the last 30 s (when there is one)"),
        ("d_own", "from the nearest own structure"),
        ("d_ally", "from the nearest ally structure"),
        ("d_start", "from the player's start"),
    ):
        values = found[column].drop_nulls()
        rows.append(
            [label, pct(values.len() / total)]
            + [num(values.quantile(q, "nearest")) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        )
    show(
        "Distances of army places (map units)",
        ["distance", "known", "p10", "p25", "median", "p75", "p90"],
        rows,
    )
    rows = []
    for name in classes.ARMY:
        part = found.filter(pl.col(f"n_{name}") * 2 > pl.col("n_army"))
        if part.height < 100:
            continue
        rows.append(
            [
                name,
                num(part.height),
                num(part["d_units"].median()),
                num(part["d_enemy"].median()),
                num(part["axis"].median(), 2),
                pct((part["closing"] < -100).mean()),
                pct((part["closing"] > 100).mean()),
            ]
        )
    show(
        "Army places by the class most units have: distance moved, distance to the enemy, "
        "how far along the way from the player's start to the enemy's (0 own start, 1 the "
        "enemy's), and whether the place is nearer to or farther from the nearest enemy than "
        "the units are (by more than 100)",
        ["class", "gestures", "move", "to enemy", "along the way", "toward the enemy", "away"],
        rows,
    )


# --- threats and answers


def section_episodes(out: Path) -> pl.DataFrame:
    episodes = collect(scan(out, "episodes"))
    players = collect(scan(out, "players")).select(
        "match_id", "team", "role", "skill", "until_frame"
    )
    episodes = episodes.join(players, on=["match_id", "team"], how="left").with_columns(
        skill_band(), (pl.col("frame") / (60 * SECOND)).alias("minute")
    )
    player_games = players.height
    # attacker class
    found = pl.read_parquet(out / "unit_classes.parquet").select(
        pl.col("unit_def").alias("by_def"), pl.col("class").alias("by_class")
    )
    episodes = episodes.join(found, on="by_def", how="left")
    rows = []
    for kind in army.EPISODE_KINDS:
        part = episodes.filter(pl.col("kind") == kind)
        rows.append(
            [
                kind,
                num(part.height),
                num(part.height / player_games, 2),
                num(part["minute"].quantile(0.25), 1),
                num(part["minute"].median(), 1),
                num(part["minute"].quantile(0.75), 1),
                num(part["events"].median()),
                pct((part["lost"] > 0).mean()),
                num(part["metal_lost"].median()),
            ]
        )
    show(
        "Threats (episodes ending a minute of quiet; responses need 60 s of game after them)",
        [
            "kind",
            "episodes",
            "per player-game",
            "minute p25",
            "median",
            "p75",
            "events median",
            "with a loss",
            "metal lost median",
        ],
        rows,
    )
    # by minute
    rows = []
    for kind in army.EPISODE_KINDS:
        part = episodes.filter(pl.col("kind") == kind)
        row = [kind]
        for low in range(0, 20, 4):
            row.append(
                num(
                    part.filter(pl.col("minute").is_between(low, low + 4, closed="left")).height
                    / player_games,
                    2,
                )
            )
        rows.append(row)
    show(
        "Threats per player-game, by minute",
        ["kind", *[f"{m}-{m + 4}" for m in range(0, 20, 4)]],
        rows,
    )
    # by role
    roles = ["front", "front/tech", "tech", "air", "sea"]
    role_players = players.group_by("role").len()
    rows = []
    for kind in army.EPISODE_KINDS:
        part = episodes.filter(pl.col("kind") == kind)
        row = [kind]
        for role in roles:
            count = role_players.filter(pl.col("role") == role)["len"].sum()
            of = part.filter(pl.col("role") == role)
            row.append(f"{num(of.height / max(count, 1), 2)} ({num(of['minute'].median(), 1)})")
        rows.append(row)
    show(
        "Threats per player-game by position role (median minute of the first in brackets "
        "is of all threats)",
        ["kind", *roles],
        rows,
    )
    # attackers
    rows = []
    for kind in ("economy", "front", "away", "commander", "sighted"):
        part = episodes.filter((pl.col("kind") == kind) & pl.col("by_class").is_not_null())
        top = part.group_by("by_class").len().sort("len", descending=True).head(5)
        rows.append(
            [kind, num(part.height)]
            + [", ".join(f"{c} {pct(n / part.height, 0)}" for c, n in top.rows())]
        )
    show(
        "Who began a threat (class of the first known attacker or unit seen)",
        ["kind", "known", "classes"],
        rows,
    )
    return episodes


RESPONSE_LABELS = {
    "orders": "any order",
    "clicked": "clicked order",
    "army": "army order",
    "army_clicked": "clicked army order",
    "army_toward": "army sent to the place",
    "army_away": "army near it sent away",
    "attack_unit": "attack on a unit",
    "defence": "defence ordered",
    "defence_near": "defence ordered near it",
    "defence_aa": "anti-air defence ordered",
    "factory": "factory order",
    "factory_army": "factory order for army",
    "factory_aa": "factory order for anti-air",
    "builder_move": "builders near it moved",
    "builder_away": "builders near it sent away",
    "repair_near": "repair near it",
}


def section_responses(episodes: pl.DataFrame) -> None:
    paired = episodes.filter(pl.col("control_frame").is_not_null())
    print(
        f"\n{episodes.height:,} threats with 60 s of game after them; "
        f"{paired.height:,} ({pct(paired.height / max(episodes.height, 1))}) have a control "
        "moment of the same player without a threat within 60 s, at most 3 minutes away."
    )
    for window in (15, 60):
        rows = []
        for name, label in RESPONSE_LABELS.items():
            row = [label]
            for kind in army.EPISODE_KINDS:
                part = paired.filter(pl.col("kind") == kind)
                after = (part[f"{name}_{window}"] > 0).mean()
                control = (part[f"c_{name}_{window}"] > 0).mean()
                row.append(f"{pct(after, 0)} / {pct(control, 0)}")
            rows.append(row)
        show(
            f"Share of threats with at least one such order within {window} s, after the "
            "threat / at the control moment (same player, same place)",
            ["order", *army.EPISODE_KINDS],
            rows,
        )
    rows = []
    for kind in army.EPISODE_KINDS:
        part = paired.filter(pl.col("kind") == kind)
        answer = part["answer_s"]
        control = part["c_answer_s"]
        rows.append(
            [
                kind,
                num(part.height),
                pct(answer.is_not_null().mean()),
                pct(control.is_not_null().mean()),
                num(answer.quantile(0.25), 1),
                num(answer.median(), 1),
                num(answer.quantile(0.75), 1),
                num(control.median(), 1),
            ]
        )
    show(
        "Time to the first clicked answer (army sent to the place or away from it, an attack "
        "or a defence or repair near it, builders sent away), within 60 s",
        [
            "kind",
            "threats",
            "answered",
            "control",
            "p25 (s)",
            "median (s)",
            "p75 (s)",
            "control median (s)",
        ],
        rows,
    )
    rows = []
    for band in [name for name, _, _ in SKILL_BANDS]:
        part = paired.filter(pl.col("skill_band") == band)
        if part.height == 0:
            continue
        row = [band, num(part.height)]
        for kind in ("economy", "front", "commander", "sighted"):
            of = part.filter(pl.col("kind") == kind)
            lift = of["answer_s"].is_not_null().mean() - of["c_answer_s"].is_not_null().mean()
            row.append(
                f"{pct(of['answer_s'].is_not_null().mean(), 0)} "
                f"(+{num(100 * lift, 0)}), {num(of['answer_s'].median(), 1)} s"
            )
        rows.append(row)
    show(
        "Answered within 60 s by skill (in brackets: points above the control), median time",
        ["skill band", "threats", "economy", "front", "commander", "sighted"],
        rows,
    )
    rows = []
    for kind in army.EPISODE_KINDS:
        part = episodes.filter(pl.col("kind") == kind)
        rows.append(
            [
                kind,
                num(part["own_army_at"].mean(), 1),
                num(part["own_army_after"].mean(), 1),
                num(part["ally_army_at"].mean(), 1),
                num(part["ally_army_after"].mean(), 1),
                pct((part["ally_army_after"] > part["ally_army_at"]).mean()),
            ]
        )
    show(
        f"Army units within {army.AROUND_THREAT} of the threat, at its start and 60 s later (mean)",
        ["kind", "own at", "own after", "allies' at", "allies' after", "more allied after"],
        rows,
    )
    # air raids: anti-air answers
    air = paired.filter(pl.col("by_class") == classes.AIR)
    ground = paired.filter(
        pl.col("by_class").is_in(list(classes.ARMY)) & (pl.col("by_class") != classes.AIR)
    )

    def pair(part: pl.DataFrame, name: str) -> str:
        after = (part[f"{name}_60"] > 0).mean()
        return f"{pct(after)} / {pct((part[f'c_{name}_60'] > 0).mean())}"

    rows = [
        [
            label,
            num(part.height),
            pair(part, "factory_aa"),
            pair(part, "defence_aa"),
            pair(part, "defence"),
        ]
        for label, part in (("by aircraft", air), ("by ground or sea units", ground))
    ]
    show(
        "Counters within 60 s of a threat by its attacker (after / control)",
        ["threat", "threats", "anti-air from factories", "anti-air defence", "any defence"],
        rows,
    )


# --- fights


def fight_frame(out: Path) -> pl.DataFrame:
    fights = collect(scan(out, "fights"))
    fights = fights.with_columns(
        (pl.col("a_metal_lost") + pl.col("b_metal_lost")).alias("metal_lost"),
        ((pl.col("a_hurt") > 0) & (pl.col("b_hurt") > 0)).alias("exchange"),
    )
    return fights


def section_fights(out: Path) -> None:
    fights = fight_frame(out)
    games = fights["match_id"].n_unique()
    real = fights.filter(pl.col("exchange") & (pl.col("metal_lost") >= 200))
    rows = []
    for label, part in (
        ("all", fights),
        ("both sides hurt", fights.filter("exchange")),
        ("both hurt, 200 metal lost or more", real),
    ):
        rows.append(
            [
                label,
                num(part.height),
                num(part.height / games, 1),
                num(part["duration_s"].median(), 1),
                num(part["duration_s"].quantile(0.9), 1),
                num((part["a_hurt"] + part["b_hurt"]).median()),
                num((part["a_hurt"] + part["b_hurt"]).quantile(0.9)),
                num(part["metal_lost"].median()),
                num(part["metal_lost"].quantile(0.9)),
            ]
        )
    show(
        "Fights",
        [
            "fights",
            "count",
            "per game",
            "duration median (s)",
            "p90",
            "units hurt median",
            "p90",
            "metal lost median",
            "p90",
        ],
        rows,
    )
    real = real.with_columns(
        pl.max_horizontal("a_metal_lost", "b_metal_lost").alias("worse"),
        pl.min_horizontal("a_metal_lost", "b_metal_lost").alias("better"),
    )
    ratio = real["worse"] / real["better"].clip(1)
    show(
        "How one-sided fights are (both hurt, 200 metal lost or more): the loser's losses "
        "against the winner's",
        ["fights", "even (under 1.5:1)", "1.5 to 3:1", "3:1 or more", "winner lost nothing"],
        [
            [
                num(real.height),
                pct((ratio < 1.5).mean()),
                pct(((ratio >= 1.5) & (ratio < 3)).mean()),
                pct((ratio >= 3).mean()),
                pct((real["better"] == 0).mean()),
            ]
        ],
    )
    # orders during fights
    sides = pl.concat(
        [
            real.select(
                pl.col(f"{side}_orders").alias("orders"),
                pl.col(f"{side}_orders_clicked").alias("clicked"),
                pl.col(f"{side}_attack_unit").alias("attack_unit"),
                pl.col(f"{side}_retreat").alias("retreat"),
                pl.col(f"{side}_reinforce").alias("reinforce"),
                pl.col(f"{side}_fight_moves").alias("moves"),
                pl.col(f"{side}_attack_moves").alias("attack_moves"),
                pl.col(f"{side}_army_units").alias("units"),
                pl.col(f"{side}_players").alias("players"),
                "duration_s",
                (pl.col(f"{side}_metal_lost") < pl.col(f"{other}_metal_lost")).alias("won"),
            )
            for side, other in (("a", "b"), ("b", "a"))
        ]
    ).filter(pl.col("units") > 0)
    minutes = (sides["duration_s"] + 5) / 60
    rows = []
    for label, part in (
        ("all sides", sides),
        ("winners", sides.filter("won")),
        ("losers", sides.filter(~pl.col("won"))),
    ):
        m = (part["duration_s"] + 5) / 60
        rows.append(
            [
                label,
                num(part.height),
                num((part["orders"] / part["units"]).median(), 2),
                num((part["clicked"] / m / part["players"].clip(1)).median(), 1),
                pct((part["attack_unit"] > 0).mean()),
                pct((part["retreat"] > 0).mean()),
                pct((part["reinforce"] > 0).mean()),
                pct((part["attack_moves"] / part["orders"].clip(1)).mean()),
            ]
        )
    show(
        "Orders of each side to its army around a fight (from 5 s before it to its end; "
        "both hurt, 200 metal lost or more; sides with army there)",
        [
            "sides",
            "count",
            "orders per unit",
            "clicked per player-minute",
            "with an attack on a unit",
            "with a retreat",
            "with reinforcements",
            "share of attack-moves",
        ],
        rows,
    )
    del minutes
    section_fight_winner(real)


def fight_features(frame: pl.DataFrame, which: Sequence[str]) -> np.ndarray:
    columns = []

    def log_ratio(a: str, b: str) -> pl.Expr:
        return (pl.col(a) + 50).log() - (pl.col(b) + 50).log()

    if "army" in which:
        columns.append(log_ratio("a_army_metal", "b_army_metal"))
        columns.append((pl.col("a_army_metal") + pl.col("b_army_metal") + 1).log())
    if "wide" in which:
        columns.append(log_ratio("a_army_wide", "b_army_wide"))
    if "peak" in which:
        columns.append(log_ratio("a_army_peak", "b_army_peak"))
    if "defence" in which:
        columns.append(log_ratio("a_defence_metal", "b_defence_metal"))
        columns.append((pl.col("a_commander") - pl.col("b_commander")).cast(pl.Float64))
    if "home" in which:
        columns.append((pl.col("b_home_distance") - pl.col("a_home_distance")).fill_null(0) / 1000)
    if "composition" in which:
        for name in classes.ARMY:
            columns.append(
                pl.col(f"a_metal_{name}") / (pl.col("a_army_metal") + 1)
                - pl.col(f"b_metal_{name}") / (pl.col("b_army_metal") + 1)
            )
    if "skill" in which:
        columns.append((pl.col("a_skill") - pl.col("b_skill")).fill_null(0) / 10)
    if "orders" in which:
        for name in ("orders", "attack_unit", "retreat", "reinforce"):
            columns.append((pl.col(f"a_{name}") + 1).log() - (pl.col(f"b_{name}") + 1).log())
    return frame.select(*[c.alias(f"f{i}") for i, c in enumerate(columns)]).fill_null(0).to_numpy()


def section_fight_winner(real: pl.DataFrame) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    decided = real.filter(pl.col("a_metal_lost") != pl.col("b_metal_lost")).with_columns(
        (pl.col("a_metal_lost") < pl.col("b_metal_lost")).alias("a_wins")
    )
    stronger = decided.with_columns(
        (
            pl.max_horizontal("a_army_metal", "b_army_metal")
            / pl.min_horizontal("a_army_metal", "b_army_metal").clip(50)
        ).alias("ratio"),
        ((pl.col("a_army_metal") > pl.col("b_army_metal")) == pl.col("a_wins")).alias(
            "stronger_wins"
        ),
        ((pl.col("a_attacker_metal") > pl.col("b_attacker_metal")) == pl.col("a_wins")).alias(
            "more_firing_wins"
        ),
        ((pl.col("a_army_wide") > pl.col("b_army_wide")) == pl.col("a_wins")).alias("wide_wins"),
        ((pl.col("a_army_peak") > pl.col("b_army_peak")) == pl.col("a_wins")).alias("peak_wins"),
    )
    rows = []
    for label, low, high in (
        ("under 1.5:1", 0, 1.5),
        ("1.5 to 3:1", 1.5, 3),
        ("3:1 or more", 3, math.inf),
    ):
        part = stronger.filter((pl.col("ratio") >= low) & (pl.col("ratio") < high))
        rows.append([label, num(part.height), pct(part["stronger_wins"].mean())])
    show(
        "The side with more army within reach when the fight began loses less metal, by how "
        "much more it had",
        ["army ratio", "fights", "stronger side loses less"],
        rows,
    )
    show(
        "Other measures of strength: the side that had more loses less metal (attackers: "
        "the units known to have hurt the other side, from first hits and kills)",
        [
            "fights",
            "attackers worth more",
            "more army within 2,500 at the start",
            "more army there at the peak",
        ],
        [
            [
                num(stronger.height),
                pct(stronger["more_firing_wins"].mean()),
                pct(stronger["wide_wins"].mean()),
                pct(stronger["peak_wins"].mean()),
            ]
        ],
    )

    def stronger_rate(part: pl.DataFrame, column: str) -> str:
        part = part.filter(pl.col(f"a_{column}") != pl.col(f"b_{column}"))
        wins = (pl.col(f"a_{column}") > pl.col(f"b_{column}")) == pl.col("a_wins")
        return f"{pct(part.select(wins.mean()).item())} of {num(part.height)}"

    army_only = decided.filter(
        (pl.col("a_defence_metal") == 0)
        & (pl.col("b_defence_metal") == 0)
        & (pl.col("a_commander") == 0)
        & (pl.col("b_commander") == 0)
    )
    sizeable = army_only.filter(pl.min_horizontal("a_army_metal", "b_army_metal") >= 300)
    show(
        "The stronger side loses less metal, by kind of fight (army: within reach at the "
        "start; peak: the most there during the fight)",
        ["fights", "by army at the start", "by army at the peak"],
        [
            [label, stronger_rate(part, "army_metal"), stronger_rate(part, "army_peak")]
            for label, part in (
                ("all", decided),
                ("no defence or commander within reach", army_only),
                ("... and both sides with 300 metal of army or more", sizeable),
            )
        ],
    )
    home = decided.with_columns(
        (pl.col("a_army_metal") > pl.col("b_army_metal")).alias("a_stronger"),
        (pl.col("a_home_distance") < pl.col("b_home_distance")).alias("a_home"),
    )
    rows = []
    for stronger in (True, False):
        for at_home in (True, False):
            part = home.filter((pl.col("a_stronger") == stronger) & (pl.col("a_home") == at_home))
            rows.append(
                [
                    "more" if stronger else "less",
                    "nearer its start" if at_home else "farther from its start",
                    num(part.height),
                    pct(part["a_wins"].mean()),
                ]
            )
    show(
        "Who loses less metal, by army at the start and by whose side of the map the fight is on",
        ["the side has army", "the fight is", "fights", "the side loses less"],
        rows,
    )
    train = decided.filter(pl.col("split") == "train")
    valid = decided.filter(pl.col("split") == "validation")
    rows = []
    base = ("army", "wide", "defence")
    sets = (
        ("more army near it at the start wins", None),
        ("army within reach at the start", ("army",)),
        ("+ army within 2,500 at the start", ("army", "wide")),
        ("+ defences and commanders", base),
        ("+ nearer home", (*base, "home")),
        ("+ composition", (*base, "home", "composition")),
        ("+ skill", (*base, "home", "composition", "skill")),
        ("+ orders during the fight", (*base, "home", "composition", "skill", "orders")),
    )
    for label, which in sets:
        if which is None:
            guess = (valid["a_army_metal"] > valid["b_army_metal"]).to_numpy()
            truth = valid["a_wins"].to_numpy()
            tie = (valid["a_army_metal"] == valid["b_army_metal"]).to_numpy()
            accuracy = float(np.where(tie, 0.5, guess == truth).mean())
            rows.append([label, pct(accuracy), ""])
            continue
        model = LogisticRegression(max_iter=2000)
        model.fit(fight_features(train, which), train["a_wins"].to_numpy())
        x_valid = fight_features(valid, which)
        probability = model.predict_proba(x_valid)[:, 1]
        truth = valid["a_wins"].to_numpy()
        rows.append(
            [
                label,
                pct(float(((probability > 0.5) == truth).mean())),
                num(roc_auc_score(truth, probability), 3),
            ]
        )
    model = LogisticRegression(max_iter=2000)
    model.fit(fight_features(train, ("peak",)), train["a_wins"].to_numpy())
    probability = model.predict_proba(fight_features(valid, ("peak",)))[:, 1]
    truth = valid["a_wins"].to_numpy()
    rows.append(
        [
            "only the most army each side had there during the fight (not known before it)",
            pct(float(((probability > 0.5) == truth).mean())),
            num(roc_auc_score(truth, probability), 3),
        ]
    )
    show(
        f"Predicting who loses less metal in a fight (logistic regression trained on "
        f"{train.height:,} fights of the training games, scored on {valid.height:,} of the "
        "validation games)",
        ["inputs", "accuracy", "AUC"],
        rows,
    )


# --- baselines


def section_baselines(out: Path) -> None:
    found = collect(
        scan(out, "orders")
        .filter(pl.col("split") == "validation")
        .select(
            "match_id",
            "team",
            "frame",
            "command",
            "origin",
            "lead_unit",
            "n_army",
            "n_builder",
            "n_commander",
            "target_kind",
            "target_status",
            "target_seen",
            "target_rank",
            "enemies_visible",
            "build_class",
            "d_units",
            "d_enemy",
            "d_enemy_recent",
            "d_threat",
            "d_threat_structure",
            "d_prev",
            "d_own",
            "d_start",
            "axis",
        )
    ).with_columns(
        (
            (pl.col("command") == pl.col("command").shift(1))
            & (pl.col("lead_unit") == pl.col("lead_unit").shift(1))
            & (pl.col("frame") - pl.col("frame").shift(1) <= REPEAT_FRAMES)
        )
        .over(["match_id", "team"], order_by="frame")
        .fill_null(False)
        .alias("repeat")
    )
    attack = found.filter(
        (pl.col("n_army") > 0)
        & pl.col("command").is_in(["ATTACK", "UNIT_SET_TARGET"])
        & (pl.col("target_status") == "enemy")
        & pl.col("target_seen").is_in(["los", "radar"])
        & ~pl.col("repeat")
    )
    rows = []
    for command, part in sorted(attack.group_by("command"), key=lambda g: g[0][0]):
        rank = part["target_rank"].drop_nulls()
        rows.append(
            [
                command[0],
                num(part.height),
                num(part["enemies_visible"].median()),
                pct((rank == 0).mean()),
                pct((rank < 3).mean()),
                pct((rank < 10).mean()),
                num(rank.median()),
            ]
        )
    show(
        "Attacks on an enemy unit in sight or radar: the rank of the target among the enemies "
        "the team saw, by distance from the units' middle (validation games, first of each run)",
        [
            "command",
            "gestures",
            "enemies seen median",
            "nearest",
            "3 nearest",
            "10 nearest",
            "median rank",
        ],
        rows,
    )
    place = found.filter(
        (pl.col("n_army") > 0)
        & pl.col("command").is_in(list(PLACE_COMMANDS))
        & (pl.col("target_kind") == "place")
        & ~pl.col("repeat")
    )
    rows = []
    for label, part in (
        ("all", place),
        ("clicked", place.filter(pl.col("origin") == army.CLICKED)),
        ("a unit hurt in the last 30 s", place.filter(pl.col("d_threat").is_not_null())),
        (
            "a structure hurt in the last 30 s",
            place.filter(pl.col("d_threat_structure").is_not_null()),
        ),
    ):
        row = [label, num(part.height)]
        for column in ("d_units", "d_enemy", "d_threat", "d_threat_structure", "d_prev", "d_own"):
            for radius in (NEAR, FAR):
                row.append(pct((part[column] <= radius).fill_null(False).mean()))
        best = part.select(
            (pl.min_horizontal("d_enemy", "d_threat", "d_prev", "d_own") <= NEAR).fill_null(False)
        ).to_series()
        row.append(pct(best.mean()))
        rows.append(row)
    show(
        "Places of army moves and attack-moves (validation, first of each run): share within "
        f"{NEAR} / {FAR} map units of what a simple rule would pick",
        [
            "orders",
            "count",
            f"stay (units) {NEAR}",
            FAR,
            f"nearest enemy seen {NEAR}",
            FAR,
            f"nearest own unit hurt {NEAR}",
            FAR,
            f"nearest own structure hurt {NEAR}",
            FAR,
            f"previous order's place {NEAR}",
            FAR,
            f"nearest own structure {NEAR}",
            FAR,
            f"any of the four {NEAR}",
        ],
        rows,
    )
    defences = found.filter(
        (pl.col("command") == "BUILD") & (pl.col("build_class") == classes.DEFENCE)
    )
    rows = []
    for label, part in (
        ("all", defences),
        ("an own unit hurt in the last 30 s", defences.filter(pl.col("d_threat").is_not_null())),
        (
            "an enemy seen in the last minute",
            defences.filter(pl.col("d_enemy_recent").is_not_null()),
        ),
    ):
        rows.append(
            [
                label,
                num(part.height),
                num(part["d_units"].median()),
                num(part["d_own"].median()),
                num(part["d_enemy_recent"].median()),
                pct((part["d_enemy_recent"] <= FAR).fill_null(False).mean()),
                num(part["d_threat"].median()),
                pct((part["d_threat"] <= FAR).fill_null(False).mean()),
                num(part["axis"].median(), 2),
            ]
        )
    others = found.filter(
        (pl.col("command") == "BUILD") & (pl.col("build_class") == classes.STRUCTURE)
    )
    rows.append(
        [
            "other structures, for comparison",
            num(others.height),
            num(others["d_units"].median()),
            num(others["d_own"].median()),
            num(others["d_enemy_recent"].median()),
            pct((others["d_enemy_recent"] <= FAR).fill_null(False).mean()),
            num(others["d_threat"].median()),
            pct((others["d_threat"] <= FAR).fill_null(False).mean()),
            num(others["axis"].median(), 2),
        ]
    )
    show(
        "Where defences are ordered (validation): distances in map units, median",
        [
            "defence orders",
            "count",
            "from the builder",
            "from own structures",
            "from the last enemy seen",
            f"within {FAR}",
            "from a unit hurt",
            f"within {FAR}",
            "along the way to the enemy",
        ],
        rows,
    )


def section_hurt(out: Path) -> None:
    hurt = collect(scan(out, "hurt").group_by("how", "moves").agg(pl.col("events").sum()))
    total = hurt["events"].sum()
    names = {
        "hit": "first hit by an enemy team",
        "damaged": "health drop between snapshots",
        "lost": "destroyed",
    }
    rows = [
        [
            names[r["how"]],
            "moves" if r["moves"] else "structure",
            num(r["events"]),
            pct(r["events"] / total),
        ]
        for r in hurt.sort("how", "moves").iter_rows(named=True)
    ]
    show(
        "How the damage that makes threats and fights was seen",
        ["seen as", "unit", "events", "share"],
        rows,
    )


def report(out: Path) -> None:
    pl.Config.set_tbl_rows(100)
    section_orders(out)
    section_targets(out)
    section_places(out)
    episodes = section_episodes(out)
    section_responses(episodes)
    section_fights(out)
    section_baselines(out)
    section_hurt(out)
