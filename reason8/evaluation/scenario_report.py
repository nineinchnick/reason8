"""Measure metadata and summary formatting for scripted scenario runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

#: Latency budget (ms) enforced by the hard health summary.
DECISION_MS_BUDGET = 50.0


@dataclass(frozen=True, kw_only=True)
class MeasureSpec:
    """Display unit, interpretation guide, and plain-English meaning of a measure."""

    unit: str
    guide: str
    meaning: str


@dataclass(frozen=True, kw_only=True)
class StartContext:
    """Starting force and economy context used in scenario summary headers and outcomes."""

    minutes: float
    bot_seats: int
    bot_fighting_metal: int
    bot_build_power: int
    bot_extractors: int
    enemy_fighting_metal: int
    enemy_has_commander: bool
    bot_has_commander: bool = True


@dataclass(frozen=True, kw_only=True)
class _HealthCheck:
    measure: str
    stat: str
    label: str
    threshold: float
    comparison: str  # "ge" or "le"


#: Single frozen specification for hard health checks shown above scenario tables.
_HEALTH_CHECKS: tuple[_HealthCheck, ...] = (
    _HealthCheck(
        measure="governor_ok",
        stat="min",
        label="governor",
        threshold=1.0,
        comparison="ge",
    ),
    _HealthCheck(
        measure="max_decision_ms",
        stat="max",
        label="latency",
        threshold=DECISION_MS_BUDGET,
        comparison="le",
    ),
)

#: The measures of a game, ordered by what decision they answer (fight outcome, base and
#: economy, bot health and timing, then legacy threat-model events).
MEASURE_SPECS: dict[str, MeasureSpec] = {
    "fighter_exchange_pct": MeasureSpec(
        unit="%",
        guide="50 = even, >50 favorable",
        meaning="enemy / (enemy + bot) combat fighter metal destroyed across the scenario",
    ),
    "army_arrived_30s": MeasureSpec(
        unit="metal",
        guide=">0 local gain, <0 drop",
        meaning="net change in bot fighting army within 1,000 elmos in first 30 s of combat",
    ),
    "fighters_lost": MeasureSpec(
        unit="units",
        guide="lower",
        meaning="bot mobile non-builder units destroyed (includes transports/scouts)",
    ),
    "enemy_killed": MeasureSpec(
        unit="units",
        guide="higher",
        meaning="enemy units destroyed",
    ),
    "killed_value": MeasureSpec(
        unit="metal eq",
        guide="higher",
        meaning="enemy finished units destroyed (metal + energy / 60)",
    ),
    "lost_value": MeasureSpec(
        unit="metal eq",
        guide="lower",
        meaning="bot finished units destroyed (metal + energy / 60)",
    ),
    "damage_dealt": MeasureSpec(
        unit="HP",
        guide="higher",
        meaning="damage bot units dealt to enemy units",
    ),
    "damage_taken": MeasureSpec(
        unit="HP",
        guide="lower",
        meaning="damage enemy units dealt to bot units",
    ),
    "commander_lost": MeasureSpec(
        unit="count",
        guide="0 = none lost",
        meaning="finished unreclaimed bot commanders destroyed",
    ),
    "commander_health": MeasureSpec(
        unit="%",
        guide="higher (floored %)",
        meaning="lowest sampled health across bot commanders (0 if destroyed or <1%)",
    ),
    "enemy_commander_lost": MeasureSpec(
        unit="count",
        guide="higher if enemy has com",
        meaning="enemy commanders destroyed",
    ),
    "extractors_lost": MeasureSpec(
        unit="count",
        guide="lower",
        meaning="bot metal extractors destroyed",
    ),
    "extractors_end": MeasureSpec(
        unit="count",
        guide="higher (vs start)",
        meaning="bot metal extractors standing at end",
    ),
    "extractors_mean": MeasureSpec(
        unit="count",
        guide="higher (vs start)",
        meaning="bot metal extractors standing, time-averaged",
    ),
    "structures_lost": MeasureSpec(
        unit="count",
        guide="lower",
        meaning="bot structures destroyed (extractors included)",
    ),
    "builders_lost": MeasureSpec(
        unit="count",
        guide="lower",
        meaning="bot builders destroyed (commander included)",
    ),
    "fighting_army_metal_end": MeasureSpec(
        unit="metal",
        guide="higher (vs start)",
        meaning="bot surviving fighting army at end",
    ),
    "metal_income": MeasureSpec(
        unit="metal/s",
        guide="higher",
        meaning="bot metal income at end",
    ),
    "build_power_per_metal_s": MeasureSpec(
        unit="BP per metal/s",
        guide="reference: 45-70 in 8v8",
        meaning="surviving eligible builder BP / final combined metal/s (omitted if <=0)",
    ),
    "governor_ok": MeasureSpec(
        unit="pass",
        guide="1 = defer pass, 0 = failed",
        meaning="all bot seats passed command-budget defer window checks (omitted if off/count)",
    ),
    "max_decision_ms": MeasureSpec(
        unit="ms",
        guide="<=50 budget",
        meaning="slowest logged builder, general, retreat, or legacy army decision",
    ),
    "general_decisions": MeasureSpec(
        unit="decisions",
        guide="sum over bot seats",
        meaning="army general decisions issued across active bot seats",
    ),
    "seen_s": MeasureSpec(
        unit="s",
        guide="earlier = faster",
        meaning="game second enemy first appeared in sight or radar",
    ),
    "first_hurt_s": MeasureSpec(
        unit="s",
        guide="info",
        meaning="damage-window second enemy first hit a bot unit (any hit)",
    ),
    "first_loss_s": MeasureSpec(
        unit="s",
        guide="later = better",
        meaning="game second bot first lost a unit",
    ),
    "fighters_hit_s": MeasureSpec(
        unit="s",
        guide="earlier = faster",
        meaning="damage-window second a bot mobile non-builder first hit an enemy",
    ),
    "threats": MeasureSpec(
        unit="count",
        guide="info",
        meaning="legacy threat-model threats opened",
    ),
    "first_threat_s": MeasureSpec(
        unit="s",
        guide="earlier = faster",
        meaning="game second first legacy threat began",
    ),
    "answers": MeasureSpec(
        unit="count",
        guide="info",
        meaning="legacy threat-model orders given",
    ),
    "first_answer_s": MeasureSpec(
        unit="s",
        guide="earlier = faster",
        meaning="game second first legacy threat-model order was given",
    ),
    "sends": MeasureSpec(
        unit="count",
        guide="info",
        meaning="legacy threat-model sends to a threat",
    ),
    "first_send_s": MeasureSpec(
        unit="s",
        guide="earlier = faster",
        meaning="game second first legacy threat-model send was given",
    ),
    "units_sent": MeasureSpec(
        unit="units",
        guide="info",
        meaning="army units ordered by first legacy threat-model send",
    ),
}

MEASURES: dict[str, str] = {name: spec.meaning for name, spec in MEASURE_SPECS.items()}

_THREAT_MODEL_MEASURES = frozenset(
    {
        "threats",
        "first_threat_s",
        "answers",
        "first_answer_s",
        "sends",
        "first_send_s",
        "units_sent",
    }
)


def spread_text(
    table: Mapping[str, Mapping],
    *,
    played_games: int | None = None,
    ok_games: int | None = None,
    general_requested: bool = False,
    start_context: StartContext | None = None,
) -> str:
    """Render hard health checks, objective outcomes, and the per-measure spread table."""
    show_threat_model = any(
        (row := table.get(name)) is not None
        and (row.get("max") not in (None, 0) or row.get("mean") not in (None, 0))
        for name in _THREAT_MODEL_MEASURES
    )
    visible = [
        (name, row)
        for name, row in table.items()
        if (show_threat_model or name not in _THREAT_MODEL_MEASURES)
        and (name != "general_decisions" or row.get("games", 0) > 0 or general_requested)
    ]
    if not visible:
        visible = list(table.items())
    if not visible:
        return "No measures to display."

    name_width = max([len("measure"), *(len(name) for name, _ in visible)])
    unit_width = max(
        [
            len("unit"),
            *(
                len(spec.unit)
                for name, _ in visible
                if (spec := MEASURE_SPECS.get(name)) is not None
            ),
        ]
    )
    guide_width = max(
        [
            len("guide"),
            *(
                len(spec.guide)
                for name, _ in visible
                if (spec := MEASURE_SPECS.get(name)) is not None
            ),
        ]
    )

    lines = [_health_checks_line(table, played_games=played_games, ok_games=ok_games)]
    if (outcome_line := _outcome_line(table, start_context=start_context)) is not None:
        lines.append(outcome_line)
    lines.append(
        f"{'measure':<{name_width}}  {'unit':<{unit_width}}  {'games':>5} {'mean':>8} "
        f"{'sd':>7} {'min':>8} {'max':>8}  {'guide':<{guide_width}}  meaning"
    )
    for name, row in visible:
        spec = MEASURE_SPECS.get(name)
        unit = spec.unit if spec is not None else ""
        guide = spec.guide if spec is not None else ""
        meaning = spec.meaning if spec is not None else ""
        if name == "general_decisions" and general_requested and row.get("games", 0) <= 0:
            meaning = f"{meaning} (event data incomplete)" if meaning else "(event data incomplete)"
        lines.append(
            f"{name:<{name_width}}  {unit:<{unit_width}}  {row.get('games', 0):>5} "
            f"{_cell(row.get('mean')):>8} {_cell(row.get('sd')):>7} {_cell(row.get('min')):>8} "
            f"{_cell(row.get('max')):>8}  {guide:<{guide_width}}  {meaning}"
        )
    return "\n".join(lines)


def _health_checks_line(
    table: Mapping[str, Mapping],
    *,
    played_games: int | None,
    ok_games: int | None,
) -> str:
    failed_games = 0
    if played_games is not None and ok_games is not None and ok_games < played_games:
        failed_games = played_games - ok_games
    inferred_games = max((int(row.get("games", 0)) for row in table.values()), default=0)
    expected_games = ok_games if ok_games is not None else inferred_games

    statuses: list[tuple[str, str]] = []
    for check in _HEALTH_CHECKS:
        statuses.append(_evaluate_health_check(check, table.get(check.measure), expected_games))

    all_passed = (
        failed_games == 0 and expected_games > 0 and all(status == "pass" for status, _ in statuses)
    )
    details = [text for _, text in statuses]
    if all_passed:
        return f"Health checks: all clear ({'; '.join(details)})"
    parts: list[str] = []
    if failed_games > 0 and played_games is not None:
        parts.append(f"{failed_games}/{played_games} failed")
    parts.extend(details)
    return "Health checks: " + "; ".join(parts)


def _evaluate_health_check(
    check: _HealthCheck,
    row: Mapping | None,
    expected_games: int,
) -> tuple[str, str]:
    games = int(row.get("games", 0)) if row is not None else 0
    stat_value = row.get(check.stat) if row is not None else None
    if games <= 0 or stat_value is None:
        if check.measure == "governor_ok":
            return "unavailable", f"{check.label} limits not enforced / unavailable"
        return "unavailable", f"{check.label} unavailable"

    passed = (
        stat_value >= check.threshold if check.comparison == "ge" else stat_value <= check.threshold
    )
    if not passed:
        if check.measure == "governor_ok":
            return (
                "failed",
                f"{check.label} FAILED (min {stat_value:g}, mean {_cell(row.get('mean'))})",
            )
        return (
            "failed",
            f"{check.label} FAILED (worst {stat_value:g} ms > {check.threshold:g} ms)",
        )

    if expected_games > 0 and games < expected_games:
        if check.measure == "governor_ok":
            return "partial", f"{check.label} partial {games}/{expected_games}"
        return (
            "partial",
            f"{check.label} partial {games}/{expected_games} "
            f"(worst {stat_value:g} ms <= {check.threshold:g} ms)",
        )

    if check.measure == "governor_ok":
        count_label = f"{games}/{expected_games}" if expected_games > 0 else str(games)
        return "pass", f"{check.label} pass {count_label}"
    return "pass", f"{check.label} worst {stat_value:g} ms <= {check.threshold:g} ms"


def _outcome_line(
    table: Mapping[str, Mapping], *, start_context: StartContext | None
) -> str | None:
    parts: list[str] = []
    if (ext_mean := _mean(table, "extractors_lost")) is not None:
        if start_context is not None and start_context.bot_extractors > 0:
            ext_end = _mean(table, "extractors_end")
            if ext_end is not None:
                parts.append(
                    f"extractors lost {ext_mean:g} "
                    f"(start {start_context.bot_extractors}, end {ext_end:g})"
                )
            else:
                parts.append(f"extractors lost {ext_mean:g} (start {start_context.bot_extractors})")
        elif start_context is None:
            parts.append(f"extractors lost {ext_mean:g}")

    if (com_lost := _mean(table, "commander_lost")) is not None:
        if com_lost > 0:
            parts.append(f"bot com lost ({com_lost:g}/game)")
        elif start_context is None or start_context.bot_has_commander:
            min_health = _stat(table, "commander_health", "min")
            if min_health is not None:
                parts.append(f"bot com survived (min {min_health:g}% HP)")
            else:
                parts.append("bot com survived")

    if (
        start_context is not None
        and start_context.enemy_has_commander
        and (enemy_com := _mean(table, "enemy_commander_lost")) is not None
    ):
        parts.append(f"enemy com killed ({enemy_com:g}/game)")

    if (trade_pct := _mean(table, "fighter_exchange_pct")) is not None:
        parts.append(f"fighter trade {trade_pct:g}%")

    if (end_metal := _mean(table, "fighting_army_metal_end")) is not None:
        if start_context is not None:
            parts.append(
                f"fighting army {start_context.bot_fighting_metal:,} -> "
                f"{_format_metal(end_metal)} metal"
            )
        else:
            parts.append(f"fighting army end {_format_metal(end_metal)} metal")

    return "Outcome: " + "; ".join(parts) if parts else None


def _mean(table: Mapping[str, Mapping], name: str) -> float | None:
    return _stat(table, name, "mean")


def _stat(table: Mapping[str, Mapping], name: str, stat: str) -> float | None:
    row = table.get(name)
    if row is None or int(row.get("games", 0)) <= 0:
        return None
    value = row.get(stat)
    return None if value is None else float(value)


def _format_metal(value: float) -> str:
    return f"{round(value):,}" if value == round(value) else f"{value:,.1f}"


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"
