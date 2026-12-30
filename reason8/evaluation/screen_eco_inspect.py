"""Game discovery, clock verification, and event-log health checks for `eval screen-eco`."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from reason8.bot import budget
from reason8.bot import check as bot_check
from reason8.bot import events as bot_events
from reason8.evaluation import benchmark, diagnose, diagnose_sql, games, scoreboard, team_settings
from reason8.evaluation.screen_eco_gates import (
    DECISION_MS_BUDGET_MS,
    GameHealth,
    GovernorHealth,
    LatencyHealth,
    StagePlan,
    StartPlan,
)

_OPTIONAL_GOV_COUNTERS = ("withdrawn", "expired")
_REQUIRED_GOV_COUNTERS = tuple(
    c for c in bot_events.GOVERNOR_COUNTERS if c not in _OPTIONAL_GOV_COUNTERS
)
_GOV_KINDS = frozenset({"start", "governor_mode", "governor_minute", "governor_total"})
_MAX_MS_KINDS = frozenset(
    {
        "general_times",
        "general_minute",
        "general_retreats",
        "decision_times",
        "army_times",
        "army_totals",
    }
)
_EVENT_MS_KINDS = frozenset({"general_decision", "slow_decision", "slow_retreat", "gesture"})


@dataclass(frozen=True, kw_only=True)
class _EventHealthResult:
    governor_ok: float | None
    max_decision_ms: float | None
    events_complete: bool
    governor_problems: tuple[str, ...]
    latency_problems: tuple[str, ...]
    unknown_event_kinds: tuple[tuple[str, int], ...]
    unknown_event_fields: tuple[tuple[str, int], ...] = ()


def inspect_stage_games(
    stage: StagePlan,
    stage_dir: Path,
    *,
    opponent: str,
    run_failures: Mapping[str, str],
    verified_export_dirs: AbstractSet[Path] = frozenset(),
) -> tuple[list[GameHealth], dict[tuple[Any, ...], diagnose.ValidatedGameEntry], list[str]]:
    """Verify every planned start exists, matches stage clock, and has healthy event logs."""
    if not stage_dir.is_dir():
        missing = [
            _missing_health(s, run_failures.get(s.start_id, "missing stage directory"))
            for s in stage.starts
        ]
        return missing, {}, [f"{stage_dir}: stage directory does not exist"]

    found_by_key, errors = _discover_stage_results(stage, stage_dir, opponent=opponent)
    expected_frames = round(stage.minutes * diagnose_sql.FRAMES_PER_MINUTE)
    health_records: list[GameHealth] = []
    valid_entries: dict[tuple[Any, ...], diagnose.ValidatedGameEntry] = {}

    for start in stage.starts:
        key = start.start_key(opponent)
        entry = found_by_key.get(key)
        if entry is None:
            reason = run_failures.get(start.start_id) or _failed_slot_reason(
                stage_dir, start.start_id
            )
            health_records.append(_missing_health(start, reason))
            continue
        folder, result = entry
        health = _inspect_one_game(
            start,
            folder,
            result,
            expected_frames=expected_frames,
            verified_export_dirs=verified_export_dirs,
        )
        health_records.append(health)
        if health.ok:
            valid_entries[key] = diagnose.ValidatedGameEntry(folder=folder, result=result)
    return health_records, valid_entries, errors


def describe_failed_result(result: Mapping[str, Any]) -> str:
    """Summarize why a played game's result.json failed."""
    parts: list[str] = []
    run_info = result.get("run")
    if isinstance(run_info, Mapping):
        if run_info.get("exit_code") not in (None, 0):
            parts.append(f"crashed (exit_code={run_info['exit_code']})")
        if run_info.get("timed_out"):
            parts.append("timed out")
        if run_info.get("desyncs"):
            parts.append(f"desyncs={run_info['desyncs']}")
    if result.get("end_problem"):
        parts.append(str(result["end_problem"]))
    return "; ".join(parts) if parts else "game failed (ok=False)"


def aggregate_governor_health(
    game_health: Sequence[GameHealth], planned_count: int
) -> GovernorHealth:
    """Compute governor pass rate across planned games, checking count-mode accounting too."""
    if planned_count <= 0:
        return GovernorHealth(pass_pct=None, missing_reason="no planned games")
    modes = {g.expected_budget_mode for g in game_health if g.expected_budget_mode is not None}
    offenders = tuple(
        f"Start `{g.start_id}` governor: {p}" for g in game_health for p in g.governor_problems
    )
    if (
        len(modes) == 1
        and next(iter(modes)) == "off"
        and all(g.ok and g.events_complete and not g.governor_problems for g in game_health)
    ):
        return GovernorHealth(
            pass_pct=None, skip_reason="command_budget=off (not enforcing ADR 0004 budget)"
        )
    if any(not g.events_complete for g in game_health):
        done = sum(1 for g in game_health if g.events_complete)
        return GovernorHealth(
            pass_pct=None,
            missing_reason=f"incomplete event logs ({done}/{planned_count} games)",
            offenders=offenders,
        )
    if any(g.governor_ok is None for g in game_health):
        return GovernorHealth(
            pass_pct=None,
            missing_reason="governor telemetry unavailable for one or more games",
            offenders=offenders,
        )
    passed = sum(1 for g in game_health if (g.governor_ok or 0.0) >= 1.0)
    return GovernorHealth(pass_pct=100.0 * passed / planned_count, offenders=offenders)


def aggregate_latency_health(
    game_health: Sequence[GameHealth], planned_count: int
) -> LatencyHealth:
    """Return unrounded worst decision latency (ms) when every planned game has valid telemetry."""
    if planned_count <= 0:
        return LatencyHealth(max_ms=None, missing_reason="no planned games")
    offenders = tuple(
        f"Start `{g.start_id}` latency: {p}" for g in game_health for p in g.latency_problems
    )
    observed = [
        g.max_decision_ms
        for g in game_health
        if g.events_complete and g.max_decision_ms is not None
    ]
    if len(observed) < planned_count:
        return LatencyHealth(
            max_ms=None,
            missing_reason=f"valid latency telemetry in {len(observed)}/{planned_count} games",
            offenders=offenders,
        )
    return LatencyHealth(max_ms=max(observed), offenders=offenders)


# --- Private helpers: Discovery, result validation, and event-log inspection


def _empty_event_health() -> _EventHealthResult:
    return _EventHealthResult(
        governor_ok=None,
        max_decision_ms=None,
        events_complete=False,
        governor_problems=(),
        latency_problems=(),
        unknown_event_kinds=(),
        unknown_event_fields=(),
    )


def _strict_nonneg_number(raw: Any) -> float | None:
    if type(raw) not in (int, float):
        return None
    try:
        val = float(raw)
    except OverflowError:
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _discover_stage_results(
    stage: StagePlan, stage_dir: Path, *, opponent: str
) -> tuple[dict[tuple[Any, ...], tuple[Path, dict[str, Any]]], list[str]]:
    raw_root = stage_dir / "raw" if (stage_dir / "raw").is_dir() else stage_dir
    found: dict[tuple[Any, ...], tuple[Path, dict[str, Any]]] = {}
    errors: list[str] = []
    for path in sorted(raw_root.rglob(games.RESULT_NAME)):
        parts = path.relative_to(stage_dir).parts
        if "failed" in parts or any(p.endswith(".partial") for p in parts):
            continue
        parsed, key, err = _read_result_and_key(path)
        if err is not None or parsed is None or key is None:
            errors.append(err or f"{path}: unreadable result.json")
            continue
        if key in found:
            errors.append(f"{path}: duplicate start {key}")
            continue
        found[key] = (path.parent, parsed)
    extra_keys = found.keys() - {s.start_key(opponent) for s in stage.starts}
    if extra_keys:
        errors.append(
            f"{stage_dir}: contains {len(extra_keys)} unexpected start(s) outside stage "
            f"{stage.name}; pass a screen-eco stage directory"
        )
    return found, errors


def _read_result_and_key(
    path: Path,
) -> tuple[dict[str, Any] | None, tuple[Any, ...] | None, str | None]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, None, f"{path}: unreadable result.json ({error})"
    if not isinstance(parsed, dict) or not isinstance(parsed.get("identity"), Mapping):
        return None, None, f"{path}: result.json and identity must be JSON objects"
    ident = parsed["identity"]
    m, seed, ais, sides = ident.get("map"), ident.get("seed"), ident.get("ais"), ident.get("sides")
    if (
        not isinstance(m, str)
        or type(seed) is not int
        or not isinstance(ais, list)
        or len(ais) != 2
        or not all(isinstance(x, str) for x in ais)
        or not isinstance(sides, list)
        or len(sides) != 2
        or not all(isinstance(x, str) for x in sides)
    ):
        return None, None, f"{path}: malformed identity key fields"
    return parsed, (m, seed, *ais, *sides), None


def _missing_health(start: StartPlan, reason: str) -> GameHealth:
    return GameHealth(
        start_id=start.start_id,
        map_name=start.map_name,
        seed=start.seed,
        side=start.side,
        faction=start.reason8_faction,
        ok=False,
        folder=None,
        problems=(reason,),
        governor_ok=None,
        max_decision_ms=None,
        events_complete=False,
        expected_budget_mode=None,
    )


def _inspect_one_game(
    start: StartPlan,
    folder: Path,
    result: Mapping[str, Any],
    *,
    expected_frames: int,
    verified_export_dirs: AbstractSet[Path] = frozenset(),
) -> GameHealth:
    problems: list[str] = []
    if result.get("ok") is not True:
        problems.append(describe_failed_result(result))
    run_info, identity, outcome = result.get("run"), result.get("identity"), result.get("outcome")
    if not isinstance(run_info, Mapping):
        problems.append("missing or invalid run object")
    else:
        if run_info.get("exit_code") != 0:
            problems.append(f"exit_code={run_info.get('exit_code')!r}")
        if run_info.get("timed_out"):
            problems.append("timed out")
        if run_info.get("desyncs"):
            problems.append(f"desyncs={run_info.get('desyncs')!r}")

    if not isinstance(identity, Mapping):
        problems.append("missing or invalid identity object")
    else:
        if type(identity.get("frames")) is not int or identity["frames"] != expected_frames:
            problems.append(
                f"wrong stage clock: identity.frames={identity.get('frames')!r}, "
                f"expected {expected_frames}"
            )
        if identity.get("full_game") is not False:
            problems.append(f"wrong mode: identity.full_game={identity.get('full_game')!r}")
        if identity.get("deathmode") != "neverend":
            problems.append(f"wrong deathmode: {identity.get('deathmode')!r} (expected 'neverend')")

    if not isinstance(outcome, Mapping):
        problems.append("missing or invalid outcome object")
    elif type(outcome.get("end_frame")) is not int or outcome["end_frame"] != expected_frames:
        problems.append(
            f"incomplete stage clock: outcome.end_frame={outcome.get('end_frame')!r}, "
            f"expected {expected_frames}"
        )

    if (
        folder.resolve() not in verified_export_dirs
        and isinstance(identity, Mapping)
        and isinstance(outcome, Mapping)
        and isinstance(run_info, Mapping)
    ):
        try:
            if export_err := games.export_problem(folder, result):
                problems.append(f"export invalid: {export_err}")
        except (KeyError, TypeError, ValueError, OSError) as error:
            problems.append(f"export check failed: {error}")

    if not (folder / "state.events.parquet").is_file():
        problems.append("missing state.events.parquet")
    our_teams, team_probs = _validate_result_teams(result.get("teams"), identity)
    problems.extend(team_probs)

    expected_mode: str | None = None
    played_opts: dict[str, str] | None = None
    if isinstance(identity, Mapping):
        try:
            raw_budget = team_settings.expected_options(identity)["command_budget"]
            if not isinstance(raw_budget, str):
                problems.append(f"invalid command_budget option: {raw_budget!r}")
            else:
                expected_mode = raw_budget
            raw_opts = identity["options"][identity["ais"].index("Reason8")]
            if isinstance(raw_opts, Mapping):
                played_opts = {str(k): str(v) for k, v in raw_opts.items()}
        except (KeyError, TypeError, AttributeError, ValueError, IndexError) as error:
            problems.append(f"invalid identity options: {error}")

    ev = _read_event_health(folder, our_teams, expected_mode, problems)
    deduped = tuple(dict.fromkeys(problems))
    return GameHealth(
        start_id=start.start_id,
        map_name=start.map_name,
        seed=start.seed,
        side=start.side,
        faction=start.reason8_faction,
        ok=not deduped,
        folder=str(folder),
        problems=deduped,
        governor_ok=ev.governor_ok,
        max_decision_ms=ev.max_decision_ms,
        events_complete=ev.events_complete,
        expected_budget_mode=expected_mode,
        governor_problems=ev.governor_problems,
        latency_problems=ev.latency_problems,
        unknown_event_kinds=ev.unknown_event_kinds,
        unknown_event_fields=ev.unknown_event_fields,
        played_options=played_opts,
    )


def _validate_result_teams(raw_teams: Any, identity: Any) -> tuple[frozenset[int], list[str]]:
    if not isinstance(identity, Mapping):
        return frozenset(), ["cannot validate teams without identity"]
    ais = identity.get("ais")
    sides = identity.get("sides")
    if (
        not isinstance(ais, list)
        or len(ais) != 2
        or ais.count("Reason8") != 1
        or not isinstance(sides, list)
        or tuple(sides) not in benchmark.FACTIONS
    ):
        return frozenset(), ["expected Reason8 against one opponent with opposite factions"]
    try:
        return scoreboard.validate_teams(raw_teams, ais, sides), []
    except (ValueError, IndexError, TypeError) as error:
        return frozenset(), [str(error)]


def _read_event_health(
    folder: Path, our_teams: frozenset[int], expected_mode: str | None, problems: list[str]
) -> _EventHealthResult:
    if not our_teams:
        return _empty_event_health()
    try:
        records = bot_events.load(folder / "run" / "infolog.txt", ("Reason8",), teams=our_teams)
    except (OSError, ValueError) as error:
        problems.append(f"failed reading Reason8 events: {error}")
        return _empty_event_health()

    fatal: list[str] = []
    if records.source != "events" or not records.events:
        fatal.append("Reason8 event file missing or empty")
    if records.capped:
        fatal.append("Reason8 event file hit size cap")
    if records.nameless or records.bad_lines or records.newer_lines:
        fatal.extend(m for m in bot_events.unread(records) if not m.startswith("this check does"))
    if fatal:
        problems.extend(fatal)
        return _empty_event_health()

    unknown = tuple(sorted((str(k), int(v)) for k, v in records.unknown_kinds.items()))
    unknown_fields = tuple(sorted((str(k), int(v)) for k, v in records.unknown_fields.items()))
    bot_only = [e for e in records.events if e.team in our_teams]
    for ev in bot_only:
        if (
            ev.kind == "notice"
            and isinstance(ev.code, str)
            and ev.code in bot_check.FAILED_ARMY_NOTICES
        ):
            detail = f"{ev.code}: {ev.text}" if ev.text else ev.code
            problems.append(f"army of team {ev.team}: {detail}"[:300])
    rel_probs = _check_release_records(bot_only, our_teams)
    problems.extend(rel_probs)
    max_ms, timing_complete, lat_probs = _inspect_timing_records(bot_only, our_teams)
    gov_ok, gov_probs = _inspect_governor_records(bot_only, our_teams, expected_mode)
    return _EventHealthResult(
        governor_ok=gov_ok,
        max_decision_ms=max_ms,
        events_complete=(not rel_probs) and timing_complete,
        governor_problems=tuple(gov_probs),
        latency_problems=tuple(lat_probs),
        unknown_event_kinds=unknown,
        unknown_event_fields=unknown_fields,
    )


def _check_release_records(
    events_list: Sequence[bot_events.Event], our_teams: frozenset[int]
) -> list[str]:
    releases_by_team: dict[int, list[bot_events.Event]] = {t: [] for t in our_teams}
    for ev in events_list:
        if ev.kind == "release":
            releases_by_team[ev.team].append(ev)
    probs: list[str] = []
    missing = sorted(t for t, rels in releases_by_team.items() if not rels)
    if missing:
        probs.append(f"missing release record for teams {missing} (unclean termination)")
    for team in sorted(our_teams):
        rels = releases_by_team[team]
        if len(rels) > 1:
            probs.append(f"team {team}: duplicate release records ({len(rels)})")
        for ev in rels:
            if not bot_events.is_whole(ev.dropped) or ev.dropped != 0:
                probs.append(f"team {team}: release dropped={ev.dropped!r} event lines")
    return probs


def _inspect_timing_records(
    events_list: Sequence[bot_events.Event], our_teams: frozenset[int]
) -> tuple[float | None, bool, list[str]]:
    structural_probs: list[str] = []
    durations: list[tuple[float, int, str]] = []
    final_builders: dict[int, list[bot_events.Event]] = {t: [] for t in our_teams}
    builder_records: dict[int, list[bot_events.Event]] = {t: [] for t in our_teams}
    gen_times: dict[int, list[bot_events.Event]] = {t: [] for t in our_teams}
    gen_decs: dict[int, int] = {t: 0 for t in our_teams}
    gen_decs_by_minute: dict[int, dict[int, int]] = {t: {} for t in our_teams}
    gm_decs: dict[int, int] = {t: 0 for t in our_teams}
    gm_by_minute: dict[int, dict[int, int]] = {t: {} for t in our_teams}

    for ev in events_list:
        if ev.kind == "decision_times":
            builder_records[ev.team].append(ev)
            if not bot_events.is_whole(ev.decisions) or ev.decisions < 0:
                structural_probs.append(
                    f"team {ev.team}: invalid decision_times.decisions={ev.decisions!r}"
                )
            if ev.final is True:
                final_builders[ev.team].append(ev)
        elif ev.kind == "general_times":
            gen_times[ev.team].append(ev)
        elif ev.kind == "general_decision":
            gen_decs[ev.team] += 1
            if bot_events.is_whole(ev.frame) and ev.frame >= 0:
                minute_idx = ev.frame // 1800 + 1
                gen_decs_by_minute[ev.team][minute_idx] = (
                    gen_decs_by_minute[ev.team].get(minute_idx, 0) + 1
                )
        elif ev.kind == "general_minute":
            if not bot_events.is_whole(ev.decisions) or ev.decisions < 0:
                structural_probs.append(
                    f"team {ev.team}: invalid general_minute.decisions={ev.decisions!r}"
                )
            elif not bot_events.is_whole(ev.minute) or ev.minute < 1:
                structural_probs.append(
                    f"team {ev.team}: invalid general_minute.minute={ev.minute!r}"
                )
            elif ev.minute in gm_by_minute[ev.team]:
                structural_probs.append(
                    f"team {ev.team}: duplicate general_minute record for minute {ev.minute}"
                )
            else:
                gm_by_minute[ev.team][ev.minute] = ev.decisions
                gm_decs[ev.team] += ev.decisions

        field = (
            "max_ms" if ev.kind in _MAX_MS_KINDS else ("ms" if ev.kind in _EVENT_MS_KINDS else None)
        )
        if field is not None:
            raw = getattr(ev, field, None)
            val = _strict_nonneg_number(raw)
            if val is None:
                structural_probs.append(f"team {ev.team}: invalid {ev.kind}.{field}={raw!r}")
            else:
                durations.append((val, ev.team, ev.kind))

    for team in sorted(our_teams):
        if len(final_builders[team]) != 1:
            structural_probs.append(
                f"team {team}: missing final decision_times ({len(final_builders[team])})"
            )
        else:
            valid_dts = [
                ev
                for ev in builder_records[team]
                if bot_events.is_whole(ev.decisions) and ev.decisions >= 0
            ]
            # Check monotonicity both in file order and in chronological (frame, final) order.
            for ordered in (
                valid_dts,
                sorted(valid_dts, key=lambda e: (e.frame, 1 if e.final is True else 0)),
            ):
                for prev_ev, cur_ev in pairwise(ordered):
                    if cur_ev.decisions < prev_ev.decisions:
                        structural_probs.append(
                            f"team {team}: non-monotonic decision_times.decisions "
                            f"({prev_ev.decisions} -> {cur_ev.decisions})"
                        )
                        break
            final_ev = final_builders[team][0]
            if any(
                ev is not final_ev
                and bot_events.is_whole(ev.decisions)
                and bot_events.is_whole(final_ev.decisions)
                and ev.decisions > final_ev.decisions
                for ev in builder_records[team]
            ):
                structural_probs.append(
                    f"team {team}: periodic decision_times exceeds final decisions"
                )
        if gm_decs[team] > gen_decs[team]:
            structural_probs.append(
                f"team {team}: general_minute decisions ({gm_decs[team]}) exceed "
                f"general_decision records ({gen_decs[team]})"
            )
        for minute_idx, recorded_decisions in sorted(gm_by_minute[team].items()):
            actual_decisions = gen_decs_by_minute[team].get(minute_idx, 0)
            if recorded_decisions != actual_decisions:
                structural_probs.append(
                    f"team {team}: general_minute {minute_idx} decisions mismatch "
                    f"(summary={recorded_decisions}, records={actual_decisions})"
                )
        if len(gen_times[team]) > 1:
            structural_probs.append(
                f"team {team}: duplicate general_times ({len(gen_times[team])})"
            )
        elif len(gen_times[team]) == 1:
            dec = gen_times[team][0].decisions
            if not bot_events.is_whole(dec) or dec < 0:
                structural_probs.append(f"team {team}: invalid general_times.decisions={dec!r}")
            elif dec != gen_decs[team]:
                structural_probs.append(
                    f"team {team}: general_times decisions mismatch "
                    f"(summary={dec}, records={gen_decs[team]})"
                )
            elif dec < gm_decs[team]:
                structural_probs.append(
                    f"team {team}: general_times decisions ({dec}) below "
                    f"general_minute sum ({gm_decs[team]})"
                )
        elif gm_decs[team] > 0 or gen_decs[team] > 0:
            structural_probs.append(
                f"team {team}: missing general_times total for "
                f"{max(gm_decs[team], gen_decs[team])} general decisions"
            )

    if structural_probs or not durations:
        if not durations and not structural_probs:
            structural_probs.append("no decision timing records found")
        return None, False, structural_probs

    worst_ms, worst_team, worst_kind = max(durations, key=lambda x: x[0])
    budget_probs: list[str] = []
    if worst_ms > DECISION_MS_BUDGET_MS:
        budget_probs.append(
            f"team {worst_team} {worst_kind}={worst_ms:.4f} ms > {DECISION_MS_BUDGET_MS:g} ms"
        )
    return worst_ms, True, budget_probs


def _inspect_governor_records(
    events_list: Sequence[bot_events.Event], our_teams: frozenset[int], expected_mode: str | None
) -> tuple[float | None, list[str]]:
    probs: list[str] = []
    seen_once: set[tuple[int, tuple[Any, ...]]] = set()
    declared: set[str] = set()
    for ev in events_list:
        if ev.kind not in _GOV_KINDS:
            continue
        if ev.kind == "governor_minute":
            if type(ev.minute) is not int or ev.minute < 1:
                probs.append(f"team {ev.team}: invalid governor_minute.minute={ev.minute!r}")
                continue
            fields = {"minute": ev.minute, "seen": ev.seen}
        else:
            fields = {}
        key = bot_events.once_key(ev.kind, fields)
        if key is not None:
            if (ev.team, key) in seen_once:
                probs.append(f"team {ev.team}: duplicate {ev.kind} record")
            seen_once.add((ev.team, key))
        if (
            ev.kind == "start"
            and isinstance(ev.options, Mapping)
            and "command_budget" in ev.options
        ):
            raw_budget = ev.options["command_budget"]
            if not isinstance(raw_budget, str):
                probs.append(f"team {ev.team}: invalid start.options.command_budget={raw_budget!r}")
            else:
                declared.add(raw_budget)
        if ev.kind == "governor_total" or (ev.kind == "governor_minute" and ev.seen is not None):
            for c in _REQUIRED_GOV_COUNTERS:
                raw = getattr(ev, c, None)
                if not bot_events.is_whole(raw) or raw < 0:
                    probs.append(f"team {ev.team}: invalid {ev.kind}.{c}={raw!r}")
            for c in _OPTIONAL_GOV_COUNTERS:
                raw = getattr(ev, c, None)
                if raw is not None and (not bot_events.is_whole(raw) or raw < 0):
                    probs.append(f"team {ev.team}: invalid {ev.kind}.{c}={raw!r}")
    if probs:
        return 0.0, probs

    mode = expected_mode
    if (mode is not None and declared - {mode}) or (mode is None and len(declared) > 1):
        return 0.0, [f"conflicting command_budget modes: {sorted(declared)}"]
    mode = mode or next(iter(declared), None)
    checked = budget.governor_events(events_list)
    if mode == "off":
        errs = budget.mode_problems(checked, our_teams, "off") if checked else []
        return (0.0, errs) if errs else (None, [])
    if mode not in ("defer", "count"):
        return 0.0, [f"unexpected command_budget mode {mode!r}"]
    if errs := budget.mode_problems(checked, our_teams, mode):
        return 0.0, errs

    for team in sorted(our_teams):
        info = checked.get(team)
        if not info or not info.get("ok") or "total" not in info:
            team_probs = "; ".join(info.get("problems", ())) if info else "missing governor records"
            probs.append(f"team {team}: {team_probs or 'governor check failed'}")
        elif mode == "defer":
            windows = info.get("windows")
            if not isinstance(windows, Mapping) or windows.get("ok") is not True:
                probs.append(f"team {team}: exceeded ADR 0004 defer action window")
    return (0.0 if probs else 1.0), probs


def _failed_slot_reason(stage_dir: Path, start_id: str) -> str:
    failed_dir = stage_dir / "failed" / start_id
    if not failed_dir.is_dir():
        return "missing result.json"
    for path in sorted(failed_dir.rglob(games.RESULT_NAME)):
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping):
                return describe_failed_result(parsed)
        except OSError, ValueError:
            return f"failed game in {failed_dir} with unreadable result.json"
    return f"failed game recorded under {failed_dir}"
