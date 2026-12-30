"""Plain-English diagnostic evaluation report with red flags and human reference ranges.

Usage::

    uv run reason8 eval diagnose data/eval/candidate
    uv run reason8 eval diagnose data/eval/candidate --baseline data/eval/baseline
    uv run reason8 eval diagnose data/eval/candidate --baseline data/eval/baseline \\
        --candidate-label "v5.2 Stage 2" --baseline-label "Shipped v4" --json report.json

Replaces opaque aggregate scoreboard metrics with seven diagnostic views over saved
evaluation games (`state.*.parquet`): match results, broken-down standing metal,
economy health and factory utilization, BAR-style tech milestones, per-seat player role
breakdowns, single-raid / skirmish fight outcomes, and governor health.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from reason8 import paths
from reason8.army import general as army_general
from reason8.army import general_push as army_general_push
from reason8.bot import events as bot_events
from reason8.bot import general_decisions
from reason8.context import views_sql
from reason8.evaluation import benchmark, games, scoreboard, team_settings
from reason8.evaluation.diagnose_aggregate import (
    aggregate_arm,
    compute_matched_comparisons,
)
from reason8.evaluation.diagnose_flags import (
    CheckOutcome,
    RedFlag,
    evaluate_checks,
    list_partial_coverage,
    list_skipped_checks,
    summarize_check_outcomes,
)
from reason8.evaluation.diagnose_governor import GovernorHealth
from reason8.evaluation.diagnose_render import build_header, render_markdown
from reason8.evaluation.diagnose_sql import (
    CALCULATION_VERSION,
    CHECKPOINT_MINUTES,
    FIGHT_BUCKETS,
    FIGHT_DOMAINS,
    FRAMES_PER_MINUTE,
    HUMAN_REFERENCE_SQL_FILES,
    OWNERSHIP_SQL,
    SQL_DIR,
    analyze_state_tables,
    build_unit_meta,
    sql_files_sha256,
)
from reason8.evaluation.unit_files import evaluation_unit_defs
from reason8.game import maps as game_maps

__all__ = [
    "ArmAnalysis",
    "CALCULATION_VERSION",
    "CheckOutcome",
    "FIGHT_BUCKETS",
    "FIGHT_DOMAINS",
    "FRAMES_PER_MINUTE",
    "HUMAN_REFERENCE_PATH",
    "HUMAN_REFERENCE_SQL_FILES",
    "OWNERSHIP_SQL",
    "RedFlag",
    "SQL_DIR",
    "ValidatedGameEntry",
    "add_arguments",
    "analyze_game",
    "analyze_state_tables",
    "analyze_validated_entries",
    "build_unit_meta",
    "diagnose_runs",
    "evaluate_checks",
    "list_partial_coverage",
    "list_skipped_checks",
    "load_human_reference",
    "load_role_lookup",
    "planned_general_for",
    "read_plan_if_present",
    "render_markdown",
    "run",
    "sql_files_sha256",
    "summarize_check_outcomes",
    "validate_result_structure",
    "verify_game_package",
]

HUMAN_REFERENCE_PATH = Path(__file__).parent / "human_reference.json"
PUSH_CHANCE_TOLERANCE = 1e-4
SHA256_HEX_LENGTH = 64
SHA256_HEX_CHARACTERS = frozenset("0123456789abcdef")
ALLOWED_ALLY_TEAMS = frozenset({0, 1})
REQUIRED_IDENTITY_STRING_FIELDS = (
    "game",
    "map",
    "map_sha256",
    "engine_sha256",
    "game_package_sha256",
)


@dataclass(frozen=True)
class ValidatedGameEntry:
    folder: Path
    result: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class ArmAnalysis:
    """Detailed per-arm output including raw floats and verified team settings."""

    summary: dict[str, Any]
    raw: dict[str, Any]
    by_key: dict[Any, dict[str, Any]]
    settings: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class _EventValidationResult:
    settings: dict[str, Any]
    first_push_frame: int | None = None
    has_push_telemetry: bool = False
    push_telemetry_corrupt: bool = False


@dataclass(frozen=True, kw_only=True)
class _GameMetadata:
    map_name: str
    faction: str
    opponent: str
    our_ally_team: int
    last_frame: int
    winner_status: str
    teams_info: list[dict[str, Any]]
    seats_by_role: dict[int, dict[str, int]]


@dataclass(kw_only=True)
class _EventCollectionState:
    teams: set[int]
    expected_hashes: Mapping[str, str]
    logged_settings_records: dict[int, list[dict[str, Any]]]
    found_model_roles: dict[str, set[int]] = field(
        default_factory=lambda: {"policy": set(), "general": set(), "general_manifest": set()}
    )
    builders_seen: set[int] = field(default_factory=set)
    push_cuts_by_team: dict[int, float] = field(default_factory=dict)
    push_decisions_by_team: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    general_times_counts_by_team: dict[int, list[Any]] = field(default_factory=dict)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "candidate", type=Path, help="candidate evaluation directory (run folder or raw/ folder)"
    )
    parser.add_argument(
        "--baseline", type=Path, help="optional baseline evaluation directory for matched starts"
    )
    parser.add_argument(
        "--candidate-label", type=str, help="plain-English display label for the candidate run"
    )
    parser.add_argument(
        "--baseline-label", type=str, help="plain-English display label for the baseline run"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=paths.data_dir() / "bar",
        help="installed BAR content directory (default: <data dir>/bar)",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        nargs="?",
        const=Path("-"),
        help="write structured JSON to FILE, or print only JSON without FILE",
    )


def run(args: argparse.Namespace) -> int:
    try:
        diagnostic = diagnose_runs(
            args.candidate,
            baseline_dir=args.baseline,
            candidate_label=args.candidate_label,
            baseline_label=args.baseline_label,
            data_dir=args.data_dir,
        )
        if args.json_out != Path("-"):
            print(render_markdown(diagnostic))
        if args.json_out is None:
            return 0
        payload = json.dumps(diagnostic, indent=2, allow_nan=False)
        if args.json_out == Path("-"):
            print(payload)
            return 0
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
        return 0
    except KeyError as error:
        print(f"diagnose failed: missing expected field {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, duckdb.Error, pl.exceptions.PolarsError) as error:
        print(error, file=sys.stderr)
        return 1


def diagnose_runs(
    candidate_dir: Path,
    *,
    baseline_dir: Path | None = None,
    candidate_label: str | None = None,
    baseline_label: str | None = None,
    data_dir: Path | None = None,
    unit_meta: pl.DataFrame | None = None,
    role_lookup: Mapping[tuple[str, str], str] | None = None,
    human_reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and analyze candidate (and optional matched baseline) runs."""
    candidate_arm = _load_validated_arm(candidate_dir)
    candidate_plan = read_plan_if_present(candidate_dir)
    baseline_arm = (
        _match_baseline_arm(baseline_dir, candidate_arm) if baseline_dir is not None else None
    )

    resolved_data_dir = data_dir if data_dir is not None else paths.data_dir() / "bar"
    first_candidate = next(iter(candidate_arm.values()))
    game_name = verify_game_package(resolved_data_dir, first_candidate.result["identity"])
    resolved_unit_meta = (
        unit_meta
        if unit_meta is not None
        else build_unit_meta(evaluation_unit_defs(resolved_data_dir, game_name))
    )
    roles = role_lookup if role_lookup is not None else load_role_lookup(resolved_data_dir)
    role_lookup_missing = role_lookup is None and not roles
    reference = dict(human_reference) if human_reference is not None else load_human_reference()
    candidate_general = planned_general_for(candidate_dir, candidate_arm)

    with views_sql.temporary_database(threads=2, memory_limit="2GB") as connection:
        views_sql.table_of(connection, "unit_meta", resolved_unit_meta)
        candidate_arm_analysis = analyze_validated_entries(
            connection,
            candidate_arm,
            label=candidate_label or _default_label(candidate_dir),
            role_lookup=roles,
            include_governor=True,
            general=candidate_general,
            role_lookup_missing=role_lookup_missing,
        )
        candidate_summary = candidate_arm_analysis.summary
        candidate_raw = candidate_arm_analysis.raw
        candidate_by_key = candidate_arm_analysis.by_key
        baseline_summary, baseline_raw, matched_public, matched_raw = None, None, None, None
        if baseline_dir is not None and baseline_arm is not None:
            baseline_arm_analysis = analyze_validated_entries(
                connection,
                baseline_arm,
                label=baseline_label or _default_label(baseline_dir),
                role_lookup=roles,
                include_governor=True,
                general=planned_general_for(
                    baseline_dir, baseline_arm, fallback_plan=candidate_plan
                ),
                role_lookup_missing=role_lookup_missing,
            )
            baseline_summary = baseline_arm_analysis.summary
            baseline_raw = baseline_arm_analysis.raw
            matched_public, matched_raw = compute_matched_comparisons(
                candidate_by_key, baseline_arm_analysis.by_key
            )

    red_flags, check_outcomes = evaluate_checks(
        candidate_summary,
        baseline_summary,
        raw_candidate=candidate_raw,
        raw_baseline=baseline_raw,
        matched=matched_raw,
        human_reference=reference,
    )
    check_summary = summarize_check_outcomes(check_outcomes)
    partial_coverage = list_partial_coverage(
        candidate_summary, baseline_summary, matched=matched_public
    )
    skipped_checks = list_skipped_checks(
        candidate_summary,
        baseline_summary,
        matched=matched_public,
        partial_coverage=partial_coverage,
        check_outcomes=check_outcomes,
    )
    return {
        "header": build_header(candidate_summary, baseline_summary, reference),
        "red_flags": [asdict(flag) for flag in red_flags],
        "check_outcomes": [asdict(outcome) for outcome in check_outcomes],
        "check_summary": check_summary,
        "skipped_checks": skipped_checks,
        "partial_coverage": partial_coverage,
        "matched_comparisons": matched_public,
        "candidate": candidate_summary,
        "baseline": baseline_summary,
        "human_reference": reference,
    }


def load_human_reference(path: Path = HUMAN_REFERENCE_PATH) -> dict[str, Any]:
    """Load the static 60-game human 8v8 reference percentiles."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: invalid human reference JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}: human reference must be a JSON object")
    return parsed


def load_role_lookup(data_dir: Path | None = None) -> dict[tuple[str, str], str]:
    """Map (map_name, position_id) to lowercase role from BAR's pinned map metadata.

    Positions without explicit role metadata are omitted so callers fall back to `unknown`.
    """
    candidate_paths: list[Path | None] = [None]
    if data_dir is not None:
        resolved = data_dir.resolve()
        candidate_paths.extend(
            [
                game_maps.map_list_path(resolved.parent / game_maps.DIRECTORY),
                game_maps.map_list_path(resolved / game_maps.DIRECTORY),
            ]
        )
    map_list: dict[str, Any] = {}
    for candidate_path in candidate_paths:
        try:
            map_list = game_maps.load_map_list(candidate_path)
        except OSError:
            continue
        if map_list:
            break
    if not map_list:
        return {}

    lookup: dict[tuple[str, str], str] = {}
    for map_name, map_metadata in map_list.items():
        if not map_metadata.start_positions:
            continue
        layout = map_metadata.start_positions.layout_for(2, 8)
        if layout is None:
            continue
        for side in layout.sides:
            for spawn in side:
                if spawn.role:
                    lookup[(map_name, spawn.id)] = spawn.role.lower()
    return lookup


def analyze_game(
    connection: duckdb.DuckDBPyConnection,
    game_dir: Path,
    result: Mapping[str, Any],
    *,
    role_lookup: Mapping[tuple[str, str], str],
    first_push_frame: int | None = None,
    has_push_telemetry: bool = False,
    push_telemetry_corrupt: bool = False,
    checkpoint_minutes: Sequence[int] = CHECKPOINT_MINUTES,
) -> dict[str, Any]:
    """Run the DuckDB SQL pipeline on one validated benchmark game directory."""
    metadata = _parse_game_metadata(game_dir, result, role_lookup)
    state_metrics = analyze_state_tables(
        connection,
        game_dir / "state",
        teams_info=metadata.teams_info,
        last_frame=metadata.last_frame,
        our_ally=metadata.our_ally_team,
        checkpoint_minutes=checkpoint_minutes,
    )
    if first_push_frame is not None:
        state_metrics["milestones"].setdefault(metadata.our_ally_team, {})["first_push"] = (
            first_push_frame
        )

    return {
        "map": metadata.map_name,
        "faction": metadata.faction,
        "opponent": metadata.opponent,
        "our_ally": metadata.our_ally_team,
        "opponent_ally": 1 - metadata.our_ally_team,
        "winner_status": metadata.winner_status,
        "duration_frames": metadata.last_frame,
        "duration_min": round(metadata.last_frame / FRAMES_PER_MINUTE, 2),
        "has_push_telemetry": has_push_telemetry,
        "push_telemetry_corrupt": push_telemetry_corrupt,
        "seats_by_role": metadata.seats_by_role,
        **state_metrics,
    }


def analyze_validated_entries(
    connection: duckdb.DuckDBPyConnection,
    keyed_entries: Mapping[Any, ValidatedGameEntry],
    *,
    label: str,
    role_lookup: Mapping[tuple[str, str], str],
    general: Mapping[str, Any] | None = None,
    role_lookup_missing: bool = False,
    include_governor: bool = False,
    checkpoint_minutes: Sequence[int] = CHECKPOINT_MINUTES,
    on_game_analyzed: Callable[
        [duckdb.DuckDBPyConnection, Any, ValidatedGameEntry, dict[str, Any]], None
    ]
    | None = None,
) -> ArmAnalysis:
    """Validate event logs, run the SQL pipeline on each entry, and aggregate arm metrics."""
    if not keyed_entries:
        raise ValueError(f"{label}: no games to analyze")
    manifest_general = dict(general) if general is not None else {}
    arm_settings: dict[str, Any] | None = None
    analyzed_games: list[dict[str, Any]] = []
    analyzed_by_key: dict[Any, dict[str, Any]] = {}
    governor = GovernorHealth() if include_governor else None
    for match_key, entry in keyed_entries.items():
        validation = _validate_and_read_events(
            entry.folder, entry.result, general=manifest_general, governor=governor
        )
        if validation.settings:
            if arm_settings and (
                differing := team_settings.differing(arm_settings, validation.settings)
            ):
                raise ValueError(
                    f"{entry.folder}: games of one arm played with different {differing}"
                )
            arm_settings = validation.settings
        game_metrics = analyze_game(
            connection,
            entry.folder,
            entry.result,
            role_lookup=role_lookup,
            first_push_frame=validation.first_push_frame,
            has_push_telemetry=validation.has_push_telemetry,
            push_telemetry_corrupt=validation.push_telemetry_corrupt,
            checkpoint_minutes=checkpoint_minutes,
        )
        if on_game_analyzed is not None:
            on_game_analyzed(connection, match_key, entry, game_metrics)
        analyzed_games.append(game_metrics)
        analyzed_by_key[match_key] = game_metrics
    summary, raw_metrics = aggregate_arm(
        analyzed_games, label=label, role_lookup_missing=role_lookup_missing
    )
    if governor is not None:
        summary["governor"] = governor.summary()
    return ArmAnalysis(
        summary=summary,
        raw=raw_metrics,
        by_key=analyzed_by_key,
        settings=arm_settings or {},
    )


def validate_result_structure(result_path: Path, result: Any) -> None:
    """Validate result.json nested mappings, strict ok=True, and ally_team in {0, 1}."""
    result_map = _require_json_object(result, result_path, "result")
    if result_map.get("ok") is not True:
        raise ValueError(f"{result_path}: failed game (ok={result_map.get('ok')!r})")

    outcome = _require_json_object(result_map.get("outcome"), result_path, "outcome")
    end_frame = outcome.get("end_frame")
    if type(end_frame) is not int or end_frame < 0:
        raise ValueError(f"{result_path}: invalid end_frame {end_frame!r}")

    _validate_result_identity(result_path, result_map.get("identity"))
    teams = result_map.get("teams")
    if not isinstance(teams, list):
        raise ValueError(f"{result_path}: teams must be a JSON list")
    for team_entry in teams:
        team_map = _require_json_object(team_entry, result_path, "team entry")
        team_id = team_map.get("team")
        ally_team = team_map.get("ally_team")
        if type(team_id) is not int or team_id < 0:
            raise ValueError(f"{result_path}: invalid team id in entry {team_entry!r}")
        if type(ally_team) is not int or ally_team not in ALLOWED_ALLY_TEAMS:
            raise ValueError(
                f"{result_path}: invalid ally_team {ally_team!r} in team entry {team_entry!r}"
            )


def read_plan_if_present(directory: Path) -> dict[str, Any] | None:
    plan_path = directory / benchmark.PLAN
    if not plan_path.is_file():
        return None
    try:
        parsed = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{plan_path}: invalid benchmark plan JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"{plan_path}: benchmark plan must be a JSON object")
    return parsed


def planned_general_for(
    directory: Path,
    arm: Mapping[Any, ValidatedGameEntry],
    *,
    fallback_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    plan = read_plan_if_present(directory)
    if plan is not None:
        general = plan.get("general")
        if general is None:
            return {}
        if not isinstance(general, Mapping):
            raise ValueError(f"{directory / benchmark.PLAN}: general must be an object")
        return dict(general)
    if fallback_plan is None:
        return {}
    plan_hashes = fallback_plan.get("sha256")
    plan_general = fallback_plan.get("general")
    if not isinstance(plan_hashes, Mapping) or not isinstance(plan_general, Mapping):
        return {}
    manifest_sha = plan_hashes.get("general_manifest")
    first_entry = next(iter(arm.values()))
    try:
        arm_hashes = benchmark.build_hashes(first_entry.result["identity"])
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{directory}: invalid benchmark file hashes: {error}") from error
    if manifest_sha and arm_hashes.get("general_manifest") == manifest_sha:
        return dict(plan_general)
    return {}


def verify_game_package(data_dir: Path, identity: Mapping[str, Any]) -> str:
    game = identity.get("game")
    if not isinstance(game, str) or not game:
        raise ValueError(f"{data_dir}: benchmark identity is missing game name")
    expected_sha = identity.get("game_package_sha256")
    if not _is_sha256(expected_sha):
        raise ValueError(
            f"{data_dir}: benchmark identity has invalid or missing game_package_sha256"
        )
    package = games.find_game_package(data_dir, game)
    if games.file_sha256(package) != expected_sha:
        raise ValueError(f"{data_dir}: installed game package differs from the benchmark")
    return game


# --- Private helpers: Run orchestration and arm validation


def _match_baseline_arm(
    baseline_dir: Path,
    candidate_arm: Mapping[tuple[Any, ...], ValidatedGameEntry],
) -> dict[tuple[Any, ...], ValidatedGameEntry]:
    loaded_baseline = _load_validated_arm(baseline_dir)
    matched_baseline: dict[tuple[Any, ...], ValidatedGameEntry] = {}
    for match_key, candidate_entry in candidate_arm.items():
        baseline_entry = loaded_baseline.get(match_key)
        if (
            baseline_entry is None
            or scoreboard.match_inputs(candidate_entry.result)
            != scoreboard.match_inputs(baseline_entry.result)
            or candidate_entry.result["identity"]["map_sha256"]
            != baseline_entry.result["identity"]["map_sha256"]
        ):
            raise ValueError(f"{baseline_dir}: no matching baseline for {match_key}")
        matched_baseline[match_key] = baseline_entry
    return matched_baseline


def _load_validated_arm(directory: Path) -> dict[tuple[Any, ...], ValidatedGameEntry]:
    if not directory.is_dir():
        raise ValueError(f"{directory}: directory does not exist")
    try:
        raw_arm = scoreboard.load_arm(directory)
    except (json.JSONDecodeError, TypeError, IndexError, KeyError, AttributeError) as error:
        raise ValueError(f"{directory}: invalid benchmark files: {error}") from error
    validated_arm: dict[tuple[Any, ...], ValidatedGameEntry] = {}
    for match_key, (folder, result) in raw_arm.items():
        events_path = folder / "state.events.parquet"
        if not events_path.is_file():
            raise ValueError(f"{events_path}: missing required events table")
        validate_result_structure(folder / games.RESULT_NAME, result)
        validated_arm[match_key] = ValidatedGameEntry(folder=folder, result=result)
    return validated_arm


def _require_json_object(value: Any, result_path: Path, field_label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{result_path}: {field_label} must be a JSON object")
    return value


def _validate_result_identity(result_path: Path, raw_identity: Any) -> None:
    identity = _require_json_object(raw_identity, result_path, "identity")
    for field_name in REQUIRED_IDENTITY_STRING_FIELDS:
        field_value = identity.get(field_name)
        if not isinstance(field_value, str) or not field_value:
            raise ValueError(f"{result_path}: identity.{field_name} must be a non-empty string")
    if not _is_sha256(identity["game_package_sha256"]):
        raise ValueError(
            f"{result_path}: identity.game_package_sha256 must be a 64-char lowercase hex SHA-256"
        )

    ais = identity.get("ais")
    sides = identity.get("sides")
    options = identity.get("options")
    if not isinstance(ais, list) or len(ais) != 2 or ais.count("Reason8") != 1:
        raise ValueError(f"{result_path}: identity.ais must name Reason8 and one opponent")
    if (
        not isinstance(sides, list)
        or len(sides) != 2
        or not all(isinstance(side, str) for side in sides)
    ):
        raise ValueError(f"{result_path}: identity.sides must be a 2-element string list")
    if not isinstance(options, list) or len(options) != 2:
        raise ValueError(f"{result_path}: identity.options must be a 2-element list")

    reason8_side = ais.index("Reason8")
    _require_json_object(options[reason8_side], result_path, f"identity.options[{reason8_side}]")
    _require_json_object(
        options[1 - reason8_side], result_path, f"identity.options[{1 - reason8_side}]"
    )
    bots = _require_json_object(identity.get("bots"), result_path, "identity.bots")
    reason8_bot = _require_json_object(bots.get("Reason8"), result_path, "identity.bots.Reason8")
    _require_json_object(
        reason8_bot.get("files_sha256"), result_path, "identity.bots.Reason8.files_sha256"
    )


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == SHA256_HEX_LENGTH
        and all(character in SHA256_HEX_CHARACTERS for character in value)
    )


# --- Private helpers: Event-log verification and metadata parsing


def _event_files(folder: Path) -> list[Path]:
    """Reuse `bot.events.event_files` discovery so plain `.jsonl` supersedes `.jsonl.gz`."""
    return [
        path
        for path in bot_events.event_files(folder / "run")
        if path.name.endswith(f"Reason8{bot_events.SUFFIX}")
        or path.name.endswith(f"Reason8{bot_events.GZIP_SUFFIX}")
    ]


def _validate_and_read_events(
    folder: Path,
    result: Mapping[str, Any],
    *,
    general: Mapping[str, Any],
    governor: GovernorHealth | None,
) -> _EventValidationResult:
    """Validate Reason8 event files identically to `scoreboard.read_events` and extract
    the earliest verified general push decision moment (`general_push.py` semantics)."""
    identity = result["identity"]
    teams = {
        int(team_entry["team"]) for team_entry in result["teams"] if team_entry["ai"] == "Reason8"
    }
    try:
        expected_hashes = benchmark.build_hashes(identity)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{folder}: missing or invalid benchmark file hash {error}") from error
    try:
        expected_options = team_settings.expected_options(identity)
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(f"{folder}: invalid benchmark identity options: {error}") from error

    event_paths = _event_files(folder)
    if not event_paths and governor is not None:
        governor.add_game({team: [] for team in teams}, {}, result["outcome"]["end_frame"])
        return _EventValidationResult(settings={})
    if not event_paths:
        raise ValueError(f"{folder}: missing Reason8 event files")

    state = _EventCollectionState(
        teams=teams,
        expected_hashes=expected_hashes,
        logged_settings_records={team_id: [] for team_id in teams},
        push_decisions_by_team={team_id: [] for team_id in teams},
        general_times_counts_by_team={team_id: [] for team_id in teams},
    )
    for event_path in event_paths:
        _read_event_file(event_path, state, include_governor=governor is not None)

    required_roles = {**state.found_model_roles, "builder": state.builders_seen}
    for role_name, seen_teams in required_roles.items():
        if role_name.startswith("general") and expected_options["army_control"] != "general":
            continue
        if seen_teams != teams:
            raise ValueError(
                f"{folder}: missing {role_name} events for teams {sorted(teams - seen_teams)}"
            )

    try:
        verified_settings = team_settings.check_teams(
            state.logged_settings_records, expected_options, general=general
        )
    except ValueError as error:
        raise ValueError(f"{folder}: {error}") from error

    if governor is not None:
        governor.add_game(
            state.logged_settings_records, verified_settings, result["outcome"]["end_frame"]
        )
    if expected_options["army_control"] != "general" or not state.push_cuts_by_team:
        return _EventValidationResult(settings=verified_settings)
    if set(state.push_cuts_by_team) != teams or len(set(state.push_cuts_by_team.values())) != 1:
        return _EventValidationResult(settings=verified_settings, push_telemetry_corrupt=True)

    earliest_push_frame, telemetry_valid = _validate_push_decisions(
        state.push_decisions_by_team,
        state.general_times_counts_by_team,
        state.push_cuts_by_team,
    )
    return _EventValidationResult(
        settings=verified_settings,
        first_push_frame=earliest_push_frame if telemetry_valid else None,
        has_push_telemetry=telemetry_valid,
        push_telemetry_corrupt=not telemetry_valid,
    )


def _read_event_file(
    event_path: Path, state: _EventCollectionState, *, include_governor: bool
) -> None:
    first_file_record: dict[str, Any] | None = None
    try:
        for line in bot_events.read_text_lines(event_path):
            if not line.strip():
                continue
            record = scoreboard.read_record(event_path, line)
            if first_file_record is None and record["kind"] == "file":
                first_file_record = record
            team_id = record["team"]
            if team_id not in state.teams:
                continue
            kind = record["kind"]
            if kind == "governor_minute" and not bot_events.is_whole(record.get("minute")):
                raise ValueError(f"{event_path}: invalid governor_minute minute")
            if kind in team_settings.KINDS or (
                include_governor and kind in ("control_gesture", "general_retreat_inputs")
            ):
                state.logged_settings_records[team_id].append(record)
            match record:
                case {"kind": "model", "role": "policy"}:
                    if record.get("sha256") != state.expected_hashes["policy"]:
                        raise ValueError(f"{event_path}: team {team_id} policy SHA-256 mismatch")
                    state.found_model_roles["policy"].add(team_id)
                case {"kind": "general_models"}:
                    for role_name, field_name in (
                        ("general", "general_sha256"),
                        ("general_manifest", "manifest_sha256"),
                    ):
                        if record.get(field_name) != state.expected_hashes[role_name]:
                            raise ValueError(
                                f"{event_path}: team {team_id} {role_name} SHA-256 mismatch"
                            )
                        state.found_model_roles[role_name].add(team_id)
                    push_cut = record.get("push_cut")
                    if general_decisions.is_number(push_cut) and 0 < push_cut < 1:
                        state.push_cuts_by_team[team_id] = float(push_cut)
                case {"kind": "decision_times", "final": True}:
                    state.builders_seen.add(team_id)
                case {"kind": "general_decision"}:
                    state.push_decisions_by_team[team_id].append(dict(record))
                case {"kind": "general_times"}:
                    state.general_times_counts_by_team[team_id].append(record.get("decisions"))
                case _:
                    continue
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error, UnicodeDecodeError) as error:
        raise ValueError(f"{event_path}: cannot read event file: {error}") from error

    named_ai = None if first_file_record is None else first_file_record.get("short_name")
    if named_ai != "Reason8":
        raise ValueError(
            f"{event_path}: names {named_ai!r} as its AI, so `bot check` would not read it as ours"
        )


def _validate_push_decisions(
    decisions_by_team: Mapping[int, Sequence[Mapping[str, Any]]],
    times_by_team: Mapping[int, Sequence[Any]],
    push_cuts_by_team: Mapping[int, float],
) -> tuple[int | None, bool]:
    """Validate general decision logs matching `reason8.bot.general_push` semantics.

    Returns `(earliest_push_moment, is_valid)`. Corrupt or incomplete logs return
    `(None, False)` so they are never mistaken for verified absence of pushes.
    """
    earliest_push_frame: int | None = None
    for team_id, decisions in decisions_by_team.items():
        team_earliest_push, is_valid = _validate_team_push_decisions(
            decisions, times_by_team.get(team_id, ()), push_cuts_by_team[team_id]
        )
        if not is_valid:
            return None, False
        if team_earliest_push is not None and (
            earliest_push_frame is None or team_earliest_push < earliest_push_frame
        ):
            earliest_push_frame = team_earliest_push
    return earliest_push_frame, True


def _validate_team_push_decisions(
    decisions: Sequence[Mapping[str, Any]],
    recorded_counts: Sequence[Any],
    push_cut: float,
) -> tuple[int | None, bool]:
    if len(recorded_counts) != 1 and (decisions or recorded_counts):
        return None, False
    for recorded_count in recorded_counts:
        if not general_decisions.is_whole(recorded_count) or recorded_count != len(decisions):
            return None, False

    seen_moments: set[int] = set()
    last_told_target = army_general_push.NO_TARGET
    earliest_push_frame: int | None = None
    for record in decisions:
        moment = record.get("moment")
        tick = record.get("tick")
        push_chance = record.get("push_chance")
        logged_last_target = record.get("push_last")
        target_cell = record.get("push_target")
        if not general_decisions.is_frame(moment) or not isinstance(tick, bool):
            return None, False
        moment_frame = int(moment)
        if moment_frame in seen_moments:
            return None, False
        seen_moments.add(moment_frame)

        valid_cells = all(
            general_decisions.is_whole(cell)
            and army_general_push.NO_TARGET <= cell < army_general.CELLS
            for cell in (logged_last_target, target_cell)
        )
        if (
            not general_decisions.is_number(push_chance)
            or not (0.0 <= float(push_chance) <= 1.0)
            or not valid_cells
            or int(logged_last_target) != last_told_target
        ):
            return None, False

        push_x = record.get("push_x")
        push_z = record.get("push_z")
        if target_cell == army_general_push.NO_TARGET and (
            push_x is not None or push_z is not None
        ):
            return None, False
        if target_cell != army_general_push.NO_TARGET and (
            not general_decisions.is_number(push_x)
            or not general_decisions.is_number(push_z)
            or float(push_chance) < push_cut - PUSH_CHANCE_TOLERANCE
        ):
            return None, False

        if not tick:
            continue
        last_told_target = int(target_cell)
        if target_cell != army_general_push.NO_TARGET and (
            earliest_push_frame is None or moment_frame < earliest_push_frame
        ):
            earliest_push_frame = moment_frame

    return earliest_push_frame, True


def _default_label(directory: Path) -> str:
    resolved = directory.resolve()
    if resolved.name == "raw" and resolved.parent.name:
        return resolved.parent.name
    return resolved.name


def _parse_game_metadata(
    game_dir: Path,
    result: Mapping[str, Any],
    role_lookup: Mapping[tuple[str, str], str],
) -> _GameMetadata:
    identity = result["identity"]
    map_name = str(identity["map"])
    ais = list(identity["ais"])
    sides = list(identity["sides"])
    our_ally_team = ais.index("Reason8")
    raw_opponent = str(ais[1 - our_ally_team])
    opponent = "Stock BARb" if raw_opponent == "BARb" else raw_opponent
    faction = str(sides[our_ally_team])

    outcome = result["outcome"]
    end_frame = outcome["end_frame"]
    if type(end_frame) is not int or end_frame < 0:
        raise ValueError(f"{game_dir / games.RESULT_NAME}: invalid end_frame {end_frame!r}")

    winner_status = {"Reason8": "win", "draw": "draw"}.get(outcome.get("winner_ai"), "loss")

    teams_info: list[dict[str, Any]] = []
    seats_by_role: dict[int, Counter[str]] = defaultdict(Counter)
    for team_entry in result["teams"]:
        team_id = team_entry.get("team")
        ally_team = team_entry.get("ally_team")
        if (
            type(team_id) is not int
            or team_id < 0
            or type(ally_team) is not int
            or ally_team not in ALLOWED_ALLY_TEAMS
        ):
            raise ValueError(f"{game_dir / games.RESULT_NAME}: invalid team entry {team_entry!r}")
        explicit_role = team_entry.get("role")
        position_id = str(team_entry.get("position") or "")
        role_name = (
            explicit_role.strip().lower()
            if isinstance(explicit_role, str) and explicit_role.strip()
            else role_lookup.get((map_name, position_id), "unknown")
        )
        teams_info.append({"team": team_id, "ally_team": ally_team, "role": role_name})
        seats_by_role[ally_team][role_name] += 1

    return _GameMetadata(
        map_name=map_name,
        faction=faction,
        opponent=opponent,
        our_ally_team=our_ally_team,
        last_frame=end_frame,
        winner_status=winner_status,
        teams_info=teams_info,
        seats_by_role={ally_team: dict(counts) for ally_team, counts in seats_by_role.items()},
    )
