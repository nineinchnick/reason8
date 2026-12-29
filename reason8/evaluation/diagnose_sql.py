"""DuckDB SQL execution, unit metadata, and spatial fight clustering for eval diagnose."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from reason8.analysis import army as army_analysis
from reason8.analysis.player_objectives import ENERGY_PER_METAL
from reason8.context import views_sql
from reason8.evaluation import breakdown, games
from reason8.game.unitdefs import UnitDef

SQL_DIR = Path(__file__).parent / "sql"
OWNERSHIP_SQL = (
    Path(__file__).resolve().parent.parent / "army" / "own_games" / "sql" / "00_ownership.sql"
)
CALCULATION_VERSION = "diagnose-v2"

HUMAN_REFERENCE_SQL_FILES: tuple[str, ...] = (
    "00_ownership.sql",
    "diagnose_events.sql",
    "diagnose_lives.sql",
    "diagnose_standing.sql",
    "diagnose_factories.sql",
    "diagnose_milestones.sql",
    "diagnose_team_stats.sql",
    "diagnose_resources.sql",
)

FRAMES_PER_MINUTE = games.FRAMES_PER_MINUTE
DEFAULT_DAMAGE_WINDOW_FRAMES = 30
# BAR state exporter `sampled` field values: "frame_start" or "frame_end".
DEFAULT_SAMPLE_TIMING = "frame_end"
VALID_SAMPLE_TIMINGS = frozenset({"frame_start", "frame_end"})
CHECKPOINT_MINUTES = (10, 20, 30)

# Named timing and spatial constants passed to DuckDB SQL variables.
TEAM_STATS_TOLERANCE_FRAMES = 450
INCOME_WINDOW_FRAMES = 900
ARRIVAL_WINDOW_FRAMES = 900
SNAPSHOT_TOLERANCE_FRAMES = 300
ARRIVAL_SNAPSHOT_TOLERANCE_FRAMES = 150
ENGAGEMENT_RADIUS_ELMOS = float(army_analysis.FIGHT_RADIUS)
ENGAGEMENT_RADIUS_SQ = ENGAGEMENT_RADIUS_ELMOS * ENGAGEMENT_RADIUS_ELMOS
STRUCTURE_PROXIMITY_RADIUS_SQ = float(army_analysis.HOME * army_analysis.HOME)

# BAR unitDef short names for milestone structures across Armada and Cortex (land + underwater).
GANTRY_UNIT_DEFS = frozenset({"armshltx", "corgant", "armshltxuw", "corgantuw"})
TIER2_EXTRACTOR_UNIT_DEFS = frozenset({"armmoho", "cormoho", "armuwmme", "coruwmme"})
FUSION_UNIT_DEFS = frozenset({"armfus", "corfus", "armuwfus", "coruwfus"})
ADVANCED_FUSION_UNIT_DEFS = frozenset({"armafus", "corafus"})

EARLY_GANTRY_MAX_MINUTES = 25.0
EARLY_GANTRY_MAX_FRAME = int(EARLY_GANTRY_MAX_MINUTES * FRAMES_PER_MINUTE)
DOMAIN_MAJORITY_SHARE = 0.50
MAJOR_PUSH_MIN_ARMY_VALUE = 3000.0
MAJOR_PUSH_MIN_TOTAL_LOSS_VALUE = 2000.0

FIGHT_DOMAINS = ("land", "air", "sea", "mixed", "unknown")

FIGHT_BUCKETS: tuple[tuple[str, str, str], ...] = (
    ("land", "raid", "Land - Eco Raid"),
    ("land", "skirmish", "Land - Fighter Skirmish"),
    ("land", "push", "Land - Major Push"),
    ("air", "raid", "Air - Eco Raid"),
    ("air", "skirmish", "Air - Fighter Skirmish"),
    ("air", "push", "Air - Major Push"),
    ("sea", "raid", "Sea - Eco Raid"),
    ("sea", "skirmish", "Sea - Fighter Skirmish"),
    ("sea", "push", "Sea - Major Push"),
    ("mixed", "raid", "Mixed - Eco Raid"),
    ("mixed", "skirmish", "Mixed - Fighter Skirmish"),
    ("mixed", "push", "Mixed - Major Push"),
    ("unknown", "raid", "Unknown Domain - Eco Raid"),
    ("unknown", "skirmish", "Unknown Domain - Fighter Skirmish"),
    ("unknown", "push", "Unknown Domain - Major Push"),
    ("all", "commander", "Commander Under Fire"),
    ("all", "unknown", "Unclassified Engagement (Missing Snapshot)"),
)

MILESTONE_SPECS: tuple[tuple[str, str], ...] = (
    ("first_t2_fac", "First Tier 2 factory"),
    ("first_t2_mex", "First Tier 2 extractor"),
    ("first_fus", "First Fusion reactor"),
    ("first_afus", "First Advanced Fusion"),
    ("first_gantry_fin", "First Tier 3 Gantry"),
    ("first_push", "First Push decision"),
    ("first_com_lost", "First own commander lost"),
)

_STANDING_BY_ROLE_FIELDS = (
    "fighting",
    "fighting_land",
    "fighting_air",
    "fighting_sea",
    "economy",
    "turret",
    "con",
    "factory",
    "extractors",
    "total_metal",
)

_MILESTONE_SQL_KEYS = (
    "first_t1_fac",
    "first_t2_fac",
    "first_t2_mex",
    "first_fus",
    "first_afus",
    "first_gantry_start",
    "first_gantry_fin",
)

_EMPTY_UNIT_DAMAGE_SCHEMA: dict[str, pl.DataType] = {
    "damage_order": pl.Int64,
    "frame": pl.Int32,
    "unit_id": pl.Int32,
    "unit_def": pl.String,
    "team": pl.Int16,
    "attacker": pl.Int32,
    "attacker_def": pl.String,
    "attacker_team": pl.Int16,
    "damage": pl.Float64,
    "bad_damage": pl.Boolean,
}

_FIGHT_CLUSTERS_SCHEMA: dict[str, pl.DataType] = {
    "track_id": pl.Int32,
    "primary_hurt_kind": pl.String,
    "first_frame": pl.Int64,
    "last_frame": pl.Int64,
    "x0": pl.Float64,
    "z0": pl.Float64,
    "x_last": pl.Float64,
    "z_last": pl.Float64,
    "hit_land": pl.Float64,
    "hit_air": pl.Float64,
    "hit_sea": pl.Float64,
    "hit_other": pl.Float64,
}


_STATIC_KIND_CATEGORIES = {
    "extractor": "economy",
    "energy": "economy",
    "converter": "economy",
    "turret": "build_turret",
    "builder": "build_con",
    "defence": "defense",
    "commander": "commander",
}


@dataclass(frozen=True, kw_only=True)
class _DomainDamage:
    land: float = 0.0
    air: float = 0.0
    sea: float = 0.0
    other: float = 0.0

    @property
    def total(self) -> float:
        return self.land + self.air + self.sea + self.other


@dataclass(kw_only=True)
class _ActiveFightCluster:
    track_id: int
    first_frame: int
    last_frame: int
    start_x: float
    start_z: float
    last_x: float
    last_z: float
    center_x: float
    center_z: float
    hurt_kinds: set[str] = field(default_factory=set)
    hit_damage_by_domain: Counter[str] = field(default_factory=Counter)
    points: set[tuple[float, float]] = field(default_factory=set)


def build_unit_meta(unit_defs: Mapping[str, UnitDef]) -> pl.DataFrame:
    """Build unit metadata table used by all diagnose SQL queries.

    Fighting units (`is_fighter = True`) are all armed mobile combat units, including
    armed scouts (for example Flea, Rover, and carrier drones). Unarmed mobile units
    (transports, mobile radar/jammers, and unarmed scout planes) are classified as
    `utility` and excluded from fighting army metal everywhere.
    """
    rows: list[dict[str, Any]] = []
    for unit_name, unit_def in unit_defs.items():
        kind, domain = breakdown.unit_kind(unit_def)
        raw_tech_level = unit_def.custom.get("techlevel")
        tech_level = int(raw_tech_level) if raw_tech_level is not None else 1
        metal_cost = float(unit_def.number("metalcost"))
        energy_cost = float(unit_def.number("energycost"))
        is_fighter = kind == "fighter" or (kind == "scout" and unit_def.has_weapons)
        rows.append(
            {
                "unit_def": unit_name,
                "kind": kind,
                "domain": domain or "static",
                "category": _unit_category(kind, domain, tech_level, is_fighter=is_fighter),
                "metal": metal_cost,
                "value": metal_cost + energy_cost / ENERGY_PER_METAL,
                "bp": float(unit_def.number("workertime")),
                "tech": tech_level,
                "is_static": bool(unit_def.is_static),
                "is_fighter": is_fighter,
                "is_t1_fac": kind == "factory" and tech_level == 1,
                "is_t2plus_fac": kind == "factory" and tech_level >= 2,
                "is_gantry": unit_name in GANTRY_UNIT_DEFS,
                "is_t2_mex": unit_name in TIER2_EXTRACTOR_UNIT_DEFS,
                "is_fus": unit_name in FUSION_UNIT_DEFS,
                "is_afus": unit_name in ADVANCED_FUSION_UNIT_DEFS,
                "is_extractor": kind == "extractor",
                "is_builder_bp": kind in ("turret", "builder", "commander"),
            }
        )
    return pl.DataFrame(rows)


def sql_files_sha256(filenames: Sequence[str] = HUMAN_REFERENCE_SQL_FILES) -> str:
    """Compute a deterministic SHA-256 digest over the named SQL query files."""
    digest = hashlib.sha256()
    for filename in filenames:
        sql_path = OWNERSHIP_SQL if filename == OWNERSHIP_SQL.name else SQL_DIR / filename
        digest.update(filename.encode("utf-8") + b"\0" + sql_path.read_bytes() + b"\0")
    return digest.hexdigest()


def analyze_state_tables(
    connection: duckdb.DuckDBPyConnection,
    stem: Path,
    *,
    teams_info: Sequence[Mapping[str, Any]],
    last_frame: int,
    our_ally: int | None,
    checkpoint_minutes: Sequence[int] = CHECKPOINT_MINUTES,
) -> dict[str, Any]:
    """Run the shared DuckDB SQL pipeline on one game's `state.*.parquet` tables.

    Used identically for benchmark games (`analyze_game`) and human reference replays.
    """
    events_path = Path(f"{stem}.events.parquet")
    if not events_path.is_file():
        raise ValueError(f"{events_path}: missing required events table")

    _initialize_core_sql_views(
        connection,
        stem,
        events_path=events_path,
        teams_info=teams_info,
        last_frame=last_frame,
        our_ally=our_ally,
        checkpoint_minutes=checkpoint_minutes,
    )

    standing_by_side = _read_standing_by_side(connection, events_path)
    factory_utilization, tier2_factory_by_role, tier2_factory_pre_gantry_20_30 = (
        _read_factory_metrics(connection, events_path)
    )
    commander_loss_frames, commander_losses_by_role = _read_commander_losses(connection)
    has_team_stats, team_stats = _load_optional_team_stats(connection, stem)
    has_resources, resource_stalls = _load_optional_resources(connection, stem, standing_by_side)
    has_unit_damage, fights = _load_optional_fights(connection, stem, our_ally)

    return {
        "has_team_stats": has_team_stats,
        "has_resources": has_resources,
        "has_unit_damage": has_unit_damage,
        "standing_by_side": standing_by_side,
        "standing_by_role": _read_standing_by_role(connection, events_path),
        "factory_utilization": factory_utilization,
        "tier2_factory_by_role": tier2_factory_by_role,
        "tier2_factory_pre_gantry_20_30": tier2_factory_pre_gantry_20_30,
        "team_stats": team_stats,
        "resource_stalls": resource_stalls,
        "milestones": _read_milestones(connection),
        "commander_loss_frames": commander_loss_frames,
        "commander_losses_by_role": commander_losses_by_role,
        "fights": fights,
    }


# --- Private helpers: SQL setup and optional table loaders


def _initialize_core_sql_views(
    connection: duckdb.DuckDBPyConnection,
    stem: Path,
    *,
    events_path: Path,
    teams_info: Sequence[Mapping[str, Any]],
    last_frame: int,
    our_ally: int | None,
    checkpoint_minutes: Sequence[int] = CHECKPOINT_MINUTES,
) -> None:
    teams_frame = pl.DataFrame(
        list(teams_info), schema={"team": pl.Int32, "ally_team": pl.Int32, "role": pl.String}
    )
    views_sql.table_of(connection, "teams", teams_frame)

    sample_timing, damage_window_frames = _read_game_export_options(Path(f"{stem}.game.parquet"))
    sql_variables: tuple[tuple[str, Any], ...] = (
        ("events_file", str(events_path)),
        ("last_frame", int(last_frame)),
        ("frames_per_minute", FRAMES_PER_MINUTE),
        ("early_gantry_max_frame", EARLY_GANTRY_MAX_FRAME),
        ("team_stats_tolerance_frames", TEAM_STATS_TOLERANCE_FRAMES),
        ("income_window_frames", INCOME_WINDOW_FRAMES),
        ("arrival_window_frames", ARRIVAL_WINDOW_FRAMES),
        ("snapshot_tolerance_frames", SNAPSHOT_TOLERANCE_FRAMES),
        ("arrival_snapshot_tolerance_frames", ARRIVAL_SNAPSHOT_TOLERANCE_FRAMES),
        ("engagement_radius_elmos", ENGAGEMENT_RADIUS_ELMOS),
        ("engagement_radius_sq", ENGAGEMENT_RADIUS_SQ),
        ("structure_proximity_radius_sq", STRUCTURE_PROXIMITY_RADIUS_SQ),
        ("sampled", sample_timing),
        ("damage_frames", damage_window_frames),
    )
    for variable_name, variable_value in sql_variables:
        connection.execute(f"set variable {variable_name} = ?", [variable_value])
    if our_ally is not None:
        connection.execute("set variable our_ally = ?", [int(our_ally)])

    _run_sql(connection, "diagnose_events.sql")
    connection.execute(OWNERSHIP_SQL.read_text(encoding="utf-8"))
    _run_sql(connection, "diagnose_lives.sql")

    active_cuts = [
        (minute, minute * FRAMES_PER_MINUTE)
        for minute in checkpoint_minutes
        if minute * FRAMES_PER_MINUTE <= last_frame
    ]
    cuts_frame = pl.DataFrame(
        active_cuts, schema={"minute": pl.Int32, "frame": pl.Int64}, orient="row"
    )
    views_sql.table_of(connection, "cuts", cuts_frame)
    _run_sql(connection, "diagnose_standing.sql")
    _run_sql(connection, "diagnose_factories.sql")
    _run_sql(connection, "diagnose_milestones.sql")


def _load_optional_team_stats(
    connection: duckdb.DuckDBPyConnection, stem: Path
) -> tuple[bool, dict[str, dict[int, dict[str, float]]]]:
    team_stats_path = Path(f"{stem}.team_stats.parquet")
    if not team_stats_path.is_file():
        return False, {}
    connection.execute("set variable team_stats_file = ?", [str(team_stats_path)])
    _run_sql(connection, "diagnose_team_stats.sql")
    team_stats_by_label: dict[str, dict[int, dict[str, float]]] = {}
    query = (
        "select label, ally_team, metal_produced, metal_used, metal_excess, "
        "bad_metal_produced, bad_metal_used, bad_metal_excess from team_stats_by_side"
    )
    for row in _query_rows(connection, query):
        for metric_name, bad_column in (
            ("metal_produced", "bad_metal_produced"),
            ("metal_used", "bad_metal_used"),
            ("metal_excess", "bad_metal_excess"),
        ):
            if row[bad_column]:
                raise ValueError(f"{team_stats_path}: non-finite value in {metric_name}")
        team_stats_by_label.setdefault(str(row["label"]), {})[int(row["ally_team"])] = {
            "metal_produced": _require_finite_or_zero(
                row["metal_produced"], team_stats_path, "metal_produced"
            ),
            "metal_used": _require_finite_or_zero(row["metal_used"], team_stats_path, "metal_used"),
            "metal_excess": _require_finite_or_zero(
                row["metal_excess"], team_stats_path, "metal_excess"
            ),
        }
    return True, team_stats_by_label


def _load_optional_resources(
    connection: duckdb.DuckDBPyConnection,
    stem: Path,
    standing_by_side: Mapping[str, Mapping[int, dict[str, Any]]],
) -> tuple[bool, dict[int, dict[str, dict[str, float | None]]]]:
    resources_path = Path(f"{stem}.resources.parquet")
    if not resources_path.is_file():
        return False, {}
    connection.execute("set variable resources_file = ?", [str(resources_path)])
    _run_sql(connection, "diagnose_resources.sql")

    stalls_by_side: dict[int, dict[str, dict[str, float | None]]] = {}
    stall_query = (
        "select ally_team, window_label, metal_stall, metal_stall_samples, "
        "energy_stall, energy_stall_samples, bad_metal_values, bad_energy_values "
        "from resource_stalls_by_side"
    )
    for row in _query_rows(connection, stall_query):
        if row["bad_metal_values"]:
            raise ValueError(f"{resources_path}: non-finite value in metal resource metrics")
        if row["bad_energy_values"]:
            raise ValueError(f"{resources_path}: non-finite value in energy resource metrics")
        stalls_by_side.setdefault(int(row["ally_team"]), {})[str(row["window_label"])] = {
            "metal_stall": (
                _require_finite(row["metal_stall"], source=resources_path, metric="metal_stall")
                if int(row["metal_stall_samples"] or 0) > 0
                else None
            ),
            "energy_stall": (
                _require_finite(row["energy_stall"], source=resources_path, metric="energy_stall")
                if int(row["energy_stall_samples"] or 0) > 0
                else None
            ),
        }

    income_query = (
        "select minute, ally_team, side_metal_income, income_frames, bad_income "
        "from metal_income_by_side"
    )
    for row in _query_rows(connection, income_query):
        if row["bad_income"]:
            raise ValueError(f"{resources_path}: non-finite value in metal_income")
        income_value = _require_finite(
            row["side_metal_income"], source=resources_path, metric="side_metal_income"
        )
        side_entry = standing_by_side.get(str(int(row["minute"])), {}).get(int(row["ally_team"]))
        if side_entry is not None and int(row["income_frames"] or 0) > 0:
            side_entry["side_metal_income"] = income_value
    return True, stalls_by_side


def _load_optional_fights(
    connection: duckdb.DuckDBPyConnection, stem: Path, our_ally: int | None
) -> tuple[bool, list[dict[str, Any]] | None]:
    hits_path = Path(f"{stem}.hits.parquet")
    units_path = Path(f"{stem}.units.parquet")
    unit_damage_path = Path(f"{stem}.unit_damage.parquet")
    positions_path = Path(f"{stem}.positions.parquet")
    has_unit_damage = unit_damage_path.is_file()

    if our_ally is None or not hits_path.is_file() or not units_path.is_file():
        return has_unit_damage, None

    connection.execute("set variable hits_file = ?", [str(hits_path)])
    connection.execute("set variable units_file = ?", [str(units_path)])
    if has_unit_damage:
        connection.execute("set variable unit_damage_file = ?", [str(unit_damage_path)])
        _run_sql(connection, "diagnose_unit_damage.sql")
        for row in _query_rows(
            connection, "select coalesce(bool_or(bad_damage), false) as bad from raw_unit_damage"
        ):
            if row["bad"]:
                raise ValueError(f"{unit_damage_path}: non-finite value in damage")
    else:
        views_sql.table_of(
            connection, "raw_unit_damage", pl.DataFrame(schema=_EMPTY_UNIT_DAMAGE_SCHEMA)
        )
    _run_sql(connection, "diagnose_damage_intervals.sql")
    _run_sql(connection, "diagnose_fights_prep.sql")

    clusters, cluster_points = _cluster_fights(connection, hits_path)
    if not clusters:
        return has_unit_damage, []

    views_sql.table_of(
        connection, "fight_clusters", pl.DataFrame(clusters, schema=_FIGHT_CLUSTERS_SCHEMA)
    )
    views_sql.table_of(
        connection,
        "fight_cluster_pts",
        pl.DataFrame(
            cluster_points, schema={"track_id": pl.Int32, "x": pl.Float64, "z": pl.Float64}
        ),
    )
    _run_sql(connection, "diagnose_fights.sql")

    damage_domains = (
        _load_fight_damage_domains(connection, unit_damage_path, positions_path, units_path)
        if has_unit_damage
        else {}
    )
    return has_unit_damage, _read_fights(connection, damage_domains, units_path)


def _domain_damage_from_row(row: Mapping[str, Any], source: Path, prefix: str) -> _DomainDamage:
    return _DomainDamage(
        land=_require_finite_or_zero(row[f"{prefix}_land"], source, f"{prefix}_land"),
        air=_require_finite_or_zero(row[f"{prefix}_air"], source, f"{prefix}_air"),
        sea=_require_finite_or_zero(row[f"{prefix}_sea"], source, f"{prefix}_sea"),
        other=_require_finite_or_zero(row[f"{prefix}_other"], source, f"{prefix}_other"),
    )


def _load_fight_damage_domains(
    connection: duckdb.DuckDBPyConnection,
    unit_damage_path: Path,
    positions_path: Path,
    units_path: Path,
) -> dict[int, _DomainDamage]:
    has_positions = positions_path.is_file()
    connection.execute("set variable has_positions = ?", [has_positions])
    connection.execute(
        "set variable positions_file = ?", [str(positions_path if has_positions else units_path)]
    )
    _run_sql(connection, "diagnose_tracks.sql")
    _run_sql(connection, "diagnose_fight_domains.sql")

    damage_domains: dict[int, _DomainDamage] = {}
    for row in _query_rows(
        connection,
        "select track_id, damage_land, damage_air, damage_sea, damage_other, bad_damage "
        "from fight_damage_domains",
    ):
        if row["bad_damage"]:
            raise ValueError(f"{unit_damage_path}: non-finite value in damage")
        damage_domains[int(row["track_id"])] = _domain_damage_from_row(
            row, unit_damage_path, "damage"
        )
    return damage_domains


# --- Private helpers: Unit classification and SQL readers


def _unit_category(kind: str, domain: str | None, tech_level: int, *, is_fighter: bool) -> str:
    if is_fighter:
        return f"fighting_{domain}" if domain in ("air", "sea") else "fighting_land"
    if kind == "factory":
        return "factory_t2plus" if tech_level >= 2 else "factory_t1"
    return _STATIC_KIND_CATEGORIES.get(kind, "utility")


def _read_game_export_options(game_path: Path) -> tuple[str, int]:
    """Read exporter `sampled` and `damage_frames` metadata from state.game.parquet."""
    if not game_path.is_file():
        return DEFAULT_SAMPLE_TIMING, DEFAULT_DAMAGE_WINDOW_FRAMES
    schema_columns = pl.scan_parquet(game_path).collect_schema().names()
    requested_columns = [
        column_name for column_name in ("sampled", "damage_frames") if column_name in schema_columns
    ]
    if not requested_columns:
        return DEFAULT_SAMPLE_TIMING, DEFAULT_DAMAGE_WINDOW_FRAMES
    metadata_frame = pl.read_parquet(game_path, columns=requested_columns)
    if metadata_frame.height == 0:
        return DEFAULT_SAMPLE_TIMING, DEFAULT_DAMAGE_WINDOW_FRAMES
    metadata_row = metadata_frame.row(0, named=True)
    raw_sample_timing = metadata_row.get("sampled")
    sample_timing = (
        raw_sample_timing
        if isinstance(raw_sample_timing, str) and raw_sample_timing in VALID_SAMPLE_TIMINGS
        else DEFAULT_SAMPLE_TIMING
    )
    raw_damage_frames = metadata_row.get("damage_frames")
    damage_window_frames = (
        int(raw_damage_frames)
        if type(raw_damage_frames) is int and raw_damage_frames > 0
        else DEFAULT_DAMAGE_WINDOW_FRAMES
    )
    return sample_timing, damage_window_frames


def _run_sql(connection: duckdb.DuckDBPyConnection, filename: str) -> None:
    connection.execute((SQL_DIR / filename).read_text(encoding="utf-8"))


def _query_rows(connection: duckdb.DuckDBPyConnection, query: str) -> Iterator[dict[str, Any]]:
    return connection.sql(query).pl().iter_rows(named=True)


def _require_finite(value: Any, *, source: Path | str, metric: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{source}: boolean value in numeric metric {metric}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{source}: invalid numeric value {value!r} in {metric}") from error
    if not math.isfinite(numeric):
        raise ValueError(f"{source}: non-finite value ({numeric}) in {metric}")
    return numeric


def _require_finite_or_zero(value: Any, source: Path, metric: str) -> float:
    return _require_finite(value, source=source, metric=metric) or 0.0


def _factory_window_metrics(
    row: Mapping[str, Any], source: Path, metric_prefix: str
) -> dict[str, int | float]:
    return {
        "standing_frames": int(row["standing_frames"] or 0),
        "busy_frames": int(row["busy_frames"] or 0),
        "standing_min": _require_finite_or_zero(
            row["standing_min"], source, f"{metric_prefix}_standing_min"
        ),
        "busy_min": _require_finite_or_zero(row["busy_min"], source, f"{metric_prefix}_busy_min"),
    }


def _read_standing_by_side(
    connection: duckdb.DuckDBPyConnection, source: Path
) -> dict[str, dict[int, dict[str, Any]]]:
    standing_by_side: dict[str, dict[int, dict[str, Any]]] = {}
    for row in _query_rows(
        connection, "select minute, ally_team, builder_bp, extractors from standing_by_side_totals"
    ):
        standing_by_side.setdefault(str(int(row["minute"])), {})[int(row["ally_team"])] = {
            "categories": defaultdict(float),
            "counts": defaultdict(int),
            "builder_bp": _require_finite_or_zero(row["builder_bp"], source, "builder_bp"),
            "extractors": int(row["extractors"] or 0),
            "side_metal_income": None,
        }

    for row in _query_rows(
        connection, "select minute, ally_team, category, metal, unit_count from standing_by_side"
    ):
        category = str(row["category"])
        entry = standing_by_side[str(int(row["minute"]))][int(row["ally_team"])]
        entry["categories"][category] += _require_finite_or_zero(
            row["metal"], source, f"standing.{category}"
        )
        entry["counts"][category] += int(row["unit_count"] or 0)
    return standing_by_side


def _read_standing_by_role(
    connection: duckdb.DuckDBPyConnection, source: Path
) -> dict[str, dict[int, dict[str, dict[str, float]]]]:
    standing_by_role: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    query = (
        "select minute, ally_team, role, fighting, fighting_land, fighting_air, fighting_sea, "
        "economy, turret, con, factory, extractors, total_metal from standing_by_role"
    )
    for row in _query_rows(connection, query):
        standing_by_role.setdefault(str(int(row["minute"])), {}).setdefault(
            int(row["ally_team"]), {}
        )[str(row["role"])] = {
            field_name: _require_finite_or_zero(
                row[field_name], source, f"standing_by_role.{field_name}"
            )
            for field_name in _STANDING_BY_ROLE_FIELDS
        }
    return standing_by_role


def _read_factory_metrics(
    connection: duckdb.DuckDBPyConnection, source: Path
) -> tuple[
    dict[int, dict[str, dict[str, dict[str, int | float]]]],
    dict[int, dict[str, dict[str, int | float]]],
    dict[int, dict[str, int | float]],
]:
    utilization_by_side: dict[int, dict[str, dict[str, dict[str, int | float]]]] = {}
    for row in _query_rows(
        connection,
        "select ally_team, tier, window_label, standing_frames, busy_frames, "
        "standing_min, busy_min from factory_util_by_side",
    ):
        utilization_by_side.setdefault(int(row["ally_team"]), {}).setdefault(str(row["tier"]), {})[
            str(row["window_label"])
        ] = _factory_window_metrics(row, source, "factory")

    utilization_by_role: dict[int, dict[str, dict[str, int | float]]] = {}
    for row in _query_rows(
        connection,
        "select ally_team, role, standing_frames, busy_frames, standing_min, busy_min "
        "from factory_util_t2_by_role",
    ):
        utilization_by_role.setdefault(int(row["ally_team"]), {})[str(row["role"])] = (
            _factory_window_metrics(row, source, "role_factory")
        )

    pre_gantry_by_side = {
        int(row["ally_team"]): _factory_window_metrics(row, source, "pre_gantry")
        for row in _query_rows(
            connection,
            "select ally_team, standing_frames, busy_frames, standing_min, busy_min "
            "from factory_util_t2_pre_gantry_20_30",
        )
    }
    return utilization_by_side, utilization_by_role, pre_gantry_by_side


def _read_milestones(connection: duckdb.DuckDBPyConnection) -> dict[int, dict[str, int | None]]:
    query = (
        "select ally_team, first_t1_fac_frame, first_t2_fac_frame, first_t2_mex_frame, "
        "first_fus_frame, first_afus_frame, first_gantry_start_frame, first_gantry_fin_frame "
        "from milestones_by_side"
    )
    return {
        int(row["ally_team"]): {
            milestone_key: (
                int(row[f"{milestone_key}_frame"])
                if row[f"{milestone_key}_frame"] is not None
                else None
            )
            for milestone_key in _MILESTONE_SQL_KEYS
        }
        for row in _query_rows(connection, query)
    }


def _read_commander_losses(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[dict[int, list[int]], dict[int, Counter[str]]]:
    losses_by_side: dict[int, list[int]] = defaultdict(list)
    losses_by_role: dict[int, Counter[str]] = defaultdict(Counter)
    for row in _query_rows(connection, "select ally_team, role, frame_lost from commander_losses"):
        ally_team = int(row["ally_team"])
        losses_by_side[ally_team].append(int(row["frame_lost"]))
        losses_by_role[ally_team][str(row["role"])] += 1
    return dict(losses_by_side), dict(losses_by_role)


# --- Private helpers: Fight clustering and domain/engagement classification


def _cluster_fights(
    connection: duckdb.DuckDBPyConnection, source: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group symmetric inter-ally hurt events into spatially bounded fights."""
    radius_elmos = ENGAGEMENT_RADIUS_ELMOS
    max_gap_frames = int(army_analysis.FIGHT_GAP)
    max_duration_frames = int(army_analysis.FIGHT_LONGEST)
    centroid_follow_weight = float(army_analysis.FIGHT_FOLLOW)

    fights: list[_ActiveFightCluster] = []
    active_indices: list[int] = []
    query = (
        "select frame, x, z, hit_domain, hit_damage, bad_damage, hurt_kind "
        "from fight_hurt_events order by frame asc, source_rank asc, source_order asc"
    )
    for row in _query_rows(connection, query):
        if row["bad_damage"]:
            raise ValueError(f"{source}: non-finite value in hit damage")
        frame = int(row["frame"])
        x = _require_finite(row["x"], source=source, metric="hit.x")
        z = _require_finite(row["z"], source=source, metric="hit.z")
        hit_damage = _require_finite_or_zero(row["hit_damage"], source, "hit.damage")
        if x is None or z is None:
            raise ValueError(f"{source}: missing coordinate in fight_hurt_events")

        active_indices = [
            fight_index
            for fight_index in active_indices
            if frame - fights[fight_index].last_frame <= max_gap_frames
            and frame - fights[fight_index].first_frame <= max_duration_frames
        ]
        matched_index = _find_nearest_active_fight(fights, active_indices, x, z, radius_elmos)
        if matched_index is None:
            fights.append(
                _ActiveFightCluster(
                    track_id=len(fights) + 1,
                    first_frame=frame,
                    last_frame=frame,
                    start_x=x,
                    start_z=z,
                    last_x=x,
                    last_z=z,
                    center_x=x,
                    center_z=z,
                )
            )
            matched_index = len(fights) - 1
            active_indices.append(matched_index)

        fight = fights[matched_index]
        fight.center_x += centroid_follow_weight * (x - fight.center_x)
        fight.center_z += centroid_follow_weight * (z - fight.center_z)
        fight.last_frame = frame
        fight.last_x = x
        fight.last_z = z
        fight.hurt_kinds.add(str(row["hurt_kind"]))
        hit_domain = row["hit_domain"]
        if hit_domain is not None:
            domain_bucket = hit_domain if hit_domain in ("land", "air", "sea") else "other"
            fight.hit_damage_by_domain[domain_bucket] += hit_damage
        fight.points.add((x, z))

    return _build_fight_cluster_tables(fights)


def _find_nearest_active_fight(
    fights: Sequence[_ActiveFightCluster],
    active_indices: Sequence[int],
    x: float,
    z: float,
    radius_elmos: float,
) -> int | None:
    best_index: int | None = None
    best_distance_elmos = radius_elmos
    for fight_index in active_indices:
        fight = fights[fight_index]
        distance_elmos = math.hypot(fight.center_x - x, fight.center_z - z)
        if distance_elmos <= best_distance_elmos:
            best_index = fight_index
            best_distance_elmos = distance_elmos
    return best_index


def _build_fight_cluster_tables(
    fights: Sequence[_ActiveFightCluster],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clusters: list[dict[str, Any]] = []
    cluster_points: list[dict[str, Any]] = []
    for fight in fights:
        primary_hurt_kind = next(
            (kind for kind in ("commander", "economy", "front") if kind in fight.hurt_kinds),
            "away",
        )
        clusters.append(
            {
                "track_id": fight.track_id,
                "primary_hurt_kind": primary_hurt_kind,
                "first_frame": fight.first_frame,
                "last_frame": fight.last_frame,
                "x0": fight.start_x,
                "z0": fight.start_z,
                "x_last": fight.last_x,
                "z_last": fight.last_z,
                "hit_land": float(fight.hit_damage_by_domain["land"]),
                "hit_air": float(fight.hit_damage_by_domain["air"]),
                "hit_sea": float(fight.hit_damage_by_domain["sea"]),
                "hit_other": float(fight.hit_damage_by_domain["other"]),
            }
        )
        cluster_points.extend(
            {"track_id": fight.track_id, "x": point_x, "z": point_z}
            for point_x, point_z in sorted(fight.points)
        )
    return clusters, cluster_points


def _classify_fight_domain(
    land_damage: float,
    air_damage: float,
    sea_damage: float,
    other_damage: float = 0.0,
) -> str:
    """Select the domain with a strict majority (> 50%) of total local combat damage.

    Static/defense and unrecognized combat damage (`other_damage`) remain in the denominator
    so minor mobile damage alongside static defenses cannot be misclassified as a pure mobile
    domain. Pure static/unknown damage maps to `unknown`; ties or non-majority splits map
    to `mixed`.
    """
    mobile_damage = land_damage + air_damage + sea_damage
    total_damage = mobile_damage + other_damage
    if total_damage <= 0.0 or mobile_damage <= 0.0:
        return "unknown"
    top_damage, top_domain = max(
        (land_damage, "land"),
        (air_damage, "air"),
        (sea_damage, "sea"),
    )
    if top_damage / total_damage > DOMAIN_MAJORITY_SHARE:
        return top_domain
    return "mixed"


def _read_fights(
    connection: duckdb.DuckDBPyConnection,
    damage_domains: Mapping[int, _DomainDamage],
    source: Path,
) -> list[dict[str, Any]]:
    query = (
        "select track_id, primary_hurt_kind, ally_lost_value, structures_lost, "
        "any_structures_lost, extractors_lost, killed_value, army_before, army_after, "
        "enemy_value, largest_side_army_value, hit_land, hit_air, hit_sea, hit_other "
        "from fight_episodes order by track_id asc"
    )
    episodes: list[dict[str, Any]] = []
    for row in _query_rows(connection, query):
        domain_damage = damage_domains.get(int(row["track_id"]), _DomainDamage())
        if domain_damage.total <= 0.0:
            domain_damage = _domain_damage_from_row(row, source, "hit")
        domain = _classify_fight_domain(
            domain_damage.land, domain_damage.air, domain_damage.sea, domain_damage.other
        )
        ally_lost_value = _require_finite_or_zero(row["ally_lost_value"], source, "ally_lost_value")
        killed_value = _require_finite_or_zero(row["killed_value"], source, "killed_value")
        largest_side_army_value = _require_finite(
            row["largest_side_army_value"], source=source, metric="largest_side_army_value"
        )
        army_before = _require_finite(row["army_before"], source=source, metric="army_before")
        army_after = _require_finite(row["army_after"], source=source, metric="army_after")
        local_army_change = (
            army_after - army_before if army_before is not None and army_after is not None else None
        )
        structures_lost = int(row["structures_lost"] or 0)
        any_structures_lost = int(row["any_structures_lost"] or 0)
        episodes.append(
            {
                "domain": domain,
                "engagement": _classify_engagement_type(
                    str(row["primary_hurt_kind"]),
                    largest_side_army_value=largest_side_army_value,
                    total_loss_value=ally_lost_value + killed_value,
                    structures_destroyed=any_structures_lost,
                ),
                "missing_enemy_snapshot": largest_side_army_value is None,
                "structures_lost": structures_lost,
                "extractors_lost": int(row["extractors_lost"] or 0),
                "ally_lost_value": ally_lost_value,
                "killed_value": killed_value,
                "local_army_change": local_army_change,
            }
        )
    return episodes


def _classify_engagement_type(
    hurt_kind: str,
    *,
    largest_side_army_value: float | None,
    total_loss_value: float,
    structures_destroyed: int = 0,
) -> str:
    """Classify engagement by size and commander involvement before economy hits.

    Order: commander -> major push (>= 3k army & >= 2k total loss) -> eco raid
    (economy structure/builder hit or any structure destroyed) -> fighter skirmish
    (usable snapshot) -> unclassified (missing snapshot).
    """
    if hurt_kind == "commander":
        return "commander"
    if (
        largest_side_army_value is not None
        and largest_side_army_value >= MAJOR_PUSH_MIN_ARMY_VALUE
        and total_loss_value >= MAJOR_PUSH_MIN_TOTAL_LOSS_VALUE
    ):
        return "push"
    if hurt_kind == "economy" or structures_destroyed > 0:
        return "raid"
    if largest_side_army_value is not None:
        return "skirmish"
    return "unknown"
