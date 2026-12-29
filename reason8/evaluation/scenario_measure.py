"""Measure a scripted scenario game from its state export and event file."""

from __future__ import annotations

import gzip
import json
import math
import statistics
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from reason8.bot import events as bot_events
from reason8.evaluation.breakdown import unit_kind
from reason8.evaluation.scenario_events import (
    general_decisions,
    governor_ok,
    is_finite_number,
    max_decision_ms,
)
from reason8.evaluation.scenario_report import MEASURES
from reason8.game.unitdefs import UnitDef
from reason8.headless.state import EndRecordError, check_end_records, read_records

BOT_TEAM, ENEMY_TEAM = 0, 1
FRAMES_PER_SECOND = 30
#: Distance around first combat contact and arrival window for `army_arrived_30s`.
ENGAGEMENT_RADIUS_ELMOS = 1000.0
ARRIVAL_WINDOW_SECONDS = 30
#: Recency window for attributing unnamed deaths (such as splash or crashes) to the last
#: opposing hit. This is a lightweight 30 s approximation, not full death-chain tracing.
HIT_ATTRIBUTION_FRAMES = 30 * FRAMES_PER_SECOND
#: Engine negative weapon_def for aircraft crashes; other negative codes are not attributed
#: to a prior enemy hit.
CRASH_WEAPON_DEF_ID = -8
#: Engine negative weapon_def codes emitted when a crawling/suicide bomb detonates in combat
#: (self-destruct -10, unit script -17, kamikaze -18).
CRAWLING_BOMB_WEAPON_DEFS = frozenset({-10, -17, -18})
#: Engine weapon_def emitted when a Lua gadget removes a unit (e.g. T1 -> T2 mex upgrade).
SCRIPT_REMOVAL_WEAPON_DEF_ID = -21
#: Distance and frame window matching a `-21` extractor removal to its replacement upgrade.
UPGRADE_RADIUS_ELMOS = 32.0
UPGRADE_WINDOW_FRAMES = 60

#: Short record codes emitted by the state export widget (`reason8_state_export.lua`).
SNAPSHOT_RECORD = "s"  # 5-second full unit snapshot
POSITION_RECORD = "p"  # mobile-unit position update
DAMAGE_RECORD = "dmg"  # per-window aggregated damage rows
RESOURCE_RECORD = "r"  # team resource and income sample

_COUNT_KEYS = (
    "extractors_lost",
    "structures_lost",
    "fighters_lost",
    "builders_lost",
    "commander_lost",
    "enemy_commander_lost",
    "lost_value",
    "enemy_killed",
    "killed_value",
    "damage_dealt",
    "damage_taken",
)


def is_crawling_bomb(unit: UnitDef) -> bool:
    """Mobile explosive or kamikaze unit whose detonation spends the unit in combat."""
    if unit.is_static:
        return False
    return unit.custom.get("unitgroup") == "explo" or bool(unit.fields.get("kamikaze"))


def is_combat_fighter(unit: UnitDef) -> bool:
    """Armed mobile combat units, including armed scouts (Flea, Rover) and crawling bombs,
    and excluding unarmed transports, mobile radar, and unarmed scout planes."""
    kind = unit_kind(unit)[0]
    return kind == "fighter" or (kind == "scout" and unit.has_weapons) or is_crawling_bomb(unit)


def unit_value(unit: UnitDef | None) -> float:
    """A unit's value as `reason8 eval fights` counts it: metal plus a sixtieth of energy."""
    return unit.number("metalcost") + unit.number("energycost") / 60 if unit else 0.0


def starting_build_power(unit: UnitDef) -> float:
    """Eligible non-factory builder build power from static UnitDef fields."""
    has_build_options = bool(unit.build_options)
    if unit.is_static and has_build_options:
        return 0.0
    if unit_kind(unit)[0] not in ("commander", "builder", "turret"):
        return 0.0
    if unit.fields.get("canassist") is False and not has_build_options:
        return 0.0
    return unit.number("workertime")


def state_problems(state_path: Path, *, min_frame: int) -> list[str]:
    """Why `state_path` is not a complete state export reaching `min_frame`."""
    if not state_path.is_file():
        return [f"missing state export {state_path.name}"]
    opener = gzip.open if str(state_path).endswith(".gz") else open
    end_records: list[dict] = []
    try:
        with opener(state_path, "rt", encoding="utf-8") as file:
            for line in file:
                if line.isspace():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    return ["state export contains a non-object record"]
                if record.get("t") == "end":
                    end_records.append(record)
        check_end_records(end_records)
    except EndRecordError as error:
        return [str(error)]
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error, ValueError) as error:
        return [f"incomplete or unreadable state export: {error}"]
    if not end_records:
        return ["state export has no end record"]
    if end_records[0]["f"] < min_frame:
        return [f"state export ended at frame {end_records[0]['f']}, before frame {min_frame}"]
    return []


def measure(
    state_path: Path,
    events: Sequence[bot_events.Event],
    unit_defs: Mapping[str, UnitDef],
    *,
    bot_teams: Iterable[int] = (BOT_TEAM,),
    enemy_teams: Iterable[int] = (ENEMY_TEAM,),
    bot_ally: int | None = None,
    options: Mapping[str, str] | None = None,
    events_complete: bool = True,
) -> dict[str, float | None]:
    """The measures of one game (`MEASURES`) from its state file and the records of the
    bot's event file. A time or ratio is None when its event did not occur."""
    measurement = _ScenarioMeasurement(
        unit_defs=unit_defs,
        bot_teams=frozenset(bot_teams),
        enemy_teams=frozenset(enemy_teams),
        bot_ally_team=BOT_TEAM if bot_ally is None else bot_ally,
    )
    for record in read_records(state_path, snapshots=True):
        measurement.apply_record(record)
    return measurement.summarize(events, options=options, events_complete=events_complete)


def spread(results: Sequence[dict]) -> dict[str, dict]:
    """Per measure over the games that went through: in how many it has a value, and the
    mean, standard deviation, least and most of those values."""
    table = {}
    for name in MEASURES:
        values = [
            result["measures"][name]
            for result in results
            if result.get("ok") and result["measures"].get(name) is not None
        ]
        table[name] = {
            "games": len(values),
            "mean": round(statistics.fmean(values), 2) if values else None,
            "sd": round(statistics.stdev(values), 2) if len(values) > 1 else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return table


@dataclass(kw_only=True)
class _LiveUnit:
    team: int
    unit_def_id: int
    x: float | None
    z: float | None
    finished: bool
    ownership_start_frame: int


@dataclass(frozen=True, kw_only=True)
class _CombatLoss:
    team: int
    metal_cost: float


@dataclass(frozen=True, kw_only=True)
class _EnemyHit:
    attacker_team: int
    frame: int


@dataclass(frozen=True, kw_only=True)
class _PendingExtractorRemoval:
    frame: int
    team: int
    unit_def_id: int
    x: float
    z: float


class _ScenarioMeasurement:
    """Stateful stream accumulator for measuring one scenario state export."""

    def __init__(
        self,
        *,
        unit_defs: Mapping[str, UnitDef],
        bot_teams: frozenset[int],
        enemy_teams: frozenset[int],
        bot_ally_team: int,
    ) -> None:
        self.unit_defs = unit_defs
        self.bot_teams = bot_teams
        self.enemy_teams = enemy_teams
        self.bot_ally_team = bot_ally_team
        self.arrival_window_frames = ARRIVAL_WINDOW_SECONDS * FRAMES_PER_SECOND

        self.units_by_definition_id: dict[int, UnitDef] = {}
        self.static_defs: set[int] = set()
        self.builder_defs: set[int] = set()
        self.loaded_defs: dict[int, Mapping] = {}
        self.extractor_defs: set[int] = set()
        self.commander_defs: set[int] = set()
        self.combat_defs: set[int] = set()
        self.bomb_defs: set[int] = set()
        self.metal_costs: dict[int, float] = {}

        self.counts: dict[str, float] = dict.fromkeys(_COUNT_KEYS, 0.0)
        self.first_times: dict[str, float | None] = dict.fromkeys(
            ("seen_s", "first_hurt_s", "first_loss_s", "fighters_hit_s")
        )
        self.last_income_frame: int | None = None
        self.last_income: dict[int, float] = {}
        self.standing_extractors: set[int] = set()
        self.extractor_frames = 0
        self.extractors_since_frame = 0
        self.last_frame = 0
        self.commander_health: float | None = None
        self.engagement_frame: int | None = None
        self.engagement_position: tuple[float, float] | None = None
        self.army_metal_before: float | None = None
        self.army_metal_after: float | None = None
        self.live_units: dict[int, _LiveUnit] = {}
        self.last_enemy_hit: dict[int, _EnemyHit] = {}
        self.damage_window_frames = FRAMES_PER_SECOND
        self.combat_losses: list[_CombatLoss] = []
        self.pending_extractor_removals: list[_PendingExtractorRemoval] = []
        self.end_records: list[dict] = []

    def apply_record(self, record: Mapping) -> None:
        kind = record["t"]
        raw_frame = record.get("f")
        frame = raw_frame if type(raw_frame) is int and raw_frame >= 0 else None
        if frame is not None:
            self._capture_arrival_if_due(frame)
            self.last_frame = max(self.last_frame, frame)
        event_frame = frame if frame is not None else 0

        match kind:
            case "header":
                self._apply_header(record)
            case "created":
                self._apply_created(record, event_frame)
            case "finished":
                self._apply_finished(record, event_frame)
            case "given":
                self._apply_given(record, event_frame)
            case "destroyed":
                self._apply_destroyed(record, event_frame)
            case "hit":
                self._apply_hit(record, event_frame)
            case _ if kind == DAMAGE_RECORD:
                self._apply_damage(record, event_frame)
            case "los" | "radar":
                if record["ally"] == self.bot_ally_team and record["in"]:
                    self._record_first("seen_s", event_frame)
            case _ if kind == SNAPSHOT_RECORD:
                self._apply_snapshot(record, event_frame)
            case _ if kind == POSITION_RECORD:
                self._apply_positions(record)
            case _ if kind == RESOURCE_RECORD:
                self._record_income(event_frame, record["teams"])
            case "end":
                self.end_records.append(record)

    def summarize(
        self,
        events: Sequence[bot_events.Event],
        *,
        options: Mapping[str, str] | None,
        events_complete: bool,
    ) -> dict[str, float | None]:
        check_end_records(self.end_records)
        self._flush_pending_extractor_removals()
        self._set_extractor_standing(self.last_frame, -1, standing=False)
        self._capture_arrival_if_due(self.last_frame, inclusive=True)

        fighting_metal, builder_build_power = self._surviving_totals()
        metal_income = (
            round(sum(self.last_income[team] for team in self.bot_teams), 2)
            if self.bot_teams and self.bot_teams.issubset(self.last_income)
            else None
        )
        arrived_metal = (
            None
            if self.army_metal_before is None or self.army_metal_after is None
            else round(self.army_metal_after - self.army_metal_before, 1)
        )
        build_power_ratio = (
            None
            if metal_income is None or metal_income <= 0
            else round(builder_build_power / metal_income, 1)
        )
        threats = [event for event in events if event.kind == "threat_begins"]
        answers = [event for event in events if event.kind == "answer_given"]
        sends = [event for event in answers if event.answer == "send"]
        command_budget = options.get("command_budget") if options is not None else None
        measures: dict[str, float | None] = {
            **{name: round(value, 1) for name, value in self.counts.items()},
            "extractors_end": len(self.standing_extractors),
            "extractors_mean": (
                round(self.extractor_frames / self.last_frame, 2) if self.last_frame else None
            ),
            "commander_health": self.commander_health,
            "fighter_exchange_pct": _fighter_exchange_pct(
                self.combat_losses, self.bot_teams, self.enemy_teams
            ),
            "army_arrived_30s": arrived_metal,
            "metal_income": metal_income,
            "fighting_army_metal_end": round(fighting_metal, 1),
            "build_power_per_metal_s": build_power_ratio,
            "governor_ok": governor_ok(events, self.bot_teams, expected_mode=command_budget),
            "max_decision_ms": max_decision_ms(events, self.bot_teams),
            "general_decisions": general_decisions(
                events, self.bot_teams, options=options, events_complete=events_complete
            ),
            **self.first_times,
            "threats": len(threats),
            "first_threat_s": _first_second(threats),
            "answers": len(answers),
            "first_answer_s": _first_second(answers),
            "sends": len(sends),
            "first_send_s": _first_second(sends),
            "units_sent": len(min(sends, key=lambda event: event.frame).units or [])
            if sends
            else 0,
        }
        return {name: measures[name] for name in MEASURES}

    def _apply_header(self, record: Mapping) -> None:
        self.units_by_definition_id = {
            int(unit_def_id): unit
            for unit_def_id, name in record["unitdefs"].items()
            if (unit := self.unit_defs.get(name)) is not None
        }
        self.static_defs = set(record.get("static", ()))
        self.builder_defs = set(record.get("builders", ()))
        self.loaded_defs = {
            int(unit_def_id): info
            for unit_def_id, info in record.get("loaded", {}).items()
            if isinstance(info, Mapping)
        }
        self.extractor_defs = {
            unit_def_id
            for unit_def_id, unit in self.units_by_definition_id.items()
            if unit.number("extractsmetal") > 0
        }
        self.commander_defs = {
            unit_def_id
            for unit_def_id, unit in self.units_by_definition_id.items()
            if unit.custom.get("iscommander")
        }
        self.combat_defs = {
            unit_def_id
            for unit_def_id, unit in self.units_by_definition_id.items()
            if is_combat_fighter(unit)
        }
        self.bomb_defs = {
            unit_def_id
            for unit_def_id, unit in self.units_by_definition_id.items()
            if is_crawling_bomb(unit)
        }
        self.metal_costs = {
            unit_def_id: unit.number("metalcost")
            for unit_def_id, unit in self.units_by_definition_id.items()
        }
        raw_damage_frames = record.get("damage_frames")
        if type(raw_damage_frames) is int and raw_damage_frames > 0:
            self.damage_window_frames = raw_damage_frames

    def _apply_created(self, record: Mapping, frame: int) -> None:
        unit_id, unit_def_id, team = record["u"], record["d"], record["team"]
        x, z = _valid_position(record.get("x"), record.get("z")) or (None, None)
        self.live_units[unit_id] = _LiveUnit(
            team=team,
            unit_def_id=unit_def_id,
            x=x,
            z=z,
            finished=False,
            ownership_start_frame=frame,
        )
        self.last_enemy_hit.pop(unit_id, None)
        if unit_def_id in self.extractor_defs:
            self._discard_upgraded_extractors(
                frame=frame, team=team, unit_def_id=unit_def_id, x=x, z=z
            )

    def _apply_finished(self, record: Mapping, frame: int) -> None:
        unit_id, unit_def_id, team = record["u"], record["d"], record["team"]
        existing = self.live_units.get(unit_id)
        position = _valid_position(record.get("x"), record.get("z"))
        x, z = position or ((existing.x, existing.z) if existing is not None else (None, None))
        same_unit = (
            existing is not None and existing.team == team and existing.unit_def_id == unit_def_id
        )
        if not same_unit:
            self.last_enemy_hit.pop(unit_id, None)
        ownership_start_frame = existing.ownership_start_frame if same_unit else frame
        self.live_units[unit_id] = _LiveUnit(
            team=team,
            unit_def_id=unit_def_id,
            x=x,
            z=z,
            finished=True,
            ownership_start_frame=ownership_start_frame,
        )
        if unit_def_id in self.extractor_defs:
            self._discard_upgraded_extractors(
                frame=frame, team=team, unit_def_id=unit_def_id, x=x, z=z
            )
            if team in self.bot_teams:
                self._set_extractor_standing(frame, unit_id, standing=True)

    def _apply_given(self, record: Mapping, frame: int) -> None:
        unit_id, new_team = record["u"], record["team"]
        unit = self.live_units.get(unit_id)
        if unit is None:
            return
        old_team = unit.team
        unit.team = new_team
        if old_team != new_team:
            unit.ownership_start_frame = frame
            self.last_enemy_hit.pop(unit_id, None)
        ownership_changed = (old_team in self.bot_teams) != (new_team in self.bot_teams)
        if ownership_changed and unit.finished and unit.unit_def_id in self.extractor_defs:
            self._set_extractor_standing(frame, unit_id, standing=new_team in self.bot_teams)

    def _apply_destroyed(self, record: Mapping, frame: int) -> None:
        unit_id, unit_def_id, team = record["u"], record["d"], record["team"]
        removed = self.live_units.pop(unit_id, None)
        if team in self.bot_teams and unit_def_id in self.extractor_defs:
            self._set_extractor_standing(frame, unit_id, standing=False)
        if team in self.bot_teams and unit_def_id in self.commander_defs:
            self.commander_health = 0.0
        prior_hit = self.last_enemy_hit.pop(unit_id, None)
        if not record.get("built") or record.get("reclaimed"):
            return

        by_team = record.get("by_team")
        weapon = record.get("weapon")
        opponents = self._opponents_of(team)
        valid_prior_hit = (
            prior_hit is not None
            and not _is_noncombat_weapon(weapon)
            and 0 <= frame - prior_hit.frame <= HIT_ATTRIBUTION_FRAMES
        )
        opposing_kill = by_team in opponents or (
            by_team in (None, -1) and valid_prior_hit and prior_hit.attacker_team in opponents
        )
        spent_bomb = (
            unit_def_id in self.bomb_defs
            and (team in self.bot_teams or team in self.enemy_teams)
            and by_team in (None, -1, team)
            and (weapon is None or weapon in CRAWLING_BOMB_WEAPON_DEFS)
        )
        position = _valid_position(record.get("x"), record.get("z"))
        death_x, death_z = position or (
            (removed.x, removed.z) if removed is not None else (None, None)
        )
        if (
            unit_def_id in self.extractor_defs
            and weapon == SCRIPT_REMOVAL_WEAPON_DEF_ID
            and by_team in (None, -1)
            and (team in self.bot_teams or team in self.enemy_teams)
            and death_x is not None
            and death_z is not None
        ):
            if self._has_live_replacement_extractor(
                team=team, replaced_def_id=unit_def_id, x=death_x, z=death_z
            ):
                return
            self.pending_extractor_removals.append(
                _PendingExtractorRemoval(
                    frame=frame,
                    team=team,
                    unit_def_id=unit_def_id,
                    x=death_x,
                    z=death_z,
                )
            )
            return
        if opposing_kill:
            self._mark_engagement(frame, death_x, death_z)
        if (opposing_kill or spent_bomb) and unit_def_id in self.combat_defs:
            self.combat_losses.append(
                _CombatLoss(
                    team=team,
                    metal_cost=self.metal_costs.get(unit_def_id, 0.0),
                )
            )
        self._record_destroyed_loss(frame=frame, team=team, unit_def_id=unit_def_id)

    def _apply_hit(self, record: Mapping, frame: int) -> None:
        team, by_team = record.get("team"), record.get("by_team")
        opposing = (team in self.bot_teams and by_team in self.enemy_teams) or (
            team in self.enemy_teams and by_team in self.bot_teams
        )
        if not opposing:
            return
        victim_id = record.get("u")
        if type(victim_id) is int:
            self.last_enemy_hit[victim_id] = _EnemyHit(attacker_team=by_team, frame=frame)
        if (position := _valid_position(record.get("x"), record.get("z"))) is not None:
            self._mark_engagement(frame, *position)
            return
        if type(victim_id) is int:
            raw_attacker = record.get("by")
            attacker_id = raw_attacker if type(raw_attacker) is int else -1
            self._mark_engagement_from_units(frame, victim_id, attacker_id)

    def _apply_damage(self, record: Mapping, frame: int) -> None:
        window_start_frame = max(0, frame - self.damage_window_frames)
        for (
            victim_id,
            victim_def_id,
            victim_team,
            attacker_id,
            attacker_def_id,
            attacker_team,
            hits,
            damage,
            _paralyze,
        ) in record["rows"]:
            bot_hurt = victim_team in self.bot_teams and attacker_team in self.enemy_teams
            enemy_hurt = victim_team in self.enemy_teams and attacker_team in self.bot_teams
            if not (bot_hurt or enemy_hurt):
                continue
            self.counts["damage_taken" if bot_hurt else "damage_dealt"] += damage
            if damage <= 0 and hits <= 0:
                continue
            valid_victim = self._matches_damage_unit(
                victim_id, victim_def_id, victim_team, window_start_frame=window_start_frame
            )
            valid_attacker = self._matches_damage_unit(
                attacker_id,
                attacker_def_id,
                attacker_team,
                window_start_frame=window_start_frame,
            )
            if valid_victim:
                self.last_enemy_hit[victim_id] = _EnemyHit(attacker_team=attacker_team, frame=frame)
            contact_unit_ids = [
                unit_id
                for unit_id, valid in ((victim_id, valid_victim), (attacker_id, valid_attacker))
                if valid
            ]
            if contact_unit_ids:
                self._mark_engagement_from_units(frame, *contact_unit_ids)
            if bot_hurt:
                self._record_first("first_hurt_s", frame)
                continue
            if attacker_def_id not in self.static_defs and attacker_def_id not in self.builder_defs:
                self._record_first("fighters_hit_s", frame)

    def _matches_damage_unit(
        self,
        unit_id: int,
        unit_def_id: int,
        team: int,
        *,
        window_start_frame: int,
    ) -> bool:
        unit = self.live_units.get(unit_id)
        return (
            unit is not None
            and unit.team == team
            and unit.unit_def_id == unit_def_id
            and unit.ownership_start_frame <= window_start_frame
        )

    def _apply_snapshot(self, record: Mapping, frame: int) -> None:
        if rows := record.get("teams"):
            self._record_income(frame, rows)
        for unit_id, _unit_def_id, _team, x, z, health, build_percent in record["units"]:
            self._update_unit_sample(unit_id, x, z, health, build_percent)

    def _apply_positions(self, record: Mapping) -> None:
        for unit_id, x, z, health in record["units"]:
            self._update_unit_sample(unit_id, x, z, health)

    def _record_income(self, frame: int, rows: Sequence) -> None:
        if self.last_income_frame is not None and frame < self.last_income_frame:
            return
        if self.last_income_frame is None or frame > self.last_income_frame:
            self.last_income_frame = frame
            self.last_income = {}
        for row in rows:
            if len(row) < 4:
                continue
            team_id, _metal_current, _metal_storage, metal_income, *_ = row
            if team_id in self.bot_teams and is_finite_number(metal_income):
                self.last_income[int(team_id)] = float(metal_income)

    def _update_unit_sample(
        self,
        unit_id: int,
        x: object,
        z: object,
        health: object,
        build_percent: object = None,
    ) -> None:
        unit = self.live_units.get(unit_id)
        if unit is None:
            return
        if (position := _valid_position(x, z)) is not None:
            unit.x, unit.z = position
        if build_percent is not None and is_finite_number(build_percent) and build_percent >= 100:
            unit.finished = True
        if (
            unit.team in self.bot_teams
            and unit.unit_def_id in self.commander_defs
            and is_finite_number(health)
        ):
            health_percent = float(health)
            self.commander_health = (
                health_percent
                if self.commander_health is None
                else min(self.commander_health, health_percent)
            )

    def _set_extractor_standing(self, frame: int, unit_id: int, *, standing: bool) -> None:
        self.extractor_frames += len(self.standing_extractors) * (
            frame - self.extractors_since_frame
        )
        self.extractors_since_frame = frame
        if standing:
            self.standing_extractors.add(unit_id)
            return
        self.standing_extractors.discard(unit_id)

    def _record_first(self, name: str, frame: int) -> None:
        second = round(frame / FRAMES_PER_SECOND, 1)
        current = self.first_times[name]
        if current is None or second < current:
            self.first_times[name] = second

    def _same_side(self, first_team: int, second_team: int) -> bool:
        if first_team == second_team:
            return True
        if first_team in self.bot_teams and second_team in self.bot_teams:
            return True
        return first_team in self.enemy_teams and second_team in self.enemy_teams

    def _has_live_replacement_extractor(
        self, *, team: int, replaced_def_id: int, x: float, z: float
    ) -> bool:
        return any(
            self._same_side(unit.team, team)
            and unit.unit_def_id in self.extractor_defs
            and unit.unit_def_id != replaced_def_id
            and unit.x is not None
            and unit.z is not None
            and math.hypot(unit.x - x, unit.z - z) <= UPGRADE_RADIUS_ELMOS
            for unit in self.live_units.values()
        )

    def _discard_upgraded_extractors(
        self, *, frame: int, team: int, unit_def_id: int, x: float | None, z: float | None
    ) -> None:
        if x is None or z is None or not self.pending_extractor_removals:
            return
        self.pending_extractor_removals = [
            pending
            for pending in self.pending_extractor_removals
            if not (
                self._same_side(pending.team, team)
                and pending.unit_def_id != unit_def_id
                and 0 <= frame - pending.frame <= UPGRADE_WINDOW_FRAMES
                and math.hypot(pending.x - x, pending.z - z) <= UPGRADE_RADIUS_ELMOS
            )
        ]

    def _flush_pending_extractor_removals(self) -> None:
        for pending in self.pending_extractor_removals:
            self._record_destroyed_loss(
                frame=pending.frame, team=pending.team, unit_def_id=pending.unit_def_id
            )
        self.pending_extractor_removals.clear()

    def _record_destroyed_loss(self, *, frame: int, team: int, unit_def_id: int) -> None:
        unit = self.units_by_definition_id.get(unit_def_id)
        if team in self.enemy_teams:
            self.counts["enemy_killed"] += 1
            self.counts["killed_value"] += unit_value(unit)
            self.counts["enemy_commander_lost"] += int(unit_def_id in self.commander_defs)
            return
        if team not in self.bot_teams:
            return
        self._record_first("first_loss_s", frame)
        self.counts["lost_value"] += unit_value(unit)
        if unit_def_id in self.static_defs:
            self.counts["structures_lost"] += 1
            self.counts["extractors_lost"] += int(unit_def_id in self.extractor_defs)
            return
        if unit_def_id in self.builder_defs:
            self.counts["builders_lost"] += 1
            self.counts["commander_lost"] += int(unit_def_id in self.commander_defs)
            return
        self.counts["fighters_lost"] += 1

    def _nearby_fighter_metal(self, target_x: float, target_z: float) -> float:
        return sum(
            self.metal_costs.get(unit.unit_def_id, 0.0)
            for unit in self.live_units.values()
            if unit.finished
            and unit.team in self.bot_teams
            and unit.unit_def_id in self.combat_defs
            and unit.x is not None
            and unit.z is not None
            and math.hypot(unit.x - target_x, unit.z - target_z) <= ENGAGEMENT_RADIUS_ELMOS
        )

    def _mark_engagement(self, frame: int, x: object, z: object) -> None:
        if self.engagement_frame is not None:
            return
        position = _valid_position(x, z)
        if position is None:
            return
        self.engagement_frame = frame
        self.engagement_position = position
        self.army_metal_before = self._nearby_fighter_metal(*position)

    def _mark_engagement_from_units(self, frame: int, *unit_ids: int) -> None:
        if self.engagement_frame is not None:
            return
        for unit_id in unit_ids:
            unit = self.live_units.get(unit_id)
            if unit is not None and unit.x is not None and unit.z is not None:
                self._mark_engagement(frame, unit.x, unit.z)
                return

    def _capture_arrival_if_due(self, current_frame: int, *, inclusive: bool = False) -> None:
        if (
            self.engagement_frame is None
            or self.engagement_position is None
            or self.army_metal_after is not None
        ):
            return
        deadline = self.engagement_frame + self.arrival_window_frames
        due = current_frame >= deadline if inclusive else current_frame > deadline
        if due:
            self.army_metal_after = self._nearby_fighter_metal(*self.engagement_position)

    def _opponents_of(self, team: int) -> frozenset[int]:
        if team in self.bot_teams:
            return self.enemy_teams
        if team in self.enemy_teams:
            return self.bot_teams
        return frozenset()

    def _surviving_totals(self) -> tuple[float, float]:
        fighting_metal = 0.0
        builder_build_power = 0.0
        for unit in self.live_units.values():
            if not unit.finished or unit.team not in self.bot_teams:
                continue
            unit_def = self.units_by_definition_id.get(unit.unit_def_id)
            if unit_def is None:
                continue
            if unit.unit_def_id in self.combat_defs:
                fighting_metal += self.metal_costs[unit.unit_def_id]
                continue
            builder_build_power += _eligible_builder_build_power(
                unit.unit_def_id,
                self.builder_defs,
                self.loaded_defs,
                unit_def,
            )
        return fighting_metal, builder_build_power


def _first_second(found: Sequence[bot_events.Event]) -> float | None:
    return round(min(event.frame for event in found) / FRAMES_PER_SECOND, 1) if found else None


def _valid_position(x: object, z: object) -> tuple[float, float] | None:
    """Reject non-finite values and the state exporter's ``-1`` missing-position sentinel."""
    if not (is_finite_number(x) and is_finite_number(z)):
        return None
    x_value, z_value = float(x), float(z)
    if x_value < 0 or z_value < 0:
        return None
    return x_value, z_value


def _is_noncombat_weapon(weapon_def_id: object) -> bool:
    """True for negative engine damage causes other than aircraft crashes (``-8``), such as
    self-destruct (``-10``), unit scripts (``-17``), kamikaze (``-18``), and decay (``-19``)."""
    return type(weapon_def_id) is int and weapon_def_id < 0 and weapon_def_id != CRASH_WEAPON_DEF_ID


def _eligible_builder_build_power(
    unit_def_id: int,
    builder_defs: set[int],
    loaded_defs: Mapping[int, Mapping],
    unit: UnitDef,
) -> float:
    loaded_info = loaded_defs.get(unit_def_id)
    if loaded_info is not None:
        has_build_options = bool(loaded_info.get("options"))
        build_power = float(loaded_info.get("bp") or 0.0)
        can_work = has_build_options or "a" in str(loaded_info.get("can", ""))
        if unit_def_id not in builder_defs or build_power <= 0 or not can_work:
            return 0.0
        return build_power
    return starting_build_power(unit)


def _fighter_exchange_pct(
    losses: Sequence[_CombatLoss],
    bot_teams: frozenset[int],
    enemy_teams: frozenset[int],
) -> float | None:
    enemy_metal = sum(loss.metal_cost for loss in losses if loss.team in enemy_teams)
    bot_metal = sum(loss.metal_cost for loss in losses if loss.team in bot_teams)
    total_metal = enemy_metal + bot_metal
    return round(100.0 * enemy_metal / total_metal, 1) if total_metal > 0 else None
