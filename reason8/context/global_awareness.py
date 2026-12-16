"""Player-level global map awareness scalars.

Provides the Python side of the 12 global map awareness numeric scalars so that training
samples (`reason8.policy.samples`) and live input checks (`reason8.bot.policy_inputs`)
match the C++ library (`ai/native/ModelInputs.h`, `ai/native/NextOrder.cpp`) with zero
drift:

- Seen enemy units in LOS (``side == ENEMY`` and ``in_sight``):
  - ``enemy_seen_mobile_light``: mobile non-air units with ``metal_cost < 500``.
  - ``enemy_seen_mobile_heavy``: mobile non-air units with ``500 <= metal_cost < 3000``.
  - ``enemy_seen_mobile_t3``: mobile non-air units with ``metal_cost >= 3000``.
  - ``enemy_seen_air``: flying units (``canfly`` / ``UnitDef_isAbleToFly``).
  - ``enemy_seen_defense``: armed static structures (``not moves`` and mounted weapons).
  - ``enemy_seen_metal``: total metal cost of all seen enemy units.
- Enemy radar-only contacts (``side == ENEMY`` and ``not in_sight``):
  - ``enemy_radar_count``: count of radar-only enemy contacts.
- Ally units (``side == ALLY``, excluding own team):
  - ``ally_mobile_light``: mobile non-air units with ``metal_cost < 500``.
  - ``ally_mobile_heavy``: mobile non-air units with ``500 <= metal_cost < 3000``.
  - ``ally_mobile_t3``: mobile non-air units with ``metal_cost >= 3000``.
  - ``ally_air``: flying units (``canfly`` / ``UnitDef_isAbleToFly``).
  - ``ally_combat_metal``: total metal cost of ally mobile and armed static units.

Trait parity with the Recoil engine:
- ``can_fly`` reads the Lua unitdef ``canfly`` boolean, which Recoil loads directly into
  ``UnitDef::canfly`` and exposes via ``UnitDef_isAbleToFly`` / ``CCircuitDef::IsAbleToFly``.
- ``is_armed`` checks ``bool(unit.fields.get("weapons"))``, which matches Recoil's
  ``UnitDef::NumWeapons() > 0`` exposed via ``UnitDef_getWeaponMounts(team, defId) > 0``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from reason8.context.entities import ALLY, ENEMY
from reason8.game.unitdefs import game_unit_defs
from reason8.game.versions import current_unit_name

GLOBAL_AWARENESS_NUMERIC = (
    "enemy_seen_mobile_light",
    "enemy_seen_mobile_heavy",
    "enemy_seen_mobile_t3",
    "enemy_seen_air",
    "enemy_seen_defense",
    "enemy_seen_metal",
    "enemy_radar_count",
    "ally_mobile_light",
    "ally_mobile_heavy",
    "ally_mobile_t3",
    "ally_air",
    "ally_combat_metal",
)

MOBILE_HEAVY_METAL_COST = 500.0
MOBILE_T3_METAL_COST = 3000.0


def global_awareness_scalars(
    units: Mapping[str, np.ndarray],
    type_moves: np.ndarray,
    type_metal_costs: np.ndarray,
    type_can_fly: np.ndarray,
    type_armed: np.ndarray,
    enemy_types_by_id: np.ndarray | None = None,
) -> tuple[float, ...]:
    """Compute the 12 `GLOBAL_AWARENESS_NUMERIC` scalars from a team's full entity view."""
    unit_types = units["type"]
    if unit_types.size == 0:
        return (0.0,) * len(GLOBAL_AWARENESS_NUMERIC)

    sides = units["side"]
    in_sight = units["in_sight"].astype(bool, copy=False)
    is_enemy = sides == ENEMY
    enemy_radar_count = float(np.sum(is_enemy & (~in_sight)))

    vocab_size = type_moves.size
    valid_type = (
        (unit_types >= 0) & (unit_types < vocab_size)
        if vocab_size > 0
        else np.zeros(unit_types.size, dtype=bool)
    )

    enemy_seen_mobile_light = 0.0
    enemy_seen_mobile_heavy = 0.0
    enemy_seen_mobile_t3 = 0.0
    enemy_seen_air = 0.0
    enemy_seen_defense = 0.0
    enemy_seen_metal = 0.0

    enemy_seen = is_enemy & in_sight & valid_type
    if enemy_seen.any():
        enemy_types = unit_types[enemy_seen]
        if enemy_types_by_id is not None:
            enemy_types = enemy_types_by_id[enemy_types]
        enemy_moves = type_moves[enemy_types].astype(bool, copy=False)
        enemy_fly = type_can_fly[enemy_types].astype(bool, copy=False)
        enemy_armed = type_armed[enemy_types].astype(bool, copy=False)
        enemy_costs = np.maximum(type_metal_costs[enemy_types].astype(np.float64), 0.0)
        enemy_mobile_non_air = enemy_moves & (~enemy_fly)
        enemy_seen_mobile_light = float(
            np.sum(enemy_mobile_non_air & (enemy_costs < MOBILE_HEAVY_METAL_COST))
        )
        enemy_seen_mobile_heavy = float(
            np.sum(
                enemy_mobile_non_air
                & (enemy_costs >= MOBILE_HEAVY_METAL_COST)
                & (enemy_costs < MOBILE_T3_METAL_COST)
            )
        )
        enemy_seen_mobile_t3 = float(
            np.sum(enemy_mobile_non_air & (enemy_costs >= MOBILE_T3_METAL_COST))
        )
        enemy_seen_air = float(np.sum(enemy_fly))
        enemy_seen_defense = float(np.sum((~enemy_moves) & enemy_armed))
        enemy_seen_metal = float(enemy_costs.sum())

    ally_mobile_light = 0.0
    ally_mobile_heavy = 0.0
    ally_mobile_t3 = 0.0
    ally_air = 0.0
    ally_combat_metal = 0.0

    ally_mask = (sides == ALLY) & valid_type
    if ally_mask.any():
        ally_types = unit_types[ally_mask]
        ally_moves = type_moves[ally_types].astype(bool, copy=False)
        ally_fly = type_can_fly[ally_types].astype(bool, copy=False)
        ally_armed = type_armed[ally_types].astype(bool, copy=False)
        ally_costs = np.maximum(type_metal_costs[ally_types].astype(np.float64), 0.0)
        ally_mobile_non_air = ally_moves & (~ally_fly)
        ally_mobile_light = float(
            np.sum(ally_mobile_non_air & (ally_costs < MOBILE_HEAVY_METAL_COST))
        )
        ally_mobile_heavy = float(
            np.sum(
                ally_mobile_non_air
                & (ally_costs >= MOBILE_HEAVY_METAL_COST)
                & (ally_costs < MOBILE_T3_METAL_COST)
            )
        )
        ally_mobile_t3 = float(np.sum(ally_mobile_non_air & (ally_costs >= MOBILE_T3_METAL_COST)))
        ally_air = float(np.sum(ally_fly))
        ally_combat_metal = float(ally_costs[ally_moves | ally_armed].sum())

    return (
        enemy_seen_mobile_light,
        enemy_seen_mobile_heavy,
        enemy_seen_mobile_t3,
        enemy_seen_air,
        enemy_seen_defense,
        enemy_seen_metal,
        enemy_radar_count,
        ally_mobile_light,
        ally_mobile_heavy,
        ally_mobile_t3,
        ally_air,
        ally_combat_metal,
    )


def unit_awareness_traits(
    content_dir: Path, game_version: str, unit_types: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-unit-type ``(can_fly, is_armed)`` boolean arrays aligned to `unit_types`."""
    can_fly_lookup, armed_lookup, _ = _cached_awareness_traits(str(content_dir), game_version)
    can_fly = np.array([can_fly_lookup.get(name, False) for name in unit_types], dtype=bool)
    armed = np.array([armed_lookup.get(name, False) for name in unit_types], dtype=bool)
    return can_fly, armed


def enemy_disguises(content_dir: Path, game_version: str) -> dict[str, str]:
    _, _, disguises = _cached_awareness_traits(str(content_dir), game_version)
    return disguises.copy()


def visible_enemy_types(
    content_dir: Path, game_version: str, unit_types: Sequence[str]
) -> np.ndarray:
    """Recoil reports the disguise to opponents, even in sight. Allies see the real unit."""
    disguises = enemy_disguises(content_dir, game_version)
    indices = {name: index for index, name in enumerate(unit_types)}
    apparent = np.arange(len(unit_types), dtype=np.int32)
    for name, disguise in disguises.items():
        if name not in indices:
            continue
        if disguise not in indices:
            raise ValueError(
                f"{game_version}: missing disguise {disguise} for {name} in unit types"
            )
        apparent[indices[name]] = indices[disguise]
    return apparent


@lru_cache(maxsize=256)
def _cached_awareness_traits(
    content_dir: str, game_version: str
) -> tuple[dict[str, bool], dict[str, bool], dict[str, str]]:
    unit_defs = game_unit_defs(Path(content_dir), game_version)
    can_fly: dict[str, bool] = {}
    armed: dict[str, bool] = {}
    disguises: dict[str, str] = {}
    for name, unit in unit_defs.items():
        flies = bool(unit.fields.get("canfly"))
        has_weapons = bool(unit.fields.get("weapons"))
        current = current_unit_name(name)
        can_fly[name] = flies
        can_fly[current] = flies
        armed[name] = has_weapons
        armed[current] = has_weapons
        if disguise := unit.fields.get("decoyfor"):
            disguises[name] = disguise
            disguises[current] = current_unit_name(disguise)
    return can_fly, armed, disguises
