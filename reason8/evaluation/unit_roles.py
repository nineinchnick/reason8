"""What a unit type counts as in `eval diagnose`, `eval screen-eco` and `eval scenario`."""

from __future__ import annotations

from reason8.evaluation.breakdown import unit_kind
from reason8.game.unitdefs import UnitDef

#: BAR unitDef short names for milestone structures across Armada and Cortex (land + underwater).
GANTRY_UNIT_DEFS = frozenset(
    {
        "armshltx",  # Armada Experimental Gantry
        "armshltxuw",  # Armada Underwater Experimental Gantry
        "corgant",  # Cortex Experimental Gantry
        "corgantuw",  # Cortex Underwater Experimental Gantry
    }
)
TIER2_EXTRACTOR_UNIT_DEFS = frozenset(
    {
        "armmoho",  # Armada Advanced Metal Extractor
        "armuwmme",  # Armada Underwater Advanced Metal Extractor
        "cormoho",  # Cortex Advanced Metal Extractor
        "coruwmme",  # Cortex Underwater Advanced Metal Extractor
    }
)
FUSION_UNIT_DEFS = frozenset(
    {
        "armfus",  # Armada Fusion Reactor
        "armuwfus",  # Armada Naval Fusion Reactor
        "corfus",  # Cortex Fusion Reactor
        "coruwfus",  # Cortex Naval Fusion Reactor
    }
)
ADVANCED_FUSION_UNIT_DEFS = frozenset(
    {
        "armafus",  # Armada Advanced Fusion Reactor
        "corafus",  # Cortex Advanced Fusion Reactor
    }
)


def is_combat_fighter(unit: UnitDef) -> bool:
    """Armed mobile combat units, including armed scouts (Flea, Rover) and crawling bombs,
    and excluding unarmed transports, mobile radar, and unarmed scout planes."""
    kind = unit_kind(unit)[0]
    return kind == "fighter" or (kind == "scout" and unit.has_weapons) or is_crawling_bomb(unit)


def is_crawling_bomb(unit: UnitDef) -> bool:
    """Mobile explosive or kamikaze unit whose detonation spends the unit in combat."""
    if unit.is_static:
        return False
    return unit.custom.get("unitgroup") == "explo" or bool(unit.fields.get("kamikaze"))


def builder_build_power(unit: UnitDef) -> float:
    """Eligible non-factory builder build power from static UnitDef fields."""
    has_build_options = bool(unit.build_options)
    if unit.is_static and has_build_options:
        return 0.0
    if unit_kind(unit)[0] not in ("commander", "builder", "turret"):
        return 0.0
    if unit.fields.get("canassist") is False and not has_build_options:
        return 0.0
    return unit.number("workertime")
