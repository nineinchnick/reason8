"""What a unit type counts as in `eval diagnose`, `eval screen-eco` and `eval scenario`."""

from __future__ import annotations

from collections.abc import Mapping

from reason8.evaluation.breakdown import unit_kind
from reason8.game.unitdefs import UnitDef

#: BAR unitDef short names for milestone structures of all three factions (land + underwater).
GANTRY_UNIT_DEFS = frozenset(
    {
        "armshltx",  # Armada Experimental Gantry
        "armshltxuw",  # Armada Underwater Experimental Gantry
        "corgant",  # Cortex Experimental Gantry
        "corgantuw",  # Cortex Underwater Experimental Gantry
        "leggant",  # Legion Experimental Gantry
        "leggantuw",  # Legion Underwater Experimental Gantry
    }
)
#: `armckfus` is the Cloakable Fusion Reactor, which only Armada has.
FUSION_UNIT_DEFS = frozenset(
    {
        "armfus",  # Armada Fusion Reactor
        "armckfus",  # Armada Cloakable Fusion Reactor
        "armuwfus",  # Armada Naval Fusion Reactor
        "corfus",  # Cortex Fusion Reactor
        "coruwfus",  # Cortex Naval Fusion Reactor
        "legfus",  # Legion Fusion Reactor
        "leganavalfusion",  # Legion Naval Fusion Reactor
    }
)
ADVANCED_FUSION_UNIT_DEFS = frozenset(
    {
        "armafus",  # Armada Advanced Fusion Reactor
        "corafus",  # Cortex Advanced Fusion Reactor
        "legafus",  # Legion Advanced Fusion Reactor
    }
)
#: Every geothermal plant of the second tier: the advanced ones, the safe one (`armgmm`, Prude)
#: and the two that are also defences (`corbhmth`, Cerberus; `legrampart`, Rampart).
ADVANCED_GEOTHERMAL_UNIT_DEFS = frozenset(
    {
        "armageo",  # Armada Advanced Geothermal Powerplant
        "armgmm",  # Armada Prude (Safe Geothermal Powerplant)
        "armuwageo",  # Armada Underwater Advanced Geothermal Powerplant
        "corageo",  # Cortex Advanced Geothermal Powerplant
        "corbhmth",  # Cortex Cerberus (Geothermal Plasma Battery)
        "coruwageo",  # Cortex Underwater Advanced Geothermal Powerplant
        "legageo",  # Legion Advanced Geothermal Powerplant
        "leganavaladvgeo",  # Legion Advanced Underwater Geothermal Powerplant
        "legrampart",  # Legion Rampart (Armed Geothermal Powerplant)
    }
)
ADVANCED_CONVERTER_UNIT_DEFS = frozenset(
    {
        "armmmkr",  # Armada Advanced Energy Converter
        "armuwmmm",  # Armada Naval Advanced Energy Converter
        "cormmkr",  # Cortex Advanced Energy Converter
        "coruwmmm",  # Cortex Naval Advanced Energy Converter
        "legadveconv",  # Legion Advanced Energy Converter
        "leganavaleconv",  # Legion Naval Advanced Energy Converter
    }
)


#: The kinds whose work rate can go into building. Legion's extractors with a work rate are not
#: among them: the construction turret attached to one is a unit of its own.
BUILDER_KINDS = ("commander", "builder", "turret")


def evaluation_kind(unit: UnitDef) -> tuple[str, str | None]:
    """`breakdown.unit_kind`, corrected for units the engine calls builders although they can
    neither build nor resurrect (spies, antinuke ships, the Webber EMP spider), and for units
    whose only weapon intercepts missiles.

    `breakdown.unit_kind` keeps the uncorrected kinds because the army samples and the factory
    counts read them, and the models are trained on both.
    """
    kind, domain = unit_kind(unit)
    is_mobile_builder = kind == "builder" and not unit.is_static
    if is_mobile_builder and not (can_construct(unit) or unit.fields.get("canresurrect")):
        return ("fighter" if has_combat_weapon(unit) else "scout"), domain
    if kind == "fighter" and not has_combat_weapon(unit):
        return "scout", domain
    return kind, domain


def is_combat_fighter(unit: UnitDef) -> bool:
    """Armed mobile combat units, including armed scouts (Flea, Rover) and crawling bombs,
    and excluding unarmed transports, mobile radar, unarmed scout planes and antinukes
    that only intercept."""
    kind = evaluation_kind(unit)[0]
    is_armed_scout = kind == "scout" and has_combat_weapon(unit)
    return kind == "fighter" or is_armed_scout or is_crawling_bomb(unit)


def is_tier2_extractor(unit: UnitDef) -> bool:
    """Every extractor of the second tier, the armed ones (`cormexp`) included: they extract
    at the same rate as a plain advanced extractor."""
    return evaluation_kind(unit)[0] == "extractor" and tech_level(unit) >= 2


def tech_level(unit: UnitDef) -> int:
    """The unit's tier. BAR gives hovercraft, amphibious and seaplane factories tier 1.5; they
    count as the first tier, since a builder of the first tier makes them."""
    raw_level = unit.custom.get("techlevel")
    return 1 if raw_level is None else int(raw_level)


def is_crawling_bomb(unit: UnitDef) -> bool:
    """Mobile explosive or kamikaze unit whose detonation spends the unit in combat."""
    if unit.is_static:
        return False
    return unit.custom.get("unitgroup") == "explo" or bool(unit.fields.get("kamikaze"))


def builder_build_power(unit: UnitDef) -> float:
    """The work rate a unit can put into building, and 0 for factories and for units that only
    repair, reclaim or resurrect: their work rate spends no metal."""
    has_build_options = bool(unit.build_options)
    if unit.is_static and has_build_options:
        return 0.0
    if evaluation_kind(unit)[0] not in BUILDER_KINDS:
        return 0.0
    return unit.number("workertime") if can_construct(unit) else 0.0


def can_construct(unit: UnitDef) -> bool:
    """Whether the unit's build power can go into a structure or unit: it has a build list or
    assists others. The engine lets a builder assist unless its unit file says otherwise. A
    unit file can also give a work rate to a unit that is no builder (Raptor matriarchs)."""
    if unit.fields.get("builder") is False:
        return False
    return bool(unit.build_options) or bool(unit.fields.get("canassist", True))


def has_combat_weapon(unit: UnitDef) -> bool:
    """Whether the unit can hurt another one: missile interceptors and the dummy weapons that
    only carry a self-destruct blast do not count."""
    weapon_defs = unit.fields.get("weapondefs")
    if not isinstance(weapon_defs, Mapping):
        return unit.has_weapons
    return any(
        not weapon.get("interceptor") and "dummy" not in str(name).lower()
        for name, weapon in weapon_defs.items()
        if isinstance(weapon, Mapping)
    )
