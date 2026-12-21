"""Measure reviewed missions independently. Overlapping windows can share outcomes."""

from functools import cache
from pathlib import Path

import polars as pl

from reason8.analysis.player_objectives import unit_facts
from reason8.game.unitdefs import game_unit_defs
from reason8.paths import data_dir


def measure(db, missions, *, version):
    """Call after read_clip and a successful read_original_orders for the same window.

    Team sightings say nothing about which unit provided vision. Damage is enemy
    hit points reported under a participant's last-attacker ID, which can include
    anonymous damage. Wind and extractor damage are subsets of economy damage.
    """
    if not missions:
        return []
    db.register("recon_types", _types(version).to_arrow())
    db.execute("set variable recon_missions=?", [missions])
    return [row for (row,) in db.execute(Path(__file__).with_suffix(".sql").read_text()).fetchall()]


@cache
def _types(version):
    rows = []
    for unit in game_unit_defs(data_dir() / "bar", version).values():
        facts = unit_facts(unit)
        wind = unit.number("windgenerator") > 0
        extractor = unit.number("extractsmetal") > 0
        # Approximate snd_notifications.lua's non-buildings from the unit files.
        commander = facts["commander"] or unit.custom.get("isscavcommander") is not None
        rows.append(
            dict(
                unit_def=unit.name,
                economy=wind or extractor or facts["bucket"] == "economy",
                wind=wind,
                extractor=extractor,
                aa=unit.custom.get("unitgroup") == "aa",
                antinuke=facts["m_antinuke"],
                factory=facts["bucket"] == "factories",
                mobile_t2=not facts["static"] and facts["tech"] == 2 and not commander,
                mobile_t3=not facts["static"] and facts["tech"] == 3,
            )
        )
    return pl.DataFrame(rows)
