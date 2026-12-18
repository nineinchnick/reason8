"""Tests for the fights of missions in the bot's own games
(`reason8.army.own_games.outcomes`), on a tiny game labelled by hand.

Teams 0 and 1 are one side, teams 2 and 3 the other. Team 0 has three missions one after
another; its ally team 1 has one mission at the same target as team 0's first, so the two
share a fight. Every death of the game is listed in `DEATHS` with what it is for, and the
rows each mission must count are written out in `EXPECTED_ROWS`, by hand from the rules.
"""

from pathlib import Path

import polars as pl
import pytest

from reason8.army.own_games import outcomes
from reason8.army.own_games.missions import MISSION_SCHEMA, UNIT_SCHEMA, Missions
from reason8.headless import tables as state_tables
from tests.models.own_games_inputs import NO_WEAPONS, named_deaths

RATE = 0.001 * outcomes.METAL_MAP_SCALE  # a first-tier extractor's metal a second per spot metal
MADE = outcomes.EXTRACTOR_SECONDS  # seconds of income an extractor counts for
KINDS = pl.DataFrame(
    {
        "unit_def": ["armpw", "corak", "armllt", "corllt", "cormex", "armmex", "cormoho", "armcom"],
        "kind": [
            "fighter",
            "fighter",
            "defence",
            "defence",
            "extractor",
            "extractor",
            "extractor",
            "commander",
        ],
        "metal": [50.0, 50.0, 100.0, 100.0, 50.0, 50.0, 620.0, 1000.0],
        "static": [False, False, True, True, True, True, True, False],
        "extracts_metal": [0.0, 0.0, 0.0, 0.0, 0.001, 0.001, 0.004, 0.0],
    }
)
ALLY = {0: 0, 1: 0, 2: 1, 3: 1}
#: The map's metal spots: x, z, metal.
SPOTS = [
    (2000.0, 2000.0, 8.0),
    (2600.0, 2000.0, 4.0),
    (2000.0, 2600.0, 6.0),
    (2000.0, 1500.0, 5.0),
    (2400.0, 2400.0, 6.0),
    (6000.0, 1000.0, 8.0),
]
MEDIAN_SPOT = 6.0

#: Missions: (team, mission, start, end, target x, z).
MISSIONS = [
    (0, 0, 0, 600, 5000, 5000),
    (0, 1, 600, 1200, 8000, 8000),
    (0, 2, 3000, 3600, 2000, 2000),
    (1, 0, 0, 2000, 5000, 5000),
]
#: Units sent: (team, mission, unit, frame).
SENDS = [
    (0, 0, 10, 0),
    (0, 0, 11, 0),
    (0, 1, 12, 600),
    (0, 1, 15, 600),
    (0, 1, 16, 700),
    (0, 1, 17, 700),
    (1, 0, 21, 0),
]

#: Every unit's life events but the deaths of `DEATHS`: (frame, kind, unit, unit_def,
#: team, x, z).
EVENTS = [
    (0, "created", 10, "armpw", 0, 4900, 5000),
    (0, "created", 11, "armpw", 0, 4900, 5000),
    (0, "created", 12, "armpw", 0, 7000, 7000),
    (0, "created", 16, "armpw", 0, 1000, 1000),
    (0, "created", 17, "armpw", 0, 1000, 1000),
    (0, "created", 20, "armpw", 1, 5000, 5100),
    (0, "created", 21, "armpw", 1, 5000, 5100),
    (0, "created", 22, "armpw", 1, 7900, 8000),
    (0, "created", 100, "corak", 2, 5000, 5000),
    (0, "created", 101, "corak", 2, 5100, 5000),
    (0, "created", 102, "corak", 2, 9000, 1000),
    (0, "created", 103, "corak", 2, 5000, 5050),
    (0, "created", 104, "corak", 2, 3100, 3000),
    (0, "created", 105, "corak", 2, 1000, 9000),
    (0, "created", 106, "corak", 2, 8000, 8050),
    (0, "created", 107, "corak", 2, 8000, 8050),
    (0, "created", 112, "corllt", 2, 5100, 5100),
    (0, "created", 113, "corak", 2, 5050, 5000),
    (0, "created", 114, "corak", 2, 1000, 8000),
    (0, "created", 115, "corak", 2, 1000, 7000),
    (5, "created", 30, "armllt", 0, 500, 500),
    (5, "created", 31, "armllt", 1, 700, 500),
    (5, "created", 32, "armllt", 0, 600, 600),
    (10, "created", 15, "armpw", 0, 3000, 3000),
    (10, "finished", 30, "armllt", 0, 500, 500),
    (10, "finished", 31, "armllt", 1, 700, 500),
    (10, "finished", 32, "armllt", 0, 600, 600),
    (10, "finished", 112, "corllt", 2, 5100, 5100),
    (50, "created", 40, "armmex", 0, 2000, 1500),
    (50, "created", 42, "armmex", 1, 6000, 1000),
    (100, "finished", 40, "armmex", 0, 2000, 1500),
    (100, "finished", 42, "armmex", 1, 6000, 1000),
    (200, "given", 42, "armmex", 0, 6000, 1000),
    (300, "given", 11, "armpw", 1, 4900, 5000),
    (400, "destroyed", 11, "armpw", 1, 1000, 1000),
    (700, "destroyed", 15, "armpw", 0, 3000, 3000),
    (800, "created", 15, "armpw", 0, 3000, 3000),
    (900, "given", 12, "armpw", 2, 7000, 7000),
    (1100, "destroyed", 15, "armpw", 0, 3000, 3000),
    (1500, "created", 43, "armmex", 0, 6000, 1000),
    (1800, "finished", 43, "armmex", 0, 6000, 1000),
    (2500, "given", 42, "armmex", 1, 6000, 1000),
    (2700, "created", 111, "cormoho", 2, 2400, 2400),
    (2750, "finished", 111, "cormoho", 2, 2400, 2400),
    (2800, "created", 108, "cormex", 2, 2000, 2000),
    (2850, "finished", 108, "cormex", 2, 2000, 2000),
    (3000, "created", 41, "armmex", 0, 2000, 2900),
    (3020, "created", 44, "armmex", 0, 2000, 2100),
    (3050, "finished", 41, "armmex", 0, 2000, 2900),
    (3150, "created", 109, "cormex", 2, 2600, 2000),
    (3250, "created", 110, "cormex", 2, 2000, 2600),
]


def death(
    frame, unit_id, team, killer_ally, x, z, metal, *, attacker=None, finished=True, acted=None
):
    unit_def = next(event[3] for event in EVENTS if event[2] == unit_id)
    kind = KINDS.row(by_predicate=pl.col("unit_def") == unit_def, named=True)
    return {
        "frame": frame,
        "unit_id": unit_id,
        "unit_def": unit_def,
        "team": team,
        "ally": ALLY[team],
        "killer_ally": killer_ally,
        "attacker": attacker,
        "action_frame": frame if acted is None else acted,
        "x": float(x),
        "z": float(z),
        "static": kind["static"],
        "extractor": kind["kind"] == "extractor",
        "finished": finished,
        "metal": float(metal),
        "value": float(metal),
    }


DEATHS = [
    # at team 0's first draw: belongs to no mission of the draw (the start is open)
    death(0, 100, 2, 0, 5000, 5000, 70),
    # near the shared target: an enemy the ally destroyed, the ally's unit lost
    death(300, 101, 2, 0, 5100, 5000, 100),
    death(350, 20, 1, 1, 5000, 5100, 50),
    # a unit team 0 sent, given to team 1 before it died far away: no longer team 0's
    death(400, 11, 1, 1, 1000, 1000, 50),
    # an enemy far away destroyed by a unit team 0 sent
    death(450, 102, 2, 0, 9000, 1000, 70, attacker=10),
    # team 0's structure and team 1's, at home
    death(500, 30, 0, 1, 500, 500, 100),
    death(520, 31, 1, 1, 700, 500, 100),
    # at the frame team 0's next mission starts: the mission before's
    death(600, 103, 2, 0, 5000, 5050, 60),
    # in what would be the tail of team 0's first mission, cut by the next mission's start
    death(650, 113, 2, 0, 5050, 5000, 40),
    # the unit sent dies; its id is used again for a new unit, whose death and kill do not
    # count as the unit sent's
    death(700, 15, 0, 1, 3000, 3000, 50),
    # its shell, in flight when it died, destroys an enemy far from the target: it was the
    # unit sent when it fired
    death(750, 114, 2, 0, 1000, 8000, 30, attacker=15, acted=700),
    death(800, 32, 0, 1, 600, 600, 100),
    # a shell of the new unit with the id of the one sent, fired after it was created
    death(900, 115, 2, 0, 1000, 7000, 20, attacker=15, acted=850),
    death(1100, 15, 0, 1, 3000, 3000, 50),
    death(1150, 105, 2, 0, 1000, 9000, 50, attacker=15),
    # the last frame of the tail of team 0's second mission, and the frame after it
    death(2100, 106, 2, 0, 8000, 8050, 80),
    death(2130, 107, 2, 0, 8000, 8050, 80),
    # extractors near team 0's third target: the enemy's finished, half built and just
    # placed, and a second-tier one; the player's own on a spot, half built and off any spot
    death(3100, 108, 2, 0, 2000, 2000, 50),
    death(3200, 109, 2, 0, 2600, 2000, 25, finished=False),
    death(3300, 110, 2, 0, 2000, 2600, 0, finished=False),
    death(3400, 40, 0, 1, 2000, 1500, 50),
    death(3450, 44, 0, 1, 2000, 2100, 25, finished=False),
    death(3500, 111, 2, 0, 2400, 2400, 620),
    death(3600, 41, 0, 1, 2000, 2900, 50),
]

#: What each mission counts: (team, mission) to (frame, unit, killed or lost, scored metal).
EXPECTED_ROWS = {
    (0, 0): [
        (300, 101, "killed", 100.0),
        (350, 20, "lost", 50.0),
        (450, 102, "killed", 70.0),
        (500, 30, "lost", 100.0),
        (600, 103, "killed", 60.0),
    ],
    (0, 1): [
        (700, 15, "lost", 50.0),
        (750, 114, "killed", 30.0),
        (800, 32, "lost", 100.0),
        (2100, 106, "killed", 80.0),
    ],
    (0, 2): [
        (3100, 108, "killed", 50 + RATE * 8 * MADE),
        (3200, 109, "killed", 25.0),
        (3300, 110, "killed", 0.0),
        (3400, 40, "lost", 50 + RATE * 5 * MADE),
        (3450, 44, "lost", 25.0),
        (3500, 111, "killed", 620 + 4 * RATE * 6 * MADE),
        (3600, 41, "lost", 50 + RATE * MEDIAN_SPOT * MADE),
    ],
    (1, 0): [
        (300, 101, "killed", 100.0),
        (350, 20, "lost", 50.0),
        (520, 31, "lost", 100.0),
        (600, 103, "killed", 60.0),
        (650, 113, "killed", 40.0),
    ],
}


def make_missions() -> Missions:
    rows = [
        {
            "team": team,
            "mission": mission,
            "start_frame": start,
            "end_frame": end,
            "target_cell": 0,
            "target_x": float(x),
            "target_z": float(z),
            "source": "approximate",
            "status": "approximate",
        }
        for team, mission, start, end, x, z in MISSIONS
    ]
    units = [
        {"team": team, "mission": mission, "unit_id": unit, "sent_frame": frame}
        for team, mission, unit, frame in SENDS
    ]
    return Missions(
        missions=pl.DataFrame(rows)
        .with_columns(
            pl.lit(None, dtype).alias(name)
            for name, dtype in MISSION_SCHEMA.items()
            if name not in rows[0]
        )
        .select(list(MISSION_SCHEMA))
        .cast(MISSION_SCHEMA),
        units=pl.DataFrame(units, schema=UNIT_SCHEMA),
        source="approximate",
    )


def write_state(stem: Path) -> None:
    """The state tables the queries read as files."""
    damage = pl.DataFrame(
        {
            # team 0's first mission: a hit by an unknown attacker and one by an ally are no
            # contact; the unit sent hitting an enemy structure at the target is. The
            # second mission: the unit sent hit far away, then on the frame of a snapshot
            # that places it at the target; the captured unit sent is no longer one.
            "frame": [100, 150, 200, 650, 660, 950],
            "unit_id": [10, 10, 112, 15, 15, 22],
            "team": [0, 0, 2, 0, 0, 1],
            "attacker": [-1, 21, 10, 104, 104, 12],
            "attacker_team": [-1, 1, 0, 2, 2, 2],
            "damage": [10.0] * 6,
        }
    )
    positions = pl.DataFrame(
        {
            "frame": [0, 600, 600, 700, 700],
            "unit_id": [10, 12, 15, 16, 17],
            "x": [4900, 7000, 3000, 1000, 1000],
            "z": [5000, 7000, 3000, 1000, 1000],
        }
    )
    frames = range(1500, 2101, 30)
    resources = pl.DataFrame(
        {
            "frame": list(frames),
            "team": [0] * len(frames),
            "metal_income": [10.0 if frame < 1800 else 10.0 + RATE * 8 for frame in frames],
        }
    )
    snapshots = pl.DataFrame(
        {
            "frame": [0, 0, 660],
            "unit_id": [10, 100, 15],
            "unit_def": ["armpw", "corak", "armpw"],
            "team": [0, 2, 0],
            "x": [4900, 5000, 8000],
            "z": [5000, 5000, 8000],
            "build_pct": [100, 100, 100],
        }
    )
    first_hits = pl.DataFrame(
        {
            "frame": [190],
            "unit_id": [112],
            "team": [2],
            "x": [5100],
            "z": [5100],
            "by": [10],
            "by_team": [0],
        }
    )
    for name, frame in {
        "hits": first_hits,
        "unit_damage": damage,
        "positions": positions,
        "resources": resources,
        "units": snapshots,
    }.items():
        frame.write_parquet(state_tables.table_path(stem, name))


def make_game(stem: Path) -> outcomes.Game:
    written = {(event[0], event[2]) for event in EVENTS if event[1] == "destroyed"}
    destroyed = [
        (
            row["frame"],
            "destroyed",
            row["unit_id"],
            row["unit_def"],
            row["team"],
            row["x"],
            row["z"],
        )
        for row in DEATHS
        if (row["frame"], row["unit_id"]) not in written
    ]
    ordered = sorted([*EVENTS, *destroyed], key=lambda event: event[0])
    events = pl.DataFrame(
        [
            {
                "event_order": order,
                "frame": frame,
                "kind": kind,
                "unit_id": unit,
                "unit_def": unit_def,
                "team": team,
                "x": float(x),
                "z": float(z),
            }
            for order, (frame, kind, unit, unit_def, team, x, z) in enumerate(ordered)
        ],
        schema=outcomes.EVENT_SCHEMA,
    )
    return outcomes.Game(
        stem=stem,
        teams=pl.DataFrame({"team": list(ALLY), "ally_team": list(ALLY.values())}).cast(pl.Int32),
        starts=pl.DataFrame(
            {
                "team": [0, 1, 2, 3],
                "x": [500.0, 700.0, 9500.0, 9700.0],
                "z": [500.0, 500.0, 9500.0, 9500.0],
            }
        ).cast({"team": pl.Int32}),
        **named_deaths(pl.DataFrame(DEATHS, schema=outcomes.DEATH_SCHEMA), ALLY),
        events=events,
        spots=pl.DataFrame(SPOTS, schema=["x", "z", "metal"], orient="row"),
        map_x=10240,
        map_z=10240,
        last_frame=20000,
    )


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    folder = tmp_path_factory.mktemp("game")
    stem = folder / "state"
    write_state(stem)
    with outcomes.connect(folder) as connection:
        outcomes.load(connection, make_game(stem), KINDS, NO_WEAPONS)
        steps = outcomes.extractor_steps(connection)
        found = outcomes.score_missions(connection, make_missions())
        deaths = outcomes.mission_deaths(connection)
        state = outcomes.mission_state(connection)
    rows = {(row["team"], row["mission"]): row for row in found.iter_rows(named=True)}
    return rows, deaths, steps, state


def test_each_mission_counts_the_deaths_labelled_by_hand(scored):
    _, deaths, _, _ = scored
    found = {
        key: [
            (
                row["frame"],
                row["unit_id"],
                "killed" if row["killed"] else "lost",
                row["scored_metal"],
            )
            for row in group.sort("frame").iter_rows(named=True)
        ]
        for key, group in deaths.group_by("team", "mission")
    }
    assert set(found) == set(EXPECTED_ROWS)
    for key, expected in EXPECTED_ROWS.items():
        assert [row[:3] for row in found[key]] == [row[:3] for row in expected], key
        assert [row[3] for row in found[key]] == pytest.approx([row[3] for row in expected]), key


def test_a_death_counts_in_one_mission_of_a_team_and_in_each_teammates(scored):
    _, deaths, _, _ = scored
    per_team = deaths.group_by("team", "frame", "unit_id").len()
    assert per_team["len"].max() == 1
    shared = (
        deaths.group_by("frame", "unit_id")
        .agg(pl.col("team").n_unique())
        .filter(pl.col("team") > 1)
    )
    assert sorted(shared["frame"]) == [300, 350, 600]


def test_the_trade_is_the_net_metal_over_all_metal_destroyed(scored):
    rows, _, _, _ = scored
    first = rows[(0, 0)]
    assert (first["killed_metal"], first["lost_metal"]) == pytest.approx((230, 150))
    assert first["trade"] == pytest.approx((230 - 150) / (230 + 150))
    assert first["lost_structure_metal"] == pytest.approx(100)


def test_a_shell_of_a_sent_unit_counts_after_it_died_and_not_for_the_next_life(scored):
    rows, deaths, _, _ = scored
    second = rows[(0, 1)]
    # killed: 114 by the shell of the unit sent, and 106 at the target; not 115 or 105,
    # destroyed by the unit that took its id
    assert (second["killed_metal"], second["lost_metal"]) == pytest.approx((110, 150))
    by_shell = deaths.filter(pl.col("unit_id").is_in([114, 115]))
    assert by_shell.select("unit_id", "killed").rows() == [(114, True)]


def test_an_extractor_counts_its_income_only_when_finished(scored):
    rows, _, _, _ = scored
    raid = rows[(0, 2)]
    assert (raid["extractors_killed"], raid["extractors_lost"]) == (4, 3)
    assert raid["killed_plain_metal"] == pytest.approx(50 + 25 + 0 + 620)


def test_contact_needs_a_known_enemy_and_sees_buildings_and_snapshots(scored):
    rows, _, _, _ = scored
    first = rows[(0, 0)]
    # the unknown attacker at 100 and the ally at 150 are no contact; the hit on the enemy
    # structure is, at the frame of its first hit (190), not the frame its damage summed
    # over the second before is written (200)
    assert (first["first_hit_frame"], first["contact_frame"]) == (190, 190)
    second = rows[(0, 1)]
    # far away at 650, at the target by the snapshot of 660; the captured unit's hit at
    # 950 is no longer a unit sent's
    assert (second["first_hit_frame"], second["contact_frame"]) == (650, 660)
    assert rows[(0, 2)]["contact_frame"] is None


def test_the_units_sent_at_the_start_are_told_from_those_sent_later(scored):
    rows, _, _, _ = scored
    second = rows[(0, 1)]
    assert (second["units_sent"], second["units_sent_at_start"]) == (4, 2)


def test_an_extractor_step_is_measured_only_when_it_comes_alone(scored):
    _, _, steps, _ = scored
    assert steps.select("team", "unit_id").rows() == [(0, 43)]
    step = steps.row(0, named=True)
    assert step["metal_per_second"] == pytest.approx(RATE * 8)
    assert step["given_metal_per_second"] == pytest.approx(RATE * 8)
    assert step["measured_as"] == "spot"


def test_a_structure_stands_for_each_of_its_owners_in_turn(scored):
    _, _, _, state = scored
    by_mission = {(row["team"], row["mission"]): row for row in state.iter_rows(named=True)}
    # at 600 team 0 owns its extractor and the one team 1 gave it; at 3000 that one is
    # team 1's again, and team 0 has finished another
    assert by_mission[(0, 1)]["situation_own_extractors"] == 2
    assert by_mission[(0, 1)]["situation_side_extractors"] == 2
    assert by_mission[(0, 2)]["situation_own_extractors"] == 2
    assert by_mission[(0, 2)]["situation_side_extractors"] == 3
    assert by_mission[(0, 2)]["situation_enemy_extractors"] == 2
    assert by_mission[(0, 1)]["situation_own_structures"] == pytest.approx(100)
    assert by_mission[(0, 1)]["target_units_sent"] == 2


def test_a_mission_not_scored_has_no_fight(tmp_path):
    stem = tmp_path / "state"
    write_state(stem)
    found = make_missions()
    refused = found.missions.with_columns(
        pl.when(pl.col("mission") == 2)
        .then(pl.lit("inside_tail"))
        .otherwise(pl.col("status"))
        .alias("status")
    )
    with outcomes.connect(tmp_path) as connection:
        outcomes.load(connection, make_game(stem), KINDS, NO_WEAPONS)
        rows = outcomes.score_missions(
            connection, Missions(missions=refused, units=found.units, source="approximate")
        )
    third = rows.filter((pl.col("team") == 0) & (pl.col("mission") == 2)).row(0, named=True)
    assert (third["scored"], third["trade"], third["killed_metal"]) == (False, None, 0)


#: A game for when the army met the enemy, apart from the labelled one. Each mission's
#: comment says what its contact shows. Events: (frame, kind, unit, unit_def, team, x, z).
CONTACT_EVENTS = [
    (0, "created", 10, "armpw", 0, 4900, 5000),
    (0, "created", 11, "armpw", 0, 1000, 1000),
    (0, "created", 12, "armpw", 0, 5000, 5000),
    (0, "created", 16, "armpw", 0, 1000, 1000),
    (0, "created", 20, "armpw", 1, 5000, 5100),
    (0, "created", 21, "armpw", 1, 5000, 5100),
    (0, "created", 22, "armpw", 1, 9000, 9100),
    (0, "created", 101, "corak", 2, 5000, 5000),
    (0, "created", 112, "corllt", 2, 5100, 5100),
    (0, "created", 300, "corak", 3, 9000, 9000),
    (10, "finished", 112, "corllt", 2, 5100, 5100),
    (1199, "destroyed", 112, "corllt", 2, 5100, 5100),
    (1405, "destroyed", 21, "armpw", 1, 5000, 5100),
    (1500, "given", 11, "armpw", 1, 1000, 1000),
    (1500, "destroyed", 11, "armpw", 1, 1000, 1000),
    (2500, "given", 12, "armpw", 2, 5000, 5000),
    (3100, "destroyed", 16, "armpw", 0, 8000, 8000),
    (3200, "created", 16, "armpw", 0, 1000, 1000),
    (6000, "created", 113, "corak", 2, 5000, 5000),
    (6199, "destroyed", 113, "corak", 2, 5000, 5000),
    (6205, "created", 113, "corak", 3, 9000, 9000),
]
#: (team, mission, start, end, target x, z) and the units sent: (team, mission, unit, frame).
CONTACT_MISSIONS = [
    # a sent unit's fatal hit on a building, written after the building is gone
    (0, 0, 1000, 2000, 5000, 5000),
    # the unit sent captured: its attack on the frame of the capture is the captor's
    (0, 1, 2000, 3000, 5000, 5000),
    # a new unit with the id of a dead one has no place until its own first one
    (0, 2, 3150, 4000, 8000, 8000),
    # the unit sent killed before its damage is written
    (1, 0, 1000, 3000, 5000, 5000),
    # damage summed over the frames before the draw does not count
    (3, 0, 2000, 3000, 9000, 9000),
    # the unit hit dies and another team's new unit takes its id before the damage is
    # written: the hit was on the unit of the team the damage row names
    (0, 3, 6000, 7000, 5000, 5000),
]
CONTACT_SENDS = [
    (0, 0, 10, 1000),
    (0, 0, 11, 1000),
    (0, 1, 12, 2000),
    (0, 2, 16, 3200),
    (1, 0, 21, 1000),
]
CONTACT_SENDS += [(3, 0, 300, 2000), (0, 3, 10, 6000)]
#: Damage as the state export writes it, summed: (frame, unit, team, attacker, its team).
CONTACT_DAMAGE = [
    (1200, 112, 2, 10, 0),
    (1410, 21, 1, 101, 2),
    (2500, 20, 1, 12, 2),
    (2010, 300, 3, 22, 1),
    (2040, 300, 3, 22, 1),
    (3300, 16, 0, 101, 2),
    (3450, 16, 0, 101, 2),
    (6210, 113, 2, 10, 0),
]
#: Mobile units' places: (frame, unit, x, z); unit 16's first life ends at the target.
CONTACT_PLACES = [
    (0, 10, 4900, 5000),
    (0, 12, 5000, 5000),
    (0, 20, 5000, 5100),
    (0, 21, 5000, 5100),
    (0, 101, 5000, 5000),
    (0, 300, 9000, 9000),
    (3000, 16, 8000, 8000),
    (3400, 16, 8000, 8000),
    (6000, 113, 5000, 5000),
    (6205, 113, 9000, 9000),
]
#: (team, mission) to (first hit anywhere, contact at the target).
CONTACT_EXPECTED = {
    (0, 0): (1199, 1199),
    (0, 1): (None, None),
    (0, 2): (3300, 3450),
    (1, 0): (1405, 1405),
    (3, 0): (2040, 2040),
    (0, 3): (6199, 6199),
}


#: The unit sent given away and destroyed on one frame, far from the target: the new
#: owner's loss, not the sender's.
CONTACT_DEATHS = [death(1500, 11, 1, 1, 1000, 1000, 50)]


@pytest.fixture
def contact(tmp_path):
    """The contact game loaded, its missions scored: the game, its missions, the rows and
    the deaths counted."""
    stem = tmp_path / "state"
    damage = pl.DataFrame(
        CONTACT_DAMAGE,
        schema=["frame", "unit_id", "team", "attacker", "attacker_team"],
        orient="row",
    ).with_columns(pl.lit(10.0).alias("damage"))
    places = pl.DataFrame(CONTACT_PLACES, schema=["frame", "unit_id", "x", "z"], orient="row")
    tables = {
        "hits": pl.DataFrame(
            schema={
                "frame": pl.Int32,
                "unit_id": pl.Int32,
                "team": pl.Int16,
                "x": pl.Int32,
                "z": pl.Int32,
                "by": pl.Int32,
                "by_team": pl.Int16,
            }
        ),
        "unit_damage": damage,
        "positions": places,
        "resources": pl.DataFrame({"frame": [0], "team": [0], "metal_income": [0.0]}),
        "units": places.with_columns(
            pl.lit("armpw").alias("unit_def"),
            pl.lit(0).alias("team"),
            pl.lit(100).alias("build_pct"),
        ).head(0),
    }
    for name, frame in tables.items():
        frame.write_parquet(state_tables.table_path(stem, name))
    events = pl.DataFrame(
        [
            {
                "event_order": order,
                "frame": frame,
                "kind": kind,
                "unit_id": unit,
                "unit_def": unit_def,
                "team": team,
                "x": float(x),
                "z": float(z),
            }
            for order, (frame, kind, unit, unit_def, team, x, z) in enumerate(CONTACT_EVENTS)
        ],
        schema=outcomes.EVENT_SCHEMA,
    )
    deaths = pl.DataFrame(CONTACT_DEATHS, schema=outcomes.DEATH_SCHEMA)
    game = outcomes.Game(
        **{**make_game(stem).__dict__, "events": events, **named_deaths(deaths, ALLY)}
    )
    found = make_missions()
    contact_missions = Missions(
        missions=pl.DataFrame(
            [
                {
                    **found.missions.row(0, named=True),
                    "team": team,
                    "mission": mission,
                    "start_frame": start,
                    "end_frame": end,
                    "target_x": float(x),
                    "target_z": float(z),
                }
                for team, mission, start, end, x, z in CONTACT_MISSIONS
            ],
            schema=MISSION_SCHEMA,
        ),
        units=pl.DataFrame(CONTACT_SENDS, schema=list(UNIT_SCHEMA), orient="row").cast(UNIT_SCHEMA),
        source="approximate",
    )
    with outcomes.connect(tmp_path) as connection:
        outcomes.load(connection, game, KINDS, NO_WEAPONS)
        rows = outcomes.score_missions(connection, contact_missions)
        counted = outcomes.mission_deaths(connection)
    return game, contact_missions, rows, counted


def test_contact_falls_inside_the_lives_and_owners_of_the_units_it_is_between(contact):
    _, _, rows, _ = contact
    assert {
        (row["team"], row["mission"]): (row["first_hit_frame"], row["contact_frame"])
        for row in rows.iter_rows(named=True)
    } == CONTACT_EXPECTED


def test_a_unit_given_away_on_the_frame_it_dies_is_no_longer_the_unit_sent(contact):
    _, _, _, counted = contact
    assert counted.is_empty()
