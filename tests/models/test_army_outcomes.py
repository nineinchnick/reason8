"""Tests for the outcome of the fight after each moment (`reason8.army.outcomes`)."""

import numpy as np
import polars as pl
import pytest

from reason8.army import outcomes
from reason8.context import army

SECOND = outcomes.SECOND
#: Teams 0 and 1 are one side, team 2 the other.
SIDES = {0: 0, 1: 0, 2: 1}


def hurt(rows: list[tuple]) -> pl.DataFrame:
    """Destroyed units: frame, team, by_team, x, z, metal."""
    return (
        pl.DataFrame(rows, schema=["frame", "team", "by_team", "x", "z", "metal"], orient="row")
        .with_row_index("unit_id")
        .with_columns(pl.lit("lost").alias("how"))
    )


def threats(rows: list[tuple]) -> pl.DataFrame:
    """Threats: player_slot, threat_index, event frames, the events' (x, z)."""
    return pl.DataFrame(
        {
            "player_slot": [row[0] for row in rows],
            "threat_index": [row[1] for row in rows],
            "event_frames": [row[2] for row in rows],
            "event_x": [[float(place[0]) for place in row[3]] for row in rows],
            "event_z": [[float(place[1]) for place in row[3]] for row in rows],
        },
        schema_overrides={
            "event_frames": pl.List(pl.Int64),
            "event_x": pl.List(pl.Float32),
            "event_z": pl.List(pl.Float32),
        },
    )


def moments(rows: list[tuple]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Moments and their open threats from (player_slot, moment_index, frame, threat
    indices, x, z) rows, each with one group of threats."""
    found = pl.DataFrame(
        [row[:3] for row in rows], schema=["player_slot", "moment_index", "frame"], orient="row"
    )
    open_threats = pl.DataFrame(
        {
            "player_slot": [row[0] for row in rows],
            "moment_index": [row[1] for row in rows],
            "threat_indices": [row[3] for row in rows],
            "x": [float(row[4]) for row in rows],
            "z": [float(row[5]) for row in rows],
        },
        schema_overrides={"threat_indices": pl.List(pl.Int32)},
    )
    return found, open_threats


def test_stretches_are_the_tables_open_spans():
    random = np.random.default_rng(0)
    threat, frames, expected = [], [], []
    for number in range(200):
        events = np.sort(random.integers(0, 8000, random.integers(1, 12))) + 1000 * number
        threat += [number] * events.size
        frames += events.tolist()
        expected += [(number, start, end) for start, end in army.open_spans(events.tolist())]
    found = outcomes.open_stretches(np.array(threat), np.array(frames))
    assert list(zip(found.threat, found.start, found.end, strict=True)) == expected
    # a stretch's places are the threat's events up to its last
    assert (found.events_end > found.first_event).all()
    assert outcomes.open_stretches(np.zeros(0), np.zeros(0)).start.size == 0


def test_a_fight_is_what_is_destroyed_near_the_threat_from_the_moment_until_it_closes():
    second = SECOND
    found_threats = threats([(0, 0, [100, 100 + 20 * second], [(0, 0), (500, 0)])])
    closes = 100 + 50 * second
    deaths = outcomes.Deaths.of(
        hurt(
            [
                (90, 2, 0, 0.0, 0.0, 1000.0),  # before the first moment
                (100, 0, 2, 0.0, 0.0, 7.0),  # at the moment itself: not after it
                (200, 2, 0, 100.0, 0.0, 50.0),  # an enemy the player's side destroyed
                (300, 0, 2, 0.0, 100.0, 30.0),  # a unit of the player
                (400, 1, 2, 1400.0, 0.0, 20.0),  # an ally's, near the second event only
                (500, 2, 1, 0.0, 5000.0, 400.0),  # far from the threat
                (closes, 2, 1, 0.0, 0.0, 5.0),  # an ally destroys an enemy as it closes
                (closes + 1, 2, 0, 0.0, 0.0, 800.0),  # after it closed
            ]
        ),
        SIDES,
    )
    found_moments, open_threats = moments([(0, 0, 100, [0], 0, 0), (0, 1, 340, [0], 0, 0)])
    rows = outcomes.game_outcomes(found_threats, found_moments, open_threats, deaths, SIDES)
    assert rows["killed"].to_list() == [55.0, 5.0]
    assert rows["lost"].to_list() == [30.0, 0.0]
    assert rows["lost_side"].to_list() == [50.0, 20.0]
    assert rows["until_s"].to_list() == [50.0, 42.0]
    # the fixed time: 60 s from the moment, around where the threat was then
    assert rows["killed_after"].to_list() == [55.0 + 800.0, 5.0 + 800.0]
    assert rows["lost_side_after"].to_list() == [30.0, 0.0]


def test_a_unit_near_two_open_threats_counts_once_and_a_closed_threat_not_at_all():
    found_threats = threats(
        [
            (0, 0, [100], [(0, 0)]),
            (0, 1, [130], [(600, 0)]),
            (0, 2, [100], [(300, 0)]),  # not among the moment's threats
            (2, 0, [100], [(300, 0)]),  # the other side's threat at the same place
        ]
    )
    deaths = outcomes.Deaths.of(hurt([(200, 2, 0, 300.0, 0.0, 10.0)]), SIDES)
    found_moments, open_threats = moments(
        [(0, 0, 130, [0, 1], 600, 0), (2, 0, 130, [0], 300, 0), (0, 1, 5000, [], 0, 0)]
    )
    rows = outcomes.game_outcomes(found_threats, found_moments, open_threats, deaths, SIDES).sort(
        "player_slot", "moment_index"
    )
    assert rows["killed"].to_list() == [10.0, 0.0, 0.0]
    assert rows["lost"].to_list() == [0.0, 0.0, 10.0]
    assert rows["lost_side"].to_list() == [0.0, 0.0, 10.0]
    assert rows["killed_after"].to_list() == [10.0, 0.0, 0.0]


def slow_outcomes(found_threats, found_moments, open_threats, deaths, sides):
    """The first definition one moment and destroyed unit at a time."""
    events = {(row["player_slot"], row["threat_index"]): row for row in found_threats.to_dicts()}
    frames = {
        (row["player_slot"], row["moment_index"]): row["frame"] for row in found_moments.to_dicts()
    }
    sums: dict[tuple, list[float]] = {key: [0.0, 0.0, 0.0] for key in frames}
    for key, frame in frames.items():
        mine = open_threats.filter(
            (pl.col("player_slot") == key[0]) & (pl.col("moment_index") == key[1])
        )
        counted = set()
        for index in [index for indices in mine["threat_indices"].to_list() for index in indices]:
            threat = events[(key[0], index)]
            for start, end in army.open_spans(threat["event_frames"]):
                if not start <= frame <= end:
                    continue
                for death in range(deaths.frame.size):
                    if not frame < deaths.frame[death] <= end:
                        continue
                    near = any(
                        np.hypot(deaths.x[death] - x, deaths.z[death] - z) <= outcomes.AROUND
                        for at, x, z in zip(
                            threat["event_frames"],
                            threat["event_x"],
                            threat["event_z"],
                            strict=True,
                        )
                        if at <= end
                    )
                    if near:
                        counted.add(death)
        side = sides[key[0]]
        for death in counted:
            metal = float(deaths.metal[death])
            if deaths.side[death] != side and deaths.by_side[death] == side:
                sums[key][0] += metal
            if deaths.team[death] == key[0]:
                sums[key][1] += metal
            if deaths.side[death] == side:
                sums[key][2] += metal
    return sums


def test_many_threats_at_once_give_what_one_at_a_time_gives():
    random = np.random.default_rng(1)
    threat_rows, moment_rows = [], []
    for slot in (0, 1, 2):
        open_at: list[tuple[int, int]] = []
        for index in range(12):
            count = int(random.integers(1, 8))
            frames = np.sort(random.integers(0, 6000, count) + int(random.integers(0, 20000)))
            places = [tuple(random.integers(0, 4000, 2).tolist()) for _ in range(count)]
            threat_rows.append((slot, index, frames.tolist(), places))
            open_at += [(index, int(frame)) for frame in frames[:3]]
        for number, (index, frame) in enumerate(open_at):
            # a moment at an event of a threat, with another threat that may be closed
            other = int(random.integers(0, 12))
            moment_rows.append((slot, number, frame, sorted({index, other}), 0, 0))
    count = 600
    teams = random.integers(0, 3, count)
    killers = np.where(teams == 2, random.integers(0, 2, count), 2)
    deaths = outcomes.Deaths.of(
        hurt(
            list(
                zip(
                    random.integers(0, 27000, count).tolist(),
                    teams.tolist(),
                    killers.tolist(),
                    random.uniform(0, 4000, count).tolist(),
                    random.uniform(0, 4000, count).tolist(),
                    random.uniform(10, 500, count).round().tolist(),
                    strict=True,
                )
            )
        ),
        SIDES,
    )
    found_threats = threats(threat_rows)
    found_moments, open_threats = moments(moment_rows)
    rows = outcomes.game_outcomes(found_threats, found_moments, open_threats, deaths, SIDES)
    expected = slow_outcomes(found_threats, found_moments, open_threats, deaths, SIDES)
    assert sum(sums[0] for sums in expected.values()) > 0
    for row in rows.to_dicts():
        key = (row["player_slot"], row["moment_index"])
        assert [row["killed"], row["lost"], row["lost_side"]] == pytest.approx(expected[key])


def test_a_team_without_a_side_destroys_and_loses_nothing_for_one():
    deaths = outcomes.Deaths.of(
        hurt([(200, 2, 5, 0.0, 0.0, 10.0), (210, 5, 2, 0.0, 0.0, 4.0)]), SIDES
    )
    assert deaths.side.tolist() == [1, -1] and deaths.by_side.tolist() == [-2, 1]
    found_moments, open_threats = moments([(5, 0, 100, [0], 0, 0)])
    rows = outcomes.game_outcomes(
        threats([(5, 0, [100], [(0, 0)])]), found_moments, open_threats, deaths, SIDES
    )
    assert rows.select("killed", "lost", "lost_side").row(0) == (0.0, 4.0, 0.0)


def test_a_unit_with_no_destroyer_named_goes_to_the_enemy_that_hurt_it_just_before():
    before = outcomes.HIT_BEFORE
    rows = pl.DataFrame(
        [
            # a crashed aircraft of team 2, hit by team 0 and then by team 1
            (100, 7, 2, 0, "hit", 80.0),
            (160, 7, 2, 1, "damaged", 80.0),
            (200, 7, 2, -1, "lost", 80.0),
            # a structure its owner blew up, and one hurt too long before
            (300, 8, 0, -1, "lost", 50.0),
            (300, 9, 0, 2, "hit", 60.0),
            (300 + before + 1, 9, 0, -1, "lost", 60.0),
            # the unit number given again: its earlier life's hit is long past
            (9000, 7, 2, -1, "lost", 80.0),
            (9100, 4, 1, 2, "lost", 20.0),
        ],
        schema=["frame", "unit_id", "team", "by_team", "how", "metal"],
        orient="row",
    ).with_columns(pl.lit(0.0).alias("x"), pl.lit(0.0).alias("z"))
    deaths = outcomes.Deaths.of(rows, SIDES)
    assert deaths.unit_id.tolist() == [7, 4]
    assert deaths.frame.tolist() == [200, 9100]
    assert deaths.team.tolist() == [2, 1]
    assert deaths.by_side.tolist() == [0, 1]
    assert deaths.metal.tolist() == [80.0, 20.0]


def test_deaths_are_found_by_unit_with_every_life_of_a_number_given_again():
    rows = pl.DataFrame(
        # in reverse frame order, number 9's death between number 7's two
        [
            (9000, 7, 2, 1, "lost", 40.0),
            (700, 9, 0, 2, "lost", 60.0),
            (500, 7, 2, 0, "lost", 80.0),
        ],
        schema=["frame", "unit_id", "team", "by_team", "how", "metal"],
        orient="row",
    ).with_columns(pl.lit(0.0).alias("x"), pl.lit(0.0).alias("z"))
    deaths = outcomes.Deaths.of(rows, SIDES)
    found = deaths.by_unit()
    assert sorted(found) == [7, 9]
    assert deaths.frame[found[7]].tolist() == [500, 9000]
    assert deaths.metal[found[9]].tolist() == [60.0]
    assert outcomes.Deaths.of(rows.clear(), SIDES).by_unit() == {}
    # the order is by_unit's own, not the record's: frames out of order, and two deaths
    # of one number in one frame keep their positions
    unordered = outcomes.Deaths(
        **{name: np.zeros(4) for name in ("x", "z", "team", "side", "by_side", "metal")},
        unit_id=np.array([7, 7, 7, 9]),
        frame=np.array([900, 100, 900, 50]),
    )
    found = unordered.by_unit()
    assert found[7].tolist() == [1, 0, 2]
    assert found[9].tolist() == [3]


def test_the_exchange_is_the_net_as_a_share_of_what_was_destroyed():
    killed, lost = np.array([300.0, 0.0, 0.0, 100.0]), np.array([100.0, 50.0, 0.0, 100.0])
    assert outcomes.net(killed, lost).tolist() == [200.0, -50.0, 0.0, 0.0]
    assert outcomes.exchange(killed, lost).tolist() == [0.5, -1.0, 0.0, 0.0]
