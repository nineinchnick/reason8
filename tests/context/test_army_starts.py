"""A viewer knows all recommendations, but only friendly commander creations."""

import polars as pl
import pytest
from polars import col
from polars.testing import assert_frame_equal

from reason8.game.maps import map_list_path
from reason8.game.positions import FROM_GAME, FROM_MAP_LIST
from tests import synthetic
from tools.army_starts import game_starts

TEAMS = pl.DataFrame({"team": [0, 1, 2, 3], "ally_team": [8, 8, 4, 4]})
EVENTS = pl.DataFrame(
    [
        (0, 30, 7, "created", "armcom", 9000, 1000),  # respawn
        (0, 0, 1, "given", "armcom", 9900, 900),
        (0, 0, 2, "created", "armmex", 9800, 800),
        (0, 2, 3, "created", "armcom", 3100, 6900),
        (1, 5, 4, "created", "armcom", 950, 9050),
        (2, 0, 5, "created", "armcom", 7100, 2900),
        (3, 0, 6, "created", "armcom", 8900, 1100),
    ],
    schema=["team", "frame", "unit_id", "kind", "unit_def", "x", "z"],
    orient="row",
)


def starts(events=EVENTS, *, lobby=True):
    # Recorded picks deliberately disagree with the actual starts.
    header = synthetic.replay(
        {8: [(7000, 3000), (9000, 1000)], 4: [(3000, 7000), (1000, 9000)]},
        options=synthetic.start_options() if lobby else {},
    )
    return game_starts(42, header, TEAMS, events.lazy(), ["armcom"])


def test_points_and_roles_are_available_only_at_creation():
    rows = starts()
    assert rows.group_by("player_slot").len()["len"].to_list() == [6] * 4
    own = rows.filter(col("kind") == "own").sort("player_slot")
    assert own.select("position", "role").rows() == [
        ("P1", "front"),
        ("P2", "air"),
        ("P3", "front"),
        ("P4", "air"),
    ]
    assert rows.filter(col("kind") != "own").select("position", "role").null_count().row(0) == (
        20,
        20,
    )
    viewer = rows.filter(col("player_slot") == 0)
    assert viewer.select("kind", "x", "z", "frame").rows() == [
        ("public", 3000, 7000, 0),
        ("public", 1000, 9000, 0),
        ("public", 7000, 3000, 0),
        ("public", 9000, 1000, 0),
        ("own", 3100, 6900, 2),
        ("ally", 950, 9050, 5),
    ]


def test_opponents_cannot_change_even_the_side_used_for_own_role():
    # Move the opposing alliance to the exact centre of our side. A global
    # matching of teams to sides would now assign our team to the wrong side.
    moved = EVENTS.with_columns(
        pl.when(col("team") >= 2).then(2000).otherwise(col("x")).alias("x"),
        pl.when(col("team") >= 2).then(8000).otherwise(col("z")).alias("z"),
    )
    before, after = starts(), starts(moved)
    friendly = col("player_slot") < 2
    assert_frame_equal(before.filter(friendly), after.filter(friendly))
    assert not before.filter(~friendly).equals(after.filter(~friendly))


def test_later_teammate_cannot_change_an_earlier_position():
    moved = EVENTS.with_columns(
        pl.when(col("team") == 1).then(9000).otherwise(col("x")).alias("x"),
        pl.when(col("team") == 1).then(1000).otherwise(col("z")).alias("z"),
    )
    early = (col("player_slot") == 0) & (col("frame") < 5)
    assert_frame_equal(starts().filter(early), starts(moved).filter(early))

    # When both are created together the team's mean puts us on the other
    # side, even though the viewer alone is nearer P1.
    simultaneous = moved.with_columns(
        pl.when(col("team") == 1).then(2).otherwise(col("frame")).alias("frame")
    )
    own = starts(simultaneous).filter(col("player_slot") == 0, col("kind") == "own")
    assert own["position"].item() == "P3"


def test_lobby_layout_precedes_pinned_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    path = map_list_path()
    path.parent.mkdir()
    path.write_text(synthetic.MAP_LIST_YAML.replace("x: 3000", "x: 3210"))
    for lobby, source, x in [(True, FROM_GAME, 3000), (False, FROM_MAP_LIST, 3210)]:
        rows = starts(lobby=lobby)
        assert set(rows["layout_source"]) == {source}
        public = rows.filter(col("kind") == "public")
        assert public.filter(col("x") == x).height == 4


def test_missing_creation_never_falls_back_to_recorded_pick():
    with pytest.raises(ValueError, match="Missing commander"):
        starts(EVENTS.filter(col("team") != 1))
