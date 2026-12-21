import duckdb

from tools.mission_review import __main__ as review
from tools.mission_review.raids import recognize


def test_individual_moves_keep_the_raid_and_reinforcements_join_when_selected():
    units = {"a": scout(40), "b": scout(60), "c": scout(80)}
    route = [
        move(1, "ab"),
        move(3, "abc"),
        move(5, "a"),
        move(12, "c", targeted=True),
        move(50, "b"),
        move(70, "c"),
    ]
    [raid] = recognize(route, units, 90)
    assert raid["guess"] == dict(kind="Raid", start=1, end=80, units=["a", "b", "c"])
    assert raid["participants"] == [
        dict(key="a", join=1, leave=40, reason="lost"),
        dict(key="b", join=1, leave=60, reason="lost"),
        dict(key="c", join=3, leave=80, reason="lost"),
    ]


def test_an_interrupted_advance_changes_objective_only_with_new_contacts_and_return_home():
    units = {"a": scout(), "b": scout()}
    route = [
        move(10, "ab"),
        move(20, "ab", advancing=False, inward=True),
        move(40, "ab", advancing=False, inward=True, incoming=30),
        move(45, "ab", advancing=False, at_home=True),
    ]
    assert not recognize(route[:-1], units, 50)
    raid, defence = recognize(route, units, 50)
    assert raid["guess"] == dict(kind="Raid", start=10, end=20, units=["a", "b"])
    assert defence["guess"] == dict(kind="Defend economy", start=40, end=45, units=["a", "b"])
    route[2]["incoming"] = 19
    assert not recognize(route, units, 50)


def test_an_extractor_sighting_then_a_return_precedes_a_reinforced_attack():
    units = {"a": scout(65), "b": scout(68), "c": dict(scout=False, lost=False, until_frame=None)}
    route = [
        move(10, "a", across=True),
        move(12, "b", across=True),
        move(20, "ab", advancing=False, inward=True, last_extractor=19),
        move(40, "abc", across=True),
        move(60, "abc", targeted=True),
        move(75, "c"),
    ]
    probe, raid = recognize(route, units, 100)
    assert probe["guess"] == dict(kind="Scout", start=10, end=20, units=["a", "b"])
    assert raid["guess"] == dict(kind="Raid", start=40, end=68, units=["a", "b", "c"])
    assert raid["participants"][-1]["reason"] == "last evidence"


def test_reassigned_members_do_not_contribute_later_losses():
    units = {"a": scout(90), "b": scout(70), "c": scout(80)}
    route = [
        move(10, "ab", across=True, deep=True),
        move(20, "abc"),
        move(30, "a", command="GUARD"),
        move(40, "bc"),
    ]
    [raid] = recognize(route, units, 100)
    assert raid["guess"]["end"] == 80
    assert raid["participants"][0] == dict(key="a", join=10, leave=30, reason="reassigned")
    assert recognize(route, units | {"b": scout()}, 100) == []


def test_damage_counts_only_the_marked_life_on_the_enemy_side_during_participation():
    with duckdb.connect() as db:
        db.execute("""
            create macro player() as 0;
            create table sides as from (values (0,0),(1,0),(2,1)) s(team,ally_team);
            create table raid_ground as select '7@5' as key,7 as unit_id,'rover' as unit_def;
            create table types as select 'mex' as unit_def,true as extractor;
            create table unit_damage as from (values
                (0,7,'rover',2,'mex',30,1),
                (0,7,'rover',2,'mex',60,2),
                (0,7,'rover',1,'mex',60,4),
                (1,7,'rover',2,'mex',60,8),
                (0,7,'rover',2,'mex',90,16)
            ) d(attacker_team,attacker,attacker_def,team,unit_def,frame,damage);
            set variable participation=[
                [{key:'7@5','join':20,leave:65}],
                [{key:'7@80','join':0,leave:90}]];
        """)
        assert db.sql((review.HERE / "raid_damage.sql").read_text()).fetchall() == [(2,), (0,)]


def scout(death=None):
    return dict(scout=True, lost=death is not None, until_frame=death)


def move(frame, members, **changes):
    return (
        dict(
            frame=frame,
            members=list(members),
            assembled=True,
            command="MOVE",
            shift=False,
            advancing=True,
            inward=False,
            across=False,
            deep=False,
            at_home=False,
            targeted=False,
            incoming=None,
            last_extractor=None,
        )
        | changes
    )
