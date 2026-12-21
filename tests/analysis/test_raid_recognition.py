import duckdb

from tools.mission_review import __main__ as review
from tools.mission_review.raids import recognize


def test_individual_moves_keep_the_raid_and_reinforcements_join_when_selected():
    units = {"a": scout(40), "b": scout(60), "c": scout(80)}
    route = [
        move(1, "ab", across=True),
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


def test_returning_to_defend_does_not_prove_a_previous_raid():
    units = {"a": scout(), "b": scout()}
    route = [
        move(10, "ab"),
        move(20, "ab", advancing=False, inward=True),
        move(40, "ab", advancing=False, inward=True, incoming=30),
        move(45, "ab", advancing=False, at_home=True),
    ]
    assert not recognize(route[:-1], units, 50)
    [defence] = recognize(route, units, 50)
    assert defence["guess"] == dict(kind="Defend economy", start=40, end=45, units=["a", "b"])
    route[2]["incoming"] = 19
    assert not recognize(route, units, 50)


def test_queued_route_evidence_must_precede_the_switch_to_defence():
    units = {"a": scout(), "b": scout()}
    route = [
        move(10, "ab", route=dict(queued=15, frame=60)),
        move(70, "ab", advancing=False, inward=True, incoming=65, at_home=True),
    ]
    raid, defence = recognize(route, units, 90)
    assert raid["guess"] == dict(kind="Raid", start=10, end=60, units=["a", "b"])
    assert raid["support"] == dict(reason="travel on queued route", queued=15, frame=60)
    route[0]["route"]["frame"] = 70
    assert recognize(route, units, 90) == [defence]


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
    [survivors] = recognize(route, units | {"b": scout()}, 100)
    assert survivors["guess"]["end"] == 80


def test_a_shared_move_by_reinforcements_keeps_the_established_raid():
    units = {key: scout() for key in "abcd"}
    route = [
        move(10, "ab", across=True),
        move(11, "ab", targeted=True),
        move(12, "cd"),
        move(14, "abcd", across=True),
        move(20, "abcd", targeted=True),
    ]
    [raid] = recognize(route, units, 30)
    assert [raid] == recognize(route[:2] + route[3:], units, 30)
    assert raid["guess"] == dict(kind="Raid", start=10, end=20, units=list("abcd"))
    assert [p["join"] for p in raid["participants"]] == [10, 10, 14, 14]


def test_combining_two_attacks_cannot_retroactively_share_their_participants():
    units = {key: scout() for key in "abcd"}
    route = [
        move(10, "ab", across=True),
        move(11, "ab", targeted=True),
        move(12, "cd", across=True),
        move(13, "cd", targeted=True),
        move(14, "abcd"),
    ]
    first, second = recognize(route, units, 30)
    assert first["guess"] == dict(kind="Raid", start=10, end=11, units=list("ab"))
    assert second["guess"] == dict(kind="Raid", start=12, end=13, units=list("cd"))


def test_solo_steering_cannot_mask_the_groups_return_after_a_new_sighting():
    units = {key: scout() for key in "abc"}
    route = [
        move(10, "ab", across=True),
        move(11, "ab", targeted=True),
        move(20, "abc", advancing=False),
        move(35, "a"),
        move(40, "abc", advancing=False, inward=True, incoming=30),
        move(45, "abc", advancing=False, at_home=True),
    ]
    raid, defence = recognize(route, units, 50)
    assert raid["guess"] == dict(kind="Raid", start=10, end=35, units=list("abc"))
    assert [p["join"] for p in raid["participants"]] == [10, 10, 20]
    assert defence["guess"] == dict(kind="Defend economy", start=40, end=45, units=list("abc"))
    earlier, same_defence = recognize(route[:3] + route[4:], units, 50)
    assert earlier["guess"] == raid["guess"] | {"end": 20}
    assert same_defence == defence


def test_only_continuous_travel_connects_an_earlier_home_move_to_the_raid():
    units = {key: scout() for key in "abc"}
    travel = [dict(key="a", since=0, tick=60), dict(key="b", since=30, tick=60)]
    route = [
        move(10, "ab"),
        move(35, "ab"),
        move(65, "abc", across=True, travel=travel),
        move(75, "abc", targeted=True),
    ]
    [raid] = recognize(route, units, 90)
    assert raid["guess"] == dict(kind="Raid", start=35, end=75, units=list("abc"))
    assert [p["join"] for p in raid["participants"]] == [35, 35, 65]
    assert raid["support"] == dict(reason="visible extractor target", frame=75)


def test_a_single_visible_attack_has_no_invented_duration():
    units = {"a": scout(), "b": scout()}
    attack = move(20, "ab", command="ATTACK", advancing=False, targeted=True)
    [raid] = recognize([attack], units, 50)
    assert raid["guess"] == dict(kind="Raid", start=20, end=20, units=["a", "b"])
    assert recognize([move(5, "ab"), attack, move(30, "ab", shift=True)], units, 50) == [raid]


def test_deaths_can_extend_a_run_but_cannot_select_it_for_review():
    route = [move(10, "ab", across=True, deep=True), move(20, "ab", across=True)]
    [survived] = recognize(route, {"a": scout(), "b": scout()}, 50)
    [lost] = recognize(route, {"a": scout(30), "b": scout(40)}, 50)
    assert survived["guess"] == dict(kind="Raid", start=10, end=20, units=["a", "b"])
    assert lost["guess"] == survived["guess"] | {"end": 40}
    assert not recognize([move(10, "ab", across=True)], {"a": scout(30), "b": scout(40)}, 50)


def test_a_deep_waypoint_needs_two_scouts_moving_closer_before_the_route_changes():
    with duckdb.connect() as db:
        db.execute("""
            create table raid_ground as select k as key,true as scout from unnest(['a','b']) u(k);
            create table raid_orders as select gesture_seq,'MOVE' as command,gesture_seq=2 as deep,
                ['a','b'] as members from range(1,3) u(gesture_seq);
            create table issued as
            select key,gesture_seq as seq,gesture_seq,gesture_seq*10 as frame,
                gesture_seq=2 as shift,false as inserted,command,10 as command_id,
                [100.5,0,50] as params from raid_orders cross join raid_ground;
            create table queues as select key,20 as frame,
                [{command:10,params:[20,0,50]},{command:10,params:[101,0,50]}] as queue
                from raid_ground;
            create table tracks as select {key:key,path:[[0,0,50],[30,10,50],[60,20,50]]} as record
                from raid_ground;
        """)
        query = (review.HERE / "raid_routes.sql").read_text()
        assert db.sql(query).fetchall() == [(1, 20, 60)]

        db.execute(
            "insert into issued values ('b',3,3,45,false,false,'UNIT_SET_TARGET',34923,[123])"
        )
        assert db.sql(query).fetchall() == [(1, 20, 60)]
        db.execute("delete from issued where seq=3")

        # Replacement at the second position sample invalidates that sample.
        db.execute("insert into issued values ('b',3,3,60,false,false,'STOP',0,[])")
        assert db.sql(query).fetchall() == []
        db.execute("delete from issued where seq=3")

        # Removing the destination briefly breaks the route even if it returns.
        db.execute("""
            insert into queues select key,55,queue from queues where key='b';
            insert into queues values ('b',45,[]);
        """)
        assert db.sql(query).fetchall() == []
        db.execute("delete from queues where frame>20")

        db.execute("""
            update tracks set record={key:'b',path:[[0,0,50],[30,10,50],[60,10,50]]}
            where record.key='b'
        """)
        assert db.sql(query).fetchall() == []


def test_incoming_scouts_can_cross_midfield_without_leaving_sight():
    with duckdb.connect() as db:
        db.execute("""
            set variable clip_match=42;
            create macro player() as 0;
            create macro last_tick() as 120;
            create macro in_window(t) as t between 0 and last_tick();
            create table sides as select 0 as team,0 as ally_team;
            create table game as select 100 as map_x,100 as map_z;
            create table units as select 42 as match_id,0 as team,0 as x,50 as z,
                0 as from_frame,true as moves;
            create table events(kind varchar,unit_id int,team int,frame int);
            create table types as select 'rover' as unit_def,100 as range,false as extractor;
            create table present as select id as unit_id,id::varchar as key,'rover' as unit_def,
                'scout' as class,0 as from_frame,1 as finished_frame,null::int as until_frame,
                if(id=1,'own','enemy') as side,true as moves from range(1,4) u(id);
            create table tracks as select {key:key,path:if(side='own',
                [[0,0,50],[30,10,50],[60,10,50],[90,30,50]],
                [[0,80,50],[30,40,50],[60,30,50],[90,80,50]])} as record from present;
            create table vision as select {key:key,fromTick:0,toTick:90,sense:'los'} as record
                from present where side='enemy';
            create table packets as select frame as gesture_seq,frame,'MOVE' as command,
                false as shift,[1] as unit_ids,[10,0,50] as params,'COMMAND' as via,
                1 as selection_size,0 as player_slot,false as inserted
                from (values (30),(31),(61),(91)) t(frame);
        """)
        db.execute((review.HERE / "raids.sql").read_text())
        assert db.sql(
            "select incoming,travel[1].since from raid_orders order by frame"
        ).fetchall() == [
            (None, None),
            (30, 0),
            (30, None),
            (30, 60),
        ]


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
                [{key:'7@80','join':0,leave:90}],
                [{key:'7@5','join':31,leave:60}],
                [{key:'7@5','join':32,leave:60}],
                [{key:'7@5','join':31,leave:59}]];
        """)
        assert db.sql((review.HERE / "raid_damage.sql").read_text()).fetchall() == [
            (2,),
            (0,),
            (2,),
            (0,),
            (0,),
        ]


def scout(death=None):
    return dict(scout=True, lost=death is not None, until_frame=death)


def move(frame, members, **changes):
    return (
        dict(
            frame=frame,
            members=list(members),
            route=None,
            command="MOVE",
            shift=False,
            advancing=True,
            inward=False,
            across=False,
            deep=False,
            at_home=False,
            targeted=False,
            travel=[],
            incoming=None,
            last_extractor=None,
        )
        | changes
    )
