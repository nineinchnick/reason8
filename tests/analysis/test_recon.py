import duckdb
import pytest

from tools.mission_review import recon


@pytest.fixture
def opening():
    with duckdb.connect() as db:
        db.execute("""
            create macro last_tick() as 300;
            create macro in_window(t) as t between 0 and last_tick();
            create table raid_direction as select 500 as cx,500 as dx,0 as dz;
            create macro progress(d,x,z) as (x-d.cx)/500;
            create table types as select 'rover' as unit_def,60 as sight;
            create table raid_ground as select k as key,'rover' as unit_def,true as scout,
                0 as finished_frame,null::int as until_frame from unnest(['a','b','c']) u(k);
            create table tracks as select {key:k,path:[[30,470,z],[60,520,z],[90,580,z],
                [120,490,z],[150,440,z],[180,400,z]]} as record
                from (values ('a',40),('b',120),('c',360)) t(k,z);
            create table raid_waypoints(key varchar,gesture_seq int,tick int);
            create table raid_orders(
                frame int,gesture_seq int,command varchar,shift boolean,members varchar[],
                advancing boolean,across boolean,deep boolean,inward boolean,
                travel struct(key varchar,since int,tick int)[] default [],
                targeted boolean default false
            );
            insert into raid_orders values
                (10,1,'MOVE',false,['a'],true,true,true,false,default,false),
                (15,2,'MOVE',false,['b'],true,true,true,false,default,false),
                (15,3,'MOVE',false,['c'],true,true,true,false,default,false),
                (100,4,'MOVE',false,['a','b'],false,false,false,true,default,false);
        """)
        yield db


def test_separate_orders_can_form_one_trip_but_another_lane_stays_separate(opening):
    first, other = recon.recognize(opening)["deep"]
    assert first["units"] == ["a", "b"]
    assert first["start"] == 10
    assert first["end"] == 120
    assert other["units"] == ["c"]
    assert other["end"] == 300
    assert first["routes"][0]["furthest"] == pytest.approx(0.16)


def test_holding_the_front_does_not_make_an_earlier_raid(opening):
    opening.execute("""
        update raid_orders set deep=false;
        insert into raid_orders values
            (160,5,'MOVE',false,['a'],true,true,true,false,default,false),
            (200,6,'GUARD',false,['a'],false,null,null,null,default,false),
            (220,7,'MOVE',false,['a','b'],true,true,false,false,default,false);
    """)
    report = recon.recognize(opening)
    [trip] = report["deep"]
    assert trip["units"] == ["a"]
    assert (trip["start"], trip["end"]) == (160, 200)
    assert report["front"][0] == dict(key="a", first_tick=30, last_tick=150)


def test_queued_route_requires_individual_evidence_and_no_target_or_kill(opening):
    opening.execute("""
        update raid_orders set shift=true where deep;
        insert into raid_waypoints values ('b',2,90);
    """)
    [trip] = recon.recognize(opening)["deep"]
    assert trip["units"] == ["b"]
    assert trip["start"] == 15
    assert trip["routes"][0]["evidence"] == 90
    opening.execute("delete from raid_waypoints")
    assert recon.recognize(opening)["deep"] == []


def test_a_second_push_after_return_starts_a_new_trip(opening):
    opening.execute("""
        delete from raid_orders where gesture_seq in (2,3);
        insert into raid_orders values
            (160,5,'MOVE',false,['a'],true,true,true,false,default,false);
    """)
    first, second = recon.recognize(opening)["deep"]
    assert (first["start"], first["end"]) == (10, 120)
    assert (second["start"], second["end"]) == (160, 300)


def test_corrected_click_needs_another_deep_order_or_a_position_sample(opening):
    opening.execute("""
        delete from raid_orders where gesture_seq<>1;
        insert into raid_orders values
            (20,3,'MOVE',false,['a'],true,true,false,false,default,false);
    """)
    assert recon.recognize(opening)["deep"] == []

    opening.execute("""
        insert into raid_orders values
            (15,2,'MOVE',false,['a'],true,true,true,false,default,false);
    """)
    [trip] = recon.recognize(opening)["deep"]
    assert trip["routes"][0]["evidence"] == 15

    opening.execute("""
        delete from raid_orders where gesture_seq=2;
        update raid_orders set command='UNIT_SET_TARGET',advancing=false,across=null
        where gesture_seq=3;
    """)
    [trip] = recon.recognize(opening)["deep"]
    assert trip["routes"][0]["evidence"] == 30


def test_visible_extractor_can_confirm_an_advance_but_cannot_start_one(opening):
    opening.execute("""
        delete from raid_orders;
        insert into raid_orders values
            (10,1,'MOVE',false,['a','b'],true,true,false,false,default,false),
            (20,2,'UNIT_SET_TARGET',false,['a','c'],false,null,null,null,default,true),
            (25,3,'ATTACK',true,['b'],false,null,null,null,default,true);
    """)
    [trip] = recon.recognize(opening)["deep"]
    assert trip["units"] == ["a", "b"]
    [route] = trip["routes"]
    assert (route["key"], route["evidence"]) == ("a", 20)

    opening.execute("update raid_orders set targeted=false")
    assert recon.recognize(opening)["deep"] == []


def test_tanks_can_continue_only_the_advance_they_shared_with_a_scout(opening):
    opening.execute("""
        update raid_ground set scout=false where key<>'a';
        update raid_ground set until_frame=50 where key='a';
        delete from raid_orders;
        insert into raid_orders values
            (10,1,'MOVE',false,['b','c'],true,true,true,false,default,false),
            (40,2,'MOVE',false,['a','b'],true,true,false,false,default,false),
            (55,3,'MOVE',false,['b'],true,true,true,false,default,false),
            (70,4,'MOVE',false,['c'],true,true,true,false,default,false);
    """)
    [trip] = recon.recognize(opening)["deep"]
    assert trip["units"] == ["a", "b"]
    assert trip["start"] == 40
    assert trip["routes"][0]["evidence"] == 60

    opening.execute("""
        insert into raid_orders values
            (52,5,'MOVE',false,['b'],false,false,false,true,default,false);
    """)
    assert recon.recognize(opening)["deep"] == []
