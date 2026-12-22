import duckdb
import pytest

from reason8.army.officer_data import SQL


@pytest.fixture
def database():
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("""
            set variable horizon=120;
            create table lives(unit_id int,team int,born int,until_frame int,fighter bool,ai bool);
            insert into lives values
                (1,1,1,65,true,false),(1,2,65,120,true,false),(2,1,1,120,true,false),
                (3,1,1,120,false,false);
            create table army as
            select unit_id,born,frame from lives cross join (values (30),(60),(90)) t(frame)
            where born<=frame and frame<until_frame and fighter;
            create table packets(seq int,gesture int,team int,unit_id int,frame int,command varchar,
                shift bool,tx float,tz float);
            insert into packets values
                (10,10,1,1,25,'MOVE',false,100,10),
                (11,10,1,2,25,'MOVE',false,200,20),
                (12,12,1,3,26,'MOVE',false,999,999),
                (13,13,1,2,32,'MOVE',true,201,21),
                (14,14,1,1,32,'FIGHT',false,101,11),
                (15,15,1,1,33,'MOVE',false,102,12),
                (16,16,1,1,66,'MOVE',false,999,999),
                (17,17,2,1,70,'MOVE',false,300,30);
        """)
        db.execute((SQL / "tasks.sql").read_text())
        yield db


def test_ordered_followups_keep_the_prior_formation_and_selection(database):
    assert database.sql("""
        select gesture,unit_id,gx,gz,selected,tx,shift from decisions
        where task=10 and frame=30 order by gesture,unit_id
    """).fetchall() == [
        (13, 1, 150, 15, False, None, True),
        (13, 2, 150, 15, True, 201, True),
        (14, 1, 150, 15, True, 101, False),
        (14, 2, 150, 15, False, None, False),
    ]
    assert database.sql("select task,gesture,gx,tx from decisions where gesture=15").fetchall() == [
        (14, 15, 101, 102)
    ]


def test_recycled_ids_never_inherit_previous_orders(database):
    assert database.sql(
        "select task,born,gx,gesture from decisions where unit_id=1 and frame=90"
    ).fetchall() == [(17, 65, 300, None)]
    assert database.sql(
        "select task,gesture from decisions where unit_id=2 and frame=90"
    ).fetchall() == [(10, None)]
    assert database.sql("select count(*) from tasks where task in (12,13,16)").fetchall() == [(0,)]


def test_future_replacement_does_not_change_earlier_decisions(database):
    earlier = database.sql("from decisions where frame=30 order by task,gesture,unit_id").fetchall()
    database.execute("insert into packets values (18,18,1,2,89,'MOVE',false,0,0)")
    database.execute((SQL / "tasks.sql").read_text())
    assert (
        database.sql("from decisions where frame=30 order by task,gesture,unit_id").fetchall()
        == earlier
    )


def test_visibility_never_exposes_radar_type_or_refreshes_a_lost_contact():
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("""
            set variable horizon=120;
            create table header as select
                [{'team':1,'ally_team':1,'gaia':false,'ai':false},
                 {'team':2,'ally_team':2,'gaia':false,'ai':false}] as teams,
                [{'name':'medic','build_power':20,'can_repair':true}] as unit_defs;
            create table kinds as select 'tank' unit_def,'assault' as class,200 metal,80 speed,
                400 as "range",false extractor,true moves;
            create table events as select 1 as unit_id,2 as team,0 as frame,'finished' as kind,
                'tank' unit_def,100 as x,120 as z,0 file_row_number;
            create table positions as select 1 unit_id,frame,frame*20 as x,120 as z,100 health_pct
                from (values (30),(60),(90)) t(frame);
            create table units as select *,100 build_pct from positions limit 0;
            create table unit_damage(team int,frame int,unit_def varchar,damage float);
            create table visibility(unit_id int,ally_team int,sense varchar,entered bool,
                x int,z int,frame int,file_row_number int);
            insert into visibility values (1,1,'radar',true,20,20,10,1),
                (1,1,'los',true,1100,120,55,2),(1,1,'los',false,1300,120,65,3);
        """)
        db.execute((SQL / "state.sql").read_text())
        assert db.sql("select frame,tile,hostile,reach from threats").fetchall() == [
            (60, 1, 200, 400)
        ]
        assert db.sql("select tile,seen,radar from history order by tile").fetchall() == [
            (0, None, 10),
            (1, 55, None),
        ]


def test_terrain_does_not_connect_repair_across_water_or_duplicate_a_transfer(tmp_path):
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("""
            set variable rows=1;
            set variable columns=3;
            create table terrain as
            from (values (0,1.0,1),(1,0.0,0),(2,1.0,2)) t(idx,ground,region);
        """)
        db.sql("""
            select 1 unit_id,30 born,10 x,10 z,300 rx,10 rz,62 action_frame
            union all select 2,30,10,10,20,10,62
            union all select 3,30,10,10,null,null,null
        """).write_parquet(str(tmp_path / "sample"))
        db.sql("""
            from (values (1,30,30),(1,30,61),(2,30,62),(3,30,90)) t(unit_id,born,until_frame)
        """).write_parquet(str(tmp_path / "ownership"))
        for name in ("sample", "ownership"):
            db.execute(f"set variable {name}=?", [str(tmp_path / name)])
        rows = db.sql((SQL / "routes.sql").read_text())
        assert rows.project("unit_id,available,connected,route").fetchall() == [
            (1, False, False, 0),
            (2, True, True, 1),
            (3, True, False, 1),
        ]
