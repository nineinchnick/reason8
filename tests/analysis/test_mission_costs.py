import duckdb
import pytest

from tools.mission_review import costs

RAID = dict(kind="Raid", start=31, end=85, units=["1@0", "2@0"])


@pytest.fixture
def replay(monkeypatch, tmp_path):
    with duckdb.connect(
        config={"threads": 1, "memory_limit": "256MB", "temp_directory": str(tmp_path)}
    ) as db:
        # Stand in for the viewer's clip tables and the three replay files.
        monkeypatch.setattr(costs.review, "read_clip", lambda db, window: None)
        db.execute("""
            create macro player() as 8;
            create table game as select 'test' as replay, 120 as last_frame,
                false as complete, 'frame_end' as sampled, 30 as damage_frames,
                'last_attacker' as attackers;
            set variable clip_match=42;
            set variable clip_start=20;
            create table sides as from (values (8,0),(5,1)) s(team,ally_team);
            create table types as from (values ('tank',26),('plant',2600)) t(unit_def,metal);
            create table units as from (values
                (42,1,'tank',8,0,10,73),
                (42,2,'tank',8,0,10,null),
                (42,3,'tank',8,0,10,null),
                (42,4,'plant',5,0,15,85)
            ) p(match_id,unit_id,unit_def,team,from_frame,finished_frame,until_frame);
            create view present as
            select u.*,concat(unit_id,'@',from_frame) as key,
                if(team=player(),'own','enemy') as side,t.metal
            from units u join types t using(unit_def)
            where until_frame is null or until_frame>getvariable('clip_start');
            create table events as from (values
                ('destroyed',73,1,'tank',8,5,4,50,false,true),
                ('destroyed',85,4,'plant',5,8,2,42,false,true)
            ) e(kind,frame,unit_id,unit_def,team,by_team,attacker,weapon_def,reclaimed,built);
            insert into events(kind,frame,unit_id) select 'created',0,unit_id from present;
            create table unit_damage as from (values
                (90,4,'plant',5,1,8,'tank',1,20),
                (90,4,'plant',5,2,8,'tank',1,30)
            ) d(frame,unit_id,unit_def,team,attacker,attacker_team,attacker_def,hits,damage);
            create table orders as select {frame:f,step:f,units:[k]} as record
                from (values (30,'1@0'),(31,'1@0'),(40,'3@0'),(85,'2@0'),(86,'2@0')) t(f,k);
        """)
        yield db


def read(db, *missions, number=1, state="locked"):
    saved = dict(
        windows=[dict(match=42, team=8, start=20, end=85, sample="selected")],
        reviews=[dict(state=state, missions=list(missions))],
    )
    return costs.report(db, saved, clip=1, mission=number)


def test_destruction_inside_last_sample_keeps_a_known_source(replay):
    result = read(replay, RAID)
    assert result["at_clip_end"] and not result["at_clip_start"]
    assert not result["complete"]
    assert [o["frame"] for o in result["orders"]] == [31, 85]
    assert [p["key"] for p in result["participants"]] == ["1@0", "2@0"]
    assert result["metal"] == dict(
        own=26, named_finishes=2600, participants_only=2600, shared=0, uncertain=0
    )
    own, enemy = result["deaths"]
    assert (own["key"], own["frame"]) == ("1@0", 73)
    assert (enemy["frame"], enemy["attacker"]) == (85, 2)
    assert enemy["reports"][0]["reason"] == "participant died in sample"


@pytest.mark.parametrize("number", [1, 2])
def test_overlapping_claims_are_visible_but_neither_mission_counts_the_death(replay, number):
    result = read(replay, RAID, RAID | dict(start=65), number=number)
    assert not any(result["metal"].values())
    assert [(d["category"], d["missions"]) for d in result["deaths"]] == [
        ("overlap", [1, 2]),
        ("overlap", [1, 2]),
    ]


def test_a_transfer_is_neither_a_loss_nor_a_terminal_shot(replay):
    replay.execute("delete from events where frame=73")
    result = read(replay, RAID)
    assert result["metal"]["own"] == 0
    assert result["metal"]["uncertain"] == 2600
    assert result["deaths"][0]["reports"][0]["reason"] == "ownership change"


@pytest.mark.parametrize(
    ("change", "category"),
    [
        ("update unit_damage set attacker=3 where attacker=1", "shared"),
        ("update unit_damage set attacker=-1 where attacker=1", "uncertain"),
        ("insert into unit_damage values (30,4,'plant',6,1,8,'tank',1,1)", "uncertain"),
        ("delete from unit_damage where attacker=2", "uncertain"),
        ("delete from unit_damage", "uncertain"),
        ("insert into unit_damage values (30,4,'plant',5,1,8,'tank',1,1)", "uncertain"),
        ("update unit_damage set frame=120 where attacker=1", "uncertain"),
        ("insert into events(kind,frame,unit_id) values ('created',80,1)", "uncertain"),
        ("insert into events(kind,frame,unit_id) values ('created',88,4)", "uncertain"),
    ],
)
def test_all_positive_damage_must_agree_with_the_finish(replay, change, category):
    replay.execute(change)
    metal = read(replay, RAID)["metal"]
    assert metal["named_finishes"] == metal[category] == 2600
    assert metal["participants_only"] == 0


def test_unlocked_reviews_cannot_show_losses(replay):
    with pytest.raises(ValueError, match="No locked mission"):
        read(replay, RAID, state="blind")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("delete from units where unit_id=4", "missing victim history"),
        ("update units set until_frame=85 where unit_id=2", "killer boundary"),
        ("update events set reclaimed=true where unit_id=4", "reclaimed"),
    ],
)
def test_excluded_deaths_still_show_the_event_and_reason(replay, change, reason):
    replay.execute(change)
    result = read(replay, RAID)
    assert result["metal"]["named_finishes"] == 0
    assert result["deaths"][-1]["category"] == reason


def test_unknown_participant_cannot_silently_disappear(replay):
    with pytest.raises(duckdb.InvalidInputException, match="wrong ownership interval: 1@10"):
        read(replay, RAID | dict(units=["1@10"]))


def test_an_attacker_dead_before_the_sample_cannot_confirm_it(replay):
    replay.execute("""
        update events set frame=59 where frame=73;
        update units set until_frame=59 where unit_id=1;
    """)
    result = read(replay, RAID)
    assert result["metal"]["uncertain"] == 2600
    assert result["deaths"][-1]["reports"][0]["reason"] == "source history"


def test_mismatched_ownership_end_keeps_the_unpriced_death(replay):
    replay.execute("update units set until_frame=74 where unit_id=1")
    result = read(replay, RAID)
    assert result["metal"]["own"] == 0
    death = result["deaths"][0]
    assert (death["frame"], death["unit_id"], death["category"]) == (
        73,
        1,
        "missing victim history",
    )


def test_enemy_destroyed_at_clip_start_can_still_be_priced(replay):
    replay.execute("""
        update units set until_frame=20 where unit_id=4;
        update events set frame=20 where frame=85;
        update unit_damage set frame=30;
    """)
    result = read(replay, RAID | dict(start=20))
    assert result["metal"]["named_finishes"] == result["metal"]["uncertain"] == 2600
    assert result["deaths"][0]["key"] == "4@0"


def test_reuse_after_the_sample_does_not_change_earlier_credit(replay):
    replay.execute("""
        insert into events(kind,frame,unit_id) values ('created',95,1),('created',95,4);
        insert into unit_damage values (120,4,'plant',5,3,8,'tank',1,20);
    """)
    result = read(replay, RAID)
    assert result["metal"]["participants_only"] == 2600
    assert len(result["deaths"][-1]["reports"]) == 2


def test_price_basis_identifies_the_unit_table(replay):
    assert "newest available unit definition" in read(replay, RAID)["price_basis"]


def test_scout_orders_use_finished_scouts_and_sight_from_before_the_order(tmp_path):
    with duckdb.connect(config={"threads": 1, "temp_directory": str(tmp_path)}) as db:
        db.execute("""
            create macro first_tick() as 20;
            create table present as from (values
                ('1@0',1,'scout','own',true,0,10,90,100,100),
                ('2@0',2,'scout','own',true,0,36,90,110,110),
                ('3@0',3,'tank','own',true,0,10,90,120,120),
                ('4@0',4,'tower','enemy',false,0,10,90,200,200),
                ('5@0',5,'tower','enemy',false,0,10,90,210,210),
                ('6@0',6,'tank','enemy',true,0,10,90,220,220)
            ) p(key,unit_id,unit_def,side,moves,from_frame,finished_frame,until_frame,x,z);
            create table types as from (values
                ('scout','scout',true,30,false),('tower','defence',false,200,false),
                ('tank','assault',true,100,false)
            ) t(unit_def,class,moves,range,extractor);
            create table vision as select {key:k,fromTick:f,toTick:90,sense:s} as record
                from (values ('4@0',35,'los'),('5@0',21,'radar'),('6@0',35,'los')) a(k,f,s);
            create table tracks as select
                {key:k,path:p} as record from (values
                ('1@0',[[30,100,100],[35,105,110],[36,110,120]]),
                ('6@0',[[34,220,220],[36,225,230]])
            ) a(k,p);
            create table orders as select {frame:f,step:i,units:u,target:t,queued:q} as record
                from (values
                    (20,1,['1@0'],null,false),
                    (33,2,['1@0','3@0'],null,false),
                    (34,3,['1@0','2@0'],null,false),
                    (35,4,['1@0'],4,false),
                    (36,5,['1@0'],4,true),
                    (37,6,['1@0','2@0'],null,true),
                    (38,7,['2@0'],null,true)
                ) o(f,i,u,t,q);
        """)
        rows = costs.read_scout_orders(db, dict(start=20, end=45, units=["1@0"]))

    before, during, later = rows
    assert [row["issued"]["step"] for row in rows] == [4, 5, 6]
    assert before["before_frame"] == 34
    assert before["finished_ground_scouts"] == [
        dict(key="1@0", unit_def="scout", position_frame=30, x=100, z=100)
    ]
    assert before["visible_buildings"] == []
    assert before["enemy_target_in_los"] is False
    assert during["enemy_target_in_los"] is True
    assert during["issued"]["queued"]
    assert during["finished_ground_scouts"][0]["position_frame"] == 35
    assert [building["key"] for building in during["visible_buildings"]] == ["4@0"]
    assert during["visible_armed_mobile"][0]["position_frame"] is None
    assert later["visible_armed_mobile"][0]["position_frame"] == 36
    assert later["enemy_target_in_los"] is None
    assert [scout["key"] for scout in later["finished_ground_scouts"]] == ["1@0", "2@0"]
