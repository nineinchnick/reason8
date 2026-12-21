import duckdb
import pytest

from reason8.game.unitdefs import UnitDef
from tools.mission_review import recon_outcomes

MISSION = dict(start=31, end=90, units=["1@0", "2@0"])


@pytest.fixture
def replay(monkeypatch, tmp_path):
    units = [
        UnitDef("wind", {"windgenerator": 20}),
        UnitDef("mex", {"extractsmetal": 0.001}),
        UnitDef("solar", {"customparams": {"unitgroup": "energy"}}),
        UnitDef("aa", {"customparams": {"unitgroup": "aa"}}),
        UnitDef("anti", {"customparams": {"unitgroup": "antinuke"}}),
        UnitDef(
            "factory", {"builder": True, "buildoptions": ["tank"], "customparams": {"techlevel": 2}}
        ),
        UnitDef("commander", {"speed": 30, "customparams": {"techlevel": 2, "iscommander": True}}),
        UnitDef("tank", {"speed": 40, "customparams": {"techlevel": "2"}}),
        UnitDef("bot", {"speed": 30, "customparams": {"techlevel": 3}}),
    ]
    monkeypatch.setattr(
        recon_outcomes, "game_unit_defs", lambda directory, version: {u.name: u for u in units}
    )
    with duckdb.connect(
        config={"threads": 1, "memory_limit": "256MB", "temp_directory": str(tmp_path)}
    ) as db:
        db.execute("""
            create macro player() as 8;
            create table game as
            select 'frame_end' as sampled,30 as damage_frames,'last_attacker' as attackers;
            create table sides as from (values (8,0),(7,0),(5,1)) s(team,ally_team);
            create table history as select *,concat(unit_id,'@',from_frame) as key from (values
                (1,'scout','own',0,90),(2,'scout','own',0,75),(1,'scout','own',95,null),
                (3,'aa','enemy',0,32),(3,'aa','enemy',32,null),
                (4,'anti','enemy',0,20),(4,'anti','enemy',40,null),
                (5,'factory','enemy',0,null),(6,'tank','enemy',0,null),
                (7,'bot','enemy',0,null),(8,'commander','enemy',0,null),
                (9,'bot','enemy',0,null),(10,'unknown','enemy',0,null)
            ) h(unit_id,unit_def,side,from_frame,until_frame);
            create table events as from (values
                ('destroyed',90,1,'scout',8),('given',75,2,'scout',7),
                ('created',0,3,'aa',5),('created',0,4,'anti',5),('created',40,4,'anti',5)
            ) e(kind,frame,unit_id,unit_def,team);
            create table issued as from (values
                (30,1,'1@0'),(31,2,'1@0'),(31,2,'2@0'),(31,3,'1@0'),(90,4,'1@0'),
                (40,5,'99@0'),(96,6,'1@95')
            ) i(frame,gesture_seq,key);
            create table unit_damage as select 11 as unit_id,* from (values
                (30,1,'scout',8,5,'wind',99),(60,1,'scout',8,5,'wind',12),
                (60,2,'scout',8,5,'mex',14),(60,1,'scout',8,5,'solar',9),
                (60,1,'scout',8,7,'wind',99),(60,1,'scout',8,5,'unknown',3),
                (60,3,'aa',5,5,'mex',99),(90,2,'scout',8,5,'mex',99),
                (120,1,'scout',8,5,'wind',99)
            ) d(frame,attacker,attacker_def,attacker_team,team,unit_def,damage);
            alter table history add column x int default 500;
            alter table history add column z int default 0;
            alter table history add column moves boolean default false;
            alter table history add column finished_frame int default 0;
            update history set moves=true where unit_def='tank';
            create table types as
            select 'scout' as unit_def,'scout' as class,600 as sight,10 as range;
            create table tracks as select {key:k,path:[[60,x,0]]} as record
                from (values ('1@0',0),('2@0',0),('6@0',800)) t(k,x);
            create table contacts as
            select {key:k,fromTick:f,toTick:130,sense:s} as record from (values
                ('3@0',15,'los'),('3@32',45,'los'),('4@0',12,'los'),('4@40',50,'los'),
                ('5@0',31,'los'),('6@0',10,'radar'),('6@0',60,'los'),('6@0',80,'los'),
                ('7@0',30,'los'),('8@0',40,'los'),('9@0',90,'los'),('10@0',80,'radar')
            ) c(k,f,s);
        """)
        yield db


def test_overlapping_windows_keep_personal_costs_separate_from_team_discoveries(replay):
    late = dict(start=32, end=120, units=["1@0"])
    later, full = recon_outcomes.measure(replay, [late, MISSION], version="test")
    assert full == dict(
        personal_orders=3,
        participant_deaths=1,
        economy_damage=35,
        wind_damage=12,
        extractor_damage=14,
        unclassified_damage=3,
        team_new_enemies=5,
        team_new_positions_checked=4,
        team_new_in_scout_range=3,
        team_new_unknown=0,
        team_new_aa=0,
        team_new_antinukes=1,
        team_new_factories=1,
        team_first_mobile_t2_frame=60,
        team_first_mobile_t3_frame=None,
    )
    assert later["personal_orders"] == 1
    assert later["economy_damage"] == 0
    assert later["team_new_enemies"] == 4


def test_no_repeat_tech_alert_after_first_contact(replay):
    early, late = recon_outcomes.measure(
        replay, [dict(MISSION, start=1, end=30), dict(MISSION, start=61)], version="test"
    )
    assert early["team_new_aa"] == 1
    assert early["team_first_mobile_t3_frame"] == 30
    assert late["team_first_mobile_t2_frame"] is None
    assert late["team_first_mobile_t3_frame"] is None
    assert late["team_new_enemies"] == 1


def test_wrong_owner_fails_instead_of_reporting_no_orders(replay):
    with pytest.raises(duckdb.InvalidInputException, match="wrong ownership interval"):
        recon_outcomes.measure(replay, [dict(MISSION, units=["3@0"])], version="test")


def test_ambiguous_victim_and_partial_damage_reports_stay_out(replay):
    replay.execute("""
        update unit_damage set unit_id=4 where unit_def='wind';
        update unit_damage set frame=55 where unit_def='mex';
    """)
    [result] = recon_outcomes.measure(replay, [MISSION], version="test")
    assert result["economy_damage"] == 9


def test_a_contact_gone_before_the_first_sample_cannot_be_credited_to_a_scout(replay):
    replay.execute("""
        update contacts set record={key:'5@0',fromTick:31,toTick:59,sense:'los'}
        where record.key='5@0'
    """)
    [result] = recon_outcomes.measure(replay, [MISSION], version="test")
    assert result["team_new_factories"] == 1
    assert result["team_new_positions_checked"] == 3
    assert result["team_new_in_scout_range"] == 2
