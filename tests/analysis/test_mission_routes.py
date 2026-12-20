import duckdb
import pytest

from tools.mission_review import routes


@pytest.fixture
def replay(tmp_path, monkeypatch):
    def read_table(db, path):
        return db.table("saved_" + path.name.split(".")[-2])

    monkeypatch.setattr(routes.review, "read_table", read_table)
    config = {"threads": 1, "memory_limit": "256MB", "temp_directory": str(tmp_path)}
    with duckdb.connect(config=config) as db:
        db.execute("""
            create table games as
                select 42 as match_id,'2026-01-01_test' as replay,100 as until_frame;
            create table saved_game as select [{team:3,gaia:false},{team:4,gaia:true}] as teams,
                [{name:'lab',static:true,build_options:['flea']}] as unit_defs;
            create table types as select 'flea' as unit_def,'scout' as class;
            create table units as from (values
                (42,8,'lab',3,1,5,null),
                (42,7,'flea',3,12,20,40),
                (42,7,'flea',5,40,20,55),
                (43,7,'flea',3,1,20,60)
            ) u(match_id,unit_id,unit_def,team,from_frame,finished_frame,until_frame);
            create table saved_events as select 'created' as kind,12 as frame,7 as unit_id,
                'flea' as unit_def,3 as team,8 as builder;
            create table saved_selections as from (values
                ('2026-01-01_test',1,7,3,[8]),('2026-01-01_test',2,7,2,[7]),
                ('other',3,7,3,[7]),('2026-01-01_test',6,25,3,[7])
            ) s(replay,seq,frame,player,units);
            create table saved_commands as from (values
                ('2026-01-01_test',4,8,3,3,'COMMAND',null,null,'MOVE',10,0,[100,2,300],false),
                ('2026-01-01_test',5,8,3,3,'COMMAND',null,null,'MOVE',10,32,[400,9,500],false),
                ('other',6,15,3,3,'COMMAND',null,null,'STOP',0,0,[],false),
                ('2026-01-01_test',7,26,3,3,'AICOMMANDS',255,[7],'FIGHT',16,16,[23,4,50],false),
                ('2026-01-01_test',8,26,3,3,'COMMAND',null,null,'STOP',0,0,[],false)
            ) c(replay,seq,frame,player,team,via,ai,units,command,command_id,
                options,params,inserted);
            create table saved_army_queues as select 3 as team,7 as unit_id,21 as frame,
                'set' as change,[{command:10,params:[3,0,4]},{command:10,params:[106,2,301]},
                                 {command:10,params:[400,9,505]}] as orders;
        """)
        yield db


def read(db):
    return routes.routes(db, match=42, team=3)


def test_same_frame_shift_keeps_packet_order_and_exit_separate(replay, capsys):
    rows = read(replay)
    routes.show(rows, details=False)
    assert capsys.readouterr().out == (
        "Factory 8@1 | 1 total, 0 no direct order | 8 MOVE(100,300) -> 8 Shift+MOVE(400,500)\n"
    )
    routes.show(rows, details=True)
    detail = capsys.readouterr().out.splitlines()[1]
    assert detail == (
        "  7@12 flea finished 20 | first direct 26 FIGHT[23, 4, 50]"
        " | queue 21 exit [3, 0, 4] | MOVE[106, 2, 301] -> MOVE[400, 9, 505]"
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("delete from saved_army_queues", "no completion queue"),
        ("update saved_army_queues set frame=22", "no completion queue"),
        ("update saved_army_queues set change='head'", "unclear exit"),
        ("update saved_army_queues set orders=orders[2:]", "unresolved factory sequence"),
        ("delete from saved_selections", "no recorded factory destination"),
        ("update saved_commands set frame=20 where seq=5", "factory change at completion"),
        ("update saved_commands set frame=21 where seq=5", "factory change at completion"),
        ("update saved_commands set inserted=true where seq=5", "unresolved factory sequence"),
        ("update units set until_frame=19 where unit_id=8", "no stable factory link"),
        ("update units set until_frame=21 where unit_id=8", "no stable factory link"),
        ("update saved_events set team=5", "no stable factory link"),
        ("update saved_events set builder=9", "no stable factory link"),
        (
            "update saved_game set unit_defs=[{name:'lab',static:true,build_options:['tank']}]",
            "no stable factory link",
        ),
    ],
)
def test_incomplete_or_disputed_evidence_stays_unconfirmed(replay, change, reason):
    replay.execute(change)
    [row] = read(replay)
    assert row[:3] == (reason, None, None)


@pytest.mark.parametrize(
    "orders",
    [
        "orders[:2]",
        "[orders[1],orders[3],orders[2]]",
        "[orders[1],orders[2],{command:16,params:[400,9,505]}]",
        "[orders[1],orders[2],{command:10,params:[400,9]}]",
        "[orders[1],orders[2],{command:10,params:[400,9,507]}]",
        "[orders[1],orders[2],{command:10,params:[400,10,505]}]",
        "[orders[1],orders[2],{command:10,params:[399,9,505]}]",
    ],
)
def test_every_command_and_parameter_must_match_in_order(replay, orders):
    replay.execute(f"update saved_army_queues set orders={orders}")
    [row] = read(replay)
    assert row[0] == "unresolved factory sequence"


@pytest.mark.parametrize("frame", [13, 20, 21])
def test_any_unit_packet_through_observation_blocks_inheritance(replay, frame):
    replay.execute("update saved_commands set frame=?,options=0 where seq=7", [frame])
    [row] = read(replay)
    assert row[0] == "unit order at or before queue snapshot"
    assert row[3]["direct"]["command"] == "STOP"


def test_reused_id_and_new_route_do_not_inherit_earlier_orders(replay):
    replay.execute("""
        update saved_commands set frame=40 where seq>=7;
        insert into units values (42,7,'flea',3,60,75,null);
        insert into saved_events values ('created',60,7,'flea',3,8);
        insert into saved_commands values
            ('2026-01-01_test',9,66,3,3,'AICOMMANDS',255,[8],'MOVE',10,16,[400,9,500],false),
            ('2026-01-01_test',10,80,3,3,'COMMAND',null,null,'STOP',0,0,[],false);
        insert into saved_army_queues select 3,7,75,'set',[orders[1],orders[3]]
            from saved_army_queues;
    """)
    earlier, later = read(replay)
    assert earlier[:3] == (None, "8@1", 5)
    assert later[:3] == (None, "8@1", 9)
    assert [row[3]["key"] for row in (earlier, later)] == ["7@12", "7@60"]
    assert earlier[3]["direct"] is later[3]["direct"] is None
    assert [order["seq"] for order in later[3]["route"]] == [9]


def test_only_exact_patrol_return_is_automatic(replay):
    replay.execute("""
        update saved_commands set command='PATROL',command_id=15 where seq=5;
        update saved_army_queues set orders=[orders[1],orders[2],
            {command:15,params:[106,2,301]},{command:15,params:[400,9,500]}];
    """)
    assert read(replay)[0][0] is None
    replay.execute("""
        update saved_army_queues set orders=[orders[1],orders[2],
            {command:15,params:[105,2,301]},orders[4]];
    """)
    assert read(replay)[0][0] == "unresolved factory sequence"


def test_reused_factory_id_does_not_carry_a_matching_route_forward(replay):
    replay.execute("""
        update units set until_frame=10 where unit_id=8;
        insert into units values (42,8,'lab',3,11,12,null);
    """)
    [row] = read(replay)
    assert row[0] == "no recorded factory destination"


def test_click_during_construction_counts_even_when_the_queue_matches(replay, capsys):
    replay.execute("""
        update saved_selections set frame=13 where seq=6;
        update saved_commands set frame=14,seq=9 where seq=8;
        delete from saved_commands where seq=7;
    """)
    routes.show(read(replay), details=True)
    assert capsys.readouterr().out.splitlines() == [
        "Unconfirmed | unit order at or before queue snapshot | 1",
        "  7@12 flea finished 20 | first direct 14 STOP[]",
    ]


def test_wrong_player_and_unsaved_game_are_distinct_from_no_finishes(replay):
    with pytest.raises(ValueError, match="Unknown validation game 43"):
        routes.routes(replay, match=43, team=3)
    with pytest.raises(ValueError, match="Unknown player 4"):
        routes.routes(replay, match=42, team=4)
    replay.execute("delete from units")
    assert read(replay) == []


def test_standing_route_counts_each_finish_once_until_transfer(replay, capsys):
    replay.execute("""
        insert into units values (42,9,'flea',3,23,30,35),(42,9,'flea',5,35,30,null);
        insert into saved_events values ('created',23,9,'flea',3,8);
        insert into saved_army_queues select 3,9,30,'set',orders from saved_army_queues;
        insert into saved_commands values
            ('2026-01-01_test',9,35,5,5,'AICOMMANDS',255,[9],'MOVE',10,16,[9,0,9],false);
    """)
    routes.show(read(replay), details=True)
    header, first, second = capsys.readouterr().out.splitlines()
    assert header.startswith("Factory 8@1 | 2 total, 1 no direct order |")
    assert "7@12 flea finished 20 | first direct 26 FIGHT" in first
    assert "9@23 flea finished 30 | first direct none" in second


def test_other_team_cannot_confirm_or_disguise_a_disputed_queue(replay):
    replay.execute("update saved_army_queues set team=5")
    assert read(replay)[0][0] == "disputed completion queue"
    replay.execute(
        "insert into saved_army_queues select 3,7,21,'set',orders from saved_army_queues"
    )
    assert read(replay)[0][0] == "disputed completion queue"


def test_foreign_packet_blocks_inheritance_without_counting_as_our_order(replay):
    replay.execute("update saved_commands set team=5,frame=18 where seq=7")
    [row] = read(replay)
    assert row[0] == "unit order at or before queue snapshot"
    assert row[3]["direct"]["command"] == "STOP"


def test_patrol_return_before_another_waypoint_is_still_automatic(replay):
    replay.execute("""
        update saved_commands set command='PATROL',command_id=15 where seq=5;
        insert into saved_commands values
            ('2026-01-01_test',9,10,3,3,'AICOMMANDS',255,[8],'MOVE',10,48,[50,0,90],false);
        update saved_army_queues set orders=[orders[1],orders[2],
            {command:15,params:[106,2,301]},{command:15,params:[400,9,500]},
            {command:10,params:[51,0,95]}];
    """)
    [row] = read(replay)
    assert row[:3] == (None, "8@1", 9)
    assert [point["id"] for point in row[3]["route"]] == [10, 15, 10]


@pytest.mark.parametrize(("params", "reason"), [("[3,4,5]", None), ("[3]", "unit target only")])
def test_attack_at_a_place_differs_from_attack_on_a_unit(replay, params, reason):
    replay.execute(f"""
        delete from saved_commands where seq=5;
        update saved_commands set command='ATTACK',command_id=20,params={params} where seq=4;
        update saved_army_queues set orders=[orders[1],{{command:20,params:{params}}}];
    """)
    assert read(replay)[0][0] == reason


def test_reissuing_identical_waypoints_starts_a_new_sequence(replay):
    replay.execute("""
        insert into units values (42,9,'flea',3,23,30,null);
        insert into saved_events values ('created',23,9,'flea',3,8);
        insert into saved_army_queues select 3,9,30,'set',orders from saved_army_queues;
        insert into saved_commands select * replace (seq+5 as seq,27 as frame,
            'AICOMMANDS' as via,255 as ai,[8] as units,options+16 as options)
            from saved_commands where seq in (4,5);
    """)
    earlier, later = read(replay)
    assert earlier[:3] == (None, "8@1", 5)
    assert later[:3] == (None, "8@1", 10)
