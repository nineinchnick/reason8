import base64
import gzip
import json
import subprocess
from pathlib import Path

import duckdb
import pytest

from reason8 import paths
from tools.mission_review import __main__ as review


@pytest.fixture
def shared_cache(tmp_path, monkeypatch):
    checkout = tmp_path / "linked"
    checkout.mkdir()
    (checkout / ".git").touch()
    monkeypatch.setattr(paths, "REPO_ROOT", checkout)
    monkeypatch.setattr(review, "REPO_ROOT", checkout)
    monkeypatch.setenv("REASON8_DATA_DIR", "")
    main = tmp_path / "main checkout"
    cache = main / "data"
    games = cache / "datasets" / review.army.NAME / "games.parquet"
    games.parent.mkdir(parents=True)
    games.touch()

    def list_worktrees(command, **kwargs):
        output = f"worktree {main}\0HEAD abc\0\0worktree {checkout}\0"
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", list_worktrees)
    return cache


def test_linked_checkout_reads_all_inputs_from_the_main_cache(shared_cache):
    review.use_shared_cache()
    assert review.data_dir() == shared_cache
    assert review.army.dataset_dir().is_relative_to(shared_cache)
    assert review.policy.dataset_dir().is_relative_to(shared_cache)


def test_partial_local_dataset_does_not_mix_with_shared_tables(shared_cache):
    local = review.army.dataset_dir()
    local.mkdir(parents=True)
    review.use_shared_cache()
    assert review.army.dataset_dir() == local


def test_missing_explicit_cache_reports_the_table_instead_of_switching(shared_cache, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(shared_cache.parent / "custom"))
    review.use_shared_cache()
    with (
        duckdb.connect() as db,
        pytest.raises(SystemExit, match="custom/.*games.parquet.*REASON8_DATA_DIR"),
    ):
        review.register(db)


def test_blind_sampling_is_repeatable_without_looking_for_orders():
    games = [(11, 12_345), (22, 1_800), (33, 1_799)]
    windows = review.sample(games, count=2, seconds=60, seed=9)
    assert windows == review.sample(games, count=2, seconds=60, seed=9)
    assert {w.match for w in windows} == {11, 22}
    for window in windows:
        assert window.sample == "random"
        assert window.end - window.start == 1800
        assert 0 <= window.start < window.end <= dict(games)[window.match]


def test_predictions_must_refer_to_own_units_alive_during_the_mission():
    clip = dict(
        match=42,
        team=1,
        start=30,
        end=90,
        roster=[
            dict(key="7@0", team=1, born=0, gone=45),
            dict(key="7@45", team=2, born=45, gone=91),
            dict(key="9@50", team=1, born=50, gone=91),
        ],
    )
    guess = dict(match=42, team=1, start=40, end=40, units=["7@0"], kind="Raid")
    review.replace_predictions([clip], [guess])
    assert clip["guesses"] == [dict(start=40, end=40, units=["7@0"], kind="Raid")]
    for invalid in [
        dict(team=2),
        dict(units=["7@45"]),
        dict(units=["9@50"]),
        dict(start=45, end=45),
        dict(units=[]),
        dict(start=50),
        dict(end=91),
    ]:
        with pytest.raises(ValueError, match="Invalid mission prediction"):
            review.replace_predictions([clip], [guess | invalid])


def test_sight_and_orders_follow_ownership_across_a_transfer():
    with duckdb.connect() as db:
        db.execute("""
            set variable clip_match=42;
            set variable clip_team=0;
            set variable clip_start=30;
            set variable clip_end=90;
            create table game as select [{'team':0,'ally_team':0,'gaia':false},
                {'team':1,'ally_team':1,'gaia':false}] as teams;
            create table units as from (values
                (42,7,0,'plane',1,2,true,0,10,60),
                (42,7,1,'plane',1,2,true,60,10,null)
            ) u(match_id,unit_id,team,unit_def,x,z,moves,from_frame,finished_frame,until_frame);
            create table types as select 'plane' as unit_def,'air' as class,'bomber' as detail,
                100 as metal,false as extractor;
            create table sight as select 42 as match_id,7 as unit_id,0 as ally_team,
                'radar' as sense,61 as from_frame,70 as until_frame;
            create table steps as select 42 as match_id, 0 as player_slot,
                frame, frame as step_index, 0 as group_id, 'enemy' as target_side,
                'ATTACK' as command, null as target_unit,
                null as target_def, 20 as point_x, 30 as point_z, false as shift,
                [7] as unit_ids, origin from (values (29,'clicked'),(40,'clicked'),
                (41,'widget'),(60,'clicked')) t(frame,origin);
            create table positions(match_id int,unit_id int,frame int,x int,z int);
            create table places as from positions;
            create table unit_damage(frame int,attacker int,unit_id int,damage float,
                paralysis float,attacker_def varchar,unit_def varchar,team int,attacker_team int);
            create table events(frame int,unit_id int,unit_def varchar,attacker int,
                kind varchar,team int,by_team int);
            create table work(match_id int,unit_id int,frame int,task varchar,target_feature int);
            create table features(match_id int,feature_id int,feature_def varchar,
                created_frame int,destroyed_frame int,x int,z int);
        """)
        db.execute((review.HERE / "clip.sql").read_text())
        db.execute((review.HERE / "guesses.sql").read_text())
        assert db.sql("select record.key from vision").fetchall() == [("7@60",)]
        assert db.sql("select record.frame,record.units from orders").fetchall() == [(40, ["7@0"])]
        assert db.sql("select record.kind from guesses").fetchall() == [("Bombing",)]


def test_export_embeds_data_without_executing_review_text(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(review, "relief", lambda _: None)
    output = tmp_path / "review.html"
    clips = [dict(map="Example", guesses=[{"kind": "</script><script>bad()</script>"}])]
    review.write_review(output, clips)
    text = output.read_text()
    assert "bad()" not in text
    encoded = text.split('type="application/octet-stream">')[1].split("</script>")[0]
    assert json.loads(gzip.decompress(base64.b64decode(encoded)))["clips"] == clips


def test_review_shows_the_whole_overlapping_strike_and_separates_credit_from_loss(tmp_path):
    with duckdb.connect() as db:
        db.execute("""
            create table games as from (values (1,'a',200), (2,'b',200),(3,'c',200))
                g(match_id,replay,until_frame);
            create table players as from (values ('a',8,200),('b',8,50))
                p(replay,team,last_frame);
            create table marks as from (values
                ('a',8,'raid',10,110,533,0.28,'ground','eco',5),
                ('a',5,'eco_strike',10,110,592,0.28,'ground','eco',null),
                ('a',5,'army_loss',10,110,349,0.12,'ground','mil',null),
                ('a',8,'first_loss',30,null,null,null,null,null,null),
                ('a',8,'radar',90,null,null,null,null,null,null),
                ('a',8,'army_loss',1,29,400,0.45,'air','mil',null),
                ('a',8,'fusion',91,null,null,null,null,null,null),
                ('c',8,'radar',30,null,null,null,null,null,null)
            ) m(replay,team,key,frame,end_frame,value,share,cause,side,victim);
        """)
        db.table("players").write_parquet(str(tmp_path / "players.parquet"))
        db.table("marks").write_parquet(str(tmp_path / "milestones.parquet"))
        windows = [
            review.Window(match=m, team=8, start=30, end=90, sample="selected") for m in (3, 1, 2)
        ]
        missing, covered, partial = review.read_milestones(db, windows, directory=tmp_path)
        assert missing is None
        assert partial == {"through": 50, "truncated": True, "events": []}
        assert not covered["truncated"]
        raid, loss, radar = covered["events"]
        assert (raid["start"], raid["end"], raid["victim"]) == (10, 110, 5)
        assert (raid["credit"], raid["loss"]) == (533, 592)
        assert [loss["kind"], radar["kind"]] == ["first_loss", "radar"]
        assert loss["start"] == loss["end"] == 30


def test_new_post_review_context_preserves_reference_and_pairing_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "relief", lambda _: None)
    output = tmp_path / "review.html"
    clips = [dict(map="Example", guesses=[])]
    review.write_review(output, clips)
    original = output.read_text()
    review.write_review(output, clips, milestones=[{"events": [{"kind": "tech2"}]}])
    updated = output.read_text()
    assert original != updated
    for name in ("referenceId", "bundleId"):
        tag = f'const {name} = "'
        assert original.split(tag)[1].split('"')[0] == updated.split(tag)[1].split('"')[0]


def test_raid_follows_the_group_through_retargets_and_losses_but_not_other_orders():
    with duckdb.connect() as db:
        db.execute("""
            create macro last_tick() as 300;
            create table types as select 'mex' as unit_def, true as extractor;
            create table commands as
            select *,frame as step_index,'scout' as class,null::varchar as detail from (values
                (0,10,'MOVE','a',110,null,null),
                (0,10,'MOVE','b',120,null,null),
                (1,20,'MOVE','c',310,null,null),
                (0,30,'ATTACK','a',110,'mex','enemy'),
                (0,30,'ATTACK','b',120,'mex','enemy'),
                (1,40,'ATTACK','c',310,'mex','enemy'),
                (0,50,'MOVE','a',110,null,null),
                (0,50,'MOVE','b',120,null,null),
                (0,70,'ATTACK','b',120,'mex','enemy'),
                (1,80,'STOP','c',310,null,null),
                (1,85,'MOVE','c',310,null,null),
                (1,90,'UNIT_SET_TARGET','c',310,'mex','enemy'),
                (0,115,'MOVE','b',120,null,null),
                (1,130,'MOVE','d',160,null,null),
                (1,140,'ATTACK','d',160,'mex','ally'),
                (2,145,'MOVE','e',200,null,null),
                (2,150,'ATTACK','e',200,'mex','enemy'),
                (3,170,'GUARD','e',200,null,null)
            ) c(group_id,frame,command,key,until_frame,target_def,target_side)
        """)
        db.execute((review.HERE / "guesses.sql").read_text())
        assert db.sql("select record from guesses order by record.start").fetchall() == [
            (dict(kind="Raid", start=10, end=120, units=["a", "b"]),),
            (dict(kind="Raid", start=20, end=40, units=["c"]),),
            (dict(kind="Raid", start=85, end=90, units=["c"]),),
            (dict(kind="Raid", start=145, end=150, units=["e"]),),
        ]


def test_preloaded_reviews_need_the_same_evidence_and_keep_the_original_guesses_out(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(review, "relief", lambda _: None)
    output = tmp_path / "example.html"
    clips = [dict(map="Example", guesses=[])]
    review.write_review(output, clips)
    reference = output.read_text().split('const referenceId = "')[1].split('"')[0]
    saved = dict(referenceId=reference, bundleId="old", reviews=[], windows=["private"])
    review.write_review(output, clips, saved_review=saved)
    encoded = output.read_text().split('type="application/octet-stream">')[1].split("</script>")[0]
    bundle = json.loads(gzip.decompress(base64.b64decode(encoded)))
    assert bundle["savedReview"] == dict(referenceId=reference, bundleId="old", reviews=[])
    with pytest.raises(ValueError, match="different replay clips"):
        review.write_review(output, [dict(map="Elsewhere")], saved_review=saved)
