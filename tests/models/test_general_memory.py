import duckdb
import numpy as np
import polars as pl
import pytest

from reason8.army import general, general_memory
from reason8.bot.general_inputs import memory_names


def test_sight_never_uses_future_coverage_or_hidden_unit_state():
    moments = pl.DataFrame({"team": [0] * 5, "frame": [0, 100, 150, 200, 300]}).with_columns(
        rows=1, columns=2, flips=1
    )
    with duckdb.connect() as connection:
        connection.execute("""
            create table teams as select * from (values (0,0),(1,1)) t(team,ally_team);
            create table coverage as select 0 as ally_team, 512 as cell, 4 as columns, *
                from (values (0,'80'),(150,'00'),(300,'81')) t(frame,los);
            create table units as select * from (values
                (1,1,'tower',false,10,20,0,180),
                (2,1,'commander',true,1,1,0,400),
                (3,1,'factory',false,1500,20,0,120)
            ) t(unit_id,team,unit_def,moves,x,z,from_frame,until_frame);
            create table kinds as select * from (values
                ('tower','defence',100), ('commander','commander',500), ('factory','factory',300)
            ) t(unit_def,class,metal);
            create table sight as select 0 as ally_team, * from (values
                (1,'los',0,120), (2,'radar',0,90), (2,'los',90,110),
                (2,'radar',110,400), (3,'los',20,120)
            ) t(unit_id,sense,from_frame,until_frame);
            create table entries as select 0 as ally_team, 2 as unit_id, 90 as frame,
                1200 as x, 20 as z;
            create table positions as select 2 as unit_id, 89 as frame, 10 as x, 20 as z;
        """)
        planes = general_memory.build(connection, moments)
    channels = dict(zip(general_memory.FAMILIES["both"], planes.transpose(1, 0, 2), strict=True))
    np.testing.assert_array_equal(channels["recent_sight_share"][:, 1], [0.25, 0.25, 0, 0, 0.25])
    np.testing.assert_array_equal(channels["never_seen"][:, 0], [1, 1, 1, 1, 0])
    np.testing.assert_allclose(
        channels["sight_age"][:, 1], [0, 0, 150 / 36000, 200 / 36000, 0], rtol=0.001
    )
    np.testing.assert_array_equal(channels["enemy_commander"][:, 0], [0, 1, 0, 0, 0])
    np.testing.assert_array_equal(channels["enemy_commander"][:, 1], 0)
    np.testing.assert_allclose(
        channels["known_enemy_factories"][:, 0], [0, np.log(4), 0, 0, 0], rtol=0.001
    )
    np.testing.assert_allclose(
        channels["known_enemy_defences"][:, 1], np.log(2) * np.array([1, 1, 1, 1, 0]), rtol=0.001
    )
    np.testing.assert_allclose(
        channels["known_structure_age"][:, 1], [0, 0, 30 / 36000, 80 / 36000, 0], rtol=0.001
    )
    np.testing.assert_array_equal(planes[:, :, 2:], 0)


def test_logged_grid_sizes_distinguish_legacy_and_each_memory_family():
    for names in ((), *general_memory.FAMILIES.values()):
        assert memory_names((len(general.CHANNELS) + len(names)) * general.CELLS) == names
    with pytest.raises(ValueError, match="grid size"):
        memory_names(68 * general.CELLS)


def test_visible_kinds_keep_replay_names_but_use_the_disguise(monkeypatch, tmp_path):
    kinds = pl.DataFrame(
        {
            "unit_def": ["cormaw", "cordrag", "armdecom", "armcom"],
            "class": ["defence", "structure", "builder", "commander"],
            "metal": [290, 8, 770, 2700],
        }
    )
    monkeypatch.setattr(
        general_memory.global_awareness,
        "enemy_disguises",
        lambda content, version: {"cormaw": "cordrag", "armdecom": "armcom"},
    )
    visible = general_memory.visible_kinds(kinds, tmp_path, "test")
    assert visible["unit_def"].equals(kinds["unit_def"])
    assert visible["class"].to_list() == ["structure", "structure", "commander", "commander"]
    assert visible["metal"].to_list() == [8, 8, 2700, 2700]
