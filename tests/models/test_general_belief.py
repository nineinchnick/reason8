import duckdb
import numpy as np
import polars as pl
import torch

from reason8.army import general
from tools.general_belief_data import targets


def test_commander_targets_follow_lifetimes_and_viewer_orientation():
    moments = pl.DataFrame(
        {
            "team": [0, 0, 0, 0, 1],
            "frame": [5, 10, 15, 20, 10],
            "flips": [0, 3, 0, 0, 2],
        }
    ).with_columns(columns=2, rows=2)
    with duckdb.connect() as connection:
        connection.execute("""
            create table teams as select * from (values (0,0),(1,1),(2,0)) t(team,ally_team);
            create table units as select * from (values
                (1,1,'commander',1200,20,5,15),
                (2,1,'commander',1,1,10,20),
                (3,1,'tower',1,1,0,null),
                (4,2,'commander',1,1,0,null)
            ) t(unit_id,team,unit_def,x,z,from_frame,until_frame);
            create table kinds as select * from (values
                ('tower','defence'), ('commander','commander')
            ) t(unit_def,class);
            create table positions as select * from (values
                (1,4,0,0), (1,10,1200,1200), (2,16,1200,20)
            ) t(unit_id,frame,x,z);
        """)
        actual = targets(connection, moments)
    expected = np.zeros_like(actual)
    expected[0, 1] = 1
    expected[1, [0, 13]] = 0.5
    expected[2, 0] = 1
    expected[4, 12] = 1
    np.testing.assert_array_equal(actual, expected)


def test_current_belief_is_normalized_only_over_map_cells():
    model = general.General(4, 1, belief=True)
    inputs = torch.zeros(2, len(general.CHANNELS), general.SIDE, general.SIDE)
    mask = torch.zeros(2, general.CELLS, dtype=torch.bool)
    mask[:, :3] = True
    placements, belief = model.predict(inputs, mask)
    torch.testing.assert_close(placements, model(inputs, mask))
    torch.testing.assert_close(belief.exp().sum(1), torch.ones(2))
    assert torch.isneginf(belief[~mask]).all()
    assert general.General(4, 1).predict(inputs, mask)[1] is None


def test_freezing_commander_predictions_preserves_their_inputs_as_the_army_learns():
    model = general.General(4, 1, belief=True)
    inputs = torch.randn(2, len(general.CHANNELS), general.SIDE, general.SIDE)
    mask = torch.ones(2, general.CELLS, dtype=torch.bool)
    previous, expected = model.predict(inputs, mask)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model.freeze_belief()
    optimizer.zero_grad()
    model(inputs, mask)[:, :, :, 0].sum().backward()
    optimizer.step()
    placements, belief = model.predict(inputs, mask)
    assert not torch.equal(previous, placements)
    assert not belief.requires_grad
    torch.testing.assert_close(belief, expected, rtol=0, atol=0)
