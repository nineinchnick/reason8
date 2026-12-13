"""Preserve frame boundaries, ownership and the choice of group."""

import polars as pl
import torch

from reason8.context import views_sql
from tools.army_clock_roster import attach
from tools.forecast_army_clock import ROSTER, Clock, RosterClock


def test_arrival_finish_transfer_and_loss():
    rows = pl.DataFrame(dict(player_slot=[1] * 5 + [2] * 5, start=[0, 6, 12, 18, 24] * 2))
    with views_sql.temporary_database(threads=1) as db:
        db.execute("""create table lives as
            select * from (values
                (1, 0, 6, 12),
                (2, 12, 6, 18),
                (1, 5, null, 6),
                (2, 18, 18, null)
            ) as data(team,from_frame,finished_frame,until_frame)""")
        result = attach(db, rows)
    assert result["unfinished"].to_list() == [0, 2, 0, 0, 0, 0, 0, 0, 0, 0]
    assert result["finished"].to_list() == [0, 0, 1, 0, 0, 0, 0, 0, 1, 1]
    assert result["arrivals"].to_list() == [0, 2, 0, 0, 0, 0, 0, 0, 1, 1]
    assert result["completions"].to_list() == [0, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    assert result["departures"].to_list() == [0, 0, 1, 1, 0, 0, 0, 0, 0, 1]
    assert result["since_arrival"].to_list()[:3] == [None, 1, 7]
    assert result["since_completion"].to_list()[5:] == [None, None, None, None, 6]


def test_both_move_answers_receive_the_same_change():
    model = RosterClock(Clock(3, True))
    inputs = torch.randn(2, 8, 3 + len(ROSTER))
    before, _ = model.base(inputs[..., :3])
    initial, _ = model(inputs)
    torch.testing.assert_close(initial, before)
    with torch.no_grad():
        model.adjust[-1].bias.fill_(2)
    after, _ = model(inputs)
    torch.testing.assert_close(after[..., :2], before[..., :2])
    torch.testing.assert_close(after[..., 2:], before[..., 2:] + 2)
    after.sum().backward()
    assert all(p.grad is None for p in model.base.parameters())
    assert model.adjust[-1].bias.grad.item() > 0


def test_opening_and_restart_scores_include_waits():
    from tools.forecast_army_clock import timing_report

    rows = pl.DataFrame(
        dict(
            start=[0, 6, 12, 306],
            last_move_frame=[None, None, 6, 6],
            move_probability=[0.1, 0.2, 0.0, 0.1],
            label=[0, 2, 0, 3],
            calibrated=[0, 2, 0, 0],
        )
    )
    result = timing_report(rows, pl.Series([False, True, True, True]))
    assert result["first"]["intervals"] == 2
    assert result["first_available"]["hits"] == 1
    assert result["first_empty"]["expected_moves"] == 0.1
    assert result["restart"]["moves"] == 1
    assert result["restart"]["hits"] == 0
