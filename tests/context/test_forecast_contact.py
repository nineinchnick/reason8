"""Positions sampled while hidden must not inform the switch prediction."""

import polars as pl

from reason8.context import team_views_sql, views_sql
from tools.forecast_contact import contact


def test_contact_requires_visible_sample_in_current_life_before_command(tmp_path):
    units = pl.DataFrame(
        dict(
            match_id=[1] * 5,
            unit_id=[1, 2, 3, 4, 5],
            team=[1, 2, 2, 2, 2],
            unit_def=["unit"] * 5,
            from_frame=[0, 0, 9, 0, 0],
            until_frame=[100] * 5,
            finished_frame=[0] * 5,
            moves=[True, True, True, False, False],
            x=[100] * 5,
            z=[0] * 5,
        )
    )
    sight = pl.DataFrame(
        dict(
            match_id=[1] * 5,
            unit_id=[1, 2, 3, 4, 5],
            ally_team=[1] * 5,
            sense=["los"] * 4 + ["radar"],
            from_frame=[8] * 5,
            until_frame=[11] * 5,
        )
    )
    positions = pl.DataFrame(
        dict(match_id=[1] * 3, unit_id=[2, 2, 3], frame=[7, 10, 8], x=[1, 30, 4], z=[0] * 3)
    )
    samples = pl.DataFrame(
        dict(
            match_id=[1] * 3,
            player_slot=[1] * 3,
            frame=[10, 11, 12],
            step_index=[0, 1, 2],
            repeat=[0] * 3,
            x=[0] * 3,
            z=[0] * 3,
        )
    )
    with views_sql.temporary_database(threads=1) as db:
        team_views_sql.set_numbering(db, [], [])
        views_sql.table_of(
            db, "teams", pl.DataFrame(dict(match_id=[1, 1], team=[1, 2], ally_team=[1, 2]))
        )
        for kind, table in (("units", units), ("sight", sight), ("positions", positions)):
            path = tmp_path / f"{kind}.parquet"
            table.write_parquet(path)
            db.execute(f"set variable {kind}_file = ?", [str(path)])
        db.execute(
            "set variable game=1; set variable end_frame=20; "
            "set variable radius=800; set variable second=30"
        )
        data = contact(db, samples)
        assert data["other_distance"].to_list() == [100, 30, None]
        assert data["other_nearby"].to_list() == [1, 2, 0]
