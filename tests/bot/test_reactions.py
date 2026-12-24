"""Tests for `reason8 bot export-reactions` (no game or dataset needed)."""

import argparse
import json

import polars as pl
import pytest

from reason8.analysis.reactions import IDLE_SCHEMA
from reason8.bot import reactions


def test_reaction_table():
    rows = []
    for index in range(10):  # builders of the band, early: 8 answered after 1..8 s, 2 not
        rows.append(
            {
                "replay": "g",
                "team": 0,
                "unit_id": index,
                "unit": "armck",
                "kind": "builder",
                "frame": 300,
                "skill": 35.0,
                "clicked_frame": 300 + 30 * (index + 1) if index < 8 else None,
                "any_frame": None,
            }
        )
    table = reactions.reaction_table(pl.DataFrame(rows, schema=IDLE_SCHEMA))
    early = table["builder"][0]
    assert early["until_seconds"] == 180 and early["events"] == 10 and early["answered"] == 0.8
    assert len(early["quantiles"]) == 19 and early["quantiles"][9] == 4.5
    assert table["factory"][0] == {
        "until_seconds": 180,
        "events": 0,
        "answered": 0.0,
        "quantiles": [],
    }


def idle_events(kind, *, started, delay, count=1):
    return [
        {
            "replay": "g",
            "team": 0,
            "unit_id": 1,
            "unit": "armcom" if kind == "commander" else "armck",
            "kind": kind,
            "frame": 300,
            "skill": 35.0,
            "started": started,
            "clicked_frame": 300 + 30 * delay,
            "any_frame": None,
        }
    ] * count


def test_commanders_have_delays_of_their_own():
    rows = idle_events("commander", started=1, delay=3) + idle_events("builder", started=1, delay=9)
    table = reactions.reaction_table(pl.DataFrame(rows, schema=IDLE_SCHEMA))
    assert set(table["commander"][0]["quantiles"]) == {3.0}
    assert set(table["builder"][0]["quantiles"]) == {9.0}


def test_batches_count_an_event_with_nothing_started_as_one_order():
    rows = (
        idle_events("commander", started=4, delay=1)
        + idle_events("commander", started=6, delay=1)
        + idle_events("commander", started=0, delay=1, count=2)
        + idle_events("builder", started=0, delay=1)
    )
    sizes = reactions.batch_sizes(pl.DataFrame(rows, schema=IDLE_SCHEMA))
    assert sizes["commander"] == 3.0  # 4, 6 and two jobs
    assert sizes["builder"] == 1.0  # it only did jobs


def test_export_refuses_events_that_count_commanders_as_builders(tmp_path):
    events, out = tmp_path / "idle.parquet", tmp_path / "reactions.json"
    args = argparse.Namespace(reactions=events, out=out)
    builder = idle_events("builder", started=1, delay=9)
    pl.DataFrame(builder, schema=IDLE_SCHEMA).write_parquet(events)
    with pytest.raises(SystemExit, match="no commanders among the idle events"):
        reactions.run(args)
    assert not out.exists()

    commander = idle_events("commander", started=1, delay=3)
    pl.DataFrame(builder + commander, schema=IDLE_SCHEMA).write_parquet(events)
    assert reactions.run(args) == 0
    assert set(json.loads(out.read_text())["batches"]) == {
        "factory",
        "commander",
        "builder",
        "turret",
    }
