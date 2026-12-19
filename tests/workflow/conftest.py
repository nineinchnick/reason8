"""The tiny data directories the plan's tests share, made by the rebuild's own steps with
their builders replaced (`tests.context.test_rebuild`)."""

import polars as pl
import pytest

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.headless import tables as state_tables
from reason8.openings import clean_games_step
from reason8.replays import tables as replay_tables
from reason8.workflow import steps
from tests import synthetic
from tests.bot.test_build import write_rapid_package
from tests.context.test_rebuild import pipeline  # noqa: F401  (a fixture)


@pytest.fixture
def data(pipeline, tmp_path):  # noqa: F811
    """A data directory with every input the steps need, each step not built yet."""
    args, paths, calls = pipeline
    args.host = None
    args.no_cache = False
    for relative in (
        "models/whole_game/inputs_and_answers_v2.json",
        "datasets/openings_v2/manifest.json",
        "datasets/openings_v2/train.parquet",
        "datasets/openings_v2/validation.parquet",
        "datasets/openings_v2/test.parquet",
        "bar/maps/map.sd7",
    ):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("{}")
    map_list = rebuild.map_list_path()
    map_list.parent.mkdir(parents=True, exist_ok=True)
    map_list.write_text("[]")
    write_state(args.state_dir, "game", game="Selected")
    write_replay_tables("game")
    write_rapid_package(tmp_path / "bar", "Selected", {"units/armcom.lua": b"return {}"})
    return args, paths, calls


@pytest.fixture
def built(data):
    args, paths, calls = data
    build(args)
    calls.clear()
    return args, paths, calls


def build(args):
    """Runs the rebuild for `args` and records the clean games table it was made from, as a
    finished build leaves both."""
    assert rebuild.run(args) == 0
    clean_games = clean_games_step.declared(args.state_dir, decision_table.state_dir())
    steps.remember(clean_games.output, steps.fingerprints_of(clean_games))


def write_replay_tables(*replays):
    document = {
        "format": "reason8.replay/1",
        "meta": {"map": "Map", "game": "Selected", "serverMatchId": "7"},
        "allyTeams": [],
        "players": [],
        "ais": [],
        "modoptions": {},
        "events": [],
    }
    synthetic.write_tables(replay_tables.tables_dir(), dict.fromkeys(replays, document))


def write_state(states, replay, *, game, tables=state_tables.TABLES):
    stem = states / "date=unknown" / replay
    stem.parent.mkdir(parents=True, exist_ok=True)
    for table in tables:
        row = {"replay": replay, "game": game} if table == "game" else {}
        frame = pl.DataFrame([row], schema=state_tables.TABLE_SCHEMAS[table])
        frame.write_parquet(state_tables.table_path(stem, table))
