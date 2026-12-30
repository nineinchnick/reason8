"""Tests for the Parquet tables of a game's state and for rebuilding units from events."""

import gzip
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from reason8.headless import standing, tables
from reason8.headless.state import read_records

COMMANDER, EXTRACTOR, BOT = 3, 7, 9
UNIT_DEFS = {str(COMMANDER): "armcom", str(EXTRACTOR): "armmex", str(BOT): "armpw"}
TEAMS = [
    {"team": 0, "ally": 0, "ai": False, "side": "Armada", "gaia": False},
    {"team": 1, "ally": 1, "ai": False, "side": "Cortex", "gaia": False},
    {"team": 2, "ally": 2, "ai": False, "side": "", "gaia": True},
]


def header(version: int) -> dict:
    record = {
        "t": "header",
        "v": version,
        "game": "Beyond All Reason test-1",
        "map": "M",
        "engine": "E",
        "mapx": 8192,
        "mapz": 8192,
        "replay": True,
        "snapshot_frames": 60,
        "wind_min": 0.0,
        "wind_max": 25.0,
        "tidal": 20.0,
        "teams": TEAMS,
        "unitdefs": UNIT_DEFS,
    }
    if version >= 5:
        record["resource_frames"] = 30
        record["static"] = [EXTRACTOR]
    return record


def event(kind: str, frame: int, unit: int, unit_def: int, team: int, x: int, z: int, **extra):
    return {"t": kind, "f": frame, "u": unit, "d": unit_def, "team": team, "x": x, "z": z, **extra}


def resources(frame: int, wind: float) -> dict:
    return {
        "t": "r",
        "f": frame,
        "wind": wind,
        "teams": [
            [0, 100 + frame, 500, 2.5, 1.2, 900, 1000, 25, 10],
            [1, 200, 500, 1.5, 0.0, 800, 1000, 20, 0],
            [2, 0, 0, 0.0, 0.0, 0, 0, 0, 0],
        ],
    }


# what happens in the game, the same for both formats:
#   the commanders (unit 1, 2) are there from the start; team 0 builds an extractor (unit
#   10) and a bot (unit 11), gives the extractor to team 1, loses the bot, and its id is
#   used again for a new extractor of team 1 that is not finished when the game ends
LIFE = [
    event("created", 0, 1, COMMANDER, 0, 100, 100),
    event("finished", 0, 1, COMMANDER, 0, 100, 100),
    event("created", 0, 2, COMMANDER, 1, 900, 900),
    event("finished", 0, 2, COMMANDER, 1, 900, 900),
    event("created", 10, 10, EXTRACTOR, 0, 120, 140, by=1),
    event("finished", 40, 10, EXTRACTOR, 0, 120, 140),
    event("created", 70, 11, BOT, 0, 100, 110, by=1),
    event("finished", 80, 11, BOT, 0, 100, 110),
    event("idle", 80, 1, COMMANDER, 0, 100, 100),
    event("given", 90, 10, EXTRACTOR, 1, 120, 140, **{"from": 0}),
    event(
        "hit",
        100,
        11,
        BOT,
        0,
        400,
        400,
        by=2,
        by_d=COMMANDER,
        by_team=1,
        damage=60,
        paralyzer=False,
    ),
    event("destroyed", 125, 11, BOT, 0, 410, 400, built=True, by_team=1),
    event("created", 130, 11, EXTRACTOR, 1, 700, 720, by=2),
]
DAMAGE = {"t": "damage", "f": 120, "team": 0, "by_team": 1, "hits": 3, "damage": 160}
END = {"t": "end", "f": 180, "reason": "maxframe", "winners": [], "attackers": "last_attacker"}


def snapshot_units(frame: int, everything: bool) -> list[list]:
    """The snapshot units at `frame`: format 5 leaves out finished extractors."""
    units = [[1, COMMANDER, 0, 100 + frame, 100, 100, 100], [2, COMMANDER, 1, 900, 900, 100, 100]]
    if frame >= 60 and everything:
        units.append([10, EXTRACTOR, 0 if frame < 90 else 1, 120, 140, 100, 100])
    if frame == 120:
        units.append([11, BOT, 0, 400, 400, 80, 100])
    if frame >= 180:
        units.append([11, EXTRACTOR, 1, 700, 720, 100, 40])
    return sorted(units)


def lines_v5() -> list[dict]:
    """A state file of format 5: resources every 30 frames, snapshots every 60, written at
    the end of the frame (after its unit lines), without finished extractors."""
    lines = [header(5)]
    life = [dict(line) for line in LIFE]  # tests change lines in place
    for frame in range(0, 181, 30):
        while life and life[0]["f"] <= frame:
            lines.append(life.pop(0))
        if frame == 120:
            lines.append(DAMAGE)
        lines.append(resources(frame, 10.0 + frame / 100))
        if frame % 60 == 0:
            lines.append({"t": "s", "f": frame, "units": snapshot_units(frame, False)})
    return [*lines, {**END, "sampled": "frame_end"}]


def lines_v4() -> list[dict]:
    """The same game in format 4: resources only in the snapshots, every unit in them."""
    lines = [header(4)]
    life = [dict(line) for line in LIFE]  # tests change lines in place
    for frame in range(0, 181, 60):
        while life and life[0]["f"] <= frame:
            lines.append(life.pop(0))
        if frame == 120:
            lines.append(DAMAGE)
        row = resources(frame, 10.0 + frame / 100)
        units = snapshot_units(frame, True)
        lines.append(
            {"t": "s", "f": frame, "wind": row["wind"], "teams": row["teams"], "units": units}
        )
    return [*lines, END]


ROCK, WRECK = 40, 41
#: The order of a frame's lines as `tables.read_table_records` gives them.
LINE_ORDER = {
    **dict.fromkeys(tables.UNIT_EVENT_KINDS, 0),
    "fdef": 1,
    "fcreated": 1,
    "reclaim": 2,
    "fdestroyed": 3,
    "hit": 4,
    "damage": 5,
    "los": 6,
    "radar": 6,
    "r": 7,
    "s": 8,
    "work": 9,
    "dmg": 10,
    "hp": 11,
    "p": 12,
    "q": 13,
    "aq": 14,
    "stock": 15,
    "us": 16,
    "tgt": 17,
    "cov": 18,
}


def lines_v6() -> list[dict]:
    """The game of format 5 in format 6, with features and builders' work: commander 1
    builds the extractor and the bot and reclaims a rock of the map; the bot leaves a wreck
    when it dies, which commander 2 resurrects."""
    lines = lines_v5()
    lines[0] = {**header(6), "work_frames": 10, "builders": [COMMANDER]}
    for line in lines:
        if line["t"] == "destroyed":
            line.update(by=2, weapon=17)
        if line["t"] == "s" and line["f"] == 180:
            line["units"] = sorted([*line["units"], [12, BOT, 1, 500, 500, 100, 100]])
    rock = {"t": "fdef", "d": ROCK, "name": "rock1", "metal": 50, "energy": 0, "reclaim_time": 600}
    wreck = {"t": "fdef", "d": WRECK, "name": "armpw_dead", "metal": 30, "energy": 0}
    wreck["reclaim_time"] = 900
    added = [
        rock,
        {
            "t": "fcreated",
            "f": 0,
            "id": 5,
            "d": ROCK,
            "x": 300,
            "z": 300,
            "metal": 50.0,
            "energy": 0.0,
        },
        {"t": "work", "f": 10, "u": 1, "team": 0, "task": "build", "unit": 10},
        {"t": "work", "f": 40, "u": 1, "team": 0, "task": "reclaim", "feature": 5},
        {"t": "reclaim", "f": 60, "id": 5, "team": 0, "from": 50, "metal": 50.0, "energy": 0.0},
        {"t": "fdestroyed", "f": 60, "id": 5, "metal": 0.0, "energy": 0.0, "reclaim_left": 0.0},
        {"t": "work", "f": 60, "u": 1, "team": 0, "task": "none"},
        {"t": "work", "f": 70, "u": 1, "team": 0, "task": "build", "unit": 11},
        {"t": "work", "f": 80, "u": 1, "team": 0, "task": "none"},
        wreck,
        {
            "t": "fcreated",
            "f": 125,
            "id": 6,
            "d": WRECK,
            "x": 410,
            "z": 400,
            "metal": 30.0,
            "energy": 0.0,
            "rez": BOT,
        },
        {"t": "work", "f": 150, "u": 2, "team": 1, "task": "resurrect", "feature": 6},
        event("created", 170, 12, BOT, 1, 410, 400, by=2, rez=6),
        event("finished", 170, 12, BOT, 1, 410, 400),  # a resurrected unit is finished
        {"t": "fdestroyed", "f": 171, "id": 6, "metal": 30.0, "energy": 0.0, "reclaim_left": 1.0},
        {"t": "work", "f": 180, "u": 2, "team": 1, "task": "repair", "unit": 12},
    ]
    # a feature type has no frame: it comes right before the first feature of its type
    keyed = [(line["f"], LINE_ORDER[line["t"]], line) for line in lines[1:-1]]
    keyed += [
        (line["f"] if "f" in line else added[i + 1]["f"], LINE_ORDER[line["t"]], line)
        for i, line in enumerate(added)
    ]
    body = [line for *_, line in sorted(keyed, key=lambda item: item[:2])]
    end = {**lines[-1], "game_reclaimed": [[0, 50.0, 0.0], [1, 0.0, 0.0]]}
    return [lines[0], *body, end]


def sight(sense: str, frame: int, unit: int, ally: int, entered: bool, x: int, z: int) -> dict:
    return {"t": sense, "f": frame, "u": unit, "ally": ally, "in": entered, "x": x, "z": z}


#: Format 7 adds: the commander of team 1 (ally 1) sees the bot coming, and keeps it on
#: radar after it leaves sight, until it dies; team 1 sees the extractor from the start and
#: is given it.
VISIBILITY = [
    sight("radar", 0, 10, 1, True, 120, 140),
    sight("los", 10, 10, 1, True, 120, 140),
    sight("radar", 100, 11, 1, True, 400, 400),
    sight("los", 100, 11, 1, True, 400, 400),
    sight("los", 110, 11, 1, False, 405, 400),
]
LOADED = {
    str(COMMANDER): {"bp": 300, "options": [EXTRACTOR, BOT], "can": "mapr"},
    str(EXTRACTOR): {"bp": 0, "options": [], "can": ""},
    str(BOT): {"bp": 0.5, "options": [], "can": "m"},
}


def lines_v7() -> list[dict]:
    """The game of format 6 in format 7, with sight and radar and the unit types as loaded."""
    lines = lines_v6()
    lines[0] = {**lines[0], "v": 7, "visibility": True, "loaded": LOADED}
    # a feature type has no frame: it goes with the feature after it
    keyed = [
        (line["f"] if "f" in line else lines[i + 2]["f"], LINE_ORDER[line["t"]], line)
        for i, line in enumerate(lines[1:-1])
    ]
    keyed += [(line["f"], LINE_ORDER[line["t"]], line) for line in VISIBILITY]
    body = [line for *_, line in sorted(keyed, key=lambda item: item[:2])]
    end = {**lines[-1], "visibility_unmatched": 0, "visibility_multiple": 0}
    return [lines[0], *body, end]


#: Format 8 adds: the bot's damage to the commander of team 1 and the commander's to the bot,
#: the extractor of team 1 hit and repaired, the bot's positions while engaged, the
#: commander's queue, and the team statistics.
ARMY = [
    {
        "t": "dmg",
        "f": 120,
        "rows": [
            [2, COMMANDER, 1, 11, BOT, 0, 2, 40.5, 0.0],
            [11, BOT, 0, 2, COMMANDER, 1, 3, 160.0, 0.0],
            [11, BOT, 0, -1, -1, -1, 1, 5.0, 12.0],
        ],
    },
    {"t": "hp", "f": 120, "units": [[10, 87]]},
    {"t": "hp", "f": 150, "units": [[10, 100]]},
    {"t": "p", "f": 90, "units": [[11, 300, 350, 100]]},
    {"t": "p", "f": 150, "units": [[1, 101, 100, 100]]},
    {"t": "q", "f": 10, "u": 1, "team": 0, "q": [[-EXTRACTOR, 120, 30, 140, 0]]},
    {"t": "q", "f": 40, "u": 1, "team": 0, "drop": 1, "add": [[-BOT, 100, 30, 110, 0]]},
    {"t": "q", "f": 70, "u": 1, "team": 0, "head": [-BOT, 100, 30, 112, 0]},
    {"t": "q", "f": 80, "u": 1, "team": 0, "drop": 1},
    {"t": "aq", "f": 90, "u": 11, "team": 0, "q": [[10, 400, 30, 400]]},
    {"t": "aq", "f": 120, "u": 11, "team": 0, "drop": 1},
    {"t": "us", "f": 90, "units": [[11, 2, 1, 0, 1, 0, -1]]},
    {"t": "us", "f": 120, "units": [[11, 2, 1, 0, 1, 1, -1]]},
    {"t": "tgt", "f": 120, "units": [[2, 1, 11, 1], [11, 1, 2, 0]]},
    {"t": "stock", "f": 150, "units": [[10, 1, 2]]},
    {
        "t": "cov",
        "f": 180,
        "ally": 1,
        "cell": 2048,
        "nx": 4,
        "los": "8c00",
        "radar": "cc80",
    },
]
TEAM_STATS = [
    {"t": "stats", "team": 0, "rows": [[0, *[0.0] * 19], [450, *[1.5] * 19]]},
    {"t": "stats", "team": 1, "rows": [[0, *[0.0] * 19]]},
]


def lines_v8() -> list[dict]:
    """The game of format 7 in format 8: resources with what was sent, received and wasted,
    damage per unit pair, health, positions, a builder's queue and the team statistics."""
    lines = lines_v7()
    lines[0] = {
        **lines[0],
        "v": 8,
        "damage_frames": 30,
        "health_frames": 30,
        "position_frames": 30,
        "position_units": "engaged",
        "engaged_frames": 300,
        "queues": True,
        "feature_visibility": 3,
        "army_queues": True,
        "unit_state_frames": 30,
        "target_frames": 30,
        "coverage_frames": 150,
        "stockpile_frames": 30,
    }
    for line in lines:
        if line["t"] == "r":
            line["teams"] = [
                [*team, 1.5, 0.0, 0.0, 10, 0, 5, 2.5, 30, 0.99, 0.95, 600, 120]
                for team in line["teams"]
            ]
    keyed = [
        (line["f"] if "f" in line else lines[i + 2]["f"], LINE_ORDER[line["t"]], line)
        for i, line in enumerate(lines[1:-1])
    ]
    keyed += [(line["f"], LINE_ORDER[line["t"]], line) for line in ARMY]
    body = [line for *_, line in sorted(keyed, key=lambda item: item[:2])]
    return [lines[0], *body, *TEAM_STATS, lines[-1]]


def write_state(path: Path, lines: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as file:
        for line in lines:
            file.write(json.dumps(line, separators=(",", ":")) + "\n")
    return path


def test_read_records_makes_format_5_snapshots_whole(tmp_path):
    path = write_state(tmp_path / "game.jsonl.gz", lines_v5())
    snapshots = [record for record in read_records(path, snapshots=True) if record["t"] == "s"]
    at_60 = snapshots[1]
    assert at_60["f"] == 60
    assert at_60["wind"] == 10.6
    assert at_60["teams"][0] == [0, 160, 500, 2.5, 1.2, 900, 1000, 25, 10]
    # the finished extractor comes from the unit lines, with an unknown health
    assert at_60["units"] == [
        [1, COMMANDER, 0, 160, 100, 100, 100],
        [2, COMMANDER, 1, 900, 900, 100, 100],
        [10, EXTRACTOR, 0, 120, 140, None, 100],
    ]
    at_120 = snapshots[2]
    assert [10, EXTRACTOR, 1, 120, 140, None, 100] in at_120["units"]  # given
    assert snapshots[3]["units"][-1] == [11, EXTRACTOR, 1, 700, 720, 100, 40]
    # without snapshots, neither snapshot nor resource lines come
    kinds = {record["t"] for record in read_records(path)}
    assert kinds == {
        "header",
        "created",
        "finished",
        "idle",
        "given",
        "hit",
        "destroyed",
        "damage",
        "end",
    }


def test_format_5_reads_like_format_4(tmp_path):
    """Made whole, the snapshots of format 5 hold what those of format 4 did."""
    new = write_state(tmp_path / "new.jsonl.gz", lines_v5())
    old = write_state(tmp_path / "old.jsonl.gz", lines_v4())

    def units(path):
        return [
            [unit[:5] + [unit[6]] for unit in record["units"]]
            for record in read_records(path, snapshots=True)
            if record["t"] == "s"
        ]

    assert units(new) == units(old)


@pytest.mark.parametrize("make_lines", [lines_v8, lines_v7, lines_v6, lines_v5, lines_v4])
def test_tables_read_like_the_state_file(tmp_path, make_lines):
    path = write_state(tmp_path / "date=2026-11-21" / "2026-11-21_game.jsonl.gz", make_lines())
    result = tables.convert(path)
    assert result["rows"]["game"] == 1
    assert tables.converted(path)
    assert tables.convert(path) == {"state_file": str(path), "skipped": True}
    events_path = tables.table_path(path, "events")
    assert events_path.name == "2026-11-21_game.events.parquet"
    for snapshots in (False, True):
        assert list(read_records(events_path, snapshots)) == list(read_records(path, snapshots))


def test_table_types_and_order(tmp_path):
    path = write_state(tmp_path / "2026-11-21_game.jsonl.gz", lines_v5())
    tables.convert(path)
    game = tables.read_game(path)
    for table, schema in tables.TABLE_SCHEMAS.items():
        assert dict(game[table].schema) == schema, table
    row = game["game"].row(0, named=True)
    assert row["replay"] == "2026-11-21_game"
    assert row["version"] == 5 and row["sampled"] == "frame_end" and row["complete"]
    assert [unit_def["name"] for unit_def in row["unit_defs"] if unit_def["static"]] == ["armmex"]
    resources = game["resources"]
    assert resources.height == 7 * 3  # every 30 frames, three teams
    assert resources.get_column("team").is_sorted()
    assert resources.filter(pl.col("team") == 0).get_column("frame").is_sorted()
    events = game["events"]
    assert events.get_column("kind").to_list()[:2] == ["created", "finished"]
    assert events.filter(pl.col("kind") == "given").row(0, named=True)["from_team"] == 0
    destroyed = events.filter(pl.col("kind") == "destroyed").row(0, named=True)
    assert destroyed["built"] is True and destroyed["by_team"] == 1
    hit = game["hits"].row(0, named=True)
    assert hit["by_def"] == "armcom" and hit["damage"] == 60
    units = game["units"]
    assert units.filter(pl.col("frame") == 60).get_column("unit_id").to_list() == [1, 2]


def test_scan_by_date(tmp_path):
    state_dir = tmp_path / "state"
    for day in ("2026-11-20", "2026-11-21"):
        tables.convert(write_state(state_dir / f"date={day}" / f"{day}_game.jsonl.gz", lines_v5()))
    every = tables.scan(state_dir, "events").collect()
    assert every.get_column("replay").cast(pl.String).unique().sort().to_list() == [
        "2026-11-20_game",
        "2026-11-21_game",
    ]
    one = tables.scan(state_dir, "game", since=date(2026, 11, 21)).collect()
    assert one.get_column("replay").to_list() == ["2026-11-21_game"]
    none = tables.scan(state_dir, "units", until=date(2026, 11, 1)).collect()
    assert none.height == 0 and dict(none.schema) == tables.TABLE_SCHEMAS["units"]


def test_paths_and_names():
    assert tables.state_stem("d/x.jsonl.gz") == Path("d/x")
    assert tables.state_stem("d/x.v1.2.units.parquet") == Path("d/x.v1.2")
    assert tables.table_path("d/x.jsonl", "damage") == Path("d/x.damage.parquet")
    assert tables.replay_name("state/date=2026-11-21/x.jsonl.gz") == "x"
    assert tables.replay_name("eval/barb-vs-barb/001-a/state.jsonl.gz") == "barb-vs-barb/001-a"


def test_state_stem_rejects_unrecognized_extensions():
    with pytest.raises(ValueError, match="neither a state file nor a state table"):
        tables.state_stem("d/x.txt")


def test_standing_units(tmp_path):
    path = write_state(tmp_path / "game.jsonl.gz", lines_v5())
    tables.convert(path)
    events = tables.scan(tmp_path, "events")

    def rebuilt(frame, team=None):
        units = standing.standing_units(events, frame, team)
        return [
            (row["unit_id"], row["unit_def"], row["team"], row["finished"])
            for row in units.iter_rows(named=True)
        ]

    assert rebuilt(20) == [
        (1, "armcom", 0, True),
        (2, "armcom", 1, True),
        (10, "armmex", 0, False),
    ]
    assert rebuilt(90, team=1) == [(2, "armcom", 1, True), (10, "armmex", 1, True)]
    assert rebuilt(124, team=0) == [(1, "armcom", 0, True), (11, "armpw", 0, True)]
    assert rebuilt(125, team=0) == [(1, "armcom", 0, True)]
    assert rebuilt(130)[-1] == (11, "armmex", 1, False)  # the id used again
    position = standing.standing_units(events, 200).filter(pl.col("unit_id") == 11)
    assert position.select("x", "z", "created_frame").row(0) == (700, 720, 130)
    assert standing.standing_units(events, 200).columns[0] == "replay"


@pytest.mark.parametrize("make_lines", [lines_v5, lines_v4])
def test_check_finds_no_difference(tmp_path, make_lines):
    lines = make_lines()
    if make_lines is lines_v4:
        # a format 4 snapshot is taken at the start of its frame: the events of that frame
        # come after it
        for line in lines:
            if line["t"] in tables.UNIT_EVENT_KINDS and line["f"] > 0:
                line["f"] -= 1
    result = standing.check_file(write_state(tmp_path / "game.jsonl.gz", lines))
    assert result["counts"]["snapshots"] == 4
    assert set(result["counts"]) == {"snapshots", "units"}, result["examples"]


def test_check_reports_differences(tmp_path):
    lines = lines_v5()
    for line in lines:
        if line["t"] == "s" and line["f"] == 120:
            line["units"] = [unit for unit in line["units"] if unit[0] != 11]  # bot missing
            line["units"].append([99, BOT, 0, 0, 0, 100, 100])  # never created
    result = standing.check_file(write_state(tmp_path / "game.jsonl.gz", lines))
    assert result["counts"]["only_rebuilt"] == 1
    assert result["counts"]["only_in_snapshot"] == 1


def test_a_doubled_snapshot_counts_once(tmp_path):
    """Up to format 4 a run stopped at a snapshot frame wrote that snapshot twice."""
    lines = lines_v4()
    lines.insert(-1, lines[-2])
    path = write_state(tmp_path / "game.jsonl.gz", lines)
    game = tables.read_game(tables.convert(path)["state_file"])
    assert game["units"].filter(pl.col("frame") == 180).height == 4
    assert game["resources"].filter(pl.col("frame") == 180).height == 3


def test_features_reclaim_and_work(tmp_path):
    path = write_state(tmp_path / "2026-11-21_game.jsonl.gz", lines_v6())
    tables.convert(path)
    game = tables.read_game(path)
    for table, schema in tables.TABLE_SCHEMAS.items():
        assert dict(game[table].schema) == schema, table
    row = game["game"].row(0, named=True)
    assert row["version"] == 6 and row["work_frames"] == 10
    assert [feature_def["name"] for feature_def in row["feature_defs"]] == ["rock1", "armpw_dead"]
    assert row["game_reclaimed"][0] == {"team": 0, "metal": 50.0, "energy": 0.0}
    features = game["features"].select(
        "feature_id", "feature_def", "created_frame", "resurrect_as", "destroyed_frame", "end"
    )
    assert [
        tuple(str(value) if value is not None else None for value in row) for row in features.rows()
    ] == [
        ("5", "rock1", "0", None, "60", "reclaimed"),
        ("6", "armpw_dead", "125", "armpw", "171", "resurrected"),
    ]
    reclaim = game["reclaim"].row(0, named=True)
    assert (reclaim["feature_id"], reclaim["team"], reclaim["from_frame"], reclaim["metal"]) == (
        5,
        0,
        50,
        50.0,
    )
    work = game["work"]
    assert work.get_column("unit_id").is_sorted()
    assert work.filter(pl.col("task") == "reclaim").row(0, named=True)["target_feature"] == 5
    events = game["events"]
    made = events.filter(pl.col("unit_id") == 12).row(0, named=True)
    assert (made["builder"], made["resurrected_from"]) == (2, 6)
    destroyed = events.filter(pl.col("kind") == "destroyed").row(0, named=True)
    assert (destroyed["attacker"], destroyed["weapon_def"], destroyed["reclaimed"]) == (
        2,
        17,
        False,
    )


@pytest.mark.parametrize("made_frame", [10, 20])
def test_resurrection_only_ends_the_matching_feature_life(made_frame):
    wreck = {"t": "fdef", "d": WRECK, "name": "armpw_dead", "metal": 30, "energy": 0}
    wreck["reclaim_time"] = 900
    created = {"t": "fcreated", "id": 6, "d": WRECK, "x": 1, "z": 2, "metal": 30, "energy": 10}
    destroyed = {"t": "fdestroyed", "id": 6, "metal": 15, "energy": 5, "reclaim_left": 0.5}
    records = [
        header(6),
        wreck,
        {**created, "f": 0},
        {**destroyed, "f": 5},
        {**created, "f": 10},
        event("created", made_frame, 12, BOT, 1, 1, 2, rez=6),
        {**destroyed, "f": 20},
        {**created, "f": 25},
        {**destroyed, "f": 30, "metal": 0, "energy": 0, "reclaim_left": 0},
        {**created, "f": 35},
    ]
    features = tables.to_tables(records, "game")["features"]
    assert features.select(
        "created_frame", "destroyed_frame", "metal_left", "energy_left", "reclaim_left", "end"
    ).rows() == [
        (0, 5, 15, 5, 0.5, "destroyed"),
        (10, 20, 15, 5, 0.5, "resurrected"),
        (25, 30, 0, 0, 0, "reclaimed"),
        (35, None, None, None, None, None),
    ]


def test_format_5_tables_read_with_format_6(tmp_path):
    """Tables written before format 6 have no feature, reclaim and work files and fewer
    event columns; they read with the tables of format 6 games as empty ones."""
    state_dir = tmp_path / "state"
    old = write_state(state_dir / "date=2026-11-20" / "2026-11-20_old.jsonl.gz", lines_v5())
    new = write_state(state_dir / "date=2026-11-21" / "2026-11-21_new.jsonl.gz", lines_v6())
    tables.convert(old)
    tables.convert(new)
    for table in ("features", "reclaim", "work"):
        tables.table_path(old, table).unlink()
    events_path = tables.table_path(old, "events")
    pl.read_parquet(events_path).drop(
        "attacker", "weapon_def", "reclaimed", "resurrected_from"
    ).write_parquet(events_path)
    game = tables.read_game(old)
    assert game["features"].height == 0
    assert dict(game["events"].schema) == tables.TABLE_SCHEMAS["events"]
    events = tables.scan(state_dir, "events").collect()
    assert events.get_column("replay").cast(pl.String).unique().len() == 2
    assert events.filter(pl.col("resurrected_from").is_not_null()).height == 1
    assert list(read_records(events_path, True)) == list(read_records(old, True))


def test_check_of_features_and_work(tmp_path):
    result = tables.check_file(write_state(tmp_path / "game.jsonl.gz", lines_v6()))
    assert set(result["counts"]) == {"snapshots", "units"}, result["examples"]
    checks = result["features"]
    assert checks["reclaim"]["teams_differing_from_game"] == []
    assert checks["reclaim"]["reclaimed_away_not_all_taken"] == 0
    assert checks["features"]["ends"] == {"reclaimed": 1, "resurrected": 1}
    assert checks["features"]["wrecks_matching_a_death"] == 1
    assert checks["resurrected"] == {
        "units": 1,
        "feature_resurrected": 1,
        "same_type": 1,
        "features_resurrected": 1,
    }
    work = checks["work"]
    # the extractor and the bot, both seen being built by the commander
    assert (work["built_by_builders"], work["built_by_builders_seen_building"]) == (2, 2)
    assert work["tasks"] == {"none": 2, "build": 2, "repair": 1, "reclaim": 1, "resurrect": 1}
    # the game counts other reclaim than ours
    lines = lines_v6()
    lines[-1]["game_reclaimed"] = [[0, 80.0, 0.0]]
    result = tables.check_file(write_state(tmp_path / "other.jsonl.gz", lines))
    assert result["features"]["reclaim"]["teams_differing_from_game"] == [
        {"team": 0, "metal": 50.0, "game": 80.0}
    ]


def test_visibility_and_loaded_unit_types(tmp_path):
    path = write_state(tmp_path / "2026-11-21_game.jsonl.gz", lines_v7())
    tables.convert(path)
    game = tables.read_game(path)
    for table, schema in tables.TABLE_SCHEMAS.items():
        assert dict(game[table].schema) == schema, table
    row = game["game"].row(0, named=True)
    assert row["version"] == 7 and row["visibility"] and row["visibility_unmatched"] == 0
    commander, extractor, bot = row["unit_defs"]
    assert commander["build_options"] == ["armmex", "armpw"]
    assert (commander["build_power"], commander["can_resurrect"], commander["can_assist"]) == (
        300,
        False,
        True,
    )
    assert extractor["build_options"] == [] and not extractor["can_move"]
    assert (bot["build_power"], bot["can_move"], bot["can_repair"]) == (0.5, True, False)
    visibility = game["visibility"]
    assert visibility.get_column("unit_id").is_sorted()
    assert visibility.row(1, named=True) == {
        "replay": "2026-11-21_game",
        "frame": 10,
        "unit_id": 10,
        "ally_team": 1,
        "sense": "los",
        "entered": True,
        "x": 120,
        "z": 140,
    }


def test_format_6_tables_read_with_format_7(tmp_path):
    """Tables written before format 7 have no visibility file and fewer unit type columns."""
    state_dir = tmp_path / "state"
    old = write_state(state_dir / "date=2026-11-20" / "2026-11-20_old.jsonl.gz", lines_v6())
    new = write_state(state_dir / "date=2026-11-21" / "2026-11-21_new.jsonl.gz", lines_v7())
    tables.convert(old)
    tables.convert(new)
    tables.table_path(old, "visibility").unlink()
    game_path = tables.table_path(old, "game")
    old_unit_def = pl.Struct({"unit_def_id": pl.Int32, "name": pl.String, "static": pl.Boolean})
    pl.read_parquet(game_path).drop(
        "visibility", "visibility_unmatched", "visibility_multiple"
    ).with_columns(pl.col("unit_defs").cast(pl.List(old_unit_def))).write_parquet(game_path)
    game = tables.read_game(old)
    assert game["visibility"].height == 0
    assert dict(game["game"].schema) == tables.TABLE_SCHEMAS["game"]
    assert game["game"].row(0, named=True)["unit_defs"][0]["build_options"] is None
    assert tables.scan(state_dir, "visibility").collect().height == len(VISIBILITY)
    every = tables.scan(state_dir, "game").collect()
    assert every.get_column("visibility").to_list() == [None, True]
    assert list(read_records(game_path, True)) == list(read_records(old, True))


def test_check_of_visibility(tmp_path):
    result = tables.check_file(write_state(tmp_path / "game.jsonl.gz", lines_v7()))
    checks = result["visibility"]
    assert checks["rows"] == {"los_enter": 2, "los_leave": 1, "radar_enter": 2}
    assert checks["widget"] == {"unmatched": 0, "multiple": 0}
    # the extractor is given to the ally team that sees it, the bot dies on its radar
    assert checks["pairs"] == {
        "leave": 1,
        "death": 1,
        "given": 2,
        "end": 0,
        "unexplained": 0,
        "leave_first": 0,
        "examples": [],
    }
    assert checks["radar_covers_sight"] == {"sight_entered": 2, "not_on_radar": 0}
    # the bot is hit in sight of the commander's ally team and destroyed on its radar
    assert checks["hits"] == {"units": 1, "in_sight": 1, "on_radar_only": 0, "neither": 0}
    assert checks["kills"] == {"units": 1, "in_sight": 0, "on_radar_only": 1, "neither": 0}
    # a leave without an enter, and a unit seen again without leaving or dying
    lines = lines_v7()
    lines.insert(-1, sight("los", 150, 2, 0, False, 900, 900))
    lines.insert(-1, sight("los", 160, 1, 1, True, 100, 100))
    lines.insert(-1, sight("los", 170, 1, 1, True, 100, 100))
    checks = tables.check_file(write_state(tmp_path / "other.jsonl.gz", lines))["visibility"]
    assert (checks["pairs"]["leave_first"], checks["pairs"]["unexplained"]) == (1, 1)
    assert checks["pairs"]["end"] == 1
    assert checks["radar_covers_sight"]["not_on_radar"] == 2


def test_format_8_tables(tmp_path):
    path = write_state(tmp_path / "2026-11-21_game.jsonl.gz", lines_v8())
    tables.convert(path)
    game = tables.read_game(path)
    for table, schema in tables.TABLE_SCHEMAS.items():
        assert dict(game[table].schema) == schema, table
    row = game["game"].row(0, named=True)
    assert (row["version"], row["position_units"], row["feature_visibility"]) == (8, "engaged", 3)
    resources = game["resources"].row(0, named=True)
    assert (resources["metal_sent"], resources["energy_excess"]) == (1.5, 5)
    damage = game["unit_damage"]
    assert damage.height == 3
    assert damage.row(2, named=True)["attacker"] == -1
    assert damage.row(2, named=True)["attacker_def"] is None
    assert damage.row(0, named=True)["attacker_def"] == "armpw"
    assert game["health"].get_column("health_pct").to_list() == [87, 100]
    assert game["positions"].get_column("unit_id").to_list() == [1, 11]
    assert game["team_stats"].height == 3
    assert (resources["metal_pull"], resources["convert_use"]) == (2.5, 120)
    assert game["army_queues"].height == 2
    states = game["unit_states"].row(1, named=True)
    assert (states["stunned"], states["transporter"], states["fire_state"]) == (True, None, 2)
    targets = game["targets"]
    assert targets.get_column("target_kind").to_list() == ["unit", "unit"]
    assert targets.filter(pl.col("unit_id") == 2).row(0, named=True)["user_target"]
    assert game["coverage"].row(0, named=True)["los"] == "8c00"
    assert game["stockpiles"].row(0, named=True)["queued"] == 2
    queues = tables.expand_queues(game["queues"])
    whole = [[order["command"] for order in queue] for queue in queues["queue"]]
    assert whole == [[-EXTRACTOR], [-BOT], [-BOT], []]
    assert queues["queue"][2][0]["params"] == [100, 30, 112, 0]


def test_format_7_tables_read_with_format_8(tmp_path):
    """Tables written before format 8 have none of its tables and fewer resource and game
    columns."""
    state_dir = tmp_path / "state"
    old = write_state(state_dir / "date=2026-11-20" / "2026-11-20_old.jsonl.gz", lines_v7())
    new = write_state(state_dir / "date=2026-11-21" / "2026-11-21_new.jsonl.gz", lines_v8())
    tables.convert(old)
    tables.convert(new)
    for table in (
        "unit_damage",
        "health",
        "positions",
        "queues",
        "team_stats",
        "army_queues",
        "unit_states",
        "targets",
        "coverage",
        "stockpiles",
    ):
        tables.table_path(old, table).unlink()
    for table, columns in (
        ("resources", tables.FLOW_FIELDS),
        ("game", ("damage_frames", "position_units", "queues", "feature_visibility")),
    ):
        table_file = tables.table_path(old, table)
        pl.read_parquet(table_file).drop(columns).write_parquet(table_file)
    game = tables.read_game(old)
    assert game["queues"].height == 0
    assert dict(game["resources"].schema) == tables.TABLE_SCHEMAS["resources"]
    assert tables.scan(state_dir, "positions").collect().height == 2
    resources = tables.scan(state_dir, "resources").collect()
    assert resources.get_column("metal_sent").null_count() == resources.height // 2
    game_path = tables.table_path(old, "game")
    assert list(read_records(game_path, True)) == list(read_records(old, True))


def test_a_newer_format_is_rejected(tmp_path):
    lines = lines_v8()
    lines[0] = {**lines[0], "v": tables.NEWEST_FORMAT + 1}
    with pytest.raises(ValueError, match="newer"):
        tables.convert(write_state(tmp_path / "game.jsonl.gz", lines))


def test_check_of_format_8(tmp_path):
    checks = tables.check_file(write_state(tmp_path / "game.jsonl.gz", lines_v8()))["army"]
    damage = checks["damage"]
    assert (damage["rows"], damage["damage"], damage["paralysis"]) == (3, 206, 12)
    # the commander's damage to the bot is the damage line of that second, and its hit
    assert damage["seconds_differing_from_damage_lines"] == 1  # the bot's 40.5 has no line
    assert (damage["first_hits"], damage["first_hits_found"]) == (1, 1)
    assert damage["attacker_unknown_share"] == round(5 / 205.5, 4)
    health = checks["health"]
    assert (health["rows"], health["not_a_structure"], health["not_standing"]) == (2, 0, 0)
    positions = checks["positions"]
    assert (positions["rows"], positions["not_mobile"], positions["not_standing"]) == (2, 0, 0)
    assert positions["faster_than_possible"] == 0
    queues = checks["queues"]
    assert queues["by_change"] == {"set": 1, "drop": 2, "head": 1}
    assert queues["not_a_builder_type"] == 0
    assert checks["team_stats"]["units_produced"]["engine_total"] == 1.5
    assert checks["army_queues"]["not_an_army_unit"] == 0
    assert checks["army_queues"]["not_standing"] == 0
    assert checks["unit_states"]["stunned_rows"] == 1
    assert checks["targets"]["target_an_enemy"] == 2
    # team 1 sees the commander of team 0 come into the square it has in sight at 3 s
    lines = lines_v8()
    lines.insert(-1, sight("los", 170, 1, 1, True, 270, 100))
    other = tables.check_file(write_state(tmp_path / "other.jsonl.gz", lines))["army"]
    coverage = other["coverage"]
    assert (coverage["units_in_sight"], coverage["in_a_square_in_sight"]) == (1, 1)


def test_to_tables_rejects_unknown_kinds_missing_header_and_unknown_unit_defs():
    from reason8.headless.state import EndRecordError, StateFormatError

    assert issubclass(EndRecordError, StateFormatError)
    with pytest.raises(StateFormatError, match="no 'header' record"):
        tables.to_tables([], "empty")
    with pytest.raises(StateFormatError, match="no string 't' kind"):
        tables.to_tables([{"f": 0}], "missing-t")
    with pytest.raises(StateFormatError, match="expected 'header' as first"):
        tables.to_tables([LIFE[0]], "no-header")
    with pytest.raises(StateFormatError, match="duplicate 'header'"):
        tables.to_tables([header(5), header(5)], "dup-header")
    with pytest.raises(StateFormatError, match="invalid state format version True"):
        tables.to_tables([{**header(5), "v": True}], "bool-version")
    with pytest.raises(StateFormatError, match="non-integer frame True"):
        tables.to_tables([header(5), event("created", True, 1, COMMANDER, 0, 10, 20)], "bool-frame")
    with pytest.raises(StateFormatError, match="unknown state record kind 'mystery'"):
        tables.to_tables([header(5), {"t": "mystery", "f": 10}], "bad-kind")
    with pytest.raises(StateFormatError, match="unknown unit_def_id 999"):
        tables.to_tables([header(5), event("created", 0, 1, 999, 0, 10, 20)], "bad-def")
    with pytest.raises(StateFormatError, match="invalid unit_def_id True"):
        tables.to_tables([header(5), event("created", 0, 1, True, 0, 10, 20)], "bool-def")
    with pytest.raises(StateFormatError, match="unknown feature_def_id 999"):
        tables.to_tables(
            [
                header(6),
                {
                    "t": "fcreated",
                    "f": 0,
                    "id": 1,
                    "d": 999,
                    "x": 0,
                    "z": 0,
                    "metal": 1,
                    "energy": 0,
                },
            ],
            "bad-fdef",
        )
    with pytest.raises(StateFormatError, match="unknown builder unit_def_id 999"):
        tables.to_tables([{**header(6), "builders": [999]}], "bad-builder")

    # Known measuring-run records are explicitly skipped without raising.
    with_measuring = [
        header(8),
        {"t": "pall", "f": 30, "units": [[1, 10, 20, 100]]},
        {"t": "dev", "f": 30, "rows": []},
        event("created", 0, 1, -1, 0, 10, 20),
    ]
    converted = tables.to_tables(with_measuring, "measuring")
    assert converted["events"].height == 1
    assert converted["events"].row(0, named=True)["unit_def"] is None


def test_read_game_requires_game_and_version_mandated_tables(tmp_path):
    with pytest.raises(FileNotFoundError, match="game.parquet"):
        tables.read_game(tmp_path / "missing")

    v5 = write_state(tmp_path / "v5.jsonl.gz", lines_v5())
    tables.convert(v5)
    tables.table_path(v5, "events").unlink()
    with pytest.raises(FileNotFoundError, match="v5.events.parquet"):
        tables.read_game(v5)

    v6 = write_state(tmp_path / "v6.jsonl.gz", lines_v6())
    tables.convert(v6)
    tables.table_path(v6, "work").unlink()
    with pytest.raises(FileNotFoundError, match="v6.work.parquet"):
        tables.read_game(v6)

    v7 = write_state(tmp_path / "v7.jsonl.gz", lines_v7())
    tables.convert(v7)
    tables.table_path(v7, "visibility").unlink()
    with pytest.raises(FileNotFoundError, match="v7.visibility.parquet"):
        tables.read_game(v7)

    v8 = write_state(tmp_path / "v8.jsonl.gz", lines_v8())
    tables.convert(v8)
    tables.table_path(v8, "army_queues").unlink()
    with pytest.raises(FileNotFoundError, match="v8.army_queues.parquet"):
        tables.read_game(v8)

    # Early format-8 trial exports wrote no extended header columns or their 5 tables.
    game_path = tables.table_path(v8, "game")
    pl.read_parquet(game_path).drop(
        "army_queues", "unit_state_frames", "target_frames", "coverage_frames", "stockpile_frames"
    ).write_parquet(game_path)
    early = tables.read_game(v8)
    assert early["army_queues"].height == 0
    tables.table_path(v8, "queues").unlink()
    with pytest.raises(FileNotFoundError, match="v8.queues.parquet"):
        tables.read_game(v8)
