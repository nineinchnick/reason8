"""Tests for the clean-games table, on made-up games written into the tables."""

import copy
import json

import polars as pl
import pytest

from reason8 import cli
from reason8.analysis import unit_classes as classes
from reason8.headless import tables as state_tables
from reason8.openings import clean
from reason8.openings.dataset import PLAY_CHANGING_MODE, SHORT_GAME
from reason8.paths import partition
from reason8.replays import widgets
from reason8.replays.replay import GAME_SPEED, load_replay
from tests import synthetic
from tests.openings.test_dataset import FIXTURE

MINUTE = 60 * GAME_SPEED
GAME_END = 25 * MINUTE
# The fixture's players: team id -> ally team; one player per team.
TEAMS = {player["teamId"]: player["allyTeamId"] for player in load_replay(FIXTURE).doc["players"]}
TEAMMATES = sorted(team for team, ally in TEAMS.items() if ally == 0)
PLAYER, DONOR = TEAMMATES[0], TEAMMATES[1]
DONOR_STOP = 20 * MINUTE + 5 * GAME_SPEED


def command(frame: int, team: int, *, via: str = "COMMAND") -> dict:
    return synthetic._command(frame, team, team, "MOVE", via=via, cmd_id=10, params=[1, 0, 1])


def game(name: str, change=None) -> tuple[str, dict]:
    """A game of 25 minutes in which every player gives a command every minute; `change`
    makes it unclean."""
    document = copy.deepcopy(load_replay(FIXTURE).doc)
    document["meta"]["endFrame"] = GAME_END
    for player in document["players"]:
        player["skill"] = "[30.0]"
    document["events"] = [
        {"frame": 0, "type": "start"},
        *(
            command(minute * MINUTE + 100, team)
            for minute in range(GAME_END // MINUTE)
            for team in TEAMS
        ),
        {"frame": GAME_END, "type": "gameover", "player": 0, "winners": [0]},
    ]
    if change is not None:
        change(document)
    document["events"].sort(key=lambda event: event["frame"])
    return name, document


def leave(team: int, frame: int, *, resign: bool) -> dict:
    if resign:
        return {"frame": frame, "type": "team", "player": team, "action": "resign", "param": team}
    return {"frame": frame, "type": "playerleft", "player": team, "reason": 0}


def stop(team: int, frame: int, *, resign: bool = True):
    def change(document):
        document["events"] = [
            event
            for event in document["events"]
            if not (event["type"] == "cmd" and event["player"] == team and event["frame"] > frame)
        ]
        document["events"].append(leave(team, frame, resign=resign))

    return change


def idle(team: int, minutes: range):
    def change(document):
        document["events"] = [
            event
            for event in document["events"]
            if not (
                event["type"] == "cmd"
                and event["player"] == team
                and event["frame"] // MINUTE in minutes
            )
        ]

    return change


def periodic(team: int, gap: int, count: int):
    def change(document):
        document["events"] += [
            command(GAME_SPEED + index * gap, team, via="AICOMMAND") for index in range(count)
        ]

    return change


def below_lobby(team: int):
    def change(document):
        for player in document["players"]:
            if player["teamId"] == team:
                player["skill"] = "[5.0]"

    return change


def option(name: str, value: str):
    def change(document):
        document["modoptions"][name] = value

    return change


def ending_at(frame: int):
    def change(document):
        document["meta"]["endFrame"] = frame
        for event in document["events"]:
            if event["type"] == "gameover":
                event["frame"] = frame
        document["events"] = [event for event in document["events"] if event["frame"] <= frame]

    return change


DAY = "2026-11-01"
GAMES = dict(
    [
        game(f"{DAY}_10-00-00-000_Map A_2026.09.03"),
        game(f"{DAY}_10-01-00-000_Map A_2026.09.03", stop(PLAYER, 8 * MINUTE)),
        game(f"{DAY}_10-02-00-000_Map A_2026.09.03", stop(PLAYER, 8 * MINUTE, resign=False)),
        # a resign at the end of a lost game is how games end
        game(f"{DAY}_10-03-00-000_Map A_2026.09.03", stop(PLAYER, GAME_END - MINUTE)),
        # after 20:00 the models do not look
        game(f"{DAY}_10-04-00-000_Map A_2026.09.03", stop(PLAYER, 21 * MINUTE)),
        game(f"{DAY}_10-05-00-000_Map A_2026.09.03", idle(PLAYER, range(5, 8))),
        game(f"{DAY}_10-06-00-000_Map A_2026.09.03", idle(PLAYER, range(5, 7))),
        game(f"{DAY}_10-07-00-000_Map A_2026.09.03", periodic(PLAYER, 15, 300)),
        game(f"{DAY}_10-08-00-000_Map A_2026.09.03", periodic(PLAYER, 15, 100)),
        game(f"{DAY}_10-09-00-000_Map A_2026.09.03", below_lobby(PLAYER)),
        game(f"{DAY}_10-10-00-000_Map A_2026.09.03"),  # a build-deciding widget
        game(f"{DAY}_10-11-00-000_Map A_2026.09.03"),  # only the copy-queue widget
        game(f"{DAY}_10-12-00-000_Map A_2026.09.03", option("evocom", "1")),
        game(f"{DAY}_10-13-00-000_Map A_2026.09.03", ending_at(9 * MINUTE)),
        # the donor stops after 20:00 and gives the player its army just before
        game(f"{DAY}_10-14-00-000_Map A_2026.09.03", stop(DONOR, DONOR_STOP)),
    ]
)
NAMES = list(GAMES)
WIDGETS = {NAMES[10]: ["OP Macro"], NAMES[11]: ["Constructors copy queue of Constructors"]}
EXPECTED = {
    NAMES[0]: [],
    NAMES[1]: [clean.STOPPED],
    NAMES[2]: [clean.STOPPED],
    NAMES[3]: [],
    NAMES[4]: [],
    NAMES[5]: [clean.IDLE],
    NAMES[6]: [],
    NAMES[7]: [clean.PERIODIC_ORDERS],
    NAMES[8]: [],
    NAMES[9]: [clean.FAR_BELOW_LOBBY],
    NAMES[10]: [clean.BUILD_WIDGET],
    NAMES[11]: [],
    NAMES[12]: [PLAY_CHANGING_MODE],
    NAMES[13]: [SHORT_GAME],
    NAMES[14]: [clean.TOOK_OVER],
}


def write_widgets(directory):
    rows = [
        {
            "replay_file_name": f"{name}.sdfz",
            "player_id": PLAYER,
            "team_id": PLAYER,
            "frame": GAME_SPEED,
            "widget_count": len(names),
            "truncated": False,
            "widgets": [
                {"name": widget, "author": None, "hash": None, "state": 1, "description": None}
                for widget in [*names, *names]  # reported twice: counted once
            ],
        }
        for name, names in WIDGETS.items()
    ]
    directory.mkdir()
    pl.DataFrame(rows, schema=widgets.REPORT_SCHEMA).write_parquet(directory / widgets.REPORTS_FILE)


def write_state(directory, unit_classes):
    """The state of the last game: 1,200 metal of army given to the player by the donor
    in the seconds before it stopped; 900 metal of army given a minute before, a
    structure, and army given after 20:00 do not count."""
    name = NAMES[14]
    rows = [
        (19 * MINUTE, 1, "corak", PLAYER, DONOR),
        (20 * MINUTE - 2 * GAME_SPEED, 2, "corraid", PLAYER, DONOR),
        (20 * MINUTE - GAME_SPEED, 3, "corraid", PLAYER, DONOR),
        (20 * MINUTE - GAME_SPEED, 4, "cormex", PLAYER, DONOR),
        (20 * MINUTE + GAME_SPEED, 5, "corak", PLAYER, DONOR),
    ]
    events = pl.DataFrame(
        [
            {"replay": name, "frame": frame, "kind": "given", "unit_id": unit_id}
            | {"unit_def": unit_def, "team": team, "from_team": from_team}
            for frame, unit_id, unit_def, team, from_team in rows
        ]
    )
    path = state_tables.table_path(directory / partition(name) / name, "events")
    path.parent.mkdir(parents=True)
    events.write_parquet(path)
    pl.DataFrame(
        {
            "unit_def": ["corak", "corraid", "cormex"],
            "class": [classes.ASSAULT, classes.ASSAULT, classes.STRUCTURE],
            "metal": [900.0, 600.0, 50.0],
        }
    ).write_parquet(unit_classes)


@pytest.fixture
def setup(tmp_path):
    synthetic.write_tables(tmp_path / "tables", GAMES)
    write_widgets(tmp_path / "widgets")
    write_state(tmp_path / "state", tmp_path / "unit_classes.parquet")
    games = pl.DataFrame(
        {
            "match_id": list(range(len(NAMES))),
            "replay_file_name": [f"{name}.sdfz" for name in NAMES],
            "map": ["Map A"] * len(NAMES),
            "split": ["train"] * len(NAMES),
        }
    )
    return tmp_path, games


def test_build_gives_each_game_its_reasons(setup):
    directory, games = setup
    manifest = clean.build(
        directory / "clean_games",
        games,
        tables_dir=directory / "tables",
        widgets_dir=directory / "widgets",
        states=[directory / "state"],
        unit_classes=directory / "unit_classes.parquet",
        log=lambda message: None,
    )
    verdicts = clean.clean_games(directory / "clean_games")
    found = dict(verdicts.select(clean.replay_stem(), pl.col("reasons")).iter_rows())
    assert found == EXPECTED
    assert verdicts["clean"].to_list() == [not reasons for reasons in EXPECTED.values()]
    assert verdicts.filter("state_checked")["match_id"].to_list() == [14]
    assert manifest["clean"] == sum(not reasons for reasons in EXPECTED.values())
    players = clean.clean_players(directory / "clean_games")
    assert players.schema == clean.PLAYER_SCHEMA
    assert manifest["players"] == players.height == 13 * len(TEAMS)
    assert manifest["clean_players"] == players.filter("clean").height
    assert players.filter(~pl.col("clean")).select("match_id", "reasons").rows() == [
        (index, EXPECTED[name])
        for index, name in enumerate(NAMES)
        if EXPECTED[name] and index not in (12, 13)
    ]
    takeover = players.filter(pl.col("match_id") == 14, pl.col("team_id") == PLAYER)
    assert takeover["army_metal_from_stopped"].to_list() == [1200.0]


def test_clean_match_ids_for_resimulated_games_need_a_state_check(setup):
    directory, games = setup
    clean.build(
        directory / "clean_games",
        games,
        tables_dir=directory / "tables",
        widgets_dir=directory / "widgets",
        log=lambda message: None,
    )
    every_clean = {index for index, name in enumerate(NAMES) if not EXPECTED[name]} | {14}
    assert clean.clean_match_ids(directory=directory / "clean_games") == every_clean
    assert clean.clean_match_ids([0, 1, 14], directory=directory / "clean_games") == {0, 14}
    with pytest.raises(ValueError, match="no state check"):
        clean.clean_match_ids([0], resimulated=True, directory=directory / "clean_games")

    path = directory / "clean_games"
    with pytest.raises(ValueError, match="no state check"):
        clean.clean_player_keys([1], resimulated=True, directory=path)
    assert (14, PLAYER) in clean.clean_player_keys(directory=path)
    clean.clean_players(path).drop("clean", "reasons").write_parquet(path / clean.PLAYERS_FILE)
    with pytest.raises(ValueError, match="--state-only"):
        clean.clean_player_keys(directory=path)

    recheck = ["clean-games", "--out", str(directory / "clean_games"), "--state-only"]
    recheck += ["--state", str(directory / "state")]
    recheck += ["--unit-classes", str(directory / "unit_classes.parquet")]
    assert cli.main(recheck) == 0
    assert clean.clean_match_ids([0, 14], directory=directory / "clean_games") == {0}
    with pytest.raises(ValueError, match="no state check"):
        clean.clean_match_ids([0], resimulated=True, directory=directory / "clean_games")
    manifest = json.loads((directory / "clean_games" / "manifest.json").read_text())
    assert manifest["state_checked"] == 1
    assert clean.clean_player_keys([12, 13, 14], resimulated=True, directory=path) == {
        (14, team) for team in TEAMS if team != PLAYER
    }
    assert manifest["clean_players"] == clean.clean_players(path).filter("clean").height


def test_missing_game_verdict_cannot_supply_builder_samples(setup):
    directory, games = setup
    path = synthetic.write_clean_games(directory / "clean_games", games)
    clean.clean_games(path).filter(pl.col("match_id") != 1).write_parquet(path / clean.GAMES_FILE)
    with pytest.raises(ValueError, match="no state check.*match 1"):
        clean.clean_player_keys([0, 1], resimulated=True, directory=path)
    assert clean.clean_player_keys([0], resimulated=True, directory=path) == {
        (0, team) for team in TEAMS
    }


def test_register_clean_games_gives_sql_the_verdicts(setup):
    import duckdb

    directory, games = setup
    synthetic.write_clean_games(directory / "clean_games", games, unclean=[1, 2])
    connection = duckdb.connect()
    clean.register_clean_games(connection, directory / "clean_games")
    kept = connection.sql("select match_id from clean_games where clean order by 1").fetchall()
    assert [row[0] for row in kept] == [index for index in range(len(NAMES)) if index not in (1, 2)]
    clean.register_clean_players(connection, directory / "clean_games")
    assert connection.sql(
        "select match_id, team_id from clean_players where not clean order by 1"
    ).fetchall() == [(1, 0), (2, 0)]
