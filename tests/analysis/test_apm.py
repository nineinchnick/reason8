from ctypes import c_float

import polars as pl

from reason8.analysis.apm import (
    FRAMES_PER_MINUTE,
    INCLUDED,
    PLAYER_SCHEMA,
    WITH_BOTS,
    ActionCounter,
    budget_caps,
    day_apm,
    end_frames,
    event_stream,
    game_apm,
    is_upkeep,
    measure,
    most_in_window,
    order_kind,
    per_minute,
    player_actions,
    report,
)
from reason8.paths import REPO_ROOT
from reason8.replays import tables
from reason8.replays.codes import command_record
from reason8.replays.replay import FORMAT, Replay
from tests import synthetic

MINUTE = FRAMES_PER_MINUTE


def player(player_id, ally_team, skill="[25.0]"):
    return {
        "playerId": player_id,
        "teamId": player_id,
        "allyTeamId": ally_team,
        "skill": skill,
        "skillUncertainty": "3.5",
    }


def select(frame, player_id, *units):
    return {"frame": frame, "type": "select", "player": player_id, "units": list(units)}


def click(frame, player_id, command="MOVE"):
    return {"frame": frame, "type": "cmd", "player": player_id, "via": "COMMAND", "cmd": command}


def widget(frame, player_id, *units, command="MOVE"):
    return {
        "frame": frame,
        "type": "cmd",
        "player": player_id,
        "via": "AICOMMANDS",
        "ai": 255,
        "units": list(units),
        "cmd": command,
    }


def make_replay(events, end_frame=3 * MINUTE, players=None, ais=()):
    return Replay(
        {
            "format": FORMAT,
            "meta": {"endFrame": end_frame, "winningAllyTeamIds": [0], "game": "test"},
            "players": players or [player(0, 0, "[45.5]"), player(1, 1, "[12.0]")],
            "ais": list(ais),
            "events": events,
        }
    )


def test_action_counter_follows_bar_rules():
    counter = ActionCounter()
    assert counter.command(10, [1, 2])
    assert not counter.command(10, [3])  # one action per frame
    assert not counter.command(14, [1])  # unit 1 got a command 4 frames ago
    assert not counter.command(20, [1])  # ...and that one marked it again
    assert counter.command(20 + 7, [1])  # 7 frames later it counts
    assert counter.command(28, [5])  # another unit counts right away
    assert not counter.command(40, [])  # a command to no unit is no action
    assert counter.frames == [10, 27, 28]


def test_held_move_and_dragged_line_are_one_action():
    events = [
        select(-30, 0, 100),  # pregame selection still applies
        *(click(frame, 0) for frame in range(100, 200, 4)),  # right button held
        select(300, 0, 101),
        *(click(300, 0, "BUILD") for _ in range(6)),  # a line of buildings in one frame
    ]
    actions = player_actions(make_replay(events))
    assert actions[0]["clicked"] == [100, 300]
    assert actions[0]["clicked_raw"] == [*range(100, 200, 4), 300]
    assert actions[1]["clicked"] == []


def test_widget_and_clicked_commands_are_counted_apart():
    events = [
        widget(1, 0, 100, 101, 200),  # the units' first commands: free
        select(5, 0, 100),
        click(10, 0),
        widget(10, 0, 100, 101),  # same frame and kind as the click: one action in `all`
        widget(30, 0, 200),
        {**widget(40, 0, 300), "ai": 3},  # a bot's command is not the player's
    ]
    actions = player_actions(make_replay(events))
    assert actions[0]["clicked"] == [10]
    assert actions[0]["widget"] == [10, 30]
    assert actions[0]["all"] == [10, 30]


def test_a_new_units_first_widget_commands_are_free():
    events = [
        widget(100, 0, 500),  # a new unit's settings
        {**widget(100, 0, 500), "cmd": "FIRE_STATE", "cmd_id": 45},
        widget(104, 0, 500),  # within 7 frames of them
        widget(120, 0, 500),
        select(200, 0, 600),
        click(200, 0),  # a click to a unit with no command yet still counts
        widget(200, 0, 600, 601),  # the same frame as the unit's first command: free
    ]
    actions = player_actions(make_replay(events))
    assert actions[0]["widget"] == [120]
    assert actions[0]["clicked"] == [200]
    assert actions[0]["all"] == [120, 200]


def test_most_in_window():
    frames = [0, 5, 10, 29, 30, 31, 100]
    assert most_in_window(frames, 30) == 5  # 5, 10, 29, 30, 31
    assert most_in_window(frames, 1) == 1
    assert most_in_window(frames, 30, start=90) == 1
    assert most_in_window(frames, 30, start=0, end=5) == 4  # only the window from frame 0
    assert most_in_window([], 30) == 0


def test_per_minute_keeps_whole_minutes():
    assert per_minute([0, 10, MINUTE, 2 * MINUTE + 5], 2) == [2, 1]


def test_end_frames():
    players = [player(0, 0), player(1, 0), player(2, 1), player(3, 1)]
    events = [
        {"frame": -100, "type": "playerleft", "player": 3, "reason": 1},
        {"frame": 500, "type": "team", "player": 0, "action": "resign", "param": 0},
        {"frame": 700, "type": "playerleft", "player": 1, "reason": 0},  # came back
        click(800, 1),
        {"frame": 900, "type": "playerleft", "player": 2, "reason": 1},  # left for good
        {"frame": 950, "type": "team", "player": 1, "action": "team_died", "param": 3},
    ]
    ends = end_frames(make_replay(events, end_frame=1000, players=players))
    assert ends == {0: 500, 1: 1000, 2: 900, 3: 950}


def test_game_apm_rows():
    events = [select(0, 0, 100)] + [
        click(minute * MINUTE + 30 * i, 0) for minute in (0, 2) for i in range(3)
    ]
    result = game_apm(make_replay(events, end_frame=3 * MINUTE + 10), "game")
    assert result.game["status"] == INCLUDED and result.game["team_size"] == 1
    first = result.players[0]
    assert (first["skill"], first["minutes"], first["clicked"], first["won"]) == (45.5, 3, 6, True)
    assert first["clicked_max_1s"] == 1 and first["clicked_max_5s"] == 3
    assert result.minutes["clicked"][:3] == [3, 0, 3]
    assert result.minutes["clicked_max_1s"][:3] == [1, 0, 1]
    assert len(result.minutes["minute"]) == 6  # two players, three whole minutes each

    with_bots = game_apm(make_replay(events, ais=[{"teamId": 5}]), "bots")
    assert with_bots.game["status"] == WITH_BOTS and not with_bots.players


def test_measure_and_report(tmp_path):
    out = tmp_path / "tables"
    events = [select(0, 0, 100), select(0, 1, 200)]
    events += [click(frame, 0) for frame in range(0, 3 * MINUTE, 200)]
    events += [widget(frame, 1, 200) for frame in range(0, 3 * MINUTE, 400)]
    later = make_replay(events[:1] + [widget(frame, 0, 100) for frame in range(0, MINUTE, 3)])
    synthetic.write_tables(out, {"2026-11-01_game": make_replay(events), "2026-11-02_game": later})
    counts = measure(tmp_path / "apm", tables_dir=out, jobs=2)
    assert counts == {"replays": 2, "games": 2, "players": 4}
    games = pl.read_parquet(tmp_path / "apm" / "games.parquet")
    assert games["replay"].to_list() == ["2026-11-01_game", "2026-11-02_game"]
    assert games["status"].to_list() == [INCLUDED, INCLUDED]
    players = pl.read_parquet(tmp_path / "apm" / "players.parquet")
    assert players.to_dicts() == [
        {name: pl.Series([value], dtype=PLAYER_SCHEMA[name]).item() for name, value in row.items()}
        for replay, name in ((make_replay(events), "2026-11-01_game"), (later, "2026-11-02_game"))
        for row in game_apm(replay, name).players
    ]
    minutes = pl.read_parquet(tmp_path / "apm" / "minutes.parquet")
    assert minutes.height == 12 and minutes["clicked"].sum() == 27
    text = report(tmp_path / "apm")
    assert "## Actions per minute, `clicked`, by game phase" in text
    assert "| 40 and up | 6 |" in text  # player-minutes of the two players with 45.5


def test_day_apm_reads_in_chunks(tmp_path):
    events = [select(0, 0, 100)] + [click(frame, 0) for frame in range(0, 2 * MINUTE, 50)]
    out = synthetic.write_tables(
        tmp_path / "tables",
        {"2026-11-01_a": make_replay(events), "2026-11-01_b": make_replay(events[:5])},
    )
    (day,) = tables.open_source(out).by_day()
    whole = day_apm(day)
    assert {name: result.players for name, result in day_apm(day, chunk=1).items()} == {
        name: result.players for name, result in whole.items()
    }
    assert sorted(whole) == ["2026-11-01_a", "2026-11-01_b"]


def test_order_kind_leaves_out_parameters_and_units():
    build = {"type": "cmd", "cmd": "BUILD", "cmd_id": -3, "unit": "armmex", "opts": ["shift"]}
    there = order_kind({**build, "params": [1, 2, 3], "units": [1]})
    assert there == order_kind({**build, "params": [9, 9, 9], "units": [2]}) == "-3:armmex:32:"
    assert order_kind({**build, "opts": []}) != there
    insert = {"type": "cmd", "cmd": "INSERT", "cmd_id": 1, "opts": ["alt"], "inner": build}
    assert order_kind(insert) == "-3:armmex:32:128"
    assert order_kind({"type": "select", "units": [1]}) is None


def test_destination_cells_match_the_native_counter_and_replay_tables(tmp_path):
    source = (REPO_ROOT / "ai/native/test_budget.cpp").read_text(encoding="utf-8")
    rows = source.split("DESTINATIONS = {\n")[1].split("\n};")[0].splitlines()
    events = []
    counter = ActionCounter()
    for unit, row in enumerate(rows, start=1):
        fields = row.strip().removeprefix("{").removesuffix("},").split(", ")
        frame, command_id, options, insert_options = map(int, fields[:4])
        x, z = (c_float(float(value.removesuffix("f"))).value for value in fields[4:6])
        target_unit, counted = fields[6:]
        params = [x] if target_unit == "true" else [x, 0, z]
        if insert_options:
            command = command_record(1, insert_options, [0, command_id, options, *params], [])
        else:
            # Keep raw Float32 values: command_record normalizes non-finite numbers to None.
            command = command_record(command_id, options, [], []) | {"params": params}
        event = widget(frame, 0, unit) | command | {"via": "AICOMMAND"}
        events.append(event)
        assert counter.command(frame, [unit], order_kind(event)) == (counted == "true"), row

    assert replay_kinds(tmp_path, events) == [order_kind(event) for event in events]


def test_only_single_recipient_right_button_batches_share_a_formation_key(tmp_path):
    move = widget(10, 0, 1) | command_record(10, tables.RIGHT, [0, 0, 0], [])
    for change in ({"units": [1, 2]}, {"via": "COMMAND"}, {"via": "AICOMMAND"}, {"opts": []}):
        first = move | change
        assert order_kind(first) != order_kind(first | {"params": [1024, 0, 0]})
    assert order_kind(move) == order_kind(move | {"units": [2], "params": [4096, 0, 0]})

    events = [
        widget(10, 0, unit) | command_record(10, options, [x, 0, 0], [])
        for options in (tables.RIGHT | tables.SHIFT, tables.SHIFT)
        for unit, x in ((1, 0), (2, 4096))
    ]
    expected = ["10::48::formation", "10::48::formation", "10::32::0:0", "10::32::4:0"]
    assert [order_kind(event) for event in events] == expected
    assert replay_kinds(tmp_path, events) == expected


def test_movement_uses_only_the_first_complete_ground_point(tmp_path):
    fight = click(10, 0) | command_record(16, 0, [0, 1, 1024, 2048, 3, 4096], [])
    assert order_kind(fight) == order_kind(fight | {"params": [0, 5, 1024]})
    incomplete = ([], [42], [0, 1], [None, 1, 2], [0, 1, float("inf")], [float("nan"), 1, 2])
    events = [fight | {"params": params} for params in incomplete]
    expected = ["16::0:"] * len(events)
    assert [order_kind(event) for event in events] == expected
    assert replay_kinds(tmp_path, events) == expected


def replay_kinds(tmp_path, events):
    name = "2026-11-01_movement"
    synthetic.write_tables(tmp_path, {name: make_replay(events)})
    stream = event_stream(tables.open_source(tmp_path), [name]).collect()
    return stream["kind"].to_list()


def test_each_kind_of_order_in_a_frame_is_an_action():
    move, queued_move, fire_state, attack = "10::0:", "10::32:", "45::0:", "20::0:"
    counter = ActionCounter()
    assert counter.command(10, [1], move)
    assert counter.command(10, [1], queued_move)  # a path to one unit: two clicks
    assert counter.command(10, [2], fire_state)
    assert not counter.command(10, [3], fire_state)  # the same kind: the same action
    assert not counter.command(12, [1], attack)  # the frame's marks hold from frame 11 on
    assert counter.command(12, [4], attack)
    assert counter.frames == [10, 10, 10, 12]


def test_player_actions_count_kinds():
    move = {"cmd": "MOVE", "cmd_id": 10}
    events = [
        widget(1, 0, 100, 101),  # the units' first commands: free
        select(0, 0, 100, 101),
        {**click(50, 0), **move},
        {**click(50, 0), **move, "opts": ["shift"]},  # a queued move in the same frame
        *({**widget(50, 0, unit), **move} for unit in (100, 101)),  # a formation move
        {**widget(50, 0, 100), "cmd": "FIRE_STATE", "cmd_id": 45},
    ]
    actions = player_actions(make_replay(events))
    assert actions[0]["clicked"] == [50, 50]
    assert actions[0]["widget"] == [50, 50]
    assert actions[0]["all"] == [50, 50, 50]  # the formation move is a MOVE, like the click


def test_upkeep_is_a_closed_set():
    def kind(command_id, *options, **command):
        return order_kind({"type": "cmd", "cmd_id": command_id, "opts": list(options), **command})

    upkeep = [
        kind(2),  # REMOVE
        kind(34571),  # PRIORITY
        kind(16, "meta"),  # the FIGHT that keeps a construction turret working
        kind(16, "meta", "shift"),
        kind(40, "internal"),  # an idle builder's REPAIR
        kind(1, cmd="INSERT", inner={"cmd_id": -3, "opts": ["internal"]}),  # a factory's quota
    ]
    assert all(map(is_upkeep, upkeep))
    actions = [
        kind(16),
        kind(10, "meta"),
        kind(0),  # STOP
        kind(45),  # FIRE_STATE
        kind(100, "shift"),  # STOCKPILE
        kind(1, "alt", cmd="INSERT", inner={"cmd_id": -3, "opts": []}),
        None,  # a counter without kinds
    ]
    assert not any(map(is_upkeep, actions))


def test_the_budget_leaves_out_upkeep_and_its_marks():
    events = [
        widget(1, 0, 100),  # the unit's first command: free
        {**widget(50, 0, 100, command="REMOVE"), "cmd_id": 2},
        {**widget(53, 0, 100), "cmd_id": 10},  # within 7 frames of the upkeep
    ]
    actions = player_actions(make_replay(events))
    assert actions[0]["all"] == actions[0]["widget"] == [50]
    assert actions[0]["budget"] == [53]


def test_running_budget_starts_with_the_fifth_minute():
    events = [select(0, 0, 100)]
    events += [click(minute * MINUTE + 30 * i, 0) for minute in range(6) for i in range(minute)]
    result = game_apm(make_replay(events, end_frame=6 * MINUTE), "game")
    assert result.minutes["budget"][:6] == [0, 1, 2, 3, 4, 5]
    assert result.minutes["budget_last_5min"][:6] == [None] * 4 + [10, 15]


def test_budget_caps_cover_nine_in_ten():
    band = "30-40"
    players = pl.DataFrame(
        {
            "skill_band": [band] * 11,
            "minutes": [6] * 11,
            "budget_max_1s": range(11),
            "budget_max_10s": range(0, 110, 10),
        }
    )
    minutes = pl.DataFrame(
        {
            "skill_band": [band] * 11,
            "minute": [0, 1, *range(2, 11)],
            "budget": [3, 5, *range(20, 29)],
            "budget_last_5min": [None] * 4 + list(range(100, 107)),
        }
    )
    assert budget_caps(players, minutes).to_dicts() == [
        {
            "skill_band": band,
            "any 1 s": 9,
            "any 10 s": 90,
            "any 60 s": 27,
            "any 60 s, first 2 min": 4,  # 4.8
            "any 5 min": 105,  # 105.4
        }
    ]


def test_budget_caps_round_the_interpolated_quantile_down():
    # The p90 of 20 values is a tenth of the way from the 18th to the 19th (index 17.1),
    # and of 3 values eight tenths of the way from the 2nd to the 3rd (index 1.8).
    players = pl.DataFrame(
        {
            "skill_band": ["10-20"] * 20 + ["30-40"] * 3,
            "minutes": [5] * 23,
            "budget_max_1s": [0] * 17 + [7, 17, 17] + [2, 4, 9],
            "budget_max_10s": [0] * 17 + [7, 8, 8] + [2, 4, 5],
        }
    )
    minutes = pl.DataFrame(
        {
            "skill_band": ["10-20", "30-40"],
            "minute": [0, 0],
            "budget": [1, 1],
            "budget_last_5min": [1, 1],
        }
    )
    caps = budget_caps(players, minutes).sort("skill_band")
    assert caps["any 1 s"].to_list() == [8, 8]  # 8.0 and 8.0; the nearest values are 7 and 9
    assert caps["any 10 s"].to_list() == [7, 4]  # 7.1 and 4.8; the nearest values are 7 and 5
