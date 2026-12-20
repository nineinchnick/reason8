"""The looks at idle builders in a game against the players' looks in the policy file."""

from reason8.bot import events, looks
from reason8.policy import export

FIRST = [30, 60]
EVERY = 300


def look(kind, index, then, *, since=1000, lag=2, late=None, ordered_after=0):
    """A look event `lag` frames after the look's frame, or `late` frames after it for a
    look no wait of the library held (no lag)."""
    idle = FIRST[index] if index < len(FIRST) else FIRST[-1] + (index - 1) * EVERY
    until = since + idle + ordered_after if then != "left" else since + idle + 30
    return events.make(
        "look",
        frame=since + idle + (lag if lag is not None else late or 0),
        team=1,
        unit=7,
        builder_kind=kind,
        look=index,
        since=since,
        idle=idle,
        lag=lag,
        then=then,
        until=until,
        leave=0.5,
    )


def test_stretch_lengths_follow_the_share_left_at_each_look_and_the_order_times():
    rows = [
        {"looks": 10, "left": 0.5, "ordered_after": [10.0]},
        {"looks": 5, "left": 0.0, "ordered_after": [20.0]},
    ]
    # half end 10 frames after the first look, the rest 20 after the second
    assert looks.lengths(rows, FIRST, EVERY) == {"median": 1.33, "p90": 2.67, "dropped": 0}
    # the last row serves every later look, 300 frames apart
    later = [rows[0], {"looks": 5, "left": 0.5, "ordered_after": [0.0]}]
    found = looks.lengths(later, FIRST, EVERY)
    # of every 16: 8 end at 1 s, 4 at 2 s, 2 at 12 s, 1 at 22 s
    assert (found["median"], found["p90"]) == (1.33, 22.0)
    assert looks.lengths([{"looks": 0, "left": None, "ordered_after": []}] * 2, FIRST, EVERY) == {
        "median": None,
        "p90": None,
        "dropped": 1.0,
    }


def test_a_game_that_looks_as_players_do_matches_their_lengths(tmp_path):
    played = [
        look("factory", 0, "left"),
        look("factory", 0, "order", lag=12, ordered_after=0),
        look("factory", 1, "later", since=2000, lag=None, ordered_after=20),
        look("factory", 1, "later", since=3000, ordered_after=20),
        look("commander", 0, "left"),
    ]
    players = {
        "first_frames": FIRST,
        "every_frames": EVERY,
        "kinds": {
            "factory": [
                {"looks": 2, "left": 0.5, "ordered_after": [0.0]},
                {"looks": 2, "left": 0.0, "ordered_after": [20.0]},
            ],
            "construction": [{"looks": 1, "left": 0.0, "ordered_after": [5.0]}] * 2,
        },
        "first_looks_by_minute": {
            "factory": [{"looks": 2, "left": 0.5}] + [{"looks": 0, "left": None}] * 59
        },
    }
    model, inputs = export.synthetic_model()
    policy = tmp_path / "policy.r8onnx"
    export.write_file(policy, model, inputs, {"name": "test"}, players=players)
    found = looks.compare(played, policy, last_frame=3600)
    # a kind the game never looked at, or players never left, is not compared
    assert set(found) == {"factory"}
    factory = found["factory"]
    assert factory["first_looks"] == 2
    assert factory["on_grid"] == 0.5  # one decided 12 frames late
    assert factory["left_at_first_look"] == factory["players_left_at_first_look"] == 0.5
    assert factory["lengths_s"] == factory["players_lengths_s"]


def test_a_file_without_players_looks_is_not_compared(tmp_path):
    model, inputs = export.synthetic_model()
    policy = tmp_path / "policy.r8onnx"
    export.write_file(policy, model, inputs, {"name": "test"})
    assert looks.compare([look("factory", 0, "left")], policy, last_frame=3600).startswith(
        "not checked"
    )


def test_the_share_left_at_the_first_look_is_players_in_the_minutes_the_game_covered(tmp_path):
    early, late = {"looks": 3, "left": 1.0}, {"looks": 1, "left": 0.0}
    players = {
        "first_frames": FIRST,
        "every_frames": EVERY,
        "kinds": {"factory": [{"looks": 4, "left": 0.75, "ordered_after": [0.0]}] * 2},
        "first_looks_by_minute": {
            "factory": [early, {"looks": 0, "left": None}, late] + [late] * 57
        },
    }
    model, inputs = export.synthetic_model()
    policy = tmp_path / "policy.r8onnx"
    export.write_file(policy, model, inputs, {"name": "test"}, players=players)
    played = [look("factory", 0, "left")]
    # a game of a minute and a half covers players' first two minutes, not the third
    factory = looks.compare(played, policy, last_frame=2700)["factory"]
    assert factory["players_left_at_first_look"] == 1.0
    assert factory["players_left_at_first_look_whole_games"] == 0.75
    three_minutes = looks.compare(played, policy, last_frame=5400)["factory"]
    assert three_minutes["players_left_at_first_look"] == 0.75


def test_a_look_no_wait_held_counts_on_the_grid_by_how_late_it_was_decided():
    rows = looks.rows_of(
        [
            look("construction", 0, "left", lag=2),
            # reached the player on its own, 3 frames after the look's frame
            look("construction", 0, "left", lag=None, late=3),
            look("construction", 0, "left", lag=None, late=20),
            look("construction", 0, "left", lag=12),
        ],
        len(FIRST),
    )
    assert rows["construction"][0]["on_grid"] == 0.5
